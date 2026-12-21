import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import gmsh
import numpy as np
import dolfinx
from dolfinx import mesh
from dolfinx.fem.petsc import assemble_matrix
from dolfinx.io import gmsh as dolfinx_gmsh
from mpi4py import MPI
from petsc4py import PETSc
from scipy.optimize import minimize

import basix.ufl
import pain_control_fenicsx as model


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results_2d" / "mass_matrix_spatial_optimum_comparison"
L_SHAPE_MESH = (
    ROOT / "results" / "2d" / "mesh" / "lshape_spatial_mass_reproduction.npz"
)
BLOB_AREA = 0.8006
BLOB_MESH_SIZE = 0.05
BLOB_BOUNDARY_SAMPLES = 48
BLOB_RADIAL_PROFILE = (
    "r(theta)=R*(1+0.12*cos(3*theta)+0.06*sin(2*theta)"
    "+0.03*cos(5*theta+0.4)); polygon scaled to area 0.8006"
)


def polygon_area(points):
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * abs(
        np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    )


def mesh_area(coordinates, triangles):
    vertices = coordinates[triangles]
    cross = (
        (vertices[:, 1, 0] - vertices[:, 0, 0])
        * (vertices[:, 2, 1] - vertices[:, 0, 1])
        - (vertices[:, 1, 1] - vertices[:, 0, 1])
        * (vertices[:, 2, 0] - vertices[:, 0, 0])
    )
    return 0.5 * float(np.abs(cross).sum())


def edge_length_statistics(coordinates, triangles):
    pairs = np.vstack(
        [
            triangles[:, [first, second]]
            for first, second in ((0, 1), (0, 2), (1, 2))
        ]
    )
    edges = np.unique(np.sort(pairs, axis=1), axis=0)
    lengths = np.linalg.norm(
        coordinates[edges[:, 0]] - coordinates[edges[:, 1]], axis=1
    )
    return float(lengths.mean()), float(lengths.max())


def create_regenerated_blob_mesh(mesh_size=BLOB_MESH_SIZE):
    theta = np.linspace(
        0.0, 2.0 * np.pi, BLOB_BOUNDARY_SAMPLES, endpoint=False
    )
    radial = (
        1.0
        + 0.12 * np.cos(3.0 * theta)
        + 0.06 * np.sin(2.0 * theta)
        + 0.03 * np.cos(5.0 * theta + 0.4)
    )
    unit_points = np.column_stack(
        (radial * np.cos(theta), radial * np.sin(theta))
    )
    unit_area = polygon_area(unit_points)
    points = 0.5 + unit_points * np.sqrt(BLOB_AREA / unit_area)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("regenerated_blob_mass_comparison")
        point_tags = [
            gmsh.model.geo.addPoint(float(x), float(y), 0.0, mesh_size)
            for x, y in points
        ]
        line_tags = [
            gmsh.model.geo.addLine(
                point_tags[index], point_tags[(index + 1) % len(point_tags)]
            )
            for index in range(len(point_tags))
        ]
        loop_tag = gmsh.model.geo.addCurveLoop(line_tags)
        surface_tag = gmsh.model.geo.addPlaneSurface([loop_tag])
        gmsh.model.geo.synchronize()
        gmsh.model.addPhysicalGroup(2, [surface_tag], 1)
        gmsh.model.addPhysicalGroup(1, line_tags, 2)
        gmsh.model.mesh.generate(2)
        domain = dolfinx_gmsh.model_to_mesh(
            gmsh.model, MPI.COMM_WORLD, rank=0, gdim=2
        ).mesh
    finally:
        gmsh.finalize()

    coordinates = np.asarray(domain.geometry.x[:, :2], dtype=float)
    domain.topology.create_connectivity(2, 0)
    triangles = np.asarray(
        domain.topology.connectivity(2, 0).array, dtype=np.int64
    ).reshape(-1, 3)
    return domain, coordinates, triangles


def load_saved_l_shape_mesh():
    with np.load(L_SHAPE_MESH) as saved:
        coordinates = np.asarray(saved["coordinates"], dtype=float)
        triangles = np.asarray(saved["triangles"], dtype=np.int64)
    coordinate_element = basix.ufl.element(
        "Lagrange", "triangle", 1, shape=(2,)
    )
    domain = mesh.create_mesh(
        MPI.COMM_WORLD, triangles, coordinate_element, coordinates
    )
    return domain, coordinates, triangles


class SharedPETScForwardSolver(model.FenicsForwardSolver):
    def __init__(self, resolution, p, domain, mass_lumped):
        super().__init__(
            resolution=resolution,
            p=p,
            domain=domain,
            mass_lumped=mass_lumped,
        )
        self._petsc_matrices = []
        self._petsc_solvers = []
        self._M_backend = self._petsc_from_csr(self.M)
        self._Au_backend = self._petsc_from_csr(self.Au)
        self._Bu_backend = self._petsc_from_csr(self.Bu)
        self._AC_backend = self._petsc_from_csr(self.AC)
        self._BC_backend = self._petsc_from_csr(self.BC)
        self._ksp_u = self._create_lu_solver(self._Au_backend)
        self._ksp_c = self._create_lu_solver(self._AC_backend)

    def _petsc_from_csr(self, matrix):
        matrix = matrix.tocsr(copy=True)
        matrix.sum_duplicates()
        matrix.sort_indices()
        petsc_matrix = PETSc.Mat().createAIJ(
            size=matrix.shape,
            csr=(
                matrix.indptr.astype(PETSc.IntType, copy=False),
                matrix.indices.astype(PETSc.IntType, copy=False),
                matrix.data,
            ),
            comm=MPI.COMM_WORLD,
        )
        petsc_matrix.assemble()
        self._petsc_matrices.append(petsc_matrix)
        return petsc_matrix

    def _create_lu_solver(self, matrix):
        solver = PETSc.KSP().create(MPI.COMM_WORLD)
        solver.setOperators(matrix)
        solver.setType(PETSc.KSP.Type.PREONLY)
        solver.getPC().setType(PETSc.PC.Type.LU)
        solver.setUp()
        self._petsc_solvers.append(solver)
        return solver

    def solve(self, uniform_input=False, gaussian_stimulus=False, control=None):
        p = self.p
        self.u_history.fill(0.0)
        self.C_history.fill(0.0)
        self.S_history.fill(0.0)
        coordinates = self.V.tabulate_dof_coordinates()
        stimulus = np.zeros(coordinates.shape[0], dtype=float)
        if gaussian_stimulus:
            stimulus = p.I0 * np.exp(
                -(
                    (coordinates[:, 0] - p.xs) ** 2
                    + (coordinates[:, 1] - p.ys) ** 2
                )
                / (2.0 * p.sigma**2)
            )
        elif uniform_input:
            stimulus.fill(p.I0)

        u = self._Au_backend.createVecRight()
        c = self._AC_backend.createVecRight()
        reaction_u = self._M_backend.createVecRight()
        reaction_c = self._M_backend.createVecRight()
        rhs_u = self._Au_backend.createVecLeft()
        rhs_c = self._AC_backend.createVecLeft()
        mass_reaction_u = self._M_backend.createVecLeft()
        mass_reaction_c = self._M_backend.createVecLeft()
        self._petsc_vectors = [
            u,
            c,
            reaction_u,
            reaction_c,
            rhs_u,
            rhs_c,
            mass_reaction_u,
            mass_reaction_c,
        ]
        try:
            for n in range(p.Nt):
                time = n * p.dt
                chi = 1.0 if p.ton <= time < p.toff else 0.0
                u_n = self.u_history[n]
                c_n = self.C_history[n]
                s_n = self.S_history[n]
                reaction_u_values = (
                    -p.a * u_n
                    + model.f_u(u_n, p)
                    - p.k * model.g_s(s_n) * c_n * u_n
                    + chi * stimulus
                )
                if control is None:
                    control_n = p.W_uniform
                else:
                    control_n = control[n]
                reaction_c_values = -p.gamma * c_n + control_n

                u.array[:] = u_n
                self._Bu_backend.mult(u, rhs_u)
                reaction_u.array[:] = reaction_u_values
                self._M_backend.mult(reaction_u, mass_reaction_u)
                rhs_u.axpy(p.dt, mass_reaction_u)
                self._ksp_u.solve(rhs_u, u)
                self.u_history[n + 1] = u.array

                c.array[:] = c_n
                self._BC_backend.mult(c, rhs_c)
                reaction_c.array[:] = reaction_c_values
                self._M_backend.mult(reaction_c, mass_reaction_c)
                rhs_c.axpy(p.dt, mass_reaction_c)
                self._ksp_c.solve(rhs_c, c)
                self.C_history[n + 1] = c.array

                self.S_history[n + 1] = s_n + p.dt * (
                    p.alpha * c_n - p.beta * s_n
                )
        finally:
            for vector in self._petsc_vectors:
                vector.destroy()
            self._petsc_vectors = []

        return (
            self.u_history.copy(),
            self.C_history.copy(),
            self.S_history.copy(),
        )

    def close(self):
        for solver in self._petsc_solvers:
            solver.destroy()
        for matrix in self._petsc_matrices:
            matrix.destroy()
        self._petsc_solvers = []
        self._petsc_matrices = []


def run_case(
    shape,
    domain,
    coordinates,
    triangles,
    mass_lumped,
    p,
    target_h=None,
    geometry_definition=None,
):
    matrix_type = "lumped" if mass_lumped else "consistent"
    started = time.perf_counter()
    solver = SharedPETScForwardSolver(
        resolution=20, p=p, domain=domain, mass_lumped=mass_lumped
    )
    ndof = solver.V.dofmap.index_map.size_global
    if ndof != len(coordinates):
        raise RuntimeError(
            f"{shape}/{matrix_type}: mesh has {len(coordinates)} vertices "
            f"but the P1 space has {ndof} DOFs."
        )

    shape_control = (p.Nt, ndof)
    initial = np.full(shape_control, 0.2, dtype=float)
    scale = 1.0 / (p.dt * float(solver.M.sum()) / ndof)

    def objective(flat_control):
        control = flat_control.reshape(shape_control)
        gradient, cost = model.fem_control_gradient_and_cost(        solver, control)
        return cost * scale, gradient * scale

    result = minimize(
        objective,
        initial.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 2.0)] * initial.size,
        options={
            "maxiter": 120,
            "maxfun": 260,
            "ftol": 1e-14,
            "gtol": 1e-5,
            "maxls": 15,
        },
    )
    control = result.x.reshape(shape_control)
    _, optimal_cost = model.fem_control_gradient_and_cost(solver, control)
    baseline_control = np.zeros(shape_control)
    baseline_states = solver.solve(
        gaussian_stimulus=True, control=baseline_control
    )
    optimal_states = solver.solve(
        gaussian_stimulus=True, control=control
    )
    baseline_cost = model.fem_cost_from_states(
        solver, baseline_control, baseline_states[0], baseline_states[2]
    )
    projected = result.jac.copy()
    at_lower = result.x <= 1e-8
    at_upper = result.x >= 2.0 - 1e-8
    projected[at_lower & (result.jac > 0.0)] = 0.0
    projected[at_upper & (result.jac < 0.0)] = 0.0
    dose = p.dt * float(
        np.sum(control @ (solver.M @ np.ones(ndof)))
    )
    h_mean, h_max = edge_length_statistics(coordinates, triangles)

    row = {
        "shape": shape,
        "geometry_definition": geometry_definition
        or (
            BLOB_RADIAL_PROFILE
            if shape == "regenerated_blob"
            else "saved L-shape mesh: lshape_spatial_mass_reproduction.npz"
        ),
        "nodes": ndof,
        "triangles": len(triangles),
        "area": float(solver.M.sum()),
        "target_h": "" if target_h is None else target_h,
        "h_mean_edge": h_mean,
        "h_max_edge": h_max,
        "Nt": p.Nt,
        "dt": p.dt,
        "J_baseline": baseline_cost,
        "J_opt": optimal_cost,
        "peak_u_opt": float(optimal_states[0].max()),
        "uT_max": float(optimal_states[0][-1].max()),
        "dose": dose,
        "optimizer_success": bool(result.success),
        "iterations": int(result.nit),
        "function_evaluations": int(result.nfev),
        "projected_gradient_inf_scaled": float(
            np.linalg.norm(projected, ord=np.inf)
        ),
        "optimizer_message": str(result.message),
        "runtime_seconds": time.perf_counter() - started,
        "dolfinx_version": dolfinx.__version__,
        "gmsh_version": gmsh.__version__,
        "mass_matrix_type": matrix_type,
        "forward_backend": "DOLFINx-assembled matrices with PETSc LU",
    }
    solver.close()
    return row, control, baseline_states[0], optimal_states[0]


def main():
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("Run this comparison with one MPI rank.")
    if not L_SHAPE_MESH.exists():
        raise FileNotFoundError(f"Saved L-shape mesh archive not found: {L_SHAPE_MESH}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    p = replace(model.P, Nt=400, T=10.0, ton=1.0, toff=4.0)
    blob = create_regenerated_blob_mesh(BLOB_MESH_SIZE)
    l_shape = load_saved_l_shape_mesh()
    meshes = {
        "regenerated_blob": blob,
        "L_shape_A_recovered_mesh": l_shape,
    }

    rows = []
    saved = {
        "blob_coordinates": blob[1],
        "blob_triangles": blob[2],
        "L_shape_coordinates": l_shape[1],
        "L_shape_triangles": l_shape[2],
    }
    for shape, (domain, coordinates, triangles) in meshes.items():
        for mass_lumped in (False, True):
            row, control, baseline_u, optimal_u = run_case(
                shape, domain, coordinates, triangles, mass_lumped, p
            )
            rows.append(row)
            key = "lumped" if mass_lumped else "consistent"
            saved[f"{shape}_{key}_W"] = control
            saved[f"{shape}_{key}_u_baseline"] = baseline_u
            saved[f"{shape}_{key}_u_optimal"] = optimal_u
            print(
                f"{shape} | {key}: Jbase={row['J_baseline']:.8g}, "
                f"Jopt={row['J_opt']:.8g}, dose={row['dose']:.8g}, "
                f"success={row['optimizer_success']}, "
                f"iterations={row['iterations']}, "
                f"scaled PG={row['projected_gradient_inf_scaled']:.3e}, "
                f"time={row['runtime_seconds']:.2f}s"
            )

    fields = list(rows[0].keys())
    with (RESULTS / "spatial_optimum_mass_matrix_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    saved["time"] = p.time
    np.savez_compressed(RESULTS / "spatial_optimum_mass_matrix_fields.npz", **saved)
    (RESULTS / "blob_geometry.json").write_text(
        json.dumps(
            {
                "status": "new regenerated comparison; not the historical Blob mesh",
                "target_mesh_size": BLOB_MESH_SIZE,
                "boundary_samples": BLOB_BOUNDARY_SAMPLES,
                "nominal_area": BLOB_AREA,
                "radial_profile": BLOB_RADIAL_PROFILE,
                "parameters": {
                    "Nt": p.Nt,
                    "dt": p.dt,
                    "T": p.T,
                    "ton": p.ton,
                    "toff": p.toff,
                    "initial_control": 0.2,
                    "bounds": [0.0, 2.0],
                },
                "dolfinx_version": dolfinx.__version__,
                "gmsh_version": gmsh.__version__,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
