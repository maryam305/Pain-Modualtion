import argparse
from dataclasses import dataclass, replace
from inspect import signature
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pyvista as pv
import ufl
from basix.ufl import element
from dolfinx import fem, mesh
from dolfinx.fem.petsc import assemble_matrix
from dolfinx.io import XDMFFile, gmsh as dolfinx_gmsh
from mpi4py import MPI
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, cg, splu


@dataclass(frozen=True)
class Params:
    T: float = 10.0
    Nt: int = 200
    Du: float = 2e-3
    DC: float = 5e-3
    a: float = 1.0
    r: float = 3.0
    K: float = 1.0
    k: float = 4.0
    gamma: float = 1.0
    alpha: float = 1.0
    beta: float = 0.2
    I0: float = 2.0
    stimulus_center: tuple = (0.5, 0.5, 0.5)
    sigma: float = 0.08
    ton: float = 1.0
    toff: float = 4.0
    w1: float = 1.0
    w2: float = 1.0
    w3: float = 0.1
    eps: float = 0.01
    Wmax: float = 2.0
    pain_threshold: float = 0.5
    g_form: str = "inv"

    @property
    def dt(self):
        return self.T / self.Nt

    @property
    def time(self):
        return np.arange(self.Nt + 1) * self.dt


P = Params()
_CG_TOLERANCE_KEY = (
    "rtol" if "rtol" in signature(cg).parameters else "tol"
)


def f_u(u, p):
    return p.r * u**2 / (p.K**2 + u**2)


def g_s(s, form="inv"):
    if form == "inv":
        return 1.0 / (1.0 + s)
    if form == "exp":
        return np.exp(-s)
    if form == "inv2":
        return 1.0 / (1.0 + s) ** 2
    if form == "none":
        return np.ones_like(s)
    raise ValueError(f"Unknown fatigue attenuation form: {form}")


def g_s_derivative(s, form="inv"):
    if form == "inv":
        return -1.0 / (1.0 + s) ** 2
    if form == "exp":
        return -np.exp(-s)
    if form == "inv2":
        return -2.0 / (1.0 + s) ** 3
    if form == "none":
        return np.zeros_like(s)
    raise ValueError(f"Unknown fatigue attenuation form: {form}")


def create_irregular_bean_mesh(mesh_size, return_exact_volume=False):
    import gmsh

    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("The current SciPy sparse 3D solver is serial-only.")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("synthetic_irregular_3d_bean")

        center = (0.5, 0.5, 0.5)
        outer = gmsh.model.occ.addSphere(*center, 0.35)
        gmsh.model.occ.dilate([(3, outer)], *center, 1.35, 1.0, 0.82)
        notch = gmsh.model.occ.addSphere(0.12, 0.5, 0.5, 0.28)
        volumes, _ = gmsh.model.occ.cut(
            [(3, outer)],
            [(3, notch)],
            removeObject=True,
            removeTool=True,
        )
        gmsh.model.occ.synchronize()

        volume_tags = [tag for dim, tag in volumes if dim == 3]
        if len(volume_tags) != 1:
            raise RuntimeError(
                f"Expected one connected tissue volume, found {len(volume_tags)}."
            )
        exact_volume = float(
            sum(gmsh.model.occ.getMass(3, tag) for tag in volume_tags)
        )
        gmsh.model.addPhysicalGroup(3, volume_tags, 1)
        gmsh.model.setPhysicalName(3, 1, "tissue")

        boundary_surfaces = [
            tag
            for dim, tag in gmsh.model.getBoundary(
                [(3, tag) for tag in volume_tags],
                oriented=False,
                recursive=False,
            )
            if dim == 2
        ]
        gmsh.model.addPhysicalGroup(2, boundary_surfaces, 2)
        gmsh.model.setPhysicalName(2, 2, "no_flux_boundary")
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.75 * mesh_size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.model.mesh.generate(3)

        mesh_data = dolfinx_gmsh.model_to_mesh(
            gmsh.model, MPI.COMM_WORLD, rank=0, gdim=3
        )
        if return_exact_volume:
            return mesh_data.mesh, exact_volume
        return mesh_data.mesh
    finally:
        gmsh.finalize()


def create_verification_mesh(shape, mesh_size, bar_thickness=0.12):
    import gmsh

    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("The current SciPy sparse 3D solver is serial-only.")
    if shape not in {"cube", "notched_cube", "thin_bar"}:
        raise ValueError(f"Unknown verification geometry: {shape}")
    if mesh_size <= 0.0 or bar_thickness <= 0.0:
        raise ValueError("Mesh size and bar thickness must be positive.")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(f"verification_{shape}")
        if shape == "cube":
            outer = gmsh.model.occ.addBox(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
            volumes = [(3, outer)]
        elif shape == "notched_cube":
            outer = gmsh.model.occ.addBox(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
            notch = gmsh.model.occ.addBox(0.0, 0.0, 0.0, 0.35, 0.35, 0.35)
            volumes, _ = gmsh.model.occ.cut([(3, outer)], [(3, notch)])
        else:
            outer = gmsh.model.occ.addBox(
                0.0, 0.0, 0.0, 1.0, bar_thickness, bar_thickness
            )
            volumes = [(3, outer)]
        gmsh.model.occ.synchronize()
        volume_tags = [tag for dim, tag in volumes if dim == 3]
        if len(volume_tags) != 1:
            raise RuntimeError(
                f"Expected one connected {shape} volume, found {len(volume_tags)}."
            )
        exact_volume = float(gmsh.model.occ.getMass(3, volume_tags[0]))
        gmsh.model.addPhysicalGroup(3, volume_tags, 1)
        boundary_surfaces = [
            tag
            for dim, tag in gmsh.model.getBoundary(
                [(3, tag) for tag in volume_tags],
                oriented=False,
                recursive=False,
            )
            if dim == 2
        ]
        gmsh.model.addPhysicalGroup(2, boundary_surfaces, 2)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.72 * mesh_size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.model.mesh.generate(3)
        domain = dolfinx_gmsh.model_to_mesh(
            gmsh.model, MPI.COMM_WORLD, rank=0, gdim=3
        ).mesh
        return domain, exact_volume
    finally:
        gmsh.finalize()


class LumpedFEM3D:
    def __init__(self, domain, p):
        if MPI.COMM_WORLD.size != 1:
            raise RuntimeError("The current SciPy sparse 3D solver is serial-only.")

        self.domain = domain
        self.p = p
        self.V = fem.functionspace(
            domain, element("Lagrange", domain.basix_cell(), 1)
        )
        self.coordinates = self.V.tabulate_dof_coordinates()[:, :3].copy()
        self.ndof = self.V.dofmap.index_map.size_global
        if self.coordinates.shape[0] != self.ndof:
            raise RuntimeError("Unexpected P1 degree-of-freedom layout.")

        trial = ufl.TrialFunction(self.V)
        test = ufl.TestFunction(self.V)
        mass_form = fem.form(trial * test * ufl.dx)
        stiffness_form = fem.form(
            ufl.dot(ufl.grad(trial), ufl.grad(test)) * ufl.dx
        )
        mass_petsc = assemble_matrix(mass_form)
        stiffness_petsc = assemble_matrix(stiffness_form)
        mass_petsc.assemble()
        stiffness_petsc.assemble()

        def petsc_to_csr(matrix):
            indptr, indices, values = matrix.getValuesCSR()
            rows, cols = matrix.size
            return csr_matrix((values, indices, indptr), shape=(rows, cols))

        consistent_mass = petsc_to_csr(mass_petsc)
        self.mass = np.asarray(consistent_mass.sum(axis=1)).ravel()
        if not np.all(np.isfinite(self.mass)) or np.any(self.mass <= 0.0):
            raise ValueError("Tetrahedral P1 lumped masses must be finite and positive.")
        self.M = diags(self.mass, format="csr")
        self.K = petsc_to_csr(stiffness_petsc)

        mass_form = fem.form(1.0 * ufl.dx(domain=domain))
        self.volume = fem.assemble_scalar(mass_form)
        relative_mass_error = abs(self.mass.sum() - self.volume) / self.volume
        if relative_mass_error > 1e-10:
            raise AssertionError(
                f"Lumped mass does not conserve volume: {relative_mass_error:.3e}"
            )

        dt = p.dt
        self.Au = (self.M + 0.5 * dt * p.Du * self.K).tocsc()
        self.Bu = (self.M - 0.5 * dt * p.Du * self.K).tocsr()
        self.AC = (self.M + 0.5 * dt * p.DC * self.K).tocsc()
        self.BC = (self.M - 0.5 * dt * p.DC * self.K).tocsr()
        if self.ndof > 20000:
            self.linear_solver = "cg"
            self.lu_Au = None
            self.lu_AC = None
            inverse_diagonal_u = 1.0 / self.Au.diagonal()
            inverse_diagonal_C = 1.0 / self.AC.diagonal()
            self.preconditioner_Au = LinearOperator(
                self.Au.shape,
                matvec=lambda vector: inverse_diagonal_u * vector,
            )
            self.preconditioner_AC = LinearOperator(
                self.AC.shape,
                matvec=lambda vector: inverse_diagonal_C * vector,
            )
        else:
            self.linear_solver = "sparse LU"
            self.lu_Au = splu(self.Au)
            self.lu_AC = splu(self.AC)
        self.q = p.w1 + p.w2 * np.sum(
            (self.coordinates - np.asarray(p.stimulus_center)) ** 2,
            axis=1,
        )
        self.stimulus = p.I0 * np.exp(
            -np.sum(
                (self.coordinates - np.asarray(p.stimulus_center)) ** 2,
                axis=1,
            )
            / (2.0 * p.sigma**2)
        )

    def _solve(self, matrix, factor, preconditioner, rhs, label):
        if self.linear_solver == "sparse LU":
            return factor.solve(rhs)
        solution, info = cg(
            matrix,
            rhs,
            M=preconditioner,
            atol=1e-14,
            maxiter=max(1000, 2 * self.ndof),
            **{_CG_TOLERANCE_KEY: 1e-12},
        )
        if info != 0:
            raise RuntimeError(
                f"Conjugate gradient failed for {label} with status {info}."
            )
        return solution

    def solve_Au(self, rhs):
        return self._solve(
            self.Au, self.lu_Au, self.preconditioner_Au if self.linear_solver == "cg" else None,
            rhs, "u",
        )

    def solve_AC(self, rhs):
        return self._solve(
            self.AC, self.lu_AC, self.preconditioner_AC if self.linear_solver == "cg" else None,
            rhs, "C",
        )

    def forward(self, control, uniform_input=False):
        p = self.p
        control = np.asarray(control, dtype=float).reshape(p.Nt, self.ndof)
        u = np.zeros((p.Nt + 1, self.ndof))
        C = np.zeros_like(u)
        S = np.zeros_like(u)
        stimulus = (
            np.full(self.ndof, p.I0)
            if uniform_input
            else self.stimulus
        )

        for n in range(p.Nt):
            t = n * p.dt
            chi = 1.0 if p.ton <= t <= p.toff else 0.0
            un, Cn, Sn = u[n], C[n], S[n]
            reaction_u = (
                -p.a * un
                + f_u(un, p)
                - p.k * g_s(Sn, p.g_form) * Cn * un
                + chi * stimulus
            )
            reaction_C = -p.gamma * Cn + control[n]
            u[n + 1] = self.solve_Au(
                self.Bu @ un + p.dt * self.mass * reaction_u
            )
            C[n + 1] = self.solve_AC(
                self.BC @ Cn + p.dt * self.mass * reaction_C
            )
            S[n + 1] = Sn + p.dt * (p.alpha * Cn - p.beta * Sn)
        return u, C, S

    def cost(self, control, states):
        p = self.p
        u, _, S = states
        control = np.asarray(control, dtype=float).reshape(p.Nt, self.ndof)
        density = (
            self.q[None, :] * u[:-1] ** 2
            + p.w3 * S[:-1] ** 2
            + 0.5 * p.eps * control**2
        )
        return float(p.dt * np.sum(density * self.mass[None, :]))

    def cost_and_gradient(self, control):
        p = self.p
        control = np.asarray(control, dtype=float).reshape(p.Nt, self.ndof)
        states = self.forward(control)
        u, C, S = states
        cost = self.cost(control, states)

        pu = np.zeros_like(u)
        pC = np.zeros_like(C)
        pS = np.zeros_like(S)
        gradient = np.zeros_like(control)
        for n in range(p.Nt - 1, -1, -1):
            un, Cn, Sn = u[n], C[n], S[n]
            zu = self.solve_Au(pu[n + 1])
            zc = self.solve_AC(pC[n + 1])
            fp = (
                2.0 * p.r * p.K**2 * un
                / (p.K**2 + un**2) ** 2
            )
            Ju = -p.a + fp - p.k * g_s(Sn, p.g_form) * Cn
            pu[n] = (
                2.0 * p.dt * self.mass * self.q * un
                + self.Bu.T @ zu
                + p.dt * self.mass * Ju * zu
            )
            pC[n] = (
                self.BC.T @ zc
                - p.dt * p.gamma * self.mass * zc
                - p.dt * self.mass * p.k * g_s(Sn, p.g_form) * un * zu
                + p.dt * p.alpha * pS[n + 1]
            )
            gp = g_s_derivative(Sn, p.g_form)
            pS[n] = (
                2.0 * p.dt * p.w3 * self.mass * Sn
                + (1.0 - p.dt * p.beta) * pS[n + 1]
                - p.dt * self.mass * p.k * gp * Cn * un * zu
            )
            gradient[n] = (
                p.dt * self.mass * (p.eps * control[n] + zc)
            )
        return cost, gradient.ravel(), states


def verify_uniform_ode(solver, p):
    control_value = 0.5
    control = np.full((p.Nt, solver.ndof), control_value)
    states = solver.forward(control, uniform_input=True)
    spread = max(float(np.ptp(state, axis=1).max()) for state in states)

    y = np.zeros(3)
    reference = np.zeros((p.Nt + 1, 3))
    for n in range(p.Nt):
        t = n * p.dt
        stimulus = p.I0 if p.ton <= t <= p.toff else 0.0
        u, C, S = y
        y += p.dt * np.array(
            [
                -p.a * u + f_u(u, p) - p.k * g_s(S, p.g_form) * C * u + stimulus,
                -p.gamma * C + control_value,
                p.alpha * C - p.beta * S,
            ]
        )
        reference[n + 1] = y
    ode_error = max(
        float(np.max(np.abs(states[0][:, 0] - reference[:, 0]))),
        float(np.max(np.abs(states[1][:, 0] - reference[:, 1]))),
        float(np.max(np.abs(states[2][:, 0] - reference[:, 2]))),
    )
    if spread > 1e-10 or ode_error > 1e-9:
        raise AssertionError(
            f"Uniform-limit check failed: spread={spread:.3e}, "
            f"ODE error={ode_error:.3e}"
        )
    print(
        f"uniform ODE check: spread={spread:.3e}, "
        f"explicit-Euler ODE error={ode_error:.3e}"
    )
    return spread, ode_error


def verify_adjoint(solver, p):
    rng = np.random.default_rng(2026)
    shape = (p.Nt, solver.ndof)
    control = np.full(shape, 0.35)
    direction = rng.standard_normal(shape)
    direction /= np.linalg.norm(direction)
    _, gradient, _ = solver.cost_and_gradient(control)
    directional = float(np.dot(gradient, direction.ravel()))
    step = 1e-4
    cost_plus = solver.cost(control + step * direction, solver.forward(control + step * direction))
    cost_minus = solver.cost(control - step * direction, solver.forward(control - step * direction))
    finite_difference = (cost_plus - cost_minus) / (2.0 * step)
    relative_error = abs(directional - finite_difference) / max(
        abs(finite_difference), 1e-14
    )
    print(
        f"adjoint check: adjoint={directional:.6e}, "
        f"finite_difference={finite_difference:.6e}, "
        f"relative_error={relative_error:.3e}"
    )
    if relative_error >= 1e-6:
        raise AssertionError(
            f"3D adjoint check failed with relative error {relative_error:.3e}"
        )
    return relative_error


def get_mesh_arrays(domain):
    domain.topology.create_connectivity(3, 0)
    tetrahedra = domain.topology.connectivity(3, 0).array.reshape(-1, 4)
    coordinates = domain.geometry.x[:, :3].copy()
    return coordinates, tetrahedra


def write_xdmf(solver, output, records):
    with XDMFFile(MPI.COMM_WORLD, output, "w") as xdmf:
        xdmf.write_mesh(solver.domain)
        for name, values, time in records:
            field = fem.Function(solver.V, name=name)
            field.x.array[:] = values
            xdmf.write_function(field, float(time))


def make_pyvista_grid(coordinates, tetrahedra):
    cells = np.column_stack(
        (np.full(len(tetrahedra), 4, dtype=np.int64), tetrahedra)
    ).ravel()
    cell_types = np.full(
        len(tetrahedra), pv.CellType.TETRA, dtype=np.uint8
    )
    return pv.UnstructuredGrid(cells, cell_types, coordinates)


def save_3d_visualizations(
    output, coordinates, tetrahedra, states, control_dose, p
):
    u_base, _, _ = states["baseline"]
    u_uniform, _, _ = states["uniform"]
    u_optimal, _, _ = states["optimal"]
    time_index = int(round(p.toff / p.dt))
    grid = make_pyvista_grid(coordinates, tetrahedra)
    grid.point_data["u_baseline"] = u_base[time_index]
    grid.point_data["u_uniform"] = u_uniform[time_index]
    grid.point_data["u_optimal"] = u_optimal[time_index]
    grid.point_data["control_dose"] = control_dose
    surface = grid.extract_surface()
    activity_levels = np.linspace(
        p.pain_threshold,
        float(u_base[time_index].max()) * 0.9,
        5,
    )
    activity_clim = (float(activity_levels[0]), float(activity_levels[-1]))
    dose_levels = np.linspace(float(control_dose.max()) * 0.2, float(control_dose.max()) * 0.8, 4)

    surface_png = output / "3d_surface_fields.png"
    plotter = pv.Plotter(off_screen=True, shape=(2, 2), window_size=(1500, 1200))
    plotter.subplot(0, 0)
    plotter.add_mesh(
        surface,
        color="lightsteelblue",
        show_edges=True,
        edge_color="#333333",
        line_width=0.35,
    )
    plotter.add_text("Gmsh irregular volume mesh", font_size=12)
    plotter.add_axes()
    plotter.view_vector((-1.0, -1.0, 0.25))

    for cell, field, title, cmap, colorbar_title in (
        (
            1,
            "u_baseline",
            "No-control activity isosurfaces",
            "magma",
            "u (no control)",
        ),
        (
            2,
            "u_optimal",
            f"Controlled activation boundary (u={p.pain_threshold:g})",
            "magma",
            "u (spatial control)",
        ),
        (
            3,
            "control_dose",
            "Integrated control-dose isosurfaces",
            "viridis",
            "control dose",
        ),
    ):
        field_values = np.asarray(grid.point_data[field])
        if field == "control_dose":
            levels = dose_levels
            color_limits = (float(levels[0]), float(levels[-1]))
        elif field == "u_optimal":
            levels = np.asarray([p.pain_threshold])
            color_limits = activity_clim
        else:
            levels = activity_levels[activity_levels < field_values.max()]
            color_limits = activity_clim
        if levels.size == 0:
            raise RuntimeError(f"No valid contour levels were found for {field}.")
        isosurfaces = grid.contour(isosurfaces=levels, scalars=field)
        if isosurfaces.n_points == 0:
            raise RuntimeError(f"No 3D isosurfaces were generated for {field}.")
        plotter.subplot(cell // 2, cell % 2)
        if field == "u_optimal":
            plotter.add_mesh(
                isosurfaces,
                color="#238bcb",
                show_edges=False,
                opacity=0.85,
                smooth_shading=True,
            )
        else:
            plotter.add_mesh(
                isosurfaces,
                scalars=field,
                cmap=cmap,
                show_edges=False,
                opacity=0.35,
                smooth_shading=True,
                clim=color_limits,
                scalar_bar_args={"title": colorbar_title},
            )
        plotter.add_text(title, font_size=12)
        plotter.add_axes()
        plotter.view_vector((-1.0, -1.0, 0.25))
    plotter.screenshot(str(surface_png))
    plotter.close()

    slice_z = 0.5 + 1e-5 * max(float(np.ptp(coordinates[:, 2])), 1.0)
    slice_mesh = grid.slice(normal="z", origin=(0.5, 0.5, slice_z))
    if slice_mesh.n_points == 0:
        raise RuntimeError("The requested central plane did not intersect the mesh.")
    slice_mesh = slice_mesh.triangulate()
    triangles = slice_mesh.faces.reshape(-1, 4)[:, 1:]
    triangulation = mtri.Triangulation(
        slice_mesh.points[:, 0],
        slice_mesh.points[:, 1],
        triangles,
    )
    slice_png = output / "3d_central_slices.png"
    activity_slice_clim = (
        0.0,
        float(max(u_base[time_index].max(), u_optimal[time_index].max())),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for ax, field, title, cmap, limits, label in (
        (
            axes[0],
            "u_baseline",
            "No control, z≈0.5",
            "magma",
            activity_slice_clim,
            "u (shared scale)",
        ),
        (
            axes[1],
            "u_optimal",
            "Spatial control, z≈0.5",
            "magma",
            activity_slice_clim,
            "u (shared scale)",
        ),
        (
            axes[2],
            "control_dose",
            "Integrated control dose, z≈0.5",
            "viridis",
            (0.0, float(control_dose.max())),
            "control dose",
        ),
    ):
        artist = ax.tripcolor(
            triangulation,
            np.asarray(slice_mesh.point_data[field]),
            shading="gouraud",
            cmap=cmap,
            vmin=limits[0],
            vmax=limits[1],
        )
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal", adjustable="box")
        fig.colorbar(artist, ax=ax, label=label)
    fig.suptitle("Central 3D slices")
    fig.savefig(slice_png, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return surface_png, slice_png


def save_dynamics_plot(output, p, states, costs, mass):
    colors = {"baseline": "#c2410c", "uniform": "#2563eb", "optimal": "#15803d"}
    labels = {
        "baseline": "No control",
        "uniform": "Best uniform control",
        "optimal": "Spatial optimal control",
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for name, (u, _, _) in states.items():
        axes[0].plot(
            p.time, u.max(axis=1), color=colors[name], label=labels[name]
        )
        pain_volume = ((u > p.pain_threshold) * mass[None, :]).sum(axis=1)
        axes[1].plot(
            p.time, pain_volume, color=colors[name], label=labels[name]
        )
    axes[0].axvline(p.toff, color="0.4", linestyle=":", linewidth=1)
    axes[0].set_title("Peak activity")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("max u")
    axes[0].legend(fontsize=8)
    axes[1].axvline(p.toff, color="0.4", linestyle=":", linewidth=1)
    axes[1].set_title(f"Active volume (u > {p.pain_threshold:g})")
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel("Volume")
    axes[1].legend(fontsize=8)
    names = ["No control", "Best uniform", "Spatial optimum"]
    values = [costs["baseline"], costs["uniform"], costs["optimal"]]
    bars = axes[2].bar(names, values, color=["#c2410c", "#2563eb", "#15803d"])
    axes[2].bar_label(bars, fmt="%.3f", padding=3)
    axes[2].set_title("Discrete objective")
    axes[2].set_ylabel("J")
    axes[2].tick_params(axis="x", labelrotation=15)
    fig.suptitle("3D irregular-domain lumped-mass control results")
    fig.tight_layout()
    path = output / "3d_dynamics_and_cost.png"
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def run(mesh_size=0.05, time_steps=200):
    p = replace(P, Nt=time_steps)
    domain = create_irregular_bean_mesh(mesh_size)
    solver = LumpedFEM3D(domain, p)
    coordinates, tetrahedra = get_mesh_arrays(domain)
    dof_coordinates = solver.coordinates
    if not np.allclose(dof_coordinates, coordinates, atol=1e-12):
        raise AssertionError(
            "P1 DOF and mesh vertex ordering differ; output mapping is required."
        )

    print(
        f"DOLFINx {__import__('dolfinx').__version__}; "
        f"tetrahedra={len(tetrahedra)}, P1 DOFs={solver.ndof}"
    )
    print(
        f"domain volume={solver.volume:.6f}, "
        f"sum(lumped mass)={solver.mass.sum():.6f}, "
        f"mesh size target={mesh_size:.3f}, dt={p.dt:.5f}"
    )
    verify_uniform_ode(solver, p)
    gradient_error = verify_adjoint(solver, p)

    zero_control = np.zeros((p.Nt, solver.ndof))
    base_states = solver.forward(zero_control)
    cost_base = solver.cost(zero_control, base_states)

    def uniform_evaluation(amplitude):
        control = np.full(
            (p.Nt, solver.ndof), float(amplitude), dtype=float
        )
        states = solver.forward(control)
        return solver.cost(control, states), control, states

    uniform_result = minimize_scalar(
        lambda value: uniform_evaluation(value)[0],
        bounds=(0.0, p.Wmax),
        method="bounded",
        options={"xatol": 1e-3, "maxiter": 60},
    )
    cost_uniform, uniform_control, uniform_states = uniform_evaluation(
        uniform_result.x
    )

    shape = (p.Nt, solver.ndof)
    scale = 1.0 / (p.dt * float(np.mean(solver.mass)))

    def objective(flat_control):
        control = flat_control.reshape(shape)
        cost, gradient, _ = solver.cost_and_gradient(control)
        return cost * scale, gradient * scale

    initial = uniform_control.copy()
    optimization = minimize(
        objective,
        initial.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, p.Wmax)] * initial.size,
        options={
            "maxiter": 160,
            "maxfun": 400,
            "ftol": 1e-11,
            "gtol": 1e-8,
            "maxls": 20,
        },
    )
    optimal_control = optimization.x.reshape(shape)
    cost_optimal, raw_gradient, optimal_states = solver.cost_and_gradient(
        optimal_control
    )
    if not np.isfinite(cost_optimal) or cost_optimal > cost_uniform + 1e-8:
        raise AssertionError(
            "Spatial optimizer failed to match or improve the uniform-control cost."
        )
    if optimal_control.min() < -1e-8 or optimal_control.max() > p.Wmax + 1e-8:
        raise AssertionError("Spatial control violated its pointwise bounds.")

    projected_gradient = raw_gradient.copy()
    at_lower = optimization.x <= 1e-8
    at_upper = optimization.x >= p.Wmax - 1e-8
    projected_gradient[at_lower & (raw_gradient > 0.0)] = 0.0
    projected_gradient[at_upper & (raw_gradient < 0.0)] = 0.0
    projected_norm = float(np.linalg.norm(projected_gradient, ord=np.inf))
    gradient_norm = float(np.linalg.norm(raw_gradient, ord=np.inf))
    projected_relative = projected_norm / max(gradient_norm, 1e-14)
    if projected_relative >= 1e-3:
        raise AssertionError(
            "Spatial optimizer failed the relative projected-gradient criterion: "
            f"{projected_relative:.3e}"
        )

    states = {
        "baseline": base_states,
        "uniform": uniform_states,
        "optimal": optimal_states,
    }
    costs = {
        "baseline": cost_base,
        "uniform": cost_uniform,
        "optimal": cost_optimal,
    }
    control_dose = p.dt * optimal_control.sum(axis=0)

    output = (
        Path(__file__).resolve().parents[1]
        / "results_3d"
        / "fenicsx_verified"
        / f"irregular_bean_h{int(round(mesh_size * 1000)):03d}_nt{p.Nt}"
    )
    output.mkdir(parents=True, exist_ok=True)
    data_file = output / "3d_bean_data.npz"
    np.savez_compressed(
        data_file,
        time=p.time,
        coordinates=coordinates,
        tetrahedra=tetrahedra,
        lumped_mass=solver.mass,
        u_baseline=base_states[0],
        C_baseline=base_states[1],
        S_baseline=base_states[2],
        u_best_uniform=uniform_states[0],
        C_best_uniform=uniform_states[1],
        S_best_uniform=uniform_states[2],
        u_spatial_optimal=optimal_states[0],
        C_spatial_optimal=optimal_states[1],
        S_spatial_optimal=optimal_states[2],
        W_spatial_optimal=optimal_control,
        control_dose=control_dose,
        best_uniform_amplitude=float(uniform_result.x),
        volume=solver.volume,
        cost_baseline=cost_base,
        cost_best_uniform=cost_uniform,
        cost_spatial_optimal=cost_optimal,
        gradient_relative_error=gradient_error,
        optimizer_success=optimization.success,
        optimizer_message=str(optimization.message),
        projected_gradient_inf=projected_norm,
        projected_gradient_relative=projected_relative,
        mesh_size=mesh_size,
        dt=p.dt,
    )

    snapshot = int(round(p.toff / p.dt))
    xdmf_file = output / "3d_bean_fields.xdmf"
    write_xdmf(
        solver,
        xdmf_file,
        [
            ("u_no_control_at_offset", base_states[0][snapshot], p.toff),
            ("u_best_uniform_at_offset", uniform_states[0][snapshot], p.toff),
            ("u_spatial_optimal_at_offset", optimal_states[0][snapshot], p.toff),
            ("u_spatial_optimal_final", optimal_states[0][-1], p.T),
            ("control_dose", control_dose, p.T),
        ],
    )
    surface_png, slice_png = save_3d_visualizations(
        output, coordinates, tetrahedra, states, control_dose, p
    )
    dynamics_png = save_dynamics_plot(
        output, p, states, costs, solver.mass
    )

    print(f"best uniform W={uniform_result.x:.6f}")
    print(
        f"cost: baseline={cost_base:.6f}, "
        f"uniform={cost_uniform:.6f}, spatial={cost_optimal:.6f}"
    )
    print(
        f"spatial optimizer: {optimization.message}; "
        f"iterations={optimization.nit}; "
        f"projected-gradient-inf={projected_norm:.3e}; "
        f"relative={projected_relative:.3e}"
    )
    print(f"adjoint relative error={gradient_error:.3e}")
    print(f"saved numeric data: {data_file}")
    print(f"saved 3D fields: {xdmf_file}")
    print(f"saved 3D surfaces: {surface_png}")
    print(f"saved central slices: {slice_png}")
    print(f"saved dynamics plot: {dynamics_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="3D irregular-domain P1 FEM with lumped mass and optimal control."
    )
    parser.add_argument("--mesh-size", type=float, default=0.05)
    parser.add_argument("--time-steps", type=int, default=200)
    args = parser.parse_args()
    if args.mesh_size <= 0.0 or args.time_steps < 1:
        parser.error("mesh-size must be positive and time-steps must be at least one.")
    run(mesh_size=args.mesh_size, time_steps=args.time_steps)
