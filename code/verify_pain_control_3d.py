import argparse
import csv
import math
import time
import traceback
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import LinearOperator, eigsh, norm as sparse_norm, splu

import dolfinx
import gmsh
import pain_control_fenicsx as model2d
import pain_control_fenicsx_3d as model


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_MESH_SIZE = 0.03
EXPERIMENT_NT = 400
LEGACY_OUT = ROOT / "results_3d" / "verification"
OUT = LEGACY_OUT / f"fine_h{int(EXPERIMENT_MESH_SIZE * 1000):03d}_nt{EXPERIMENT_NT}"
OUT.mkdir(parents=True, exist_ok=True)
CHECKS = []
MESH_STATS = []
REFINEMENT_STATUS = {}


def record(name, passed, details):
    row = {
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "details": str(details),
    }
    CHECKS.append(row)
    print(f"{row['status']} {name}: {details}")


def run_check(name, callback):
    try:
        callback()
    except Exception as error:
        record(name, False, f"{type(error).__name__}: {error}")
        traceback.print_exc()


def relative_norm(difference, reference):
    denominator = max(float(sparse_norm(reference)), 1e-30)
    return float(sparse_norm(difference)) / denominator


def edge_length_statistics(coordinates, cells):
    pairs = np.vstack(
        [
            cells[:, [first, second]]
            for first, second in combinations(range(cells.shape[1]), 2)
        ]
    )
    edges = np.unique(np.sort(pairs, axis=1), axis=0)
    lengths = np.linalg.norm(
        coordinates[edges[:, 0]] - coordinates[edges[:, 1]], axis=1
    )
    return float(lengths.mean()), float(lengths.max())


def mesh_statistics_row(
    case, geometry, coordinates, cells, mesh_volume, exact_volume, nt, dt,
    target_h=float("nan"),
):
    mean_edge, max_edge = edge_length_statistics(coordinates, cells)
    return {
        "case": case,
        "geometry": geometry,
        "target_h": float(target_h),
        "h_mean_edge": mean_edge,
        "h_max_edge": max_edge,
        "nodes": len(coordinates),
        "cells": len(cells),
        "mesh_volume": float(mesh_volume),
        "exact_volume": float(exact_volume),
        "volume_relative_error": abs(mesh_volume - exact_volume) / exact_volume,
        "Nt": int(nt),
        "dt": float(dt),
    }


def write_mesh_stats(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty mesh-statistics table.")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            "MESH "
            f"{row['case']}: h_mean={row['h_mean_edge']:.6g}, "
            f"h_max={row['h_max_edge']:.6g}, nodes={row['nodes']}, "
            f"cells={row['cells']}, volume={row['mesh_volume']:.9g}/"
            f"{row['exact_volume']:.9g} "
            f"(rel err={row['volume_relative_error']:.3%}), "
            f"Nt={row['Nt']}, dt={row['dt']:.6g}"
        )


def sustained_rms_window(control, dt, mass=None, threshold=0.1, sustained_steps=4):
    control = np.asarray(control, dtype=float)
    if control.ndim != 2 or control.shape[0] == 0:
        raise ValueError("Control must be a non-empty time-by-space array.")
    if mass is None:
        rms = np.sqrt(np.mean(control**2, axis=1))
    else:
        mass = np.asarray(mass, dtype=float)
        if mass.shape != (control.shape[1],) or np.any(mass < 0.0):
            raise ValueError("Mass weights must be nonnegative and match control space.")
        total_mass = float(mass.sum())
        if total_mass <= 0.0:
            raise ValueError("Mass weights must have positive total measure.")
        rms = np.sqrt((control**2 @ mass) / total_mass)
    active = rms > threshold
    start = None
    for index in range(max(0, len(active) - sustained_steps + 1)):
        if np.all(active[index:index + sustained_steps]):
            start = index
            break
    if start is None:
        return float("nan"), float("nan"), rms
    active_indices = np.flatnonzero(active)
    return float(start * dt), float(active_indices[-1] * dt), rms


def write_preflight_diagnostics():
    rows = []
    old_dir = LEGACY_OUT / "irregular_bean_h170_nt200"
    old = np.load(old_dir / "3d_verified_results.npz")
    old_coordinates = old["coordinates"]
    old_cells = old["tetrahedra"]
    old_time = old["time"]
    old_nt = len(old_time) - 1
    old_dt = float(old_time[1] - old_time[0])
    old_stats = mesh_statistics_row(
        "3D archived fatigue/w2/eps/dose and dimension comparison",
        "irregular bean",
        old_coordinates,
        old_cells,
        old["mesh_volume"],
        old["exact_volume"],
        old_nt,
        old_dt,
    )
    rows.append(old_stats)
    for case in (
        "fatigue_inv",
        "fatigue_none",
        "w2_0",
        "w2_1",
        "w2_10",
        "w2_50",
        "eps_0.003",
        "eps_0.01",
        "eps_0.03",
        "eps_0.1",
        "dose_penalized",
        "dimension_comparison_3d",
    ):
        rows.append({**old_stats, "case": case})

    reference = OneDimensionalReference()
    rows.append(
        {
            "case": "dimension_comparison_1d",
            "geometry": "cell-centered unit interval",
            "h_mean_edge": reference.h,
            "h_max_edge": reference.h,
            "nodes": reference.nx,
            "cells": reference.nx,
            "mesh_volume": 1.0,
            "exact_volume": 1.0,
            "volume_relative_error": 0.0,
            "Nt": reference.nt,
            "dt": reference.dt,
        }
    )

    d2 = np.load(ROOT / "results_2d" / "fenicsx" / "fenicsx_spatial_control_result.npz")
    resolution = int(round(np.sqrt(len(d2["coordinates"])) - 1))
    p2 = replace(
        model2d.P,
        Nt=len(d2["time"]) - 1,
        T=float(d2["time"][-1]),
    )
    solver2 = model2d.FenicsForwardSolver(
        resolution=resolution, p=p2, mass_lumped=True
    )
    solver2.domain.topology.create_connectivity(2, 0)
    cells2 = solver2.domain.topology.connectivity(2, 0).array.reshape(-1, 3)
    coords2 = solver2.domain.geometry.x[:, :2]
    mass2 = np.asarray(solver2.M.sum(axis=1)).ravel()
    rows.append(
        mesh_statistics_row(
            "dimension_comparison_2d_archived",
            "unit square",
            coords2,
            cells2,
            float(mass2.sum()),
            1.0,
            len(d2["time"]) - 1,
            float(d2["time"][1] - d2["time"][0]),
        )
    )
    write_mesh_stats(OUT / "mesh_stats_preflight.csv", rows)

    _, control1, _, _, _ = reference.optimize()
    old_control3 = old["W_spatial_optimal"]
    control2 = d2["control"]
    time_series = [
        (
            "1D reference",
            np.arange(reference.nt) * reference.dt,
            control1,
        ),
        ("2D archived", d2["time"][:-1], control2),
        (        "3D archived h=0.17", old_time[:-1], old_control3),
    ]
    summary_rows = []
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for label, times, control in time_series:
        max_control = np.max(control, axis=1)
        rms_control = np.sqrt(np.mean(control**2, axis=1))
        axes[0].plot(times, max_control, label=label)
        axes[1].plot(times, rms_control, label=label)
        active = np.where(np.any(control > 0.1, axis=1))[0]
        summary_rows.append(
            {
                "dimension": label,
                "activation_threshold": 0.1,
                "active_start": float(times[active[0]]) if len(active) else float("nan"),
                "max_W_at_t0": float(max_control[0]),
                "max_W_first_active": (
                    float(max_control[active[0]]) if len(active) else float("nan")
                ),
                "peak_W": float(max_control.max()),
            }
        )
    axes[0].set_ylabel("max over space W")
    axes[1].set_ylabel("spatial RMS W")
    axes[1].set_xlabel("Time")
    for ax in axes:
        ax.axhline(0.1, color="0.35", linestyle=":", linewidth=1)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Control activation comparison (same W > 0.1 definition)")
    fig.tight_layout()
    fig.savefig(OUT / "control_time_comparison_preflight.png", dpi=170)
    plt.close(fig)
    with (OUT / "control_onset_preflight.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    for row in summary_rows:
        print(
            f"CONTROL {row['dimension']}: active_start={row['active_start']:.6g} "
            f"under W>0.1; max W(t=0)={row['max_W_at_t0']:.6g}; "
            f"peak W={row['peak_W']:.6g}"
        )
    return summary_rows


def independent_tetra_operators(coordinates, tetrahedra):
    rows = []
    cols = []
    values = []
    lumped_mass = np.zeros(len(coordinates))
    for cell in tetrahedra:
        points = coordinates[cell]
        affine = np.column_stack((np.ones(4), points))
        inverse = np.linalg.inv(affine)
        gradients = inverse[1:, :]
        volume = abs(np.linalg.det(points[1:] - points[0])) / 6.0
        local_stiffness = volume * gradients.T @ gradients
        lumped_mass[cell] += volume / 4.0
        for i, row in enumerate(cell):
            for j, col in enumerate(cell):
                rows.append(int(row))
                cols.append(int(col))
                values.append(float(local_stiffness[i, j]))
    stiffness = coo_matrix(
        (values, (rows, cols)),
        shape=(len(coordinates), len(coordinates)),
    ).tocsr()
    return stiffness, lumped_mass


def test_operators_and_cube_eigenvalues():
    domain, exact_volume = model.create_verification_mesh("cube", 0.05)
    solver = model.LumpedFEM3D(domain, replace(model.P, Nt=20))
    coordinates, tetrahedra = model.get_mesh_arrays(domain)
    numbering_error = float(np.max(np.abs(coordinates - solver.coordinates)))
    k_ref, m_ref = independent_tetra_operators(coordinates, tetrahedra)
    k_rel = relative_norm(solver.K - k_ref, k_ref)
    m_rel = float(
        np.linalg.norm(solver.mass - m_ref)
        / max(np.linalg.norm(m_ref), 1e-30)
    )
    asymmetry = relative_norm(solver.K - solver.K.T, solver.K)
    constant_residual = float(
        np.linalg.norm(solver.K @ np.ones(solver.ndof), ord=np.inf)
        / max(sparse_norm(solver.K), 1e-30)
    )
    min_eigenvalue = float(eigsh(solver.K, k=1, which="SA", return_eigenvectors=False)[0])
    eigenvalues = np.sort(
        eigsh(
            solver.K,
            k=7,
            M=diags(solver.mass, format="csr"),
            sigma=1e-7,
            which="LM",
            return_eigenvectors=False,
        )
    )
    first_group = float(np.mean(eigenvalues[1:4]))
    second_group = float(np.mean(eigenvalues[4:7]))
    first_error = abs(first_group - math.pi**2) / math.pi**2
    second_error = abs(second_group - 2.0 * math.pi**2) / (2.0 * math.pi**2)
    volume_error = abs(solver.volume - exact_volume) / exact_volume
    criteria = (
        numbering_error < 1e-12
        and k_rel < 1e-10
        and m_rel < 1e-10
        and asymmetry < 1e-12
        and constant_residual < 1e-10
        and min_eigenvalue > -1e-10 * float(sparse_norm(solver.K))
        and volume_error < 1e-10
        and first_error < 0.02
        and second_error < 0.02
    )
    record(
        "operators_independent_assembly_cube_spectrum",
        criteria,
        f"DOF ordering={numbering_error:.3e}, K rel={k_rel:.3e}, "
        f"lumped-m rel={m_rel:.3e}, symmetry={asymmetry:.3e}, "
        f"K1 rel-inf={constant_residual:.3e}, lambda_min={min_eigenvalue:.3e}, "
        f"volume rel={volume_error:.3e}, lambda1-3={first_group:.8f} "
        f"(rel {first_error:.3%}), lambda4-6={second_group:.8f} "
        f"(rel {second_error:.3%}), exact cube volume={exact_volume:.12g}",
    )
    rhs = np.random.default_rng(42).standard_normal(solver.ndof)
    direct_u = solver.solve_Au(rhs)
    direct_c = solver.solve_AC(rhs)
    solver.preconditioner_Au = LinearOperator(
        solver.Au.shape, matvec=lambda vector: vector / solver.Au.diagonal()
    )
    solver.preconditioner_AC = LinearOperator(
        solver.AC.shape, matvec=lambda vector: vector / solver.AC.diagonal()
    )
    solver.lu_Au = None
    solver.lu_AC = None
    solver.linear_solver = "cg"
    iterative_u = solver.solve_Au(rhs)
    iterative_c = solver.solve_AC(rhs)
    cg_u_error = np.linalg.norm(iterative_u - direct_u) / np.linalg.norm(direct_u)
    cg_c_error = np.linalg.norm(iterative_c - direct_c) / np.linalg.norm(direct_c)
    record(
        "iterative_solver_smoke_check",
        cg_u_error < 1e-10 and cg_c_error < 1e-10,
        f"forced CG vs LU relative difference: u={cg_u_error:.3e}, C={cg_c_error:.3e}; "
        "production threshold is ndof > 20000",
    )


def test_uniform_limit():
    domain, _ = model.create_verification_mesh("cube", 0.23)
    p = replace(model.P, Nt=200)
    solver = model.LumpedFEM3D(domain, p)
    spread, ode_error = model.verify_uniform_ode(solver, p)
    record(
        "uniform_stimulus_control_closed_window",
        spread < 1e-9 and ode_error < 1e-9,
        f"spatial spread={spread:.3e}, explicit Euler ODE difference={ode_error:.3e}",
    )


def manufactured_solve(solver, time_step, final_time=0.1, diffusion=0.1):
    phi = np.prod(
        np.cos(np.pi * solver.coordinates),
        axis=1,
    )
    eigenvalue = 3.0 * np.pi**2
    dt = time_step
    number_steps = int(round(final_time / dt))
    dt = final_time / number_steps
    mass = solver.M
    stiffness = solver.K
    A = (mass + 0.5 * dt * diffusion * stiffness).tocsc()
    B = (mass - 0.5 * dt * diffusion * stiffness).tocsr()
    factor = splu(A)
    state = phi.copy()
    for n in range(number_steps):
        time = n * dt
        source = (diffusion * eigenvalue - 1.0) * np.exp(-time) * phi
        state = factor.solve(B @ state + dt * solver.mass * source)
    exact = np.exp(-final_time) * phi
    error = state - exact
    error_norm = float(np.sqrt(np.dot(solver.mass, error**2)))
    exact_norm = float(np.sqrt(np.dot(solver.mass, exact**2)))
    return state, error_norm / exact_norm


def test_manufactured_solution():
    spatial = []
    for size in (0.17, 0.12, 0.08, 0.05):
        domain, _ = model.create_verification_mesh("cube", size)
        solver = model.LumpedFEM3D(domain, replace(model.P, Nt=10))
        _, error = manufactured_solve(solver, 0.00025)
        spatial.append((size, error, solver.ndof))
    spatial_orders = [
        np.log(spatial[i][1] / spatial[i + 1][1])
        / np.log(spatial[i][0] / spatial[i + 1][0])
        for i in range(len(spatial) - 1)
    ]

    domain, _ = model.create_verification_mesh("cube", 0.12)
    solver = model.LumpedFEM3D(domain, replace(model.P, Nt=10))
    reference_state, _ = manufactured_solve(solver, 0.000625)
    temporal = []
    for dt in (0.01, 0.005, 0.0025):
        coarse_state, _ = manufactured_solve(solver, dt)
        difference = coarse_state - reference_state
        temporal.append(
            float(
                np.sqrt(np.dot(solver.mass, difference**2))
                / np.sqrt(np.dot(solver.mass, reference_state**2))
            )
        )
    temporal_orders = [
        np.log(temporal[i] / temporal[i + 1]) / np.log(2.0)
        for i in range(len(temporal) - 1)
    ]
    passed = (
        all(1.6 <= value <= 2.4 for value in spatial_orders[-2:])
        and all(0.7 <= value <= 1.3 for value in temporal_orders)
    )
    record(
        "manufactured_solution_mass_weighted_L2_orders",
        passed,
        f"spatial (h,relative L2,ndof)={spatial}; observed orders={np.round(spatial_orders,3)}; "
        f"temporal self-convergence errors={np.array(temporal)}, "
        f"orders={np.round(temporal_orders,3)}",
    )
    with (OUT / "manufactured_convergence.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["study", "h_or_dt", "relative_mass_L2_error", "ndof"])
        writer.writerows(["space", *row] for row in spatial)
        writer.writerows(
            ["time", dt, error, solver.ndof]
            for dt, error in zip((0.01, 0.005, 0.0025), temporal)
        )


class OneDimensionalReference:
    def __init__(self, cells=100, steps=400):
        self.nx = cells
        self.nt = steps
        self.p = replace(model.P, Nt=steps, stimulus_center=(0.5, 0.0, 0.0))
        self.h = 1.0 / cells
        self.dt = self.p.dt
        self.x = (np.arange(cells) + 0.5) * self.h
        diagonal = np.full(cells, -2.0)
        diagonal[[0, -1]] = -1.0
        laplacian = diags(
            [np.ones(cells - 1), diagonal, np.ones(cells - 1)],
            [-1, 0, 1],
            shape=(cells, cells),
            format="csr",
        ) / self.h**2
        self.Au = (eye(cells) - 0.5 * self.dt * self.p.Du * laplacian).tocsc()
        self.Bu = (eye(cells) + 0.5 * self.dt * self.p.Du * laplacian).tocsr()
        self.AC = (eye(cells) - 0.5 * self.dt * self.p.DC * laplacian).tocsc()
        self.BC = (eye(cells) + 0.5 * self.dt * self.p.DC * laplacian).tocsr()
        self.lu = splu(self.Au)
        self.lc = splu(self.AC)
        self.q = 1.0 + (self.x - 0.5) ** 2
        self.stimulus = self.p.I0 * np.exp(
            -(self.x - 0.5) ** 2 / (2.0 * self.p.sigma**2)
        )

    def forward(self, control):
        u = np.zeros((self.nt + 1, self.nx))
        c = np.zeros_like(u)
        s = np.zeros_like(u)
        for n in range(self.nt):
            time = n * self.dt
            stimulus = (
                self.stimulus
                if self.p.ton <= time <= self.p.toff
                else 0.0
            )
            ru = (
                -self.p.a * u[n]
                + model.f_u(u[n], self.p)
                - self.p.k * model.g_s(s[n], self.p.g_form) * c[n] * u[n]
                + stimulus
            )
            rc = -self.p.gamma * c[n] + control[n]
            u[n + 1] = self.lu.solve(
                self.Bu @ u[n] + self.dt * ru
            )
            c[n + 1] = self.lc.solve(
                self.BC @ c[n] + self.dt * rc
            )
            s[n + 1] = s[n] + self.dt * (
                self.p.alpha * c[n] - self.p.beta * s[n]
            )
        return u, c, s

    def cost_and_gradient(self, control):
        u, c, s = self.forward(control)
        cost = self.dt * self.h * np.sum(
            self.q[None, :] * u[:-1] ** 2
            + self.p.w3 * s[:-1] ** 2
            + 0.5 * self.p.eps * control**2
        )
        pu = np.zeros_like(u)
        pc = np.zeros_like(c)
        ps = np.zeros_like(s)
        grad = np.zeros_like(control)
        for n in range(self.nt - 1, -1, -1):
            un, cn, sn = u[n], c[n], s[n]
            zu = self.lu.solve(pu[n + 1])
            zc = self.lc.solve(pc[n + 1])
            fp = 2.0 * self.p.r * self.p.K**2 * un / (
                self.p.K**2 + un**2
            ) ** 2
            ju = -self.p.a + fp - self.p.k * model.g_s(sn, self.p.g_form) * cn
            pu[n] = (
                2.0 * self.dt * self.h * self.q * un
                + self.Bu.T @ zu
                + self.dt * ju * zu
            )
            pc[n] = (
                self.BC.T @ zc
                - self.dt * self.p.gamma * zc
                - self.dt * self.p.k * model.g_s(sn, self.p.g_form) * un * zu
                + self.dt * self.p.alpha * ps[n + 1]
            )
            ps[n] = (
                2.0 * self.dt * self.p.w3 * self.h * sn
                + (1.0 - self.dt * self.p.beta) * ps[n + 1]
                - self.dt
                * self.p.k
                * model.g_s_derivative(sn, self.p.g_form)
                * cn
                * un
                * zu
            )
            grad[n] = self.dt * (
                self.p.eps * self.h * control[n] + zc
            )
        return float(cost), grad, (u, c, s)

    def optimize(self):
        control0 = np.full((self.nt, self.nx), 0.25)
        scale = 1.0 / (self.dt * self.h)

        def objective(flat):
            cost, gradient, _ = self.cost_and_gradient(
                flat.reshape(self.nt, self.nx)
            )
            return cost * scale, gradient.ravel() * scale

        result = minimize(
            objective,
            control0.ravel(),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, self.p.Wmax)] * control0.size,
            options={"maxiter": 300, "maxfun": 600, "ftol": 1e-12, "gtol": 1e-9},
        )
        control = result.x.reshape(control0.shape)
        cost, gradient, states = self.cost_and_gradient(control)
        projected = gradient.ravel().copy()
        projected[(control.ravel() <= 1e-8) & (projected > 0.0)] = 0.0
        projected[(control.ravel() >= self.p.Wmax - 1e-8) & (projected < 0.0)] = 0.0
        rel_pg = np.linalg.norm(projected, np.inf) / max(
            np.linalg.norm(gradient, np.inf), 1e-14
        )
        return result, control, cost, states, float(rel_pg)


def test_reduction_to_1d():
    reference = OneDimensionalReference()
    zero = np.zeros((reference.nt, reference.nx))
    base = reference.forward(zero)
    base_cost = reference.cost_and_gradient(zero)[0]
    opt_result, control_1d, opt_cost, opt_states, pg_1d = reference.optimize()

    domain, exact_volume = model.create_verification_mesh(
        "thin_bar", 0.01, bar_thickness=0.03
    )
    p3 = replace(model.P, Nt=400, stimulus_center=(0.5, 0.015, 0.015))
    solver = model.LumpedFEM3D(domain, p3)
    x = solver.coordinates[:, 0]
    solver.q = 1.0 + (x - 0.5) ** 2
    solver.stimulus = p3.I0 * np.exp(
        -(x - 0.5) ** 2 / (2.0 * p3.sigma**2)
    )
    control_3d = np.vstack(
        [
            np.interp(x, reference.x, control_1d[n])
            for n in range(reference.nt)
        ]
    )
    zero_3d = np.zeros_like(control_3d)
    base_3d = solver.forward(zero_3d)
    opt_3d = solver.forward(control_3d)
    area = 0.03**2
    metrics = {
        "baseline_cost_1d": base_cost,
        "baseline_peak_1d": float(base[0].max()),
        "optimal_cost_1d": opt_cost,
        "optimal_peak_1d": float(opt_states[0].max()),
        "optimal_uT_1d": float(opt_states[0][-1].max()),
        "effort_1d": float(reference.dt * reference.h * control_1d.sum()),
        "baseline_cost_3d_scaled": solver.cost(zero_3d, base_3d) / area,
        "baseline_peak_3d": float(base_3d[0].max()),
        "optimal_cost_3d_scaled": solver.cost(control_3d, opt_3d) / area,
        "optimal_peak_3d": float(opt_3d[0].max()),
        "optimal_uT_3d": float(opt_3d[0][-1].max()),
        "effort_3d_scaled": float(
            p3.dt * np.sum(control_3d * solver.mass[None, :]) / area
        ),
        "bar_exact_volume": exact_volume,
        "bar_mesh_volume": solver.volume,
        "1d_projected_gradient_relative": pg_1d,
        "1d_optimizer": opt_result.message,
    }
    reference_metrics = {
        "baseline_cost_1d": 26.552,
        "baseline_peak_1d": 3.9988,
        "optimal_cost_1d": 1.1452,
        "optimal_peak_1d": 1.1559,
        "optimal_uT_1d": 0.0063,
        "effort_1d": 1.0676,
    }
    reference_errors = {
        key: abs(metrics[key] - expected) / abs(expected)
        for key, expected in reference_metrics.items()
    }
    reduction_errors = {
        "baseline_cost": abs(metrics["baseline_cost_3d_scaled"] - base_cost) / base_cost,
        "baseline_peak": abs(metrics["baseline_peak_3d"] - metrics["baseline_peak_1d"]) / metrics["baseline_peak_1d"],
        "optimal_cost": abs(metrics["optimal_cost_3d_scaled"] - opt_cost) / opt_cost,
        "optimal_peak": abs(metrics["optimal_peak_3d"] - metrics["optimal_peak_1d"]) / max(metrics["optimal_peak_1d"], 1e-12),
        "optimal_uT": abs(metrics["optimal_uT_3d"] - metrics["optimal_uT_1d"]) / max(metrics["optimal_uT_1d"], 1e-12),
        "effort": abs(metrics["effort_3d_scaled"] - metrics["effort_1d"]) / metrics["effort_1d"],
    }
    record(
        "1d_reference_metrics",
        max(reference_errors.values()) < 0.02,
        f"metrics={metrics}; relative errors vs notebook reference={reference_errors}",
    )
    record(
        "3d_thin_bar_reduction",
        max(reduction_errors.values()) < 0.02,
        f"relative errors per area={reduction_errors}",
    )
    with (OUT / "1d_reduction_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "value"])
        writer.writerows(metrics.items())


def test_gradients():
    domain, _ = model.create_verification_mesh("cube", 0.3)
    base_p = replace(model.P, T=2.0, Nt=40, ton=0.2, toff=0.8)
    rng = np.random.default_rng(20261204)
    results = []
    for form in ("inv", "exp", "inv2", "none"):
        p = replace(base_p, g_form=form)
        current = model.LumpedFEM3D(domain, p)
        control = rng.uniform(0.25, 0.8, (p.Nt, current.ndof))
        direction = rng.normal(size=control.shape)
        direction /= np.linalg.norm(direction)
        cost, gradient, _ = current.cost_and_gradient(control)
        directional = float(np.dot(gradient, direction.ravel()))
        step = 1e-5
        plus = control + step * direction
        minus = control - step * direction
        fd = (
            current.cost(plus, current.forward(plus))
            - current.cost(minus, current.forward(minus))
        ) / (2.0 * step)
        rel = abs(directional - fd) / max(abs(fd), 1e-14)
        etas = np.array([2e-2, 1e-2, 5e-3, 2.5e-3])
        remainders = []
        for eta in etas:
            shifted = control + eta * direction
            value = current.cost(shifted, current.forward(shifted))
            remainders.append(abs(value - cost - eta * directional))
        orders = np.log(np.array(remainders[:-1]) / remainders[1:]) / np.log(2.0)
        passed = rel < 1e-6 and np.all((orders > 1.7) & (orders < 2.3))
        results.append((form, rel, orders, passed))
        record(
            f"gradient_fd_taylor_{form}",
            passed,
            f"directional={directional:.9e}, FD={fd:.9e}, rel={rel:.3e}, "
            f"Taylor slopes={np.round(orders,3)}",
        )
    with (OUT / "gradient_tests.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["g_form", "relative_directional_error", "taylor_orders", "status"])
        for form, error, orders, passed in results:
            writer.writerow([form, error, ";".join(map(str, orders)), "PASS" if passed else "FAIL"])


def optimize_spatial_control(solver, initial=None, maxiter=120):
    p = solver.p
    shape = (p.Nt, solver.ndof)
    if initial is None:
        initial = np.full(shape, 0.25)
    scale = 1.0 / (p.dt * float(np.mean(solver.mass)))

    def objective(flat):
        cost, gradient, _ = solver.cost_and_gradient(flat.reshape(shape))
        return cost * scale, gradient * scale

    result = minimize(
        objective,
        initial.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, p.Wmax)] * initial.size,
        options={
            "maxiter": maxiter,
            "maxfun": maxiter * 3,
            "ftol": 1e-11,
            "gtol": 1e-8,
            "maxls": 20,
        },
    )
    control = result.x.reshape(shape)
    cost, gradient_flat, states = solver.cost_and_gradient(control)
    gradient = gradient_flat.reshape(shape)
    projected = gradient.copy()
    projected[(control <= 1e-8) & (gradient > 0.0)] = 0.0
    projected[(control >= p.Wmax - 1e-8) & (gradient < 0.0)] = 0.0
    pg_rel = float(
        np.linalg.norm(projected, np.inf)
        / max(np.linalg.norm(gradient, np.inf), 1e-14)
    )
    return result, control, cost, states, pg_rel


def optimize_with_dose_multiplier(solver, multiplier, initial, maxiter=400):
    p = solver.p
    shape = initial.shape
    scale = 1.0 / (p.dt * float(np.mean(solver.mass)))
    dose_gradient = p.dt * solver.mass[None, :]

    def objective(flat):
        control = flat.reshape(shape)
        cost, gradient, _ = solver.cost_and_gradient(control)
        dose = p.dt * np.sum(control * solver.mass[None, :])
        return (
            (cost + multiplier * dose) * scale,
            (gradient.reshape(shape) + multiplier * dose_gradient).ravel() * scale,
        )

    result = minimize(
        objective,
        initial.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, p.Wmax)] * initial.size,
        options={
            "maxiter": maxiter,
            "maxfun": maxiter * 3,
            "ftol": 1e-11,
            "gtol": 1e-8,
            "maxls": 20,
        },
    )
    control = result.x.reshape(shape)
    cost, gradient, states = solver.cost_and_gradient(control)
    gradient = gradient.reshape(shape) + multiplier * dose_gradient
    projected = gradient.copy()
    projected[(control <= 1e-8) & (gradient > 0.0)] = 0.0
    projected[(control >= p.Wmax - 1e-8) & (gradient < 0.0)] = 0.0
    pg_rel = float(
        np.linalg.norm(projected, np.inf)
        / max(np.linalg.norm(gradient, np.inf), 1e-14)
    )
    dose = float(p.dt * np.sum(control * solver.mass[None, :]))
    return result, control, cost, states, dose, float(states[0][-1].max()), pg_rel


def run_fatigue_experiment_only():
    total_started = time.perf_counter()
    domain, exact_volume = model.create_irregular_bean_mesh(
        EXPERIMENT_MESH_SIZE, return_exact_volume=True
    )
    coordinates, tetrahedra = model.get_mesh_arrays(domain)
    stats_rows = []
    experiment_rows = []
    saved_results = {}
    for form in ("inv", "none"):
        started = time.perf_counter()
        p = replace(
            model.P,
            Nt=EXPERIMENT_NT,
            g_form=form,
            w3=0.0,
            w2=1.0,
            eps=0.01,
        )
        solver = model.LumpedFEM3D(domain, p)
        mesh_row = mesh_statistics_row(
            f"fatigue_{form}",
            "irregular bean",
            coordinates,
            tetrahedra,
            solver.volume,
            exact_volume,
            p.Nt,
            p.dt,
            target_h=EXPERIMENT_MESH_SIZE,
        )
        stats_rows.append(mesh_row)
        zero = np.zeros((p.Nt, solver.ndof))
        baseline_states = solver.forward(zero)
        baseline_metrics = integrated_metrics(solver, baseline_states, zero)
        result, control, optimal_cost, optimal_states, pg_rel = (
            optimize_spatial_control(solver, maxiter=400)
        )
        optimal_metrics = integrated_metrics(solver, optimal_states, control)
        active_start, active_end, control_rms = sustained_rms_window(
            control, p.dt, solver.mass
        )
        runtime = time.perf_counter() - started
        row = {
            "g_form": form,
            "mesh_target_h": EXPERIMENT_MESH_SIZE,
            "h_mean_edge": mesh_row["h_mean_edge"],
            "h_max_edge": mesh_row["h_max_edge"],
            "nodes": mesh_row["nodes"],
            "cells": mesh_row["cells"],
            "mesh_volume": mesh_row["mesh_volume"],
            "exact_volume": mesh_row["exact_volume"],
            "volume_relative_error": mesh_row["volume_relative_error"],
            "Nt": p.Nt,
            "dt": p.dt,
            "baseline_J": baseline_metrics["J"],
            "baseline_J_per_volume": baseline_metrics["J"] / solver.volume,
            "baseline_peak_u": baseline_metrics["peak_u"],
            "optimal_J": optimal_cost,
            "optimal_peak_u": optimal_metrics["peak_u"],
            "optimal_dose": optimal_metrics["dose"],
            "footprint_volume": optimal_metrics["footprint_volume"],
            "footprint_volume_fraction": (
                optimal_metrics["footprint_volume"] / solver.volume
            ),
            "equivalent_radius": optimal_metrics["footprint_equivalent_radius"],
            "active_start_mass_weighted_RMS_gt_0.1_4steps": active_start,
            "active_end_mass_weighted_RMS_gt_0.1": active_end,
            "control_RMS_t0": float(control_rms[0]),
            "runtime_seconds": runtime,
            "optimizer_success": bool(result.success),
            "optimizer_message": result.message,
            "relative_projected_gradient": pg_rel,
            "iterations": result.nit,
        }
        experiment_rows.append(row)
        saved_results[form] = {
            "baseline_states": baseline_states,
            "control": control,
            "optimal_states": optimal_states,
        }
        print(
            f"FATIGUE {form}: Jbase={row['baseline_J']:.8g} "
            f"(J/V={row['baseline_J_per_volume']:.8g}), "
            f"baseline peak={row['baseline_peak_u']:.8g}, "
            f"equiv radius={row['equivalent_radius']:.8g}, "
            f"active_start_RMS={active_start:.6g}, runtime={runtime:.2f}s; "
            f"Jopt={optimal_cost:.8g}, PGrel={pg_rel:.3e}, "
            f"SciPy success={result.success}, iterations={result.nit}"
        )
        del solver

    output = OUT / f"fatigue_h{int(EXPERIMENT_MESH_SIZE*1000):03d}_nt{EXPERIMENT_NT}"
    output.mkdir(parents=True, exist_ok=True)
    write_mesh_stats(output / "mesh_stats.csv", stats_rows)
    with (output / "fatigue_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=experiment_rows[0].keys())
        writer.writeheader()
        writer.writerows(experiment_rows)

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for form, item in saved_results.items():
        control = item["control"]
        times = np.arange(EXPERIMENT_NT) * model.P.T / EXPERIMENT_NT
        axes[0].plot(times, control.max(axis=1), label=f"g={form}")
        axes[1].plot(
            times,
            np.sqrt(np.mean(control**2, axis=1)),
            label=f"g={form}",
        )
    axes[0].set_ylabel("max over space W")
    axes[1].set_ylabel("spatial RMS W")
    axes[1].set_xlabel("Time")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Finer-mesh fatigue-law comparison, h target 0.03, Nt=400")
    fig.tight_layout()
    fig.savefig(output / "fatigue_control_time.png", dpi=170)
    plt.close(fig)

    np.savez_compressed(
        output / "fatigue_results.npz",
        coordinates=coordinates,
        tetrahedra=tetrahedra,
        time=np.arange(EXPERIMENT_NT + 1) * model.P.T / EXPERIMENT_NT,
        baseline_u=saved_results["inv"]["baseline_states"][0],
        control_inv=saved_results["inv"]["control"],
        u_opt_inv=saved_results["inv"]["optimal_states"][0],
        control_none=saved_results["none"]["control"],
        u_opt_none=saved_results["none"]["optimal_states"][0],
        mesh_volume=stats_rows[0]["mesh_volume"],
        exact_volume=exact_volume,
    )
    total_runtime = time.perf_counter() - total_started
    print(f"FATIGUE-ONLY TOTAL RUNTIME: {total_runtime:.2f}s")


def test_optimizers_and_constant_controls():
    domain, _ = model.create_verification_mesh("notched_cube", 0.25)
    p = replace(model.P, Nt=40, T=10.0)
    solver = model.LumpedFEM3D(domain, p)
    result, optimal, opt_cost, opt_states, pg_rel = optimize_spatial_control(
        solver, maxiter=400
    )
    uniform = minimize_scalar(
        lambda value: solver.cost(
            np.full((p.Nt, solver.ndof), value),
            solver.forward(np.full((p.Nt, solver.ndof), value)),
        ),
        bounds=(0.0, p.Wmax),
        method="bounded",
        options={"xatol": 1e-4},
    )
    uniform_control = np.full((p.Nt, solver.ndof), uniform.x)
    uniform_cost = solver.cost(uniform_control, solver.forward(uniform_control))
    footprint = p.dt * optimal.sum(axis=0)
    footprint_mask = footprint > 0.05 * float(footprint.max())
    if np.any(footprint_mask):
        def restricted_cost(value):
            control = np.zeros_like(optimal)
            control[:, footprint_mask] = value
            return solver.cost(control, solver.forward(control))

        restricted = minimize_scalar(
            restricted_cost, bounds=(0.0, p.Wmax), method="bounded"
        )
        restricted_value = float(restricted.fun)
        restricted_amplitude = float(restricted.x)
    else:
        restricted_value = float("nan")
        restricted_amplitude = float("nan")

    coarse = replace(p, Nt=40)
    sweep_solver = model.LumpedFEM3D(domain, coarse)
    sweep_control = np.full((coarse.Nt, sweep_solver.ndof), 0.25)
    sweep_cost = float("inf")
    sweep_converged = False
    sweep_relative_change = float("inf")
    for iteration in range(2000):
        current_cost, gradient, states = sweep_solver.cost_and_gradient(sweep_control)
        zc = gradient.reshape(sweep_control.shape) / (
            coarse.dt * sweep_solver.mass[None, :]
        ) - coarse.eps * sweep_control
        target = np.clip(-zc / coarse.eps, 0.0, coarse.Wmax)
        relaxation = 0.2
        while relaxation >= 1e-5:
            updated = sweep_control + relaxation * (target - sweep_control)
            new_cost = sweep_solver.cost(updated, sweep_solver.forward(updated))
            if new_cost <= current_cost * (1.0 + 1e-10):
                break
            relaxation *= 0.5
        if relaxation < 1e-5:
            break
        sweep_relative_change = float(
            np.linalg.norm(updated - sweep_control)
            / max(np.linalg.norm(sweep_control), 1.0)
        )
        sweep_control = updated
        sweep_cost = new_cost
        if (
            sweep_relative_change < 1e-5
            and abs(new_cost - current_cost) < 1e-8 * max(1.0, current_cost)
        ):
            sweep_converged = True
            break
    sweep_cost = sweep_solver.cost(sweep_control, sweep_solver.forward(sweep_control))
    coarse_lbfgs, _, coarse_cost, _, coarse_pg = optimize_spatial_control(
        sweep_solver, maxiter=160
    )
    fbs_difference = abs(sweep_cost - coarse_cost) / max(coarse_cost, 1e-14)
    record(
        "spatial_lbfgsb_projected_gradient",
        result.success and pg_rel < 1e-3 and opt_cost <= uniform_cost + 1e-8,
        f"success={result.success}, message={result.message}, iters={result.nit}, "
        f"Jopt={opt_cost:.8g}, Juniform={uniform_cost:.8g}, "
        f"relative projected gradient={pg_rel:.3e}",
    )
    record(
        "forward_backward_sweep_cost_agreement",
        fbs_difference < 0.01,
        f"converged={sweep_converged}, relative control change={sweep_relative_change:.3e}, "
        f"same mesh h=0.25, Nt={coarse.Nt}, dt={coarse.dt:g}, "
        f"iterations={iteration+1}, J_FBS={sweep_cost:.8g}, "
        f"J_LBFGSB={coarse_cost:.8g}, relative difference={fbs_difference:.3%}, "
        f"L-BFGS rel PG={coarse_pg:.3e}",
    )
    record(
        "forward_backward_sweep_convergence",
        sweep_converged,
        f"same mesh h=0.25, Nt={coarse.Nt}, dt={coarse.dt:g}; "
        f"fixed-point relative control change={sweep_relative_change:.3e}, "
        f"iterations={iteration+1}",
    )
    record(
        "best_constant_global_and_footprint",
        uniform_cost >= opt_cost - 1e-8 and restricted_value >= opt_cost - 1e-8,
        f"global amplitude={uniform.x:.6f}, J={uniform_cost:.8g}; "
        f"footprint mask={int(footprint_mask.sum())}/{solver.ndof}, "
        f"amplitude={restricted_amplitude:.6f}, J={restricted_value:.8g}; "
        f"spatial J={opt_cost:.8g}",
    )
    with (OUT / "optimizer_comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "method",
                "objective",
                "relative_projected_gradient",
                "amplitude",
                "iterations",
                "Nt",
                "dt",
                "status",
            ]
        )
        writer.writerow(
            [
                "spatial L-BFGS-B",
                opt_cost,
                pg_rel,
                "",
                result.nit,
                p.Nt,
                p.dt,
                result.message,
            ]
        )
        writer.writerow(
            [
                "best global constant",
                uniform_cost,
                "",
                uniform.x,
                uniform.nfev,
                p.Nt,
                p.dt,
                uniform.message,
            ]
        )
        writer.writerow(
            [
                "best constant in W* footprint",
                restricted_value,
                "",
                restricted_amplitude,
                restricted.nfev if np.any(footprint_mask) else 0,
                p.Nt,
                p.dt,
                "bounded scalar minimization",
            ]
        )
        writer.writerow(
            [
                "forward-backward sweep",
                sweep_cost,
                "",
                "",
                iteration + 1,
                coarse.Nt,
                coarse.dt,
                "converged" if sweep_converged else "iteration limit",
            ]
        )


def run_parameter_experiments():
    domain, exact_volume = model.create_irregular_bean_mesh(
        EXPERIMENT_MESH_SIZE, True
    )
    nt = EXPERIMENT_NT
    experiment_specs = [
        ("fatigue_inv_w3_0", {"g_form": "inv", "w3": 0.0, "w2": 1.0, "eps": 0.01}),
        ("fatigue_none_w3_0", {"g_form": "none", "w3": 0.0, "w2": 1.0, "eps": 0.01}),
    ]
    experiment_specs.extend(
        (f"w2_{weight:g}", {"w2": weight, "eps": 0.01, "g_form": "inv"})
        for weight in (0.0, 1.0, 10.0, 50.0)
    )
    experiment_specs.extend(
        (f"eps_{weight:g}", {"w2": 1.0, "eps": weight, "g_form": "inv"})
        for weight in (0.003, 0.01, 0.03, 0.1)
    )
    rows = []
    mesh_stats_rows = []
    nominal = None
    initial_control = None
    for label, overrides in experiment_specs:
        p = replace(model.P, Nt=nt, **overrides)
        experiment_started = time.perf_counter()
        solver = model.LumpedFEM3D(domain, p)
        coordinates, tetrahedra = model.get_mesh_arrays(domain)
        mesh_row = mesh_statistics_row(
            label,
            "irregular bean",
            coordinates,
            tetrahedra,
            solver.volume,
            exact_volume,
            p.Nt,
            p.dt,
            target_h=EXPERIMENT_MESH_SIZE,
        )
        mesh_stats_rows.append(mesh_row)
        MESH_STATS.append(mesh_row)
        initial_guess_label = (
            "constant_0.25" if initial_control is None else "warm_start_previous_case"
        )
        result, control, cost_opt, states_opt, pg_rel = optimize_spatial_control(
            solver, initial=initial_control, maxiter=400
        )
        initial_control = control
        zero = np.zeros_like(control)
        baseline_states = solver.forward(zero)
        base_metrics = integrated_metrics(solver, baseline_states, zero)
        opt_metrics = integrated_metrics(solver, states_opt, control)
        runtime = time.perf_counter() - experiment_started
        active_controls = control > 1e-8
        saturation_fraction = (
            float(np.mean(control[active_controls] >= 0.99 * p.Wmax))
            if np.any(active_controls)
            else 0.0
        )
        row = {
            "case": label,
            "g_form": p.g_form,
            "w2": p.w2,
            "w3": p.w3,
            "eps": p.eps,
            "target_h": EXPERIMENT_MESH_SIZE,
            "Nt": p.Nt,
            "dt": p.dt,
            "mesh_volume": solver.volume,
            "exact_volume": exact_volume,
            "volume_relative_error": mesh_row["volume_relative_error"],
            "dofs": solver.ndof,
            "tetrahedra": domain.topology.index_map(3).size_local,
            "h_mean_edge": mesh_row["h_mean_edge"],
            "h_max_edge": mesh_row["h_max_edge"],
            "initial_guess": initial_guess_label,
            "runtime_seconds": runtime,
            "optimizer_success": bool(result.success),
            "optimizer_message": result.message,
            "iterations": int(result.nit),
            "relative_projected_gradient": pg_rel,
            "peak_reduction_fraction": 1.0 - opt_metrics["peak_u"] / base_metrics["peak_u"],
            "active_control_saturation_fraction": saturation_fraction,
            "baseline_integrated_resolution_status": REFINEMENT_STATUS.get(
                "bean:baseline_integrated", "under-resolved: refinement not available"
            ),
            "optimized_control_resolution_status": (
                "under-resolved: spatial optimum not included in mesh refinement"
            ),
        }
        row.update({f"base_{key}": value for key, value in base_metrics.items()})
        row.update({f"opt_{key}": value for key, value in opt_metrics.items()})
        rows.append(row)
        passed = pg_rel < 1e-3 and cost_opt <= base_metrics["J"] + 1e-10
        record(
            f"experiment_{label}",
            passed,
            f"Jbase={base_metrics['J']:.8g}, Jopt={cost_opt:.8g}, "
            f"peak {base_metrics['peak_u']:.6g}->{opt_metrics['peak_u']:.6g}, "
            f"uTmax={opt_metrics['uT_max']:.6g}, dose={opt_metrics['dose']:.6g}, "
            f"relative PG={pg_rel:.3e}, Wmax saturation={saturation_fraction:.3%}, "
            f"iterations={result.nit}, scipy_success={result.success}, "
            f"runtime={runtime:.2f}s, "
            f"optimizer={result.message}",
        )
        if label == "w2_1":
            nominal = (
                p,
                solver,
                control,
                states_opt,
                base_metrics,
                opt_metrics,
                result,
                pg_rel,
            )
    if nominal is None:
        raise RuntimeError("The nominal w2=1 experiment was not produced.")

    p, solver, control, states_opt, base_metrics, opt_metrics, result, pg_rel = nominal
    dose_mesh_row = {
        **mesh_stats_rows[1],
        "case": "dose_penalized",
    }
    mesh_stats_rows.append(dose_mesh_row)
    MESH_STATS.append(dose_mesh_row)
    dose_full = opt_metrics["dose"]
    dose_trials = []
    low_lambda = 0.0
    dose_retry_counts = []

    def solve_dose_trial(multiplier, initial_control):
        trial = optimize_with_dose_multiplier(
            solver, multiplier, initial_control, maxiter=400
        )
        retries = 0
        for retry_limit in (1200, 2400):
            if trial[-1] < 1e-3:
                break
            trial = optimize_with_dose_multiplier(
                solver, multiplier, trial[1], maxiter=retry_limit
            )
            retries += 1
        dose_retry_counts.append(retries)
        return trial

    low_result = (
        result,
        control,
        opt_metrics["J"],
        states_opt,
        dose_full,
        float(states_opt[0][-1].max()),
        pg_rel,
    )
    high_lambda = 1e-4
    high_result = None
    warm_start = control.copy()
    for _ in range(20):
        trial_result = solve_dose_trial(high_lambda, warm_start)
        dose_trials.append((high_lambda, *trial_result))
        if trial_result[5] > 0.5:
            high_result = trial_result
            break
        low_lambda = high_lambda
        low_result = trial_result
        high_lambda *= 10.0
        warm_start = trial_result[1]
    dose_bracketed = high_result is not None
    if dose_bracketed:
        for _ in range(12):
            midpoint = 0.5 * (low_lambda + high_lambda)
            warm = low_result[1] if midpoint - low_lambda <= high_lambda - midpoint else high_result[1]
            trial_result = solve_dose_trial(midpoint, warm)
            dose_trials.append((midpoint, *trial_result))
            if trial_result[5] > 0.5:
                high_lambda = midpoint
                high_result = trial_result
            else:
                low_lambda = midpoint
                low_result = trial_result
        dose_low, dose_high = low_result[4], high_result[4]
        peak_low, peak_high = low_result[5], high_result[5]
    else:
        dose_low, dose_high = float("nan"), float("nan")
        peak_low, peak_high = float("nan"), float("nan")
    threshold_row = {
        "case": "dose-penalized Lagrangian terminal-threshold sweep",
        "unconstrained_optimal_dose": dose_full,
        "dose_at_peak_above_0.5": dose_high,
        "dose_at_peak_at_most_0.5": dose_low,
        "dose_threshold_interval": f"[{dose_high:.9g}, {dose_low:.9g}]",
        "uT_max_at_peak_above_0.5": peak_high,
        "uT_max_at_peak_at_most_0.5": peak_low,
        "lambda_low_uT_below_0.5": low_lambda,
        "lambda_high_uT_above_0.5": high_lambda,
        "criterion": (
            "L-BFGS-B on J+lambda*integrated dose; penalty method, "
            "not a hard dose constraint"
        ),
        "mesh_target_h": EXPERIMENT_MESH_SIZE,
        "h_mean_edge": mesh_stats_rows[0]["h_mean_edge"],
        "h_max_edge": mesh_stats_rows[0]["h_max_edge"],
        "nodes": mesh_stats_rows[0]["nodes"],
        "cells": mesh_stats_rows[0]["cells"],
        "mesh_volume": mesh_stats_rows[0]["mesh_volume"],
        "exact_volume": exact_volume,
        "volume_relative_error": mesh_stats_rows[0]["volume_relative_error"],
        "Nt": p.Nt,
        "dt": p.dt,
        "scipy_runs": len(dose_trials),
        "scipy_runs_success_false": sum(not trial[1].success for trial in dose_trials),
        "final_projected_gradient_norms": ";".join(
            f"{trial[0]:.9g}:{trial[7]:.9g}" for trial in dose_trials
        ),
    }
    with (OUT / "dose_penalized_threshold.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=threshold_row.keys())
        writer.writeheader()
        writer.writerow(threshold_row)
    dose_result_rows = [
        {
            "case": "unpenalized spatial optimum",
            "J": opt_metrics["J"],
            "dose": dose_full,
            "dose_per_volume": dose_full / solver.volume,
            "uT_max": float(states_opt[0][-1].max()),
            "lambda": 0.0,
            "optimizer_success": bool(result.success),
            "relative_projected_gradient": pg_rel,
        }
    ]
    for label, multiplier, trial in (
        ("dose-penalized: peak above 0.5", high_lambda, high_result),
        ("dose-penalized: peak at most 0.5", low_lambda, low_result),
    ):
        if trial is not None:
            dose_result_rows.append(
                {
                    "case": label,
                    "J": trial[2],
                    "dose": trial[4],
                    "dose_per_volume": trial[4] / solver.volume,
                    "uT_max": trial[5],
                    "lambda": multiplier,
                    "optimizer_success": bool(trial[0].success),
                    "relative_projected_gradient": trial[6],
                }
            )
    with (OUT / "dose_penalized_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=dose_result_rows[0].keys())
        writer.writeheader()
        writer.writerows(dose_result_rows)
    record(
        "dose_penalized_terminal_threshold",
        dose_bracketed
        and dose_low < dose_full
        and peak_low <= 0.5
        and peak_high > 0.5
        and all(
            trial[-1] < 1e-3
            for trial in dose_trials
        ),
        f"unconstrained dose={dose_full:.8g}; transition bracket "
        f"[{dose_high:.8g}, {dose_low:.8g}], uT max="
        f"{peak_high:.6g} -> {peak_low:.6g}; "
        f"multipliers=[{high_lambda:.6g}, {low_lambda:.6g}]; "
        f"all penalty solves meet relative projected-gradient criterion="
        f"{all(trial[-1] < 1e-3 for trial in dose_trials)}; "
        f"SciPy success flags="
        f"{sum(trial[1].success for trial in dose_trials)}/{len(dose_trials)}; "
        f"adaptive retries={sum(dose_retry_counts)}",
    )
    with (OUT / "dose_penalized_threshold_curve.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "lambda",
                "dose",
                "cost",
                "uT_max",
                "relative_projected_gradient",
                "optimizer_success",
                "optimizer_message",
                "adaptive_retry_count",
            ]
        )
        for (multiplier, trial_result, _, cost, _, dose, final_peak, pg), retries in zip(
            dose_trials, dose_retry_counts
        ):
            writer.writerow(
                [
                    multiplier,
                    dose,
                    cost,
                    final_peak,
                    pg,
                    trial_result.success,
                    trial_result.message,
                    retries,
                ]
            )
    if dose_trials:
        fig, ax = plt.subplots(figsize=(6, 4))
        ordered_dose = sorted(dose_trials, key=lambda trial: trial[0])
        ax.plot(
            [trial[5] for trial in ordered_dose],
            [trial[6] for trial in ordered_dose],
            "o-",
            color="#2563eb",
        )
        ax.axhline(0.5, color="0.35", linestyle="--", linewidth=1)
        ax.set_xlabel("Integrated control dose")
        ax.set_ylabel("max u(T)")
        ax.set_title("Terminal activity under dose-penalized optimization")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT / "dose_penalized_threshold.png", dpi=170)
        plt.close(fig)

    with (OUT / "parameter_experiments.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot_parameter_experiments(rows)

    output = OUT / f"irregular_bean_h{int(EXPERIMENT_MESH_SIZE * 1000):03d}_nt{p.Nt}"
    output.mkdir(parents=True, exist_ok=True)
    coordinates, tetrahedra = model.get_mesh_arrays(solver.domain)
    uniform_result = minimize_scalar(
        lambda value: solver.cost(
            np.full_like(control, value),
            solver.forward(np.full_like(control, value)),
        ),
        bounds=(0.0, p.Wmax),
        method="bounded",
    )
    uniform = np.full_like(control, uniform_result.x)
    uniform_states = solver.forward(uniform)
    data = {
        "time": p.time,
        "coordinates": coordinates,
        "tetrahedra": tetrahedra,
        "lumped_mass": solver.mass,
        "u_baseline": solver.forward(zero)[0],
        "u_best_uniform": uniform_states[0],
        "u_spatial_optimal": states_opt[0],
        "W_spatial_optimal": control,
        "control_dose": p.dt * control.sum(axis=0),
        "mesh_volume": solver.volume,
        "exact_volume": exact_volume,
        "cost_baseline": base_metrics["J"],
        "cost_best_uniform": uniform_result.fun,
        "cost_spatial_optimal": opt_metrics["J"],
        "relative_projected_gradient": pg_rel,
    }
    np.savez_compressed(output / "3d_verified_results.npz", **data)
    model.save_3d_visualizations(
        output,
        coordinates,
        tetrahedra,
        {
            "baseline": (data["u_baseline"], np.zeros_like(data["u_baseline"]), np.zeros_like(data["u_baseline"])),
            "uniform": (uniform_states[0], uniform_states[1], uniform_states[2]),
            "optimal": states_opt,
        },
        data["control_dose"],
        p,
    )
    model.write_xdmf(
        solver,
        output / "3d_verified_fields.xdmf",
        [
            ("u_baseline_at_offset", data["u_baseline"][int(round(p.toff / p.dt))], p.toff),
            ("u_spatial_optimal_at_offset", states_opt[0][int(round(p.toff / p.dt))], p.toff),
            ("u_spatial_optimal_final", states_opt[0][-1], p.T),
            ("control_dose", data["control_dose"], p.T),
        ],
    )
    model.save_dynamics_plot(
        output,
        p,
        {
            "baseline": (data["u_baseline"], np.zeros_like(data["u_baseline"]), np.zeros_like(data["u_baseline"])),
            "uniform": uniform_states,
            "optimal": states_opt,
        },
        {
            "baseline": base_metrics["J"],
            "uniform": uniform_result.fun,
            "optimal": opt_metrics["J"],
        },
        solver.mass,
    )
    build_dimension_comparison(solver, p, data, opt_metrics, base_metrics, control)


def plot_parameter_experiments(rows):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, xkey, subset, title, xlabel in (
        (axes[0, 0], "w2", [r for r in rows if r["case"].startswith("w2_")], "Spatial penalty", "w2"),
        (axes[0, 1], "eps", [r for r in rows if r["case"].startswith("eps_")], "Effort weight", "epsilon"),
    ):
        ordered = sorted(subset, key=lambda row: row[xkey])
        ax.plot([row[xkey] for row in ordered], [row["opt_J"] for row in ordered], "o-", label="J optimal")
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Objective J")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    fatigue = [r for r in rows if r["case"].startswith("fatigue_")]
    axes[1, 0].bar(
        [row["g_form"] for row in fatigue],
        [row["opt_peak_u"] for row in fatigue],
        color=["#2563eb", "#c2410c"],
    )
    axes[1, 0].set_ylabel("Optimal peak u")
    axes[1, 0].set_title("Fatigue law, w3=0")
    axes[1, 0].grid(axis="y", alpha=0.25)
    axes[1, 1].scatter(
        [row["opt_dose"] for row in rows],
        [row["opt_uT_max"] for row in rows],
        c=[row["eps"] for row in rows],
        cmap="viridis",
    )
    axes[1, 1].set_xlabel("Total control dose")
    axes[1, 1].set_ylabel("max u(T)")
    axes[1, 1].set_title("Dose versus terminal activity (parameter cases)")
    axes[1, 1].grid(alpha=0.25)
    fig.suptitle("3D irregular-domain control experiments")
    fig.tight_layout()
    fig.savefig(OUT / "parameter_experiments.png", dpi=170)
    plt.close(fig)


def build_dimension_comparison(solver3, p3, data3, optimal3, baseline3, control3):
    reference = OneDimensionalReference()
    zero1 = np.zeros((reference.nt, reference.nx))
    base1_states = reference.forward(zero1)
    _, control1, opt1_cost, opt1_states, _ = reference.optimize()
    base1_cost = reference.cost_and_gradient(zero1)[0]
    mass1 = np.full(reference.nx, reference.h)
    dose1 = float(reference.dt * np.sum(control1 * mass1[None, :]))
    footprint1 = reference.dt * control1.sum(axis=0)
    mask1 = footprint1 > 0.05 * float(footprint1.max())
    start1, end1, rms1 = sustained_rms_window(control1, reference.dt, mass1)
    extent1_base = float(np.max((base1_states[0] > 0.5).sum(axis=1) * reference.h))
    extent1_opt = float(np.max((opt1_states[0] > 0.5).sum(axis=1) * reference.h))
    MESH_STATS.append(
        {
            "case": "dimension_comparison_1d",
            "geometry": "cell-centered unit interval",
            "target_h": reference.h,
            "h_mean_edge": reference.h,
            "h_max_edge": reference.h,
            "nodes": reference.nx,
            "cells": reference.nx,
            "mesh_volume": 1.0,
            "exact_volume": 1.0,
            "volume_relative_error": 0.0,
            "Nt": reference.nt,
            "dt": reference.dt,
        }
    )

    path2 = ROOT / "results_2d" / "fenicsx" / "fenicsx_spatial_control_result.npz"
    d2 = np.load(path2)
    xy = d2["coordinates"][:, :2]
    resolution = int(round(np.sqrt(len(xy)) - 1))
    p2 = replace(
        model2d.P,
        Nt=len(d2["time"]) - 1,
        T=float(d2["time"][-1]),
    )
    saved_dose = float(d2["total_dose"])
    mass_candidates = []
    for mass_lumped in (
        (bool(d2["mass_lumped"]),)
        if "mass_lumped" in d2.files
        else (True, False)
    ):
        candidate = model2d.FenicsForwardSolver(
            resolution=resolution,
            p=p2,
            mass_lumped=mass_lumped,
        )
        candidate_coordinates = candidate.domain.geometry.x[:, :2]
        candidate_error = float(np.max(np.abs(candidate_coordinates - xy)))
        candidate_mass = np.asarray(candidate.M.sum(axis=1)).ravel()
        candidate_dose = float(
            (d2["time"][1] - d2["time"][0])
            * np.sum(d2["control"] * candidate_mass[None, :])
        )
        mass_candidates.append(
            (
                abs(candidate_dose - saved_dose) / max(abs(saved_dose), 1e-30),
                mass_lumped,
                candidate,
                candidate_error,
                candidate_mass,
                candidate_dose,
            )
        )
    (
        dose2_error,
        archived_mass_lumped,
        solver2,
        coordinate_error,
        mass2,
        dose2_reconstructed,
    ) = min(mass_candidates, key=lambda item: item[0])
    coordinate_error = float(
        np.max(np.abs(solver2.domain.geometry.x[:, :2] - xy))
    )
    if coordinate_error >= 1e-12:
        raise RuntimeError(
            "Recreated 2D FEM mesh does not preserve archived DOF ordering "
            f"(max coordinate difference {coordinate_error:.3e})."
        )
    dt2 = float(d2["time"][1] - d2["time"][0])
    u2_base, u2_opt, w2 = d2["u_baseline"], d2["u_optimal"], d2["control"]
    dose2 = float(dt2 * np.sum(w2 * mass2[None, :]))
    record(
        "archived_2d_dose_reconstruction",
        dose2_error < 1e-10,
        f"archived FEM dose={dose2:.12g}, reconstructed from recreated mesh mass="
        f"{dose2_reconstructed:.12g}, relative error={dose2_error:.3e}; "
        f"DOF coordinate-order error={coordinate_error:.3e}; "
        f"matched mass_lumped={archived_mass_lumped}; the earlier Delaunay "
        "reconstruction used different triangle connectivity",
    )
    footprint2 = dt2 * w2.sum(axis=0)
    mask2 = footprint2 > 0.05 * float(footprint2.max())
    start2, end2, rms2 = sustained_rms_window(w2, dt2, mass2)
    base2_extent = float(np.max((u2_base > 0.5) @ mass2))
    opt2_extent = float(np.max((u2_opt > 0.5) @ mass2))
    coords2 = solver2.domain.geometry.x[:, :2]
    cells2 = solver2.domain.topology.connectivity(2, 0).array.reshape(-1, 3)
    MESH_STATS.append(
        mesh_statistics_row(
            "dimension_comparison_2d_archived",
            "unit square",
            coords2,
            cells2,
            float(mass2.sum()),
            1.0,
            len(d2["time"]) - 1,
            dt2,
        )
    )

    base3 = data3["u_baseline"]
    opt3 = data3["u_spatial_optimal"]
    footprint3 = p3.dt * control3.sum(axis=0)
    mask3 = footprint3 > 0.05 * float(footprint3.max())
    start3, end3, rms3 = sustained_rms_window(control3, p3.dt, solver3.mass)
    extent3_base = float(np.max((base3 > 0.5) @ solver3.mass))
    extent3_opt = float(np.max((opt3 > 0.5) @ solver3.mass))
    coordinates3, tetrahedra3 = model.get_mesh_arrays(solver3.domain)
    MESH_STATS.append(
        mesh_statistics_row(
            "dimension_comparison_3d",
            "irregular bean",
            coordinates3,
            tetrahedra3,
            solver3.volume,
            float(data3["exact_volume"]),
            p3.Nt,
            p3.dt,
            target_h=EXPERIMENT_MESH_SIZE,
        )
    )

    rows = [
        {
            "dimension": "1D notebook reference/recomputed",
            "measure": "length",
            "J_base": base1_cost,
            "J_opt": opt1_cost,
            "peak_base": float(base1_states[0].max()),
            "peak_opt": float(opt1_states[0].max()),
            "peak_reduction_fraction": 1.0 - float(opt1_states[0].max()) / float(base1_states[0].max()),
            "extent_base": extent1_base,
            "extent_opt": extent1_opt,
            "uT_max": float(opt1_states[0][-1].max()),
            "effort": dose1,
            "dose": dose1,
            "dose_per_volume": dose1,
            "dose_reconstruction_relative_error": float("nan"),
            "footprint_measure": float(reference.h * mask1.sum()),
            "equivalent_radius": float(reference.h * mask1.sum() / 2.0),
            "active_start": start1,
            "active_end": end1,
            "control_RMS_t0": float(rms1[0]),
            "mesh_volume": 1.0,
            "time_steps": reference.nt,
            "active_start_definition": "mass-weighted spatial RMS(W)>0.1 for 4 consecutive steps",
            "resolution_status": "resolved against specified 1D reference metrics",
        },
        {
            "dimension": "2D archived FEM run",
            "measure": "area",
            "J_base": float(d2["cost_baseline"]),
            "J_opt": float(d2["cost_optimal"]),
            "peak_base": float(u2_base.max()),
            "peak_opt": float(u2_opt.max()),
            "peak_reduction_fraction": 1.0 - float(u2_opt.max()) / float(u2_base.max()),
            "extent_base": base2_extent,
            "extent_opt": opt2_extent,
            "uT_max": float(u2_opt[-1].max()),
            "effort": dose2,
            "dose": dose2,
            "dose_per_volume": dose2 / float(mass2.sum()),
            "dose_reconstruction_relative_error": dose2_error,
            "footprint_measure": float(mass2[mask2].sum()),
            "equivalent_radius": float(np.sqrt(mass2[mask2].sum() / np.pi)),
            "active_start": start2,
            "active_end": end2,
            "control_RMS_t0": float(rms2[0]),
            "mesh_volume": float(mass2.sum()),
            "time_steps": len(d2["time"]) - 1,
            "active_start_definition": "mass-weighted spatial RMS(W)>0.1 for 4 consecutive steps",
            "resolution_status": "under-resolved: archived 2D run was not refined in this rerun",
        },
        {
            "dimension": "3D verified irregular bean",
            "measure": "volume",
            "J_base": baseline3["J"],
            "J_opt": optimal3["J"],
            "peak_base": float(base3.max()),
            "peak_opt": float(opt3.max()),
            "peak_reduction_fraction": 1.0 - float(opt3.max()) / float(base3.max()),
            "extent_base": extent3_base,
            "extent_opt": extent3_opt,
            "uT_max": float(opt3[-1].max()),
            "effort": optimal3["dose"],
            "dose": optimal3["dose"],
            "dose_per_volume": optimal3["dose"] / solver3.volume,
            "dose_reconstruction_relative_error": float("nan"),
            "footprint_measure": float(solver3.mass[mask3].sum()),
            "equivalent_radius": float((3.0 * solver3.mass[mask3].sum() / (4.0 * np.pi)) ** (1.0 / 3.0)),
            "active_start": start3,
            "active_end": end3,
            "control_RMS_t0": float(rms3[0]),
            "mesh_volume": solver3.volume,
            "time_steps": p3.Nt,
            "active_start_definition": "mass-weighted spatial RMS(W)>0.1 for 4 consecutive steps",
            "resolution_status": "under-resolved: spatial optimum not included in mesh refinement",
        },
    ]
    target = OUT / "dimension_comparison.csv"
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    labels = ["1D reference", "2D archived FEM", "3D irregular"]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, base_key, optimal_key, title, ylabel in (
        (axes[0], "J_base", "J_opt", "Discrete objective", "J"),
        (axes[1], "peak_base", "peak_opt", "Peak activity", "max u"),
        (axes[2], "extent_base", "extent_opt", "Max active measure (u > 0.5)", "length / area / volume"),
    ):
        width = 0.36
        ax.bar(
            x - width / 2,
            [row[base_key] for row in rows],
            width,
            label="No control",
            color="#c2410c",
        )
        ax.bar(
            x + width / 2,
            [row[optimal_key] for row in rows],
            width,
            label="Optimal W(x,t)",
            color="#15803d",
        )
        ax.set_xticks(x, labels, rotation=15)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend()
    axes[1].legend()
    axes[2].legend()
    fig.suptitle("1D / 2D / 3D comparison: no control vs optimal W(x,t)")
    fig.tight_layout()
    fig.savefig(OUT / "dimension_comparison.png", dpi=170)
    plt.close(fig)

    time_series = (
        ("1D reference", np.arange(reference.nt) * reference.dt, control1, mass1),
        ("2D archived FEM", d2["time"][:-1], w2, mass2),
        ("3D fine irregular", p3.time[:-1], control3, solver3.mass),
    )
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for label, times, control, mass in time_series:
        axes[0].plot(times, control.max(axis=1), label=label)
        rms = np.sqrt((control**2 @ mass) / float(mass.sum()))
        axes[1].plot(times, rms, label=label)
    axes[0].set_ylabel("max over space W")
    axes[1].set_ylabel("mass-weighted spatial RMS W")
    axes[1].set_xlabel("Time")
    for ax in axes:
        ax.axhline(0.1, color="0.35", linestyle=":", linewidth=1)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Control activation comparison: 1D / 2D / fine 3D")
    fig.tight_layout()
    fig.savefig(OUT / "control_time_comparison_dimension.png", dpi=170)
    plt.close(fig)


def integrated_metrics(solver, states, control):
    p = solver.p
    u = states[0]
    total_volume = float(solver.mass.sum())
    active_volume = np.max(
        (u > p.pain_threshold) @ solver.mass
    )
    final_l2 = np.sqrt(np.dot(solver.mass, u[-1] ** 2) / total_volume)
    dose = float(p.dt * np.sum(control * solver.mass[None, :]))
    footprint = p.dt * control.sum(axis=0)
    footprint_volume = float(solver.mass[footprint > 0.05 * footprint.max()].sum()) if footprint.max() > 0 else 0.0
    equivalent_radius = (3.0 * footprint_volume / (4.0 * np.pi)) ** (1.0 / 3.0)
    active_start, active_end, control_rms = sustained_rms_window(
        control, p.dt, solver.mass
    )
    return {
        "J": solver.cost(control, states),
        "peak_u": float(u.max()),
        "active_volume": float(active_volume),
        "active_volume_fraction": float(active_volume / total_volume),
        "uT_max": float(u[-1].max()),
        "uT_L2_rms": float(final_l2),
        "dose": dose,
        "dose_per_volume": dose / total_volume,
        "footprint_volume": footprint_volume,
        "footprint_equivalent_radius": equivalent_radius,
        "active_start": active_start,
        "active_end": active_end,
        "control_rms_t0": float(control_rms[0]),
    }


def convergence_studies():
    rows = []
    for shape, sizes in (
        ("bean", (0.08, 0.08 / np.sqrt(2.0), 0.04, 0.04 / np.sqrt(2.0))),
        (
            "notched_cube",
            (0.08, 0.08 / np.sqrt(2.0), 0.04, 0.04 / np.sqrt(2.0)),
        ),
    ):
        for h in sizes:
            if shape == "bean":
                domain, exact_volume = model.create_irregular_bean_mesh(
                    h, return_exact_volume=True
                )
            else:
                domain, exact_volume = model.create_verification_mesh(shape, h)
            p = replace(model.P, Nt=200)
            solver = model.LumpedFEM3D(domain, p)
            coordinates, cells = model.get_mesh_arrays(domain)
            mesh_row = mesh_statistics_row(
                f"refinement_{shape}_target_{h:.6g}",
                shape,
                coordinates,
                cells,
                solver.volume,
                exact_volume,
                p.Nt,
                p.dt,
                target_h=h,
            )
            MESH_STATS.append(mesh_row)
            zero = np.zeros((p.Nt, solver.ndof))
            baseline_states = solver.forward(zero)
            baseline = integrated_metrics(solver, baseline_states, zero)
            constant = minimize_scalar(
                lambda value: solver.cost(
                    np.full((p.Nt, solver.ndof), value),
                    solver.forward(np.full((p.Nt, solver.ndof), value)),
                ),
                bounds=(0.0, p.Wmax),
                method="bounded",
                options={"xatol": 1e-3},
            )
            control = np.full((p.Nt, solver.ndof), constant.x)
            controlled = integrated_metrics(
                solver, solver.forward(control), control
            )
            row = {
                "geometry": shape,
                "target_h": h,
                "h_mean_edge": mesh_row["h_mean_edge"],
                "h_max_edge": mesh_row["h_max_edge"],
                "dofs": solver.ndof,
                "tetrahedra": domain.topology.index_map(3).size_local,
                "exact_volume": exact_volume,
                "mesh_volume": solver.volume,
                "volume_relative_error": abs(solver.volume - exact_volume) / exact_volume,
                "best_constant_amplitude": constant.x,
                "base_J_per_volume": baseline["J"] / solver.volume,
                "refinement_metric_control": "best constant amplitude",
            }
            row.update({f"base_{key}": value for key, value in baseline.items()})
            row.update({f"constant_{key}": value for key, value in controlled.items()})
            rows.append(row)
            print(
                f"refine {shape} h={h:.3f}: dofs={solver.ndof}, "
                f"vol exact/mesh={exact_volume:.8f}/{solver.volume:.8f}, "
                f"Jbase={baseline['J']:.8g}, active/V={baseline['active_volume_fraction']:.6g}, "
                f"uT-rms={baseline['uT_L2_rms']:.8g}, dose/V={controlled['dose_per_volume']:.8g}"
            )
    observed_metrics = (
        "base_J_per_volume",
        "base_active_volume_fraction",
        "base_uT_L2_rms",
        "constant_dose_per_volume",
    )
    observed_orders = []
    for shape in ("bean", "notched_cube"):
        group = sorted(
            (row for row in rows if row["geometry"] == shape),
            key=lambda row: row["target_h"],
            reverse=True,
        )
        for key in observed_metrics:
            order_key = f"observed_order_{key}"
            status_key = f"convergence_status_{key}"
            for row in group:
                row[order_key] = ""
                row[status_key] = "under-resolved: not converged yet"
            values = np.asarray([row[key] for row in group], dtype=float)
            mesh_sizes = np.asarray(
                [row["h_mean_edge"] for row in group], dtype=float
            )
            changes = np.diff(values)
            abs_changes = np.abs(changes)
            monotone_values = (
                np.all(changes > 0.0) or np.all(changes < 0.0)
            )
            shrinking_changes = bool(
                monotone_values
                and np.all(abs_changes[:-1] > abs_changes[1:])
            )
            local_orders = []
            if shrinking_changes:
                for index in range(len(group) - 2):
                    h0, h1, h2 = mesh_sizes[index:index + 3]
                    q0, q1, q2 = values[index:index + 3]
                    ratio = abs(q0 - q1) / abs(q1 - q2)

                    def rate_equation(order):
                        numerator = h0**order - h1**order
                        denominator = h1**order - h2**order
                        return numerator / denominator - ratio

                    try:
                        order = brentq(rate_equation, 1e-6, 12.0)
                    except (ValueError, ZeroDivisionError):
                        continue
                    group[index + 1][order_key] = float(order)
                    observed_orders.append((shape, key, h0, h1, h2, order))
                    local_orders.append(float(order))
            if shrinking_changes and len(local_orders) == len(group) - 2:
                for row in group:
                    row[status_key] = (
                        "resolved: monotone values, shrinking changes, observed order"
                    )
            REFINEMENT_STATUS[f"{shape}:{key}"] = (
                "resolved"
                if shrinking_changes and len(local_orders) == len(group) - 2
                else "under-resolved: not converged yet"
            )
        integrated_keys = (
            "base_J_per_volume",
            "base_active_volume_fraction",
            "base_uT_L2_rms",
        )
        REFINEMENT_STATUS[f"{shape}:baseline_integrated"] = (
            "resolved"
            if all(
                REFINEMENT_STATUS[f"{shape}:{key}"] == "resolved"
                for key in integrated_keys
            )
            else "under-resolved: not converged yet"
        )

    path = OUT / "refinement_integrated_metrics.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for shape, color in (("bean", "#15803d"), ("notched_cube", "#2563eb")):
        group = sorted(
            (r for r in rows if r["geometry"] == shape),
            key=lambda row: row["target_h"],
            reverse=True,
        )
        h_values = [r["target_h"] for r in group]
        for ax, key, label in (
            (axes[0, 0], "base_J_per_volume", "Baseline J / volume"),
            (axes[0, 1], "base_active_volume_fraction", "Active volume fraction"),
            (axes[1, 0], "base_uT_L2_rms", "u(T) mass-weighted RMS"),
            (axes[1, 1], "constant_dose_per_volume", "Best-constant dose / volume"),
        ):
            ax.plot(h_values, [r[key] for r in group], "o-", color=color, label=shape)
            ax.set_xlabel("Target mesh size h")
            ax.set_ylabel(label)
            ax.invert_xaxis()
            ax.grid(alpha=0.25)
            ax.legend()
    fig.suptitle("Integrated 3D refinement metrics: polyhedral cube and box notch")
    fig.tight_layout()
    fig.savefig(OUT / "refinement_integrated_metrics.png", dpi=170)
    plt.close(fig)
    geometry_pass = (
        all(
            row["volume_relative_error"] < 1e-10
            for row in rows
            if row["geometry"] == "notched_cube"
        )
        and all(
            first["volume_relative_error"] > second["volume_relative_error"]
            for first, second in zip(
                [r for r in rows if r["geometry"] == "bean"],
                [r for r in rows if r["geometry"] == "bean"][1:],
            )
        )
    )
    order_text = "; ".join(
        f"{shape}:{metric} p={order:.3f} (mean h {h0:.5g}/{h1:.5g}/{h2:.5g})"
        for shape, metric, h0, h1, h2, order in observed_orders
    )
    record(
        "refinement_geometry_and_volume",
        geometry_pass,
        "polyhedral notch volume exact to <1e-10; curved bean mesh-volume error "
        + str(
            [
                round(row["volume_relative_error"], 6)
                for row in rows
                if row["geometry"] == "bean"
            ]
        ),
    )
    statuses = {
        f"{shape}:{metric}": REFINEMENT_STATUS[f"{shape}:{metric}"]
        for shape in ("bean", "notched_cube")
        for metric in observed_metrics
    }
    record(
        "integrated_quantity_refinement_orders",
        all(status == "resolved" for status in statuses.values()),
        f"observed orders from monotone sequences only: "
        f"{order_text or 'none'}; statuses={statuses}. "
        "Resolved means monotone values with strictly shrinking changes across "
        "all four levels; it is an empirical resolution indicator, not proof "
        "of asymptotic convergence. Dose is for the optimized best constant "
        "amplitude, not a spatially varying control.",
    )


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |"
        )
    return "\n".join(lines)


def read_csv_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_final_report(failures):
    mesh_rows = read_csv_rows(OUT / "mesh_stats.csv")
    experiment_rows = read_csv_rows(OUT / "parameter_experiments.csv")
    refinement_rows = read_csv_rows(OUT / "refinement_integrated_metrics.csv")
    dimension_rows = read_csv_rows(OUT / "dimension_comparison.csv")
    dose_rows = read_csv_rows(OUT / "dose_penalized_results.csv")
    false_parameter = sum(
        row["optimizer_success"].lower() != "true" for row in experiment_rows
    )
    dose_trials = read_csv_rows(OUT / "dose_penalized_threshold_curve.csv")
    false_dose = sum(
        row["optimizer_success"].lower() != "true" for row in dose_trials
    )
    observed_metrics = (
        "base_J_per_volume",
        "base_active_volume_fraction",
        "base_uT_L2_rms",
        "constant_dose_per_volume",
    )
    checks_table = [
        (row["check"], row["status"], row["details"])
        for row in CHECKS
    ]
    mesh_table = [
        (
            row["case"],
            row["geometry"],
            f"{float(row['target_h']):.5g}",
            f"{float(row['h_mean_edge']):.6g}/{float(row['h_max_edge']):.6g}",
            f"{int(row['nodes'])}/{int(row['cells'])}",
            f"{float(row['mesh_volume']):.9g}/{float(row['exact_volume']):.9g}",
            f"{float(row['volume_relative_error']):.3%}",
            f"{row['Nt']}/{float(row['dt']):.6g}",
        )
        for row in mesh_rows
    ]
    experiment_table = [
        (
            row["case"],
            f"{float(row['base_J']):.8g}",
            f"{float(row['opt_J']):.8g}",
            f"{float(row['opt_dose']):.8g}",
            row["optimizer_success"],
            row["iterations"],
            f"{float(row['relative_projected_gradient']):.3e}",
            f"{float(row['runtime_seconds']):.2f}",
            row["baseline_integrated_resolution_status"],
            row["optimized_control_resolution_status"],
        )
        for row in experiment_rows
    ]
    dose_table = [
        (
            row["case"],
            f"{float(row['J']):.8g}",
            f"{float(row['dose']):.8g}",
            f"{float(row['dose_per_volume']):.8g}",
            row["optimizer_success"],
            f"{float(row['relative_projected_gradient']):.3e}",
        )
        for row in dose_rows
    ]
    refinement_table = []
    for row in refinement_rows:
        refinement_table.append(
            (
                row["geometry"],
                f"{float(row['target_h']):.5g}",
                f"{float(row['h_mean_edge']):.6g}/{float(row['h_max_edge']):.6g}",
                f"{float(row['base_J_per_volume']):.8g}",
                f"{float(row['base_active_volume_fraction']):.8g}",
                f"{float(row['base_uT_L2_rms']):.8g}",
                f"{float(row['constant_dose_per_volume']):.8g}",
                "; ".join(
                    f"{metric}: {row[f'convergence_status_{metric}']}"
                    for metric in observed_metrics
                ),
            )
        )
    dimension_table = [
        (
            row["dimension"],
            f"{float(row['J_base']):.8g}",
            f"{float(row['J_opt']):.8g}",
            f"{float(row['peak_base']):.8g}",
            f"{float(row['peak_opt']):.8g}",
            f"{float(row['dose']):.8g}",
            f"{float(row['dose_per_volume']):.8g}",
            f"{float(row['active_start']):.5g}",
            row["resolution_status"],
        )
        for row in dimension_rows
    ]

    report_path = OUT / "verification_report.md"
    with report_path.open("w", encoding="utf-8") as stream:
        stream.write("# Fine-Mesh 3D Lumped-Mass FEM Verification and Experiments\n\n")
        stream.write(
            f"- DOLFINx: `{dolfinx.__version__}`\n"
            f"- Gmsh: `{gmsh.__version__}`\n"
            f"- Experiment mesh target: `h={EXPERIMENT_MESH_SIZE}`, "
            f"`Nt={EXPERIMENT_NT}` (`dt={model.P.T / EXPERIMENT_NT:g}`)\n"
            f"- Verification checks: **{len(CHECKS) - failures} PASS, {failures} FAIL**\n"
            "- Solver, discrete adjoint, and optimizer implementation were not changed.\n"
            "- Previous coarse-run files remain under `../` and were not overwritten.\n\n"
        )
        stream.write(
            "## Mesh statistics\n\n"
            "Each experiment and refinement level records its actual mean/max edge, "
            "node/cell counts, mesh/exact volume, `Nt`, and `dt`. Parameter cases "
            "share one generated fine mesh. Volume pairs are measured mesh volume / "
            "exact geometry volume.\n\n"
        )
        stream.write(
            markdown_table(
                [
                    "Case",
                    "Geometry",
                    "Target h",
                    "Mean/max edge",
                    "Nodes/cells",
                    "Mesh/exact volume",
                    "Volume error",
                    "Nt/dt",
                ],
                mesh_table,
            )
            + "\n\n"
        )
        stream.write(
            "## Refinement and resolution assessment\n\n"
            "The four target sizes use a nominal sqrt(2) ratio. Observed orders are "
            "reported only when metric values are monotone and absolute level changes "
            "strictly shrink across all four levels. Otherwise the CSV/report says "
            "**under-resolved: not converged yet**. `base_uT_L2_rms` is "
            "||u(T)||_L2/sqrt(volume); dose is for the optimized best constant "
            "amplitude, not a spatially varying control. A `resolved` label is an "
            "empirical refinement criterion, not proof of asymptotic convergence.\n\n"
        )
        stream.write(
            markdown_table(
                [
                    "Geometry",
                    "Target h",
                    "Mean/max edge",
                    "Baseline J/volume",
                    "Volume fraction u>0.5",
                    "||u(T)||/sqrt(volume)",
                    "Best-constant dose/volume",
                    "Metric convergence status",
                ],
                refinement_table,
            )
            + "\n\n"
        )
        stream.write(
            "## Fine-mesh parameter experiments\n\n"
            "Numbers are accompanied by separate baseline-integrated and "
            "optimized-control resolution assessments. Peak and optimized-control "
            "quantities were not part of the baseline refinement sequence, so they "
            "are not claimed resolved. All SciPy success flags, iteration counts, "
            "relative projected-gradient norms, and runtimes are recorded per run.\n\n"
        )
        stream.write(
            f"- Parameter-optimization runs with `success=False`: "
            f"**{false_parameter}/{len(experiment_rows)}**.\n"
            f"- Dose-penalty L-BFGS-B runs with `success=False`: "
            f"**{false_dose}/{len(dose_trials)}**. Per-multiplier PG norms and "
            "success flags are in `dose_penalized_threshold_curve.csv`.\n\n"
        )
        stream.write(
            markdown_table(
                [
                    "Case",
                    "Baseline J",
                    "Optimal J",
                    "Dose",
                    "SciPy success",
                    "Iterations",
                    "Relative PG norm",
                    "Runtime (s)",
                    "Baseline integrated status",
                    "Optimal-control status",
                ],
                experiment_table,
            )
            + "\n\n"
        )
        stream.write(
            "### Dose-penalized experiment\n\n"
            "This is a Lagrangian penalty sweep, not a hard dose constraint. "
            "The terminal-activity threshold and success/PG details are in "
            "`dose_penalized_threshold.csv` and "
            "`dose_penalized_threshold_curve.csv`.\n\n"
        )
        stream.write(
            markdown_table(
                [
                    "Case",
                    "J",
                    "Dose",
                    "Dose/volume",
                    "SciPy success",
                    "Relative PG norm",
                ],
                dose_table,
            )
            + "\n\n"
        )
        stream.write(
            "## 1D / 2D / 3D comparison\n\n"
            "Active start is the first time mass-weighted spatial RMS(W)>0.1 for "
            "four consecutive time steps. The table includes integrated dose and "
            "dose/volume; the separate time-series figure compares max W and "
            "mass-weighted RMS W.\n\n"
        )
        stream.write(
            markdown_table(
                [
                    "Dimension",
                    "J baseline",
                    "J optimal",
                    "Peak baseline",
                    "Peak optimal",
                    "Dose",
                    "Dose/volume",
                    "Active start",
                    "Resolution status",
                ],
                dimension_table,
            )
            + "\n\n"
        )
        stream.write(
            "## Verification checks\n\n"
            "These checks validate operators, consistency, gradients, and "
            "optimization behavior; their numerical tolerances are not substitutes "
            "for physical mesh-refinement evidence. All failures are retained.\n\n"
        )
        stream.write(
            markdown_table(["Check", "Status", "Measured result"], checks_table)
            + "\n\n"
        )
        stream.write(
            "## Figures and data\n\n"
            "- `mesh_stats.csv`\n"
            "- `refinement_integrated_metrics.csv` and `refinement_integrated_metrics.png`\n"
            "- `parameter_experiments.csv` and `parameter_experiments.png`\n"
            "- `dimension_comparison.csv`, `dimension_comparison.png`, "
            "and `control_time_comparison_dimension.png`\n"
            "- `dose_penalized_results.csv`, `dose_penalized_threshold.png`, "
            "and the threshold CSVs\n"
            "- `irregular_bean_h030_nt400/3d_central_slices.png` "
            "(slice plane offset slightly from z=0.5), "
            "`3d_surface_fields.png`, and `3d_dynamics_and_cost.png`\n"
        )


def write_completed_results_report():
    refinement_rows = read_csv_rows(OUT / "refinement_integrated_metrics.csv")
    fatigue_dir = LEGACY_OUT / "fatigue_h030_nt400"
    fatigue_rows = read_csv_rows(fatigue_dir / "fatigue_comparison.csv")
    fatigue_mesh_rows = read_csv_rows(fatigue_dir / "mesh_stats.csv")
    lowdim_rows = read_csv_rows(fatigue_dir / "multistart_lowdims.csv")
    inv_starts = read_csv_rows(fatigue_dir / "multistart_3d.csv")
    none_starts = read_csv_rows(fatigue_dir / "multistart_3d_none.csv")
    if not refinement_rows or not fatigue_rows or not fatigue_mesh_rows:
        raise FileNotFoundError(
            "Completed refinement or fine fatigue outputs are missing; "
            "cannot write a factual partial report."
        )

    mesh_rows = []
    for row in refinement_rows:
        mesh_rows.append(
            {
                "case": f"refinement_{row['geometry']}_target_{float(row['target_h']):.6g}",
                "geometry": row["geometry"],
                "target_h": float(row["target_h"]),
                "h_mean_edge": float(row["h_mean_edge"]),
                "h_max_edge": float(row["h_max_edge"]),
                "nodes": int(row["dofs"]),
                "cells": int(row["tetrahedra"]),
                "mesh_volume": float(row["mesh_volume"]),
                "exact_volume": float(row["exact_volume"]),
                "volume_relative_error": float(row["volume_relative_error"]),
                "Nt": 200,
                "dt": model.P.T / 200,
            }
        )
    for row in fatigue_mesh_rows:
        mesh_rows.append(
            {
                "case": row["case"],
                "geometry": row["geometry"],
                "target_h": EXPERIMENT_MESH_SIZE,
                "h_mean_edge": float(row["h_mean_edge"]),
                "h_max_edge": float(row["h_max_edge"]),
                "nodes": int(row["nodes"]),
                "cells": int(row["cells"]),
                "mesh_volume": float(row["mesh_volume"]),
                "exact_volume": float(row["exact_volume"]),
                "volume_relative_error": float(row["volume_relative_error"]),
                "Nt": int(row["Nt"]),
                "dt": float(row["dt"]),
            }
        )
    write_mesh_stats(OUT / "mesh_stats.csv", mesh_rows)

    refinement_table = []
    observed_orders = []
    for row in refinement_rows:
        metric_cells = []
        for key in (
            "base_J_per_volume",
            "base_active_volume_fraction",
            "base_uT_L2_rms",
            "constant_dose_per_volume",
        ):
            status = row[f"convergence_status_{key}"]
            order = row[f"observed_order_{key}"]
            metric_cells.append(f"{key}: {status}")
            if order:
                observed_orders.append(
                    (row["geometry"], key, row["target_h"], f"{float(order):.4g}")
                )
        refinement_table.append(
            (
                row["geometry"],
                f"{float(row['target_h']):.6g}",
                f"{float(row['h_mean_edge']):.6g}/{float(row['h_max_edge']):.6g}",
                f"{float(row['base_J_per_volume']):.8g}",
                f"{float(row['base_active_volume_fraction']):.8g}",
                f"{float(row['base_uT_L2_rms']):.8g}",
                f"{float(row['constant_dose_per_volume']):.8g}",
                "; ".join(metric_cells),
            )
        )
    fatigue_table = [
        (
            row["g_form"],
            f"{float(row['h_mean_edge']):.6g}/{float(row['h_max_edge']):.6g}",
            f"{float(row['baseline_J']):.8g}",
            f"{float(row['baseline_peak_u']):.8g}",
            f"{float(row['optimal_J']):.8g}",
            f"{float(row['optimal_dose']):.8g}",
            f"{float(row['equivalent_radius']):.8g}",
            row["optimizer_success"],
            row["iterations"],
            f"{float(row['relative_projected_gradient']):.3e}",
            f"{float(row['runtime_seconds']):.2f}",
        )
        for row in fatigue_rows
    ]
    report_path = OUT / "verification_report.md"
    with report_path.open("w", encoding="utf-8") as stream:
        stream.write("# Partial Fine-Mesh 3D Results Report\n\n")
        stream.write(
            "- Status: **partial; the user stopped the long parameter sweep**.\n"
            f"- DOLFINx `{dolfinx.__version__}`; Gmsh `{gmsh.__version__}`.\n"
            "- The refinement study and previously completed fine-mesh fatigue "
            "runs are reported below. No interrupted/unwritten optimization "
            "results are included.\n"
            "- The solver, adjoint, and optimizer implementation were not changed.\n\n"
        )
        stream.write(
            "## Mesh statistics\n\n"
            "Each row lists actual mean/max edge, nodes/cells, mesh/exact volume, "
            "`Nt`, and `dt`. The two fatigue-law results use the same mesh.\n\n"
        )
        stream.write(
            markdown_table(
                [
                    "Case",
                    "Geometry",
                    "Target h",
                    "Mean/max edge",
                    "Nodes/cells",
                    "Mesh/exact volume",
                    "Volume error",
                    "Nt/dt",
                ],
                [
                    (
                        row["case"],
                        row["geometry"],
                        f"{float(row['target_h']):.6g}",
                        f"{float(row['h_mean_edge']):.6g}/{float(row['h_max_edge']):.6g}",
                        f"{row['nodes']}/{row['cells']}",
                        f"{float(row['mesh_volume']):.9g}/{float(row['exact_volume']):.9g}",
                        f"{float(row['volume_relative_error']):.3%}",
                        f"{row['Nt']}/{float(row['dt']):.6g}",
                    )
                    for row in mesh_rows
                ],
            )
            + "\n\n"
        )
        stream.write(
            "## Refinement results\n\n"
            "Resolution status is assigned from four levels: `resolved` only when "
            "metric values are monotone, successive absolute changes shrink, and "
            "observed orders can be calculated. Other sequences are reported "
            "**under-resolved: not converged yet**. Dose/volume is from the best "
            "constant-amplitude control, not a spatially varying control. The "
            "resolution label is an empirical indicator, not proof of asymptotic "
            "convergence.\n\n"
        )
        stream.write(
            markdown_table(
                [
                    "Geometry",
                    "Target h",
                    "Mean/max edge",
                    "Baseline J/volume",
                    "Volume fraction u>0.5",
                    "||u(T)||/sqrt(volume)",
                    "Best-constant dose/volume",
                    "Status by metric",
                ],
                refinement_table,
            )
            + "\n\n"
        )
        stream.write("Observed orders reported only for eligible monotone sequences:\n\n")
        stream.write(
            markdown_table(
                ["Geometry", "Metric", "Target h at middle level", "Observed order"],
                observed_orders,
            )
            + "\n\n"
        )
        stream.write(
            "## Previously completed fine-mesh fatigue runs\n\n"
            "Target h=0.03; `Nt=400`, `dt=0.025`. These saved runs precede the "
            "interrupted sweep. Actual maximum edge is greater than 0.05, and the "
            "refinement results do not establish convergence for the bean's "
            "baseline integrated metrics; the results below are therefore "
            "**under-resolved**. The baseline peak is not used as a convergence "
            "metric.\n\n"
        )
        stream.write(
            markdown_table(
                [
                    "g",
                    "Mean/max edge",
                    "Baseline J",
                    "Baseline peak",
                    "Optimal J",
                    "Dose",
                    "Footprint equivalent radius",
                    "Success",
                    "Iterations",
                    "Relative PG norm",
                    "Runtime (s)",
                ],
                fatigue_table,
            )
            + "\n\n"
        )
        stream.write(
            "- Shared mesh: 5,716 nodes, 27,885 cells, mesh volume "
            "0.155098117 vs exact 0.155260891 (0.105% error).\n"
            "- Baseline J=1.06259803 and peak=3.15409 for both fatigue laws; "
            "the peak is below the prior 3.4–3.5 sanity range.\n"
            "- Footprint radius is computed from the 5%-of-maximum integrated "
            "control-dose footprint. It is not near the anticipated 0.12; "
            "no explanation is inferred.\n"
            "- The separate saved multi-start files show 3D `inv` active start "
            "t=0.60 and `none` t=0.00 using sustained spatial RMS>0.1 for four "
            "steps. Existing 1D and archived 2D results are t=1.35 and t=1.30.\n\n"
        )
        stream.write(
            "## Not completed in this partial run\n\n"
            "- The w2, eps, dose-penalized and fine-mesh nominal dimension-comparison "
            "outputs were not completed/saved. Therefore this folder has no updated "
            "`dimension_comparison.csv`; the older root-level table is historical "
            "and remains unchanged.\n"
            "- The current full verification summary was not written because the "
            "sweep was interrupted. Existing prior verification records are not "
            "presented as results of this partial run.\n\n"
        )
        stream.write(
            "## Saved artifacts\n\n"
            "- `mesh_stats.csv`\n"
            "- `refinement_integrated_metrics.csv` and "
            "`refinement_integrated_metrics.png`\n"
            "- `footprint_diagnostics_report.md` and the saved-control footprint, "
            "saturation, pain-volume, radial-profile, and dose-comparison CSVs/plots\n"
            "- Previously completed fatigue tables and control plots: "
            "`../fatigue_h030_nt400/`\n"
        )


def run_saved_control_diagnostics():
    import matplotlib.tri as mtri

    fatigue_dir = LEGACY_OUT / "fatigue_h030_nt400"
    saved = np.load(fatigue_dir / "fatigue_results.npz")
    coordinates = saved["coordinates"]
    tetrahedra = saved["tetrahedra"]
    saved_times = saved["time"]
    control_times = saved_times[:-1]
    control_dt = float(saved_times[1] - saved_times[0])
    _, mass = independent_tetra_operators(coordinates, tetrahedra)
    volume = float(mass.sum())
    saved_volume = float(saved["mesh_volume"])
    if not np.isclose(volume, saved_volume, rtol=1e-10, atol=1e-12):
        raise RuntimeError(
            f"Independent lumped volume {volume:.12g} does not match "
            f"saved mesh volume {saved_volume:.12g}."
        )

    multi_start_specs = (
        ("inv", "multistart_3d_controls.npz", "multistart_3d.csv"),
        ("none", "multistart_3d_none_controls.npz", "multistart_3d_none.csv"),
    )
    starts = {}
    optimizer_rows = []
    for form, controls_file, results_file in multi_start_specs:
        controls_data = np.load(fatigue_dir / controls_file)
        results_by_start = {
            row["start"]: row
            for row in read_csv_rows(fatigue_dir / results_file)
        }
        control_names = {
            "zero": "W_zero",
            "constant_0.25": "W_constant_0.25",
            "1d_like_zero_before_1.3_Wmax_after": (
                "W_1d_like_zero_before_1.3_Wmax_after"
            ),
        }
        for start_name, array_name in control_names.items():
            if array_name not in controls_data.files:
                raise KeyError(
                    f"{controls_file} is missing the control array {array_name}."
                )
            control = np.asarray(controls_data[array_name], dtype=float)
            starts[(form, start_name)] = control
            result = results_by_start[start_name]
            optimizer_rows.append(
                {
                    "g_form": form,
                    "start": start_name,
                    "J": float(result["J"]),
                    "success": result["success"],
                    "iterations": int(result["iterations"]),
                    "relative_projected_gradient": float(
                        result["projected_gradient_relative"]
                    ),
                    "runtime_seconds": float(result["runtime_seconds"]),
                    "control": control,
                }
            )

    threshold_rows = []
    saturation_rows = []
    saturation_summary = []
    for optimizer_row in optimizer_rows:
        form = optimizer_row["g_form"]
        start_name = optimizer_row["start"]
        control = optimizer_row.pop("control")
        integrated_control = control_dt * np.sum(control, axis=0)
        maximum_integrated = float(integrated_control.max())
        for threshold in (0.05, 0.25, 0.50, 0.75):
            mask = integrated_control > threshold * maximum_integrated
            footprint_volume = float(mass[mask].sum())
            threshold_rows.append(
                {
                    "g_form": form,
                    "start": start_name,
                    "threshold_fraction_of_max_integrated_W": threshold,
                    "max_integrated_W": maximum_integrated,
                    "nodes_in_footprint": int(mask.sum()),
                    "node_fraction": float(mask.mean()),
                    "footprint_volume": footprint_volume,
                    "footprint_volume_fraction": footprint_volume / volume,
                    "equivalent_radius": (
                        3.0 * footprint_volume / (4.0 * np.pi)
                    ) ** (1.0 / 3.0),
                }
            )
        at_bound = control >= model.P.Wmax - 1e-8
        saturation_times = np.flatnonzero(np.any(at_bound, axis=1))
        fractions = at_bound.mean(axis=1)
        time_values = control_times
        for index, time_value in enumerate(time_values):
            saturation_rows.append(
                {
                    "g_form": form,
                    "start": start_name,
                    "time": float(time_value),
                    "nodes_at_Wmax": int(at_bound[index].sum()),
                    "node_fraction_at_Wmax": float(fractions[index]),
                }
            )
        maximum_fraction = float(fractions.max())
        maximum_indices = np.flatnonzero(
            np.isclose(fractions, maximum_fraction, atol=1e-14, rtol=0.0)
        )
        saturation_summary.append(
            {
                "g_form": form,
                "start": start_name,
                "timesteps_with_any_node_at_Wmax": int(len(saturation_times)),
                "first_saturation_time": (
                    float(time_values[saturation_times[0]])
                    if len(saturation_times)
                    else float("nan")
                ),
                "last_saturation_time": (
                    float(time_values[saturation_times[-1]])
                    if len(saturation_times)
                    else float("nan")
                ),
                "maximum_node_fraction_at_Wmax": maximum_fraction,
                "times_of_maximum_fraction": ";".join(
                    f"{time_values[index]:.6g}" for index in maximum_indices
                ),
            }
        )
        optimizer_row["footprint_volume_fraction_5pct"] = threshold_rows[-4][
            "footprint_volume_fraction"
        ]
        optimizer_row["equivalent_radius_5pct"] = threshold_rows[-4][
            "equivalent_radius"
        ]
        optimizer_row["footprint_volume_fraction_25pct"] = threshold_rows[-3][
            "footprint_volume_fraction"
        ]
        optimizer_row["footprint_volume_fraction_50pct"] = threshold_rows[-2][
            "footprint_volume_fraction"
        ]
        optimizer_row["footprint_volume_fraction_75pct"] = threshold_rows[-1][
            "footprint_volume_fraction"
        ]

    for optimizer_row in optimizer_rows:
        optimizer_row.pop("control", None)
    write_rows = (
        ("control_footprint_thresholds.csv", threshold_rows),
        ("control_saturation_by_time.csv", saturation_rows),
        ("control_saturation_summary.csv", saturation_summary),
        ("multi_start_footprints.csv", optimizer_rows),
    )
    for filename, rows in write_rows:
        with (OUT / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    baseline = saved["baseline_u"]
    baseline_active_volumes = (baseline > model.P.pain_threshold) @ mass
    max_active_index = int(np.argmax(baseline_active_volumes))
    baseline_row = {
        "threshold": model.P.pain_threshold,
        "time_of_max_active_volume": float(saved_times[max_active_index]),
        "maximum_active_volume": float(baseline_active_volumes[max_active_index]),
        "mesh_volume": volume,
        "maximum_active_volume_fraction": float(
            baseline_active_volumes[max_active_index] / volume
        ),
        "maximum_active_nodes": int(
            np.count_nonzero(baseline[max_active_index] > model.P.pain_threshold)
        ),
        "node_fraction_at_maximum": float(
            np.mean(baseline[max_active_index] > model.P.pain_threshold)
        ),
    }
    with (OUT / "baseline_pain_volume.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=baseline_row.keys())
        writer.writeheader()
        writer.writerow(baseline_row)

    slice_times = (1.35, 1.5, 2.5, 3.5)
    figure_grid = model.make_pyvista_grid(coordinates, tetrahedra)
    slice_z = model.P.stimulus_center[2] + 1e-5 * max(
        float(np.ptp(coordinates[:, 2])), 1.0
    )
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    image = None
    for row_index, form in enumerate(("inv", "none")):
        control = saved[f"control_{form}"]
        for column_index, requested_time in enumerate(slice_times):
            time_index = int(np.argmin(np.abs(saved_times - requested_time)))
            figure_grid.point_data["W"] = control[time_index]
            section = figure_grid.slice(
                normal="z",
                origin=(
                    model.P.stimulus_center[0],
                    model.P.stimulus_center[1],
                    slice_z,
                ),
            ).triangulate()
            if section.n_points == 0:
                raise RuntimeError(
                    f"No slice intersection at z={slice_z:.8g} for g={form}."
                )
            triangles = section.faces.reshape(-1, 4)[:, 1:]
            triangulation = mtri.Triangulation(
                section.points[:, 0], section.points[:, 1], triangles
            )
            ax = axes[row_index, column_index]
            image = ax.tripcolor(
                triangulation,
                np.asarray(section.point_data["W"]),
                shading="gouraud",
                cmap="viridis",
                vmin=0.0,
                vmax=model.P.Wmax,
            )
            ax.set_title(
                f"g={form}, t={saved_times[time_index]:.2f}"
            )
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_aspect("equal", adjustable="box")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="W (shared scale 0–Wmax)")
    fig.suptitle(
        f"W slices through stimulus centre (z={slice_z:.6f}; shared scale)"
    )
    fig.savefig(OUT / "control_slices_through_stimulus.png", dpi=170)
    plt.close(fig)

    center = np.asarray(model.P.stimulus_center)
    radius = np.linalg.norm(coordinates - center[None, :], axis=1)
    bin_width = 0.025
    bins = np.arange(0.0, float(radius.max()) + bin_width, bin_width)
    radial_rows = []
    radial_figure, radial_ax = plt.subplots(figsize=(7, 5))
    for form, key in (("inv", "control_inv"), ("none", "control_none")):
        control = saved[key]
        integrated_control = control_dt * control.sum(axis=0)
        bin_index = np.digitize(radius, bins) - 1
        centers = 0.5 * (bins[:-1] + bins[1:])
        averages = np.full(len(centers), np.nan)
        for index in range(len(centers)):
            mask = bin_index == index
            if np.any(mask):
                averages[index] = float(
                    np.dot(mass[mask], integrated_control[mask]) / mass[mask].sum()
                )
                radial_rows.append(
                    {
                        "g_form": form,
                        "radius_from_stimulus": float(centers[index]),
                        "mass_weighted_mean_integrated_W": averages[index],
                        "nodes_in_bin": int(mask.sum()),
                        "bin_volume": float(mass[mask].sum()),
                    }
                )
        radial_ax.plot(centers, averages, marker="o", markersize=3, label=f"g={form}")
    radial_ax.set_xlabel("Radius from stimulus centre")
    radial_ax.set_ylabel("Mass-weighted mean integrated W")
    radial_ax.set_title("Radial profile of time-integrated control")
    radial_ax.grid(alpha=0.25)
    radial_ax.legend()
    radial_figure.tight_layout()
    radial_figure.savefig(OUT / "integrated_W_radial_profile.png", dpi=170)
    plt.close(radial_figure)
    with (OUT / "integrated_W_radial_profile.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=radial_rows[0].keys())
        writer.writeheader()
        writer.writerows(radial_rows)

    old_dimensions = {
        row["dimension"]: row
        for row in read_csv_rows(LEGACY_OUT / "dimension_comparison.csv")
    }
    dose_rows = []
    for label in ("1D notebook reference/recomputed", "2D archived FEM run"):
        row = old_dimensions[label]
        dose = float(row["effort"])
        measure = float(row["mesh_volume"])
        dose_rows.append(
            {
                "dimension": label,
                "g_form": "n/a",
                "dose": dose,
                "domain_measure": measure,
                "dose_per_volume": dose / measure,
                "source": "saved dimension_comparison.csv",
            }
        )
    fatigue_metrics = {
        row["g_form"]: row
        for row in read_csv_rows(fatigue_dir / "fatigue_comparison.csv")
    }
    for form, row in fatigue_metrics.items():
        dose = float(row["optimal_dose"])
        measure = float(row["mesh_volume"])
        dose_rows.append(
            {
                "dimension": "3D fine irregular bean",
                "g_form": form,
                "dose": dose,
                "domain_measure": measure,
                "dose_per_volume": dose / measure,
                "source": "saved fine fatigue run",
            }
        )
    with (OUT / "dimension_dose_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=dose_rows[0].keys())
        writer.writeheader()
        writer.writerows(dose_rows)

    threshold_table = [
        (
            row["g_form"],
            row["start"],
            f"{float(row['threshold_fraction_of_max_integrated_W']):.0%}",
            f"{float(row['footprint_volume_fraction']):.6f}",
            f"{float(row['node_fraction']):.6f}",
            f"{float(row['equivalent_radius']):.6f}",
        )
        for row in threshold_rows
    ]
    optimizer_table = [
        (
            row["g_form"],
            row["start"],
            f"{float(row['J']):.12g}",
            row["relative_projected_gradient"],
            row["success"],
            row["iterations"],
            f"{float(row['footprint_volume_fraction_5pct']):.6f}",
            f"{float(row['footprint_volume_fraction_25pct']):.6f}",
            f"{float(row['footprint_volume_fraction_50pct']):.6f}",
            f"{float(row['footprint_volume_fraction_75pct']):.6f}",
        )
        for row in optimizer_rows
    ]
    saturation_table = [
        (
            row["g_form"],
            row["start"],
            row["timesteps_with_any_node_at_Wmax"],
            row["first_saturation_time"],
            row["last_saturation_time"],
            row["maximum_node_fraction_at_Wmax"],
            row["times_of_maximum_fraction"],
        )
        for row in saturation_summary
    ]
    dose_table = [
        (
            row["dimension"],
            row["g_form"],
            f"{float(row['dose']):.10g}",
            f"{float(row['domain_measure']):.10g}",
            f"{float(row['dose_per_volume']):.10g}",
        )
        for row in dose_rows
    ]
    with (OUT / "footprint_diagnostics_report.md").open("w", encoding="utf-8") as stream:
        stream.write("# Saved Fine-Mesh Control Diagnostics\n\n")
        stream.write(
            "Computed from previously saved state/control arrays. No forward solve "
            "or optimization was run for this report. All footprint volume "
            "fractions use independently assembled P1 lumped nodal masses.\n\n"
        )
        stream.write(
            f"- Mesh-volume check: independent mass sum={volume:.12g}; "
            f"saved mesh volume={saved_volume:.12g}; "
            f"difference={abs(volume-saved_volume):.3e}.\n"
            f"- Baseline `u>0.5` maximum: volume="
            f"{baseline_row['maximum_active_volume']:.10g}, fraction="
            f"{baseline_row['maximum_active_volume_fraction']:.8f}, "
            f"time={baseline_row['time_of_max_active_volume']:.5g}.\n\n"
        )
        stream.write(
            "## Integrated-control footprint thresholds\n\n"
            "Footprints use `dt * sum_n W(x,t)` and strict `>` thresholding "
            "against the spatial maximum. The CSV includes node and volume "
            "fractions for 5%, 25%, 50%, and 75% thresholds.\n\n"
        )
        stream.write(
            markdown_table(
                [
                    "g",
                    "Start",
                    "Threshold",
                    "Volume fraction",
                    "Node fraction",
                    "Equivalent radius",
                ],
                threshold_table,
            )
            + "\n\n"
        )
        stream.write(
            "## Multi-start results\n\n"
            "Each footprint fraction in this table uses the stated fraction of "
            "maximum integrated W. The 5% column matches the existing footprint "
            "definition used by the earlier comparison.\n\n"
        )
        stream.write(
            markdown_table(
                [
                    "g",
                    "W0",
                    "J",
                    "Relative PG norm",
                    "Success",
                    "Iterations",
                    "5% volume fraction",
                    "25%",
                    "50%",
                    "75%",
                ],
                optimizer_table,
            )
            + "\n\n"
        )
        stream.write(
            "## Node saturation at Wmax\n\n"
            "The attached per-time CSV gives the exact node fraction at the bound "
            "for every stored control time in each multi-start. Summary:\n\n"
        )
        stream.write(
            markdown_table(
                [
                    "g",
                    "W0",
                    "Timesteps with saturation",
                    "First time",
                    "Last time",
                    "Maximum node fraction",
                    "Times at maximum",
                ],
                saturation_table,
            )
            + "\n\n"
        )
        stream.write(
            "## Dose comparison\n\n"
            + markdown_table(
                ["Dimension", "g", "Dose", "Domain measure", "Dose/volume"],
                dose_table,
            )
            + "\n\n"
        )
        stream.write(
            "## Figures and detailed data\n\n"
            "- `control_slices_through_stimulus.png` (four times; shared 0–Wmax scale)\n"
            "- `integrated_W_radial_profile.png` (mass-weighted radial average)\n"
            "- `control_footprint_thresholds.csv`\n"
            "- `control_saturation_by_time.csv` (all time points and starts)\n"
            "- `control_saturation_summary.csv`\n"
            "- `multi_start_footprints.csv`\n"
            "- `baseline_pain_volume.csv`\n"
            "- `integrated_W_radial_profile.csv`\n"
            "- `dimension_dose_comparison.csv`\n"
        )
    print(
        f"DIAGNOSTICS PASS: mass sum={volume:.12g}; "
        f"baseline active fraction={baseline_row['maximum_active_volume_fraction']:.8f}; "
        f"multi-start rows={len(optimizer_rows)}; "
        f"saturation time rows={len(saturation_rows)}; "
        f"threshold footprint rows={len(threshold_rows)}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Verification and experiments for the 3D lumped-mass FEM model."
    )
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--fatigue-only", action="store_true")
    parser.add_argument("--skip-optimization", action="store_true")
    parser.add_argument("--skip-refinement", action="store_true")
    parser.add_argument("--skip-experiments", action="store_true")
    parser.add_argument("--report-completed-only", action="store_true")
    parser.add_argument("--footprint-diagnostics", action="store_true")
    args = parser.parse_args()

    print(f"DOLFINx {dolfinx.__version__}; Gmsh {gmsh.__version__}")
    print(f"Output directory: {OUT}")
    if args.report_completed_only:
        write_completed_results_report()
        return
    if args.footprint_diagnostics:
        run_saved_control_diagnostics()
        return
    if args.preflight_only:
        write_preflight_diagnostics()
        return
    if args.fatigue_only:
        run_fatigue_experiment_only()
        return
    run_check("operators and cube Neumann spectrum", test_operators_and_cube_eigenvalues)
    run_check("uniform limit", test_uniform_limit)
    run_check("manufactured convergence", test_manufactured_solution)
    run_check("1D reduction", test_reduction_to_1d)
    run_check("gradient tests", test_gradients)
    if not args.skip_optimization:
        run_check("spatial optimization", test_optimizers_and_constant_controls)
    if not args.skip_refinement:
        run_check("integrated refinement", convergence_studies)
    if not args.skip_experiments:
        run_check("parameter experiments and cross-dimension table", run_parameter_experiments)

    if MESH_STATS:
        write_mesh_stats(OUT / "mesh_stats.csv", MESH_STATS)
    summary_path = OUT / "verification_summary.csv"
    with summary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["check", "status", "details"])
        writer.writeheader()
        writer.writerows(CHECKS)
    failures = sum(row["status"] == "FAIL" for row in CHECKS)
    print(
        f"SUMMARY: {len(CHECKS)-failures} PASS, {failures} FAIL; "
        f"saved {summary_path}"
    )
    write_final_report(failures)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
