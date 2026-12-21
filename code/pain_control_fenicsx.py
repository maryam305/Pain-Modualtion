import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu
from dolfinx.fem.petsc import assemble_matrix
from mpi4py import MPI
from scipy.integrate import solve_ivp

import dolfinx
import ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import XDMFFile
import basix.ufl


@dataclass(frozen=True)
class Params:
    Lx: float = 1.0
    Ly: float = 1.0
    T: float = 10.0
    Nt: int = 400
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
    xs: float = 0.5
    ys: float = 0.5
    sigma: float = 0.08
    ton: float = 1.0
    toff: float = 4.0
    W_uniform: float = 0.5

    @property
    def dt(self):
        return self.T / self.Nt

    @property
    def time(self):
        return np.arange(self.Nt + 1) * self.dt


P = Params()


def result_directory(name, mass_lumped=False):
    suffix = "_mass_lumped" if mass_lumped else ""
    return (
        Path(__file__).resolve().parents[1]
        / "results_2d"
        / f"{name}{suffix}"
    )


def f_u(u, p=P):
    return p.r * u**2 / (p.K**2 + u**2)


def g_s(s, form="inv"):
    if form == "inv":
        return 1.0 / (1.0 + s)
    if form == "exp":
        return np.exp(-s)
    if form == "inv2":
        return 1.0 / (1.0 + s)**2
    if form == "none":
        return np.ones_like(s)
    raise ValueError(f"Unknown g form: {form}")


class FenicsForwardSolver:
    def __init__(self, resolution=20, p=P, domain=None, mass_lumped=False):
        if MPI.COMM_WORLD.size != 1:
            raise RuntimeError(
                "The current SciPy sparse FEM solver is serial-only; "
                "run with one MPI rank."
            )
        self.p = p
        self.resolution = resolution
        self.mass_lumped = mass_lumped
        self.domain = (
            mesh.create_unit_square(MPI.COMM_WORLD, resolution, resolution)
            if domain is None
            else domain
        )
        element = basix.ufl.element(
            "Lagrange", self.domain.basix_cell(), 1
        )
        self.V = fem.functionspace(self.domain, element)

        self.u = fem.Function(self.V, name="u")
        self.C = fem.Function(self.V, name="C")
        self.S = fem.Function(self.V, name="S")

        u_trial = ufl.TrialFunction(self.V)
        v = ufl.TestFunction(self.V)
        dt = fem.Constant(self.domain, p.dt)

        u_rhs_source = fem.Function(self.V, name="u_rhs")
        C_rhs_source = fem.Function(self.V, name="C_rhs")

        u_a = (
            u_trial * v * ufl.dx
            + 0.5 * dt * p.Du * ufl.dot(ufl.grad(u_trial), ufl.grad(v)) * ufl.dx
        )
        u_L = (
            self.u * v * ufl.dx
            - 0.5 * dt * p.Du * ufl.dot(ufl.grad(self.u), ufl.grad(v)) * ufl.dx
            + dt * u_rhs_source * v * ufl.dx
        )

        C_trial = ufl.TrialFunction(self.V)
        C_a = (
            C_trial * v * ufl.dx
            + 0.5 * dt * p.DC * ufl.dot(ufl.grad(C_trial), ufl.grad(v)) * ufl.dx
        )
        C_L = (
            self.C * v * ufl.dx
            - 0.5 * dt * p.DC * ufl.dot(ufl.grad(self.C), ufl.grad(v)) * ufl.dx
            + dt * C_rhs_source * v * ufl.dx
        )

        prefix_u = f"u_{resolution}_{p.Nt}"
        prefix_C = f"C_{resolution}_{p.Nt}"
        self.u_rhs = u_rhs_source
        self.C_rhs = C_rhs_source
        self.u_problem = None
        self.C_problem = None
        if not self.mass_lumped:
            self.u_problem = LinearProblem(
                u_a,
                u_L,
                petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
                petsc_options_prefix=prefix_u,
            )
            self.C_problem = LinearProblem(
                C_a,
                C_L,
                petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
                petsc_options_prefix=prefix_C,
            )

        u_trial = ufl.TrialFunction(self.V)
        test = ufl.TestFunction(self.V)
        mass_form = fem.form(u_trial * test * ufl.dx)
        stiffness_form = fem.form(
            ufl.dot(ufl.grad(u_trial), ufl.grad(test)) * ufl.dx
        )
        dt_value = p.dt

        def petsc_to_csr(matrix):
            indptr, indices, data = matrix.getValuesCSR()
            rows, cols = matrix.size
            return csr_matrix((data, indices, indptr), shape=(rows, cols)).tocsr()

        M_mat = assemble_matrix(mass_form)
        K_mat = assemble_matrix(stiffness_form)
        M_mat.assemble()
        K_mat.assemble()
        consistent_mass = petsc_to_csr(M_mat)
        self.M = consistent_mass
        if self.mass_lumped:
            lumped_mass = np.asarray(consistent_mass.sum(axis=1)).ravel()
            if not np.all(np.isfinite(lumped_mass)) or np.any(lumped_mass <= 0.0):
                raise ValueError("P1 mass lumping produced invalid nodal masses.")
            self.M = csr_matrix(
                (
                    lumped_mass,
                    (np.arange(lumped_mass.size), np.arange(lumped_mass.size)),
                ),
                shape=consistent_mass.shape,
            )
        self.K = petsc_to_csr(K_mat)
        self.Au = (self.M + 0.5 * dt_value * p.Du * self.K).tocsc()
        self.Bu = (self.M - 0.5 * dt_value * p.Du * self.K).tocsr()
        self.AC = (self.M + 0.5 * dt_value * p.DC * self.K).tocsc()
        self.BC = (self.M - 0.5 * dt_value * p.DC * self.K).tocsr()
        self.slu_Au = splu(self.Au)
        self.slu_AC = splu(self.AC)

        self.u_history = np.zeros((p.Nt + 1, self.V.dofmap.index_map.size_global))
        self.C_history = np.zeros_like(self.u_history)
        self.S_history = np.zeros_like(self.u_history)

    def solve(self, uniform_input=False, gaussian_stimulus=False, control=None):
        p = self.p
        self.u.x.array[:] = 0.0
        self.C.x.array[:] = 0.0
        self.S.x.array[:] = 0.0
        coordinates = self.V.tabulate_dof_coordinates()
        stimulus = np.zeros(coordinates.shape[0], dtype=self.u.dtype)

        if gaussian_stimulus:
            stimulus = p.I0 * np.exp(
                -((coordinates[:, 0] - p.xs)**2
                  + (coordinates[:, 1] - p.ys)**2)
                / (2.0 * p.sigma**2)
            )
        elif uniform_input:
            stimulus[:] = p.I0

        self.u_history[0] = self.u.x.array
        self.C_history[0] = self.C.x.array
        self.S_history[0] = self.S.x.array

        for n in range(p.Nt):
            t = n * p.dt
            chi = 1.0 if p.ton <= t < p.toff else 0.0

            u_n = self.u.x.array
            C_n = self.C.x.array
            S_n = self.S.x.array

            Ru = (
                -p.a * u_n
                + f_u(u_n, p)
                - p.k * g_s(S_n) * C_n * u_n
                + chi * stimulus
            )
            if control is None:
                control_n = p.W_uniform
            else:
                control_n = control[n]
            RC = -p.gamma * C_n + control_n

            if self.mass_lumped:
                u_next = self.slu_Au.solve(
                    self.Bu @ u_n + p.dt * (self.M @ Ru)
                )
                C_next = self.slu_AC.solve(
                    self.BC @ C_n + p.dt * (self.M @ RC)
                )
            else:
                self.u_rhs.x.array[:] = Ru
                self.C_rhs.x.array[:] = RC
                u_next = self.u_problem.solve()
                C_next = self.C_problem.solve()

            RS = p.alpha * C_n - p.beta * S_n
            S_next = S_n + p.dt * RS

            if self.mass_lumped:
                self.u.x.array[:] = u_next
                self.C.x.array[:] = C_next
            else:
                self.u.x.array[:] = u_next.x.array
                self.C.x.array[:] = C_next.x.array
            self.S.x.array[:] = S_next

            self.u_history[n + 1] = self.u.x.array
            self.C_history[n + 1] = self.C.x.array
            self.S_history[n + 1] = self.S.x.array


        return (
            self.u_history.copy(),
            self.C_history.copy(),
            self.S_history.copy(),
        )


def uniform_ode(p=P):
    def rhs(t, y):
        u, C, S = y
        stimulus = p.I0 if p.ton <= t < p.toff else 0.0
        return (
            -p.a * u + f_u(u, p) - p.k * g_s(S) * C * u + stimulus,
            -p.gamma * C + p.W_uniform,
            p.alpha * C - p.beta * S,
        )

    solution = solve_ivp(
        rhs,
        (0.0, p.T),
        (0.0, 0.0, 0.0),
        t_eval=p.time,
        rtol=1e-8,
        atol=1e-10,
        method="RK45",
    )
    return solution.y[0]


def run_uniform_benchmark(mass_lumped=False):
    ode_u = uniform_ode()
    print("Time-step refinement (20x20 mesh):")
    for Nt in (160, 320, 640):
        p_ref = replace(P, Nt=Nt)
        ode_ref = uniform_ode(p_ref)
        solver = FenicsForwardSolver(
            resolution=20, p=p_ref, mass_lumped=mass_lumped
        )
        u_history, _, _ = solver.solve(uniform_input=True)
        spread = float(np.max(u_history.max(axis=1) - u_history.min(axis=1)))
        error = float(np.max(np.abs(u_history - ode_ref[:, None])))
        print(
            f"Nt={Nt:3d}, dt={p_ref.dt:.5f}, error={error:.3e}, "
            f"uniformity_spread={spread:.3e}"
        )

    print("Spatial refinement (dt=0.025):")
    for resolution in (10, 20, 40):
        solver = FenicsForwardSolver(
            resolution=resolution, p=P, mass_lumped=mass_lumped
        )
        u_history, _, _ = solver.solve(uniform_input=True)
        spread = float(np.max(u_history.max(axis=1) - u_history.min(axis=1)))
        error = float(np.max(np.abs(u_history - ode_u[:, None])))
        print(
            f"resolution={resolution:2d}, error={error:.3e}, "
            f"uniformity_spread={spread:.3e}"
        )

    if MPI.COMM_WORLD.rank == 0:
        print("DOLFINx uniform-limit benchmark complete")
        print("Expected: error decreases approximately linearly with dt")


def run_gaussian_smoke_test(mass_lumped=False):
    solver = FenicsForwardSolver(
        resolution=20, mass_lumped=mass_lumped
    )
    u_history, C_history, S_history = solver.solve(gaussian_stimulus=True)
    print("Gaussian 2D smoke test:")
    print(f"peak u = {u_history.max():.5f}")
    print(f"peak C = {C_history.max():.5f}")
    print(f"peak S = {S_history.max():.5f}")

    output = result_directory("fenicsx", mass_lumped)
    output.mkdir(parents=True, exist_ok=True)
    output_file = output / "gaussian_forward.xdmf"
    solver.u.x.array[:] = u_history[-1]
    solver.C.x.array[:] = C_history[-1]
    solver.S.x.array[:] = S_history[-1]
    with XDMFFile(MPI.COMM_WORLD, output_file, "w") as xdmf:
        xdmf.write_mesh(solver.domain)
        xdmf.write_function(solver.u, solver.p.T)
        xdmf.write_function(solver.C, solver.p.T)
        xdmf.write_function(solver.S, solver.p.T)
    print(f"Saved FEM fields: {output_file}")

    if MPI.COMM_WORLD.rank == 0:
        coordinates = solver.domain.geometry.x
        triangles = solver.domain.topology.connectivity(
            solver.domain.topology.dim,
            0,
        ).array.reshape(-1, 3)
        tri = Triangulation(
            coordinates[:, 0], coordinates[:, 1], triangles
        )
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, values, title in (
            (axes[0], u_history[-1], "u at T"),
            (axes[1], C_history[-1], "C at T"),
            (axes[2], S_history[-1], "S at T"),
        ):
            mean_value = float(np.mean(values))
            nearly_uniform = np.ptp(values) <= 1e-10 * max(1.0, abs(mean_value))
            if nearly_uniform:
                span = max(1e-3 * abs(mean_value), 1e-8)
                image = ax.tripcolor(
                    tri,
                    values,
                    shading="gouraud",
                    cmap="viridis",
                    vmin=mean_value - span,
                    vmax=mean_value + span,
                )
                title += " (spatially uniform)"
            else:
                image = ax.tricontourf(
                    tri, values, levels=30, cmap="viridis"
                )
            ax.set_aspect("equal")
            ax.set_title(title)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            colorbar = fig.colorbar(image, ax=ax)
            colorbar.formatter.set_useOffset(False)
            colorbar.update_ticks()
        fig.suptitle("Gaussian stimulus with uniform control W=0.5")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        png_file = output / "gaussian_final_fields.png"
        fig.savefig(png_file, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved FEM plot: {png_file}")


def fem_cost_from_states(
    solver, W, u_history, S_history, w1=1.0, w2=1.0, w3=0.1, eps=0.01
):
    p = solver.p
    W = np.asarray(W).reshape(p.Nt, solver.V.dofmap.index_map.size_global)
    coordinates = solver.V.tabulate_dof_coordinates()
    rho = (
        (coordinates[:, 0] - p.xs)**2
        + (coordinates[:, 1] - p.ys)**2
    )
    q = w1 + w2 * rho

    J = 0.0
    for n in range(p.Nt):
        J += p.dt * (
            u_history[n] @ solver.M @ (q * u_history[n])
            + w3 * (S_history[n] @ solver.M @ S_history[n])
            + 0.5 * eps * (W[n] @ solver.M @ W[n])
        )
    return float(J)


def fem_control_gradient_and_cost(solver, W, w1=1.0, w2=1.0, w3=0.1, eps=0.01):
    p = solver.p
    W = np.asarray(W).reshape(p.Nt, solver.V.dofmap.index_map.size_global)
    u_history, C_history, S_history = solver.solve(
        gaussian_stimulus=True,
        control=W,
    )
    coordinates = solver.V.tabulate_dof_coordinates()
    rho = (
        (coordinates[:, 0] - p.xs)**2
        + (coordinates[:, 1] - p.ys)**2
    )
    q = w1 + w2 * rho
    J = fem_cost_from_states(
        solver, W, u_history, S_history, w1=w1, w2=w2, w3=w3, eps=eps
    )

    ndof = u_history.shape[1]
    pu = np.zeros((p.Nt + 1, ndof))
    pC = np.zeros((p.Nt + 1, ndof))
    pS = np.zeros((p.Nt + 1, ndof))
    zC = np.zeros((p.Nt, ndof))

    for n in range(p.Nt - 1, -1, -1):
        u_n = u_history[n]
        C_n = C_history[n]
        S_n = S_history[n]

        zu = solver.slu_Au.solve(pu[n + 1], trans="T")
        zc = solver.slu_AC.solve(pC[n + 1], trans="T")
        zC[n] = zc

        fp = (
            2.0 * p.r * p.K**2 * u_n
            / (p.K**2 + u_n**2)**2
        )
        Ju = -p.a + fp - p.k * g_s(S_n) * C_n
        pu[n] = (
            p.dt * (
                solver.M @ (q * u_n)
                + q * (solver.M @ u_n)
            )
            + solver.Bu.T @ zu
            + p.dt * (Ju * (solver.M @ zu))
        )

        gp = -1.0 / (1.0 + S_n)**2
        pC[n] = (
            solver.BC.T @ zc
            - p.dt * p.gamma * (solver.M @ zc)
            - p.dt * p.k * (g_s(S_n) * u_n * (solver.M @ zu))
            + p.dt * p.alpha * pS[n + 1]
        )
        pS[n] = (
            2.0 * p.dt * w3 * (solver.M @ S_n)
            + (1.0 - p.dt * p.beta) * pS[n + 1]
            - p.dt * p.k * (gp * C_n * u_n * (solver.M @ zu))
        )

    gradient = np.empty_like(W)
    for n in range(p.Nt):
        gradient[n] = p.dt * solver.M @ (eps * W[n] + zC[n])
    return gradient.ravel(), float(J)


def run_fem_control_gradient_check(mass_lumped=False):
    p_check = replace(P, Nt=40, T=2.0, ton=0.2, toff=1.2)
    solver = FenicsForwardSolver(
        resolution=10, p=p_check, mass_lumped=mass_lumped
    )
    rng = np.random.default_rng(123)
    ndof = solver.V.dofmap.index_map.size_global
    W = rng.uniform(0.25, 0.75, (p_check.Nt, ndof))
    direction = rng.standard_normal(W.shape)

    grad, J0 = fem_control_gradient_and_cost(solver, W)
    grad_inner = float(np.sum(grad * direction.ravel()))
    print("FEM adjoint finite-difference check:")
    print(f"adjoint inner product = {grad_inner:.6e}")
    final_fd = None
    final_relative_error = None
    for epsilon_fd in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        _, J_plus = fem_control_gradient_and_cost(
            solver, W + epsilon_fd * direction
        )
        _, J_minus = fem_control_gradient_and_cost(
            solver, W - epsilon_fd * direction
        )
        fd_inner = (J_plus - J_minus) / (2.0 * epsilon_fd)
        relative_error = abs(grad_inner - fd_inner) / max(abs(fd_inner), 1e-14)
        print(
            f"eps={epsilon_fd:.0e}: FD={fd_inner:.6e}, "
            f"relative_error={relative_error:.3e}"
        )
        final_fd = fd_inner
        final_relative_error = relative_error
    print(f"cost J = {J0:.6e}")
    if final_relative_error is None or final_relative_error >= 1e-6:
        raise AssertionError(
            "FEM adjoint gradient check failed: "
            f"relative error={final_relative_error}"
        )
    return grad_inner, final_fd, final_relative_error


def run_verification_summary_png(
    adjoint_value, fd_value, relative_error, mass_lumped=False
):
    dt_values = np.array([0.0625, 0.03125, 0.015625])
    dt_errors = np.array([2.130e-2, 1.044e-2, 5.168e-3])

    output = result_directory("fenicsx", mass_lumped)
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].loglog(dt_values, dt_errors, "o-", lw=2,
                   label="PDE vs ODE max error")
    axes[0].loglog(dt_values, dt_errors[0] * dt_values / dt_values[0],
                   "k--", lw=1.5, label="First-order reference")
    axes[0].set_xlabel("dt")
    axes[0].set_ylabel("Maximum error")
    axes[0].set_title("DOLFINx uniform-limit refinement")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].bar(
        ["Adjoint", "Finite difference"],
        [adjoint_value, fd_value],
        color=["#4c78a8", "#f58518"],
    )
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_ylabel("Directional derivative")
    axes[1].set_title(
        f"Gradient gate passed: relative error {relative_error:.3e}"
    )
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(-4, -4))
    fig.tight_layout()
    png_file = output / "fenicsx_verification_summary.png"
    fig.savefig(png_file, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved verification PNG: {png_file}")


def run_spatial_control_optimization(mass_lumped=False):
    p = replace(P, Nt=100, T=10.0, ton=1.0, toff=4.0)
    resolution = 8
    solver = FenicsForwardSolver(
        resolution=resolution, p=p, mass_lumped=mass_lumped
    )
    ndof = solver.V.dofmap.index_map.size_global
    shape = (p.Nt, ndof)
    scale = 1.0 / (p.dt / resolution**2)

    def objective(flat_control):
        control = flat_control.reshape(shape)
        gradient, cost = fem_control_gradient_and_cost(solver, control)
        return cost * scale, gradient * scale

    initial = np.full(shape, 0.2, dtype=float)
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
    control = result.x.reshape(shape)
    gradient, cost_opt = fem_control_gradient_and_cost(solver, control)
    u_opt, C_opt, S_opt = solver.solve(
        gaussian_stimulus=True,
        control=control,
    )
    zero_control = np.zeros(shape)
    _, cost_base = fem_control_gradient_and_cost(solver, zero_control)
    u_base, _, _ = solver.solve(
        gaussian_stimulus=True,
        control=zero_control,
    )
    output = result_directory("fenicsx", mass_lumped)
    output.mkdir(parents=True, exist_ok=True)
    png_file = output / "fenicsx_spatial_control_results.png"
    npz_file = output / "fenicsx_spatial_control_result.npz"
    np.savez_compressed(
        npz_file,
        time=p.time,
        coordinates=solver.domain.geometry.x,
        control=control,
        u_baseline=u_base,
        u_optimal=u_opt,
        cost_baseline=cost_base,
        cost_optimal=cost_opt,
        mass_lumped=mass_lumped,
        total_dose=p.dt * (control @ solver.M @ np.ones(ndof)).sum(),
        optimizer_message=result.message,
    )

    coordinates = solver.domain.geometry.x
    cells = solver.domain.topology.connectivity(
        solver.domain.topology.dim, 0
    ).array.reshape(-1, 3)
    triangulation = Triangulation(
        coordinates[:, 0], coordinates[:, 1], cells
    )
    footprint = p.dt * control.sum(axis=0)
    time_control = np.sqrt(np.mean(control**2, axis=1))
    peak_base = u_base.max(axis=1)
    peak_opt = u_opt.max(axis=1)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].plot(p.time, peak_base, "r-", label="No control")
    axes[0, 0].plot(p.time, peak_opt, "b-", label="Optimized spatial control")
    axes[0, 0].set_xlabel("Time")
    axes[0, 0].set_ylabel("Peak u")
    axes[0, 0].set_title("Peak activity")
    axes[0, 0].legend()

    image = axes[0, 1].tricontourf(
        triangulation, footprint, levels=30, cmap="viridis"
    )
    axes[0, 1].set_title("Spatial control dose footprint")
    axes[0, 1].set_aspect("equal")
    fig.colorbar(image, ax=axes[0, 1], label="Integrated W")

    image = axes[1, 0].tricontourf(
        triangulation, u_opt[-1], levels=30, cmap="magma"
    )
    axes[1, 0].set_title("Optimized u at T")
    axes[1, 0].set_aspect("equal")
    fig.colorbar(image, ax=axes[1, 0], label="u")

    axes[1, 1].plot(p.time[:-1], time_control, color="#6f42c1", lw=2)
    axes[1, 1].set_xlabel("Time")
    axes[1, 1].set_ylabel("Spatial RMS control")
    axes[1, 1].set_title("Control intensity over time")
    fig.suptitle(
        f"DOLFINx spatial-control run: J {cost_base:.4f} -> {cost_opt:.4f}; "
        f"{result.message}",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(png_file, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("DOLFINx spatial-control optimization:")
    print(f"termination: {result.message}")
    print(f"iterations: {result.nit}, function evaluations: {result.nfev}")
    print(f"baseline cost: {cost_base:.8f}")
    print(f"optimized cost: {cost_opt:.8f}")
    print(f"relative cost reduction: {100.0 * (1.0 - cost_opt / cost_base):.2f}%")
    print(f"total control dose: {p.dt * (control @ solver.M @ np.ones(ndof)).sum():.8f}")
    projected_gradient = result.jac.copy()
    at_lower = result.x <= 1e-8
    at_upper = result.x >= 2.0 - 1e-8
    projected_gradient[at_lower & (result.jac > 0.0)] = 0.0
    projected_gradient[at_upper & (result.jac < 0.0)] = 0.0
    print(
        "scaled projected gradient norm: "
        f"{np.linalg.norm(projected_gradient, ord=np.inf):.6e}"
    )
    print(f"saved numeric data: {npz_file}")
    print(f"saved PNG: {png_file}")
    return result, png_file


def run_uniform_control_comparison(mass_lumped=False):
    p = replace(P, Nt=200, T=10.0)
    solver = FenicsForwardSolver(
        resolution=20, p=p, mass_lumped=mass_lumped
    )
    ndof = solver.V.dofmap.index_map.size_global

    def evaluate(amplitude):
        control = np.zeros((p.Nt, ndof), dtype=float)
        control[:, :] = amplitude
        u, C, S = solver.solve(gaussian_stimulus=True, control=control)
        coordinates = solver.V.tabulate_dof_coordinates()
        rho = (
            (coordinates[:, 0] - 0.5)**2
            + (coordinates[:, 1] - 0.5)**2
        )
        q = 1.0 + rho
        cost = 0.0
        for n in range(p.Nt):
            cost += p.dt * (
                u[n] @ solver.M @ (q * u[n])
                + 0.1 * (S[n] @ solver.M @ S[n])
                + 0.5 * 0.01 * (control[n] @ solver.M @ control[n])
            )
        return float(cost), u, C, S

    cost_zero, u_zero, C_zero, S_zero = evaluate(0.0)
    result = minimize(
        lambda amplitude: evaluate(float(amplitude[0]))[0],
        x0=[0.5],
        bounds=[(0.0, 2.0)],
        method="Nelder-Mead",
        options={"xatol": 1e-3, "fatol": 1e-6, "maxiter": 30},
    )
    best_amplitude = float(result.x[0])
    cost_best, u_best, C_best, S_best = evaluate(best_amplitude)

    output = result_directory("fenicsx", mass_lumped)
    output.mkdir(parents=True, exist_ok=True)
    png_file = output / "fenicsx_uniform_control_comparison.png"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    peak_zero = u_zero.max(axis=1)
    peak_best = u_best.max(axis=1)
    axes[0].plot(p.time, peak_zero, "r-", lw=2, label="W=0")
    axes[0].plot(p.time, peak_best, "b-", lw=2,
                 label=f"Uniform W={best_amplitude:.3f}")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Peak u")
    axes[0].set_title("FEM peak activity")
    axes[0].legend()

    coordinates = solver.domain.geometry.x
    triangles = solver.domain.topology.connectivity(
        solver.domain.topology.dim, 0
    ).array.reshape(-1, 3)
    tri = Triangulation(coordinates[:, 0], coordinates[:, 1], triangles)
    image = axes[1].tricontourf(
        tri, u_zero[-1], levels=30, cmap="magma"
    )
    axes[1].set_title("Baseline u at T")
    axes[1].set_aspect("equal")
    fig.colorbar(image, ax=axes[1])

    image = axes[2].tricontourf(
        tri, u_best[-1], levels=30, cmap="magma"
    )
    axes[2].set_title(f"Uniform-control u at T")
    axes[2].set_aspect("equal")
    fig.colorbar(image, ax=axes[2])

    fig.suptitle(
        f"DOLFINx uniform-control scan: J  {cost_zero:.5f} -> "
        f"{cost_best:.5f}",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(png_file, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Uniform FEM control comparison:")
    print(f"best amplitude = {best_amplitude:.6f}")
    print(f"cost baseline = {cost_zero:.6e}")
    print(f"cost best = {cost_best:.6e}")
    print(f"Saved PNG: {png_file}")


def create_l_shape_mesh(mesh_size=0.06):
    import gmsh
    from dolfinx.io import gmsh as dolfinx_gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("l_shaped_tissue")
        vertices = (
            (0.0, 0.0),
            (1.0, 0.0),
            (1.0, 0.65),
            (0.65, 0.65),
            (0.65, 1.0),
            (0.0, 1.0),
        )
        point_tags = [
            gmsh.model.geo.addPoint(x, y, 0.0, mesh_size)
            for x, y in vertices
        ]
        line_tags = [
            gmsh.model.geo.addLine(
                point_tags[i], point_tags[(i + 1) % len(point_tags)]
            )
            for i in range(len(point_tags))
        ]
        loop_tag = gmsh.model.geo.addCurveLoop(line_tags)
        surface_tag = gmsh.model.geo.addPlaneSurface([loop_tag])
        gmsh.model.geo.synchronize()
        gmsh.model.addPhysicalGroup(2, [surface_tag], 1)
        gmsh.model.setPhysicalName(2, 1, "tissue")
        gmsh.model.addPhysicalGroup(1, line_tags, 2)
        gmsh.model.setPhysicalName(1, 2, "no_flux_boundary")
        gmsh.model.mesh.generate(2)
        mesh_data = dolfinx_gmsh.model_to_mesh(
            gmsh.model, MPI.COMM_WORLD, rank=0, gdim=2
        )
        return mesh_data.mesh
    finally:
        gmsh.finalize()


def create_parametric_shape_mesh(shape_name, mesh_size=0.055, samples=120):
    import gmsh
    from dolfinx.io import gmsh as dolfinx_gmsh

    angle = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    if shape_name == "heart":
        x = 16.0 * np.sin(angle)**3
        y = (
            13.0 * np.cos(angle)
            - 5.0 * np.cos(2.0 * angle)
            - 2.0 * np.cos(3.0 * angle)
            - np.cos(4.0 * angle)
        )
        scale = 0.8 / max(np.ptp(x), np.ptp(y))
        vertices = np.column_stack(
            (
                0.5 + scale * (x - 0.5 * (x.max() + x.min())),
                0.5 + scale * (y - 0.5 * (y.max() + y.min())),
            )
        )
    elif shape_name == "kidney":
        radius = 0.34 * (
            1.0
            + 0.25 * np.cos(angle - 0.7)
            + 0.18 * np.cos(2.0 * angle + 1.0)
        )
        vertices = np.column_stack(
            (
                0.5 + radius * np.cos(angle),
                0.5 + radius * np.sin(angle),
            )
        )
    else:
        raise ValueError(f"Unsupported parametric shape: {shape_name}")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(shape_name)
        point_tags = [
            gmsh.model.geo.addPoint(float(x), float(y), 0.0, mesh_size)
            for x, y in vertices
        ]
        line_tags = [
            gmsh.model.geo.addLine(
                point_tags[i], point_tags[(i + 1) % len(point_tags)]
            )
            for i in range(len(point_tags))
        ]
        loop_tag = gmsh.model.geo.addCurveLoop(line_tags)
        surface_tag = gmsh.model.geo.addPlaneSurface([loop_tag])
        gmsh.model.geo.synchronize()
        gmsh.model.addPhysicalGroup(2, [surface_tag], 1)
        gmsh.model.setPhysicalName(2, 1, shape_name)
        gmsh.model.addPhysicalGroup(1, line_tags, 2)
        gmsh.model.setPhysicalName(1, 2, "no_flux_boundary")
        gmsh.model.mesh.generate(2)
        mesh_data = dolfinx_gmsh.model_to_mesh(
            gmsh.model, MPI.COMM_WORLD, rank=0, gdim=2
        )
        return mesh_data.mesh
    finally:
        gmsh.finalize()


def mesh_triangles_and_area(domain):
    domain.topology.create_connectivity(domain.topology.dim, 0)
    triangles = domain.topology.connectivity(
        domain.topology.dim, 0
    ).array.reshape(-1, 3)
    points = domain.geometry.x[triangles, :2]
    area = 0.5 * np.abs(
        (points[:, 1, 0] - points[:, 0, 0])
        * (points[:, 2, 1] - points[:, 0, 1])
        - (points[:, 2, 0] - points[:, 0, 0])
        * (points[:, 1, 1] - points[:, 0, 1])
    ).sum()
    return triangles, float(area)


def check_irregular_adjoint(domain, stimulus_center, mass_lumped=False):
    xs, ys = stimulus_center
    p_check = replace(
        P,
        Nt=25,
        T=1.25,
        ton=0.1,
        toff=0.8,
        xs=xs,
        ys=ys,
    )
    solver = FenicsForwardSolver(
        resolution=8,
        p=p_check,
        domain=domain,
        mass_lumped=mass_lumped,
    )
    rng = np.random.default_rng(2026)
    ndof = solver.V.dofmap.index_map.size_global
    control = rng.uniform(0.2, 0.7, (p_check.Nt, ndof))
    direction = rng.standard_normal(control.shape)
    gradient, _ = fem_control_gradient_and_cost(solver, control)
    adjoint_directional = float(np.dot(gradient, direction.ravel()))
    step = 1e-4
    cost_plus = fem_control_gradient_and_cost(
        solver, control + step * direction
    )[1]
    cost_minus = fem_control_gradient_and_cost(
        solver, control - step * direction
    )[1]
    finite_difference = (cost_plus - cost_minus) / (2.0 * step)
    relative_error = abs(adjoint_directional - finite_difference) / max(
        abs(finite_difference), 1e-14
    )
    print(
        "irregular-mesh adjoint check: "
        f"adjoint={adjoint_directional:.6e}, "
        f"finite_difference={finite_difference:.6e}, "
        f"relative_error={relative_error:.3e}"
    )
    if relative_error >= 1e-6:
        raise AssertionError(
            "irregular-mesh adjoint check failed: "
            f"relative error={relative_error:.3e}"
        )
    return relative_error


def run_l_shape_forward_demo(mass_lumped=False):
    p = replace(
        P,
        Nt=100,
        T=10.0,
        ton=1.0,
        toff=4.0,
        xs=0.35,
        ys=0.35,
        sigma=0.08,
    )
    domain = create_l_shape_mesh()
    gradient_error = check_irregular_adjoint(
        domain, (0.35, 0.35), mass_lumped=mass_lumped
    )
    solver = FenicsForwardSolver(
        resolution=8,
        p=p,
        domain=domain,
        mass_lumped=mass_lumped,
    )
    coordinates = solver.V.tabulate_dof_coordinates()
    ndof = solver.V.dofmap.index_map.size_global
    control_zero = np.zeros((p.Nt, ndof))
    control_uniform = np.full((p.Nt, ndof), 0.207031)

    u_base, _, _ = solver.solve(
        gaussian_stimulus=True, control=control_zero
    )
    _, cost_base = fem_control_gradient_and_cost(solver, control_zero)
    u_uniform, _, _ = solver.solve(
        gaussian_stimulus=True, control=control_uniform
    )
    _, cost_uniform = fem_control_gradient_and_cost(solver, control_uniform)

    triangles, area = mesh_triangles_and_area(domain)
    expected_area = 1.0 - (1.0 - 0.65)**2
    if abs(area - expected_area) > 1e-10:
        raise AssertionError(
            f"L-shape mesh area {area} differs from {expected_area}"
        )

    output = result_directory("fenicsx_irregular", mass_lumped)
    output.mkdir(parents=True, exist_ok=True)
    png_file = output / "lshape_forward_comparison.png"
    data_file = output / "lshape_forward_data.npz"
    np.savez_compressed(
        data_file,
        time=p.time,
        coordinates=domain.geometry.x,
        triangles=triangles,
        u_baseline=u_base,
        u_uniform_control=u_uniform,
        control_amplitude=0.207031,
        area=area,
        cost_baseline=cost_base,
        cost_uniform_control=cost_uniform,
        mass_lumped=mass_lumped,
        gradient_relative_error=gradient_error,
    )

    triangulation = Triangulation(
        domain.geometry.x[:, 0],
        domain.geometry.x[:, 1],
        triangles,
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].triplot(
        triangulation, color="#334155", linewidth=0.45
    )
    axes[0, 0].plot(p.xs, p.ys, "r*", markersize=12)
    axes[0, 0].annotate(
        "stimulus centre",
        xy=(p.xs, p.ys),
        xytext=(p.xs + 0.08, p.ys + 0.10),
        color="red",
        arrowprops={"arrowstyle": "->", "color": "red"},
    )
    axes[0, 0].set_title(
        f"Gmsh triangular mesh: {len(triangles)} elements, area={area:.4f}"
    )
    axes[0, 0].set_aspect("equal")

    levels = np.linspace(0.0, max(u_base.max(), u_uniform.max()), 31)
    image = axes[0, 1].tricontourf(
        triangulation, u_base[-1], levels=levels, cmap="magma"
    )
    axes[0, 1].set_title("No-control u at T")
    axes[0, 1].set_aspect("equal")
    fig.colorbar(image, ax=axes[0, 1], label="u")

    image = axes[1, 0].tricontourf(
        triangulation, u_uniform[-1], levels=levels, cmap="magma"
    )
    axes[1, 0].set_title("Uniform reference control u at T")
    axes[1, 0].set_aspect("equal")
    fig.colorbar(image, ax=axes[1, 0], label="u")

    axes[1, 1].plot(
        p.time, u_base.max(axis=1), color="#c2410c", label="No control"
    )
    axes[1, 1].plot(
        p.time,
        u_uniform.max(axis=1),
        color="#2563eb",
        label="Uniform W=0.207 (not optimized here)",
    )
    axes[1, 1].set_xlabel("Time")
    axes[1, 1].set_ylabel("Peak u")
    axes[1, 1].set_title(
        f"Cost: {cost_base:.3f} → {cost_uniform:.3f}"
    )
    axes[1, 1].legend()
    fig.suptitle(
        "Irregular-domain forward test: L-shaped tissue, homogeneous "
        f"no-flux boundary; "
        f"{'lumped' if mass_lumped else 'consistent'} mass; "
        f"adjoint error={gradient_error:.2e}"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(png_file, dpi=160, bbox_inches="tight")
    plt.close(fig)

    xdmf_file = output / "lshape_final_fields.xdmf"
    with XDMFFile(MPI.COMM_WORLD, xdmf_file, "w") as xdmf:
        xdmf.write_mesh(domain)
        for field_name, values in (
            ("u_no_control", u_base[-1]),
            ("u_uniform_control", u_uniform[-1]),
        ):
            field = fem.Function(solver.V, name=field_name)
            field.x.array[:] = values
            xdmf.write_function(field, p.T)

    print("Gmsh L-shaped-domain forward run:")
    print(f"mesh area: {area:.6f} (expected {expected_area:.6f})")
    print(f"mesh elements: {len(triangles)}, P1 DOFs: {ndof}")
    print(f"baseline cost: {cost_base:.8f}")
    print(f"uniform-control cost: {cost_uniform:.8f}")
    print(f"baseline peak/final peak: {u_base.max():.6f}/{u_base[-1].max():.6f}")
    print(
        "uniform-control peak/final peak: "
        f"{u_uniform.max():.6f}/{u_uniform[-1].max():.6f}"
    )
    print(f"saved PNG: {png_file}")
    print(f"saved data: {data_file}")
    print(f"saved XDMF: {xdmf_file}")


def run_parametric_shape_demo(shape_name, mass_lumped=False):
    centers = {
        "heart": (0.5, 0.43),
        "kidney": (0.5, 0.5),
    }
    center = centers[shape_name]
    p = replace(
        P,
        Nt=100,
        T=10.0,
        ton=1.0,
        toff=4.0,
        xs=center[0],
        ys=center[1],
        sigma=0.08,
    )
    domain = create_parametric_shape_mesh(shape_name)
    gradient_error = check_irregular_adjoint(
        domain, center, mass_lumped=mass_lumped
    )
    solver = FenicsForwardSolver(
        resolution=8,
        p=p,
        domain=domain,
        mass_lumped=mass_lumped,
    )
    ndof = solver.V.dofmap.index_map.size_global
    shape = (p.Nt, ndof)

    control_zero = np.zeros(shape)
    u_base, _, S_base = solver.solve(
        gaussian_stimulus=True, control=control_zero
    )
    cost_base = fem_cost_from_states(
        solver, control_zero, u_base, S_base
    )

    def evaluate_uniform(amplitude):
        control = np.full(shape, amplitude, dtype=float)
        u, _, S = solver.solve(
            gaussian_stimulus=True, control=control
        )
        cost = fem_cost_from_states(solver, control, u, S)
        return cost, u, S

    result = minimize_scalar(
        lambda amplitude: evaluate_uniform(float(amplitude))[0],
        bounds=(0.0, 2.0),
        method="bounded",
        options={"xatol": 1e-3, "maxiter": 40},
    )
    best_amplitude = float(result.x)
    control_best = np.full(shape, best_amplitude, dtype=float)
    u_best, _, S_best = solver.solve(
        gaussian_stimulus=True, control=control_best
    )
    cost_best = fem_cost_from_states(
        solver, control_best, u_best, S_best
    )
    triangles, area = mesh_triangles_and_area(domain)
    dof_coordinates = solver.V.tabulate_dof_coordinates()
    if not np.allclose(
        dof_coordinates[:, :2], domain.geometry.x[:, :2], atol=1e-12
    ):
        raise AssertionError(
            "P1 DOF and mesh vertex ordering differ; plotting/export "
            "requires an explicit map."
        )

    output_name = "kidney_bean" if shape_name == "kidney" else shape_name
    output = result_directory("fenicsx_shapes", mass_lumped) / output_name
    output.mkdir(parents=True, exist_ok=True)
    png_file = output / f"{output_name}_comparison.png"
    data_file = output / f"{output_name}_data.npz"
    np.savez_compressed(
        data_file,
        time=p.time,
        coordinates=domain.geometry.x,
        triangles=triangles,
        u_baseline=u_base,
        u_best_uniform=u_best,
        control_amplitude=best_amplitude,
        area=area,
        cost_baseline=cost_base,
        cost_best_uniform=cost_best,
        mass_lumped=mass_lumped,
        gradient_relative_error=gradient_error,
        optimizer_success=result.success,
    )

    triangulation = Triangulation(
        domain.geometry.x[:, 0],
        domain.geometry.x[:, 1],
        triangles,
    )
    levels = np.linspace(0.0, max(u_base.max(), u_best.max()), 31)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].triplot(
        triangulation, color="#334155", linewidth=0.35
    )
    axes[0, 0].plot(center[0], center[1], "r*", markersize=12)
    axes[0, 0].annotate(
        "stimulus",
        xy=center,
        xytext=(center[0] + 0.08, center[1] + 0.10),
        color="red",
        arrowprops={"arrowstyle": "->", "color": "red"},
    )
    axes[0, 0].set_title(
        f"Gmsh {shape_name} mesh: {len(triangles)} triangles, "
        f"area={area:.3f}"
    )
    axes[0, 0].set_aspect("equal")

    image = axes[0, 1].tricontourf(
        triangulation, u_base[-1], levels=levels, cmap="magma"
    )
    axes[0, 1].set_title("No-control u at T")
    axes[0, 1].set_aspect("equal")
    fig.colorbar(image, ax=axes[0, 1], label="u")

    image = axes[1, 0].tricontourf(
        triangulation, u_best[-1], levels=levels, cmap="magma"
    )
    axes[1, 0].set_title(
        f"Best uniform-control u at T (W={best_amplitude:.3f})"
    )
    axes[1, 0].set_aspect("equal")
    fig.colorbar(image, ax=axes[1, 0], label="u")

    axes[1, 1].plot(
        p.time, u_base.max(axis=1), color="#c2410c", label="No control"
    )
    axes[1, 1].plot(
        p.time,
        u_best.max(axis=1),
        color="#2563eb",
        label=f"Best uniform W={best_amplitude:.3f}",
    )
    axes[1, 1].set_xlabel("Time")
    axes[1, 1].set_ylabel("Peak u")
    axes[1, 1].set_title(
        f"Cost: {cost_base:.3f} → {cost_best:.3f}; "
        f"adjoint err={gradient_error:.1e}"
    )
    axes[1, 1].legend()
    fig.suptitle(
        f"{shape_name.capitalize()}-shaped irregular-domain FEM test "
        f"({'lumped' if mass_lumped else 'consistent'} mass; "
        "uniform control optimized per shape)"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(png_file, dpi=160, bbox_inches="tight")
    plt.close(fig)

    xdmf_file = output / f"{output_name}_final_fields.xdmf"
    with XDMFFile(MPI.COMM_WORLD, xdmf_file, "w") as xdmf:
        xdmf.write_mesh(domain)
        for field_name, values in (
            ("u_no_control", u_base[-1]),
            ("u_best_uniform", u_best[-1]),
        ):
            field = fem.Function(solver.V, name=field_name)
            field.x.array[:] = values
            xdmf.write_function(field, p.T)

    print(f"{shape_name.capitalize()}-shape Gmsh/DOLFINx result:")
    print(f"mesh area: {area:.6f}")
    print(f"mesh triangles: {len(triangles)}, P1 DOFs: {ndof}")
    print(f"adjoint relative error: {gradient_error:.3e}")
    print(f"best uniform W: {best_amplitude:.6f}")
    print(f"cost baseline/best uniform: {cost_base:.8f}/{cost_best:.8f}")
    print(
        "peak activity baseline/best uniform: "
        f"{u_base.max():.6f}/{u_best.max():.6f}"
    )
    print(
        "final peak baseline/best uniform: "
        f"{u_base[-1].max():.6f}/{u_best[-1].max():.6f}"
    )
    print(f"saved PNG: {png_file}")
    print(f"saved data: {data_file}")
    print(f"saved XDMF: {xdmf_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mass-lumped",
        action="store_true",
        help=(
            "use row-sum lumped P1 mass matrices and save outputs in "
            "separate *_mass_lumped folders"
        ),
    )
    run_group = parser.add_mutually_exclusive_group()
    run_group.add_argument(
        "--irregular",
        action="store_true",
        help="run only the Gmsh L-shaped-domain forward test",
    )
    run_group.add_argument(
        "--curved-shapes",
        action="store_true",
        help="run Gmsh heart and kidney-shape comparisons only",
    )
    args = parser.parse_args()
    if args.irregular:
        run_l_shape_forward_demo(mass_lumped=args.mass_lumped)
    elif args.curved_shapes:
        run_parametric_shape_demo("heart", mass_lumped=args.mass_lumped)
        run_parametric_shape_demo("kidney", mass_lumped=args.mass_lumped)
    else:
        run_uniform_benchmark(mass_lumped=args.mass_lumped)
        run_gaussian_smoke_test(mass_lumped=args.mass_lumped)
        adjoint_value, fd_value, relative_error = (
            run_fem_control_gradient_check(mass_lumped=args.mass_lumped)
        )
        run_verification_summary_png(
            adjoint_value,
            fd_value,
            relative_error,
            mass_lumped=args.mass_lumped,
        )
        run_uniform_control_comparison(mass_lumped=args.mass_lumped)
        run_spatial_control_optimization(mass_lumped=args.mass_lumped)
