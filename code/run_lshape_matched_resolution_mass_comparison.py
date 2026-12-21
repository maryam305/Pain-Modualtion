import csv
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.tri import Triangulation

import pain_control_fenicsx as model
from run_2d_spatial_mass_comparison import SharedPETScForwardSolver


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results_2d" / "lshape_matched_resolution_mass_comparison"
TARGET_H = 0.018
CONTROL_AMPLITUDE = 0.207031
SNAPSHOT_TIME = 4.0
PAIN_THRESHOLD = 0.5


def mesh_arrays(domain):
    domain.topology.create_connectivity(2, 0)
    coordinates = np.asarray(domain.geometry.x[:, :2], dtype=float)
    triangles = np.asarray(
        domain.topology.connectivity(2, 0).array, dtype=np.int64
    ).reshape(-1, 3)
    return coordinates, triangles


def nodal_area_weights(coordinates, triangles):
    vertices = coordinates[triangles]
    cross = (
        (vertices[:, 1, 0] - vertices[:, 0, 0])
        * (vertices[:, 2, 1] - vertices[:, 0, 1])
        - (vertices[:, 1, 1] - vertices[:, 0, 1])
        * (vertices[:, 2, 0] - vertices[:, 0, 0])
    )
    element_areas = 0.5 * np.abs(cross)
    weights = np.zeros(len(coordinates), dtype=float)
    np.add.at(
        weights,
        triangles.ravel(),
        np.repeat(element_areas / 3.0, 3),
    )
    return weights


def edge_statistics(coordinates, triangles):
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
    return float(lengths.mean()), float(np.quantile(lengths, 0.9)), float(lengths.max())


def run_case(domain, p, mass_lumped, control, zero_control):
    solver = SharedPETScForwardSolver(
        resolution=8, p=p, domain=domain, mass_lumped=mass_lumped
    )
    try:
        baseline_states = solver.solve(
            gaussian_stimulus=True, control=zero_control
        )
        control_states = solver.solve(
            gaussian_stimulus=True, control=control
        )
        baseline_cost = model.fem_cost_from_states(
            solver,
            zero_control,
            baseline_states[0],
            baseline_states[2],
        )
        control_cost = model.fem_cost_from_states(
            solver,
            control,
            control_states[0],
            control_states[2],
        )
        return (
            baseline_cost,
            control_cost,
            baseline_states[0],
            control_states[0],
        )
    finally:
        solver.close()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    p = replace(
        model.P,
        Nt=400,
        T=10.0,
        ton=1.0,
        toff=4.0,
        xs=0.35,
        ys=0.35,
        sigma=0.08,
    )
    domain = model.create_l_shape_mesh(TARGET_H)
    coordinates, triangles = mesh_arrays(domain)
    area_weights = nodal_area_weights(coordinates, triangles)
    mean_edge, p90_edge, max_edge = edge_statistics(coordinates, triangles)
    area = float(area_weights.sum())
    ndof = len(coordinates)
    zero_control = np.zeros((p.Nt, ndof), dtype=float)
    control = np.full((p.Nt, ndof), CONTROL_AMPLITUDE, dtype=float)
    snapshot = int(round(SNAPSHOT_TIME / p.dt))
    triangulation = Triangulation(
        coordinates[:, 0], coordinates[:, 1], triangles
    )

    results = {}
    rows = []
    for mass_lumped in (False, True):
        key = "lumped" if mass_lumped else "consistent"
        baseline_cost, control_cost, baseline_u, control_u = run_case(
            domain, p, mass_lumped, control, zero_control
        )
        results[key] = {
            "baseline_u": baseline_u,
            "control_u": control_u,
        }
        rows.append(
            {
                "mass_matrix": key,
                "nodes": ndof,
                "triangles": len(triangles),
                "area": area,
                "target_h": TARGET_H,
                "mean_edge": mean_edge,
                "p90_edge": p90_edge,
                "max_edge": max_edge,
                "Nt": p.Nt,
                "dt": p.dt,
                "stimulus_x": p.xs,
                "stimulus_y": p.ys,
                "control_amplitude": CONTROL_AMPLITUDE,
                "baseline_J": baseline_cost,
                "uniform_control_J": control_cost,
                "baseline_peak_t4": float(baseline_u[snapshot].max()),
                "control_peak_t4": float(control_u[snapshot].max()),
                "baseline_pain_area_t4": float(
                    area_weights @ (baseline_u[snapshot] > PAIN_THRESHOLD)
                ),
                "control_pain_area_t4": float(
                    area_weights @ (control_u[snapshot] > PAIN_THRESHOLD)
                ),
                "forward_backend": "DOLFINx-assembled matrices with PETSc LU",
            }
        )
        print(
            f"{key}: J={baseline_cost:.8f} -> {control_cost:.8f}; "
            f"peak(u) at t=4: {baseline_u[snapshot].max():.6f} -> "
            f"{control_u[snapshot].max():.6f}"
        )

    with (OUTPUT / "lshape_matched_resolution_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    np.savez_compressed(
        OUTPUT / "lshape_matched_resolution_fields.npz",
        coordinates=coordinates,
        triangles=triangles,
        nodal_area_weights=area_weights,
        time=p.time,
        consistent_baseline_u=results["consistent"]["baseline_u"],
        consistent_uniform_control_u=results["consistent"]["control_u"],
        lumped_baseline_u=results["lumped"]["baseline_u"],
        lumped_uniform_control_u=results["lumped"]["control_u"],
    )

    baseline_max = max(
        float(results[key]["baseline_u"][snapshot].max())
        for key in ("consistent", "lumped")
    )
    controlled_max = max(
        float(results[key]["control_u"][snapshot].max())
        for key in ("consistent", "lumped")
    )
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), constrained_layout=True)
    image_baseline = None
    image_control = None
    for row_index, key in enumerate(("consistent", "lumped")):
        result = results[key]
        baseline_u = result["baseline_u"]
        control_u = result["control_u"]
        image_baseline = axes[row_index, 0].tricontourf(
            triangulation,
            baseline_u[snapshot],
            levels=np.linspace(0.0, baseline_max, 24),
            cmap="magma",
            vmin=0.0,
            vmax=baseline_max,
        )
        image_control = axes[row_index, 1].tricontourf(
            triangulation,
            control_u[snapshot],
            levels=np.linspace(0.0, controlled_max, 24),
            cmap="magma",
            vmin=0.0,
            vmax=controlled_max,
        )
        for column in (0, 1):
            axes[row_index, column].plot(
                p.xs,
                p.ys,
                marker="+",
                color="cyan",
                markersize=8,
                markeredgewidth=1.5,
            )
            axes[row_index, column].set_aspect("equal")
            axes[row_index, column].set_xlim(0.0, 1.0)
            axes[row_index, column].set_ylim(0.0, 1.0)
            axes[row_index, column].set_xlabel("x")
            axes[row_index, column].set_ylabel("y")

        axes[row_index, 0].set_title(
            f"{key.capitalize()} mass: no control, t={SNAPSHOT_TIME:g}\n"
            f"J {rows[row_index]['baseline_J']:.3f} -> "
            f"{rows[row_index]['uniform_control_J']:.3f}"
        )
        axes[row_index, 1].set_title(
            f"{key.capitalize()} mass: uniform W={CONTROL_AMPLITUDE:.3f}, "
            f"t={SNAPSHOT_TIME:g}"
        )

        axes[row_index, 2].plot(
            p.time, baseline_u.max(axis=1), color="#c44e24", label="No control"
        )
        axes[row_index, 2].plot(
            p.time,
            control_u.max(axis=1),
            color="#3274d9",
            label="Uniform reference",
        )
        axes[row_index, 2].axvline(
            p.toff, color="0.35", linestyle=":", linewidth=1.0
        )
        axes[row_index, 2].set_title(f"{key.capitalize()} mass: peak activity")
        axes[row_index, 2].set_xlabel("Time")
        axes[row_index, 2].set_ylabel("max u")
        axes[row_index, 2].legend(fontsize=8)
        axes[row_index, 2].grid(alpha=0.25)

        baseline_area = (baseline_u > PAIN_THRESHOLD) @ area_weights
        control_area = (control_u > PAIN_THRESHOLD) @ area_weights
        axes[row_index, 3].plot(
            p.time, baseline_area, color="#c44e24", label="No control"
        )
        axes[row_index, 3].plot(
            p.time, control_area, color="#3274d9", label="Uniform reference"
        )
        axes[row_index, 3].axvline(
            p.toff, color="0.35", linestyle=":", linewidth=1.0
        )
        axes[row_index, 3].set_title(
            f"{key.capitalize()} mass: pain area (u > {PAIN_THRESHOLD:g})"
        )
        axes[row_index, 3].set_xlabel("Time")
        axes[row_index, 3].set_ylabel("Area")
        axes[row_index, 3].legend(fontsize=8)
        axes[row_index, 3].grid(alpha=0.25)

    fig.colorbar(
        image_baseline,
        ax=axes[:, 0].tolist(),
        label="u, no control",
        shrink=0.82,
    )
    fig.colorbar(
        image_control,
        ax=axes[:, 1].tolist(),
        label="u, uniform reference",
        shrink=0.82,
    )
    fig.suptitle(
        "L-shape: consistent vs lumped mass at matched spatial resolution "
        f"(target h={TARGET_H:g}, mean/p90/max edge="
        f"{mean_edge:.4f}/{p90_edge:.4f}/{max_edge:.4f}, "
        f"{ndof} nodes, {len(triangles)} triangles, Nt={p.Nt})",
        fontsize=14,
    )
    figure_path = OUTPUT / "lshape_matched_resolution_mass_comparison.png"
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {figure_path}")


if __name__ == "__main__":
    main()
