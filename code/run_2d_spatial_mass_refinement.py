import csv
import gc
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpi4py import MPI

import pain_control_fenicsx as model
import run_2d_spatial_mass_comparison as comparison


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results_2d" / "mass_matrix_spatial_refinement_petsc"
TARGET_SIZES = (0.10, 0.075, 0.06, 0.05)
NT = 400
GEOMETRY_LABELS = {
    "regenerated_blob": (
        "New radial blob-like polygon; area scaled to 0.8006; "
        "not the unavailable historical Blob mesh"
    ),
    "L_shape_A_regenerated": (
        "L-shape A polygon from pain_control_fenicsx.create_l_shape_mesh"
    ),
}


def mesh_arrays(domain):
    domain.topology.create_connectivity(2, 0)
    coordinates = np.asarray(domain.geometry.x[:, :2], dtype=float)
    triangles = np.asarray(
        domain.topology.connectivity(2, 0).array, dtype=np.int64
    ).reshape(-1, 3)
    return coordinates, triangles


def append_csv_row(path, row):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()


def write_rows(path, rows):
    if not rows:
        raise ValueError(f"No refinement rows to write to {path}.")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_mass_gap_table(rows):
    summary = []
    grouped = {}
    for row in rows:
        grouped.setdefault((row["shape"], row["target_h"]), {})[
            row["mass_matrix_type"]
        ] = row

    for (shape, target_h), pair in grouped.items():
        if set(pair) != {"consistent", "lumped"}:
            raise RuntimeError(
                f"Incomplete consistent/lumped pair for {shape} at "
                f"target h={target_h}."
            )
        consistent = pair["consistent"]
        lumped = pair["lumped"]
        summary.append(
            {
                "shape": shape,
                "target_h": target_h,
                "h_mean_edge": consistent["h_mean_edge"],
                "h_max_edge": consistent["h_max_edge"],
                "nodes": consistent["nodes"],
                "triangles": consistent["triangles"],
                "area": consistent["area"],
                "Nt": consistent["Nt"],
                "dt": consistent["dt"],
                "J_baseline_consistent": consistent["J_baseline"],
                "J_baseline_lumped": lumped["J_baseline"],
                "J_baseline_relative_gap_pct": 100.0
                * abs(
                    float(lumped["J_baseline"])
                    - float(consistent["J_baseline"])
                )
                / float(consistent["J_baseline"]),
                "J_opt_consistent": consistent["J_opt"],
                "J_opt_lumped": lumped["J_opt"],
                "J_opt_relative_gap_pct": 100.0
                * abs(float(lumped["J_opt"]) - float(consistent["J_opt"]))
                / float(consistent["J_opt"]),
                "dose_consistent": consistent["dose"],
                "dose_lumped": lumped["dose"],
                "peak_consistent": consistent["peak_u_opt"],
                "peak_lumped": lumped["peak_u_opt"],
                "uTmax_consistent": consistent["uT_max"],
                "uTmax_lumped": lumped["uT_max"],
                "both_optimizers_success": (
                    consistent["optimizer_success"]
                    and lumped["optimizer_success"]
                ),
                "forward_backend": "DOLFINx-assembled matrices; PETSc LU for both",
            }
        )

    summary.sort(
        key=lambda row: (
            row["shape"],
            -float(row["h_mean_edge"]),
        )
    )
    write_rows(OUTPUT / "mass_matrix_refinement_summary.csv", summary)

    convergence_rows = []
    for shape in GEOMETRY_LABELS:
        shape_rows = [
            row for row in summary if row["shape"] == shape
        ]
        shape_rows.sort(key=lambda row: -float(row["h_mean_edge"]))
        for mass in ("consistent", "lumped"):
            for metric in ("J_baseline", "J_opt", "dose"):
                name = f"{metric}_{mass}_per_area"
                values = np.asarray(
                    [
                        float(row[f"{metric}_{mass}"])
                        / float(row["area"])
                        for row in shape_rows
                    ]
                )
                differences = np.abs(np.diff(values))
                monotone = bool(
                    np.all(np.diff(values) >= 0.0)
                    or np.all(np.diff(values) <= 0.0)
                )
                shrinking = bool(
                    len(differences) >= 2
                    and np.all(differences[1:] < differences[:-1])
                )
                if monotone and shrinking:
                    classification = "monotone; successive changes shrink"
                elif monotone:
                    classification = "monotone; not yet stabilized"
                else:
                    classification = "non-monotone; not converged"
                convergence_rows.append(
                    {
                        "shape": shape,
                        "mass_matrix_type": mass,
                        "metric_per_area": name,
                        "values_coarse_to_fine": ";".join(
                            f"{value:.10g}" for value in values
                        ),
                        "observed_order": (
                            "not reported without a justified asymptotic limit"
                        ),
                        "status": classification,
                    }
                )
    write_rows(
        OUTPUT / "convergence_classification.csv",
        convergence_rows,
    )

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex="col")
    for row_idx, shape in enumerate(GEOMETRY_LABELS):
        shape_rows = [row for row in summary if row["shape"] == shape]
        shape_rows.sort(key=lambda row: float(row["h_mean_edge"]))
        for mass, style in (("consistent", "o-"), ("lumped", "s--")):
            h_values = [float(row["h_mean_edge"]) for row in shape_rows]
            for col_idx, metric in enumerate(("J_baseline", "J_opt")):
                values = [
                    float(row[f"{metric}_{mass}"]) / float(row["area"])
                    for row in shape_rows
                ]
                axes[row_idx, col_idx].plot(
                    h_values, values, style, label=mass
                )
                axes[row_idx, col_idx].set_xlabel("Mean mesh edge length")
                axes[row_idx, col_idx].set_ylabel(f"{metric}/area")
                axes[row_idx, col_idx].set_title(
                    f"{shape}: {metric.replace('_', ' ')} per area"
                )
                axes[row_idx, col_idx].grid(alpha=0.25)
                axes[row_idx, col_idx].legend()
                axes[row_idx, col_idx].invert_xaxis()
    fig.suptitle(
        f"Spatial mass-matrix refinement, Nt={NT}, dt={10.0 / NT:g}"
    )
    fig.tight_layout()
    fig.savefig(
        OUTPUT / "mass_matrix_refinement.png",
        dpi=170,
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("Run the refinement study with one MPI rank.")
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refinement output already exists; preserve it and choose a new "
            f"directory before rerunning: {OUTPUT}"
        )
    OUTPUT.mkdir(parents=True)
    detail_path = OUTPUT / "spatial_optimum_refinement.csv"
    parameters = replace(
        model.P, Nt=NT, T=10.0, ton=1.0, toff=4.0
    )
    all_rows = []
    start = time.perf_counter()
    for shape in GEOMETRY_LABELS:
        for target_h in TARGET_SIZES:
            if shape == "regenerated_blob":
                domain, _, _ = comparison.create_regenerated_blob_mesh(
                    target_h
                )
            else:
                domain = model.create_l_shape_mesh(target_h)
            coordinates, triangles = mesh_arrays(domain)
            for mass_lumped in (False, True):
                row, _, _, _ = comparison.run_case(
                    shape,
                    domain,
                    coordinates,
                    triangles,
                    mass_lumped,
                    parameters,
                    target_h=target_h,
                    geometry_definition=GEOMETRY_LABELS[shape],
                )
                row["study_status"] = (
                    "PASS" if row["optimizer_success"] else "FAIL"
                )
                mass_type = row.pop("mass_matrix_type")
                row["mass_matrix_type"] = mass_type
                append_csv_row(detail_path, row)
                all_rows.append(row)
                print(
                    f"REFINEMENT {shape} target_h={target_h:g} "
                    f"h_mean={row['h_mean_edge']:.5g} "
                    f"nodes={row['nodes']} triangles={row['triangles']} "
                    f"mass={row['mass_matrix_type']} "
                    f"Jbase={row['J_baseline']:.8g} "
                    f"Jopt={row['J_opt']:.8g} "
                    f"success={row['optimizer_success']} "
                    f"iterations={row['iterations']} "
                    f"runtime={row['runtime_seconds']:.2f}s"
                )
                gc.collect()
    write_mass_gap_table(all_rows)
    elapsed = time.perf_counter() - start
    (OUTPUT / "study_metadata.txt").write_text(
        "\n".join(
            [
                f"Target mesh sizes: {TARGET_SIZES}",
                f"Nt={NT}",
                f"dt={parameters.dt}",
                f"ton={parameters.ton}",
                f"toff={parameters.toff}",
                "Each consistent/lumped pair shares one mesh.",
                "Both mass choices use the same DOLFINx-assembled PETSc-matrix LU forward path.",
                "All optimizations use initial W=0.2 and bounds [0,2].",
                "The regenerated Blob-like shape is not the historical Blob mesh.",
                "No observed order is claimed without a justified asymptotic reference.",
                f"Total runtime seconds: {elapsed:.3f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Refinement study completed in {elapsed:.1f} seconds.")
    print(f"Results: {OUTPUT}")


if __name__ == "__main__":
    main()
