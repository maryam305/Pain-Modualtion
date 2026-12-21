# Pain Modulation Modeling

Research code for modeling nociceptive dynamics and studying optimal control
in one-, two-, and three-dimensional domains. The project includes finite
difference and finite element implementations, verification scripts, and
Jupyter notebooks.

> This repository contains research software. It is not a medical device and
> must not be used for clinical diagnosis or treatment decisions.

## Repository layout

```text
code/       Python models, solvers, verification, and experiment scripts
notebooks/  1D and 2D exploratory/reproduction notebooks
results/    Selected CSV summaries and figures from verified runs
```

Large generated state arrays, output archives, PDFs, paper sources, and
methodology/progress documents are intentionally not tracked. A small saved
L-shape mesh input required by the 2D mass-comparison runner is included under
`results/2d/mesh/`. Re-running the solvers can generate new output files
locally.

## Environment

The finite-element workflows use DOLFINx and PETSc. A Conda-forge environment
is provided:

```bash
mamba env create -f environment.yml
conda activate pain-modulation
```

Alternatively, use Conda in place of Mamba. DOLFINx is best supported on Linux;
Windows users can use WSL with Ubuntu.

## Running the code

From the repository root:

```bash
python code/pain_control_fenicsx.py --help
python code/verify_pain_control_3d.py --help
python code/run_lshape_matched_resolution_mass_comparison.py
```

Open the notebooks with:

```bash
jupyter lab notebooks/
```

The notebooks clear saved cell outputs so the repository contains source rather
than stale execution state. Their first cell sets the working directory to the
repository root when run from Jupyter.

Most scripts save generated files beneath `results_1d/`, `results_2d/`, or
`results_3d/`. Large numerical arrays and mesh files are excluded by
`.gitignore`; selected tables and plots are kept under `results/`.

## Reproducibility notes

- The 2D L-shape mass-matrix comparison uses the same mesh and PETSc LU backend
  for consistent and row-sum-lumped mass matrices.
- The saved matched-resolution L-shape result uses \(N_t=400\), a target mesh
  size of 0.018, and a fixed uniform reference control.
- CSV summaries record the mesh, time step, and solver metadata where those
  values are available.
- `pain_control_fenicsx_pre_mass_lumping.py` is retained as a historical
  implementation; new comparisons should use the shared-backend scripts.

## License

Released under the MIT License. See [LICENSE](LICENSE).