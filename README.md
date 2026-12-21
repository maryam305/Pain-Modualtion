<div align="center">

# Pain Modulation Modeling

**Spatiotemporal nociceptive dynamics and PDE-constrained optimal control in 1D, 2D and 3D**

[![Interactive website](https://img.shields.io/badge/Website-Interactive%20experiments-2563eb?style=for-the-badge)](https://pde3-sigma.vercel.app/)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![DOLFINx](https://img.shields.io/badge/FEM-DOLFINx%20%2B%20PETSc-0f766e)
![License](https://img.shields.io/badge/License-Academic-orange?style=for-the-badge)

</div>

> **Research software only.** This is not a medical device and must not be used for clinical diagnosis or treatment decisions.

## Interactive companion website

Further information and interactive experiments are available at **[pde3-sigma.vercel.app](https://pde3-sigma.vercel.app/)**.

## Abstract

This work presents a spatiotemporal model of nociceptive activity under descending inhibition with inhibitory fatigue. Pain modulation is formulated as a PDE-constrained optimal control problem, in which a bounded control input is chosen to suppress nociceptive activity while limiting fatigue and control effort. The problem is studied numerically in one, two and three spatial dimensions using finite difference and finite element methods.

## Mathematical model

| Variable | Meaning |
| --- | --- |
| u(x,t) | Nociceptive (pain) activity |
| C(x,t) | Descending inhibitory signal |
| S(x,t) | Inhibitory fatigue |
| W(x,t) | Control input |

```text
∂u/∂t = Du Δu − a u + r u² / (K² + u²) − k g(S) C u + χ(t) I(x)
∂C/∂t = DC ΔC − γ C + W
∂S/∂t = α C − β S

g(S) = 1 / (1 + S)
```

Here I(x) is the applied stimulus and χ(t) switches it on and off.

## Optimal control problem

The control W is obtained by minimising

```text
J(W) = ∫₀ᵀ ∫Ω [ (w₁ + w₂ ρ(x)) u² + w₃ S² + (ε/2) W² ] dx dt,    0 ≤ W ≤ Wmax
```

subject to the state equations above, where ρ(x) is the squared distance from the stimulus centre. The weights w₁, w₂ and w₃ penalise activity, its spatial spread and fatigue, and ε penalises control effort.

## Numerical methods

The 2D finite element solver uses piecewise linear (P1) elements. Diffusion is treated by the Crank–Nicolson scheme, reaction terms explicitly, and fatigue by the explicit Euler method. Gradients are computed with a discrete adjoint, and the bound-constrained problem is solved with L-BFGS-B.

## Results in two dimensions

| Strategy | Objective J | Approx. peak activity | Post-stimulus behaviour |
| --- | ---: | ---: | --- |
| No control | 6.422 | 3.5 | Persistent (about 2.5) |
| Best constant control | 0.830 | 2.3 | Decays by t ≈ 10 |
| Optimal control | **0.154** | **1.0** | Faster decay |

### 1. Temporal structure of the optimal control

![Optimal versus constant control](results/2d/figures/fig_6_optimal_vs_best_constant.png)

In the uncontrolled case, activity persists after stimulus withdrawal and the affected area continues to expand. Optimal control reduces J by approximately 98% relative to no control and 81% relative to the best constant control. The control is concentrated within the stimulation interval.

### 2. Effect of inhibitory fatigue

![Fatigue ablation](results/2d/figures/fig_7_fatigue_ablation.png)

Inhibitory fatigue increases the required control effort and raises the attained peak activity (approximately 1.0, compared with 0.65 without fatigue). Neglecting fatigue would therefore overestimate the efficacy of control within this model.

### 3. Dose-constrained control

![Dose constraint](results/2d/figures/fig_8_dose_constraint.png)

At 75% of the unconstrained optimal dose, the response remains close to the full-dose solution. At 50%, the peak approximately doubles, although activity has nearly decayed by the final time. At 30%, activity rebounds after stimulation and remains elevated, indicating a strongly nonlinear dose–response relationship.

> These findings follow from a mathematical model with prescribed parameters and do not constitute evidence of clinical efficacy.

## Results in three dimensions (irregular domain)

| Metric | No control | Optimal control |
| --- | ---: | ---: |
| Objective J | 0.811 | **0.012** |
| Peak activity | 2.40 | **0.54** |

Optimal control reduces J by approximately 98% and peak activity by approximately 77%.

### 4. Dose threshold

![3D dose threshold](results/3d/verification/dose_threshold.png)

The figure shows the maximum terminal activity, max u(T), as a function of the integrated control dose. Terminal activity falls below the 0.5 reference level at a dose of approximately 0.0132, or 37% of the unconstrained optimum (0.0355). Beyond approximately 0.02, additional dose has little visible effect on terminal activity, although it may still influence earlier dynamics.

## Verification

| Check | Result |
| --- | --- |
| Adjoint gradient, 3D (inverse fatigue law) | Matches finite differences (relative error 1.2e-8), Taylor slope 2 |
| Uniform stimulus, 3D | Matches the ODE solution to 5.3e-15 |
| 3D thin bar against 1D | All compared metrics within 0.31% |
| Manufactured solution, 3D | Spatial orders about 1.8 to 2.2 |
| 3D refinement of integrated quantities | **Not passed**: asymptotic convergence not yet established |

All figures and summary tables are in [`results/`](results/).

## Software and usage

The finite element workflows use DOLFINx and PETSc. DOLFINx is best supported on Linux; Windows users can use WSL with Ubuntu.

```bash
git clone https://github.com/maryam305/Pain-Modualtion.git
cd Pain-Modualtion
mamba env create -f environment.yml   # or: conda env create -f environment.yml
conda activate pain-modulation
```

Execute the scripts from the repository root:

```bash
python code/pain_control_fenicsx.py --help
python code/verify_pain_control_3d.py --help
python code/run_lshape_matched_resolution_mass_comparison.py
```

The accompanying notebooks are opened with:

```bash
jupyter lab notebooks/
```

## Repository structure

```text
code/       Models, solvers, verification and experiment scripts
notebooks/  1D and 2D exploratory and reproduction notebooks
results/    Selected CSV summaries and figures
```

Most scripts write their output to `results_1d/`, `results_2d/` or `results_3d/`. Large arrays and mesh files are excluded by `.gitignore`, while selected tables and figures are retained in `results/`.


## 👥 Team

Developed by students of the **Biomedical Engineering Department, Cairo University**
under the supervision of **Dr.Ahmed Sayed **

| 👤 Name | 💻 GitHub | 🔗 LinkedIn |
|---------|----------|------------|
| Aya Sayed | [GitHub](https://github.com/14930) | [LinkedIn](https://www.linkedin.com/in/aya-sayed-bb6a80397) |
| Mazen Mohamed | [GitHub](https://github.com/mazenElzeiny) | [LinkedIn](https://www.linkedin.com/in/mazenelzeiny) |
| Maryam Moustafa | [GitHub](https://github.com/maryamkhalid-06) | [LinkedIn](https://www.linkedin.com/in/maryam-moustafa-653257378) |
| Radwa Hamdy | [GitHub]((https://github.com/RadwaHa)) | [LinkedIn](https://www.linkedin.com/in/radwa-hamdy1) |
| Yahya Ismail|[GitHub]((https://github.com/yahyaismail134 ) ) |[LinkedIn](https://www.linkedin.com/in/yahya-ismail-75325b204?utm_source=share&utm_campaign=share_via&utm_content=profile&utm_medium=android_app) |
| Marvin Ehab | |  |

---
