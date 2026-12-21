import os, sys, time, shutil
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from dataclasses import dataclass, replace
from scipy.fft import dctn, idctn
from scipy.optimize import minimize

np.set_printoptions(precision=5, suppress=True)
plt.rcParams.update({'figure.dpi': 130, 'axes.grid': True, 'grid.alpha': 0.25, 'font.size': 10})

OUT_DIR = Path(__file__).resolve().parents[1] / "results_2d" / "figures"
os.makedirs(OUT_DIR, exist_ok=True)

@dataclass(frozen=True)
class Params2D:
    Lx: float = 1.0
    Ly: float = 1.0
    Nx: int   = 40
    Ny: int   = 40
    T:  float = 10.0
    Nt: int   = 400
    Du: float = 2e-3
    DC: float = 5e-3
    a:  float = 1.0
    r:  float = 3.0
    K:  float = 1.0
    k:  float = 4.0
    gamma: float = 1.0
    alpha: float = 1.0
    beta:  float = 0.2
    gform: str = 'inv'
    I0:    float = 2.0
    xs:    float = 0.5
    ys:    float = 0.5
    sigma: float = 0.08
    ton:   float = 1.0
    toff:   float = 4.0
    w1: float = 1.0
    w2: float = 1.0
    w3: float = 0.1
    eps: float = 0.01
    Wmax: float = 2.0
    thr:  float = 0.5

    @property
    def dx(self): return self.Lx / self.Nx
    @property
    def dy(self): return self.Ly / self.Ny
    @property
    def dt(self): return self.T  / self.Nt
    @property
    def x(self):  return (np.arange(self.Nx) + 0.5) * self.dx
    @property
    def y(self):  return (np.arange(self.Ny) + 0.5) * self.dy
    @property
    def XY(self): return np.meshgrid(self.x, self.y, indexing='ij')
    @property
    def t(self):  return np.arange(self.Nt + 1) * self.dt

p = Params2D()

def neumann_eigs_2d(p):
    kx = np.arange(p.Nx)
    ky = np.arange(p.Ny)
    lam_x = -(4.0 / p.dx**2) * np.sin(np.pi * kx / (2 * p.Nx))**2
    lam_y = -(4.0 / p.dy**2) * np.sin(np.pi * ky / (2 * p.Ny))**2
    return lam_x[:, None] + lam_y[None, :]

def make_ops_2d(p):
    lam = neumann_eigs_2d(p)
    ops = {}
    for name, D in (('u', p.Du), ('C', p.DC)):
        ops[name] = (1 - 0.5 * p.dt * D * lam, 1 + 0.5 * p.dt * D * lam)
    return ops

def apply_sym_2d(z, sym):
    return idctn(sym * dctn(z, norm='ortho'), norm='ortho')

def f_fun(u, p): return p.r * u**2 / (p.K**2 + u**2)
def fp_fun(u, p): return 2 * p.r * p.K**2 * u / (p.K**2 + u**2)**2
def g_fun(S, form): return 1.0 / (1.0 + S)
def gp_fun(S, form): return -1.0 / (1.0 + S)**2

def chi_array(p):
    tn = np.arange(p.Nt) * p.dt
    return ((tn >= p.ton - 1e-12) & (tn < p.toff - 1e-12)).astype(float)

def stim_profile_2d(p):
    X, Y = p.XY
    return p.I0 * np.exp(-((X - p.xs)**2 + (Y - p.ys)**2) / (2 * p.sigma**2))

def forward_2d(W, p):
    Nx, Ny, Nt, dt = p.Nx, p.Ny, p.Nt, p.dt
    ops = make_ops_2d(p)
    Au, Bu = ops['u']; AC, BC = ops['C']
    u = np.zeros((Nt + 1, Nx, Ny))
    C = np.zeros((Nt + 1, Nx, Ny))
    S = np.zeros((Nt + 1, Nx, Ny))
    chi = chi_array(p)
    prof = stim_profile_2d(p)
    for n in range(Nt):
        un, Cn, Sn = u[n], C[n], S[n]
        Ru = -p.a * un + f_fun(un, p) - p.k * g_fun(Sn, p.gform) * Cn * un + chi[n] * prof
        RC = -p.gamma * Cn + W[n]
        RS =  p.alpha * Cn - p.beta * Sn
        u[n+1] = apply_sym_2d(apply_sym_2d(un, Bu) + dt * Ru, 1.0 / Au)
        C[n+1] = apply_sym_2d(apply_sym_2d(Cn, BC) + dt * RC, 1.0 / AC)
        S[n+1] = Sn + dt * RS
    return u, C, S

def cost_2d(W, u, S, p):
    X, Y = p.XY
    q = p.w1 + p.w2 * ((X - p.xs)**2 + (Y - p.ys)**2)
    integrand = q * u[:-1]**2 + p.w3 * S[:-1]**2 + 0.5 * p.eps * W**2
    return p.dt * p.dx * p.dy * integrand.sum()

def adjoint_2d(W, u, C, S, p):
    Nx, Ny, Nt, dt = p.Nx, p.Ny, p.Nt, p.dt
    ops = make_ops_2d(p)
    Au, Bu = ops['u']; AC, BC = ops['C']
    X, Y = p.XY
    q = p.w1 + p.w2 * ((X - p.xs)**2 + (Y - p.ys)**2)
    pu = np.zeros((Nt + 1, Nx, Ny))
    pC = np.zeros((Nt + 1, Nx, Ny))
    pS = np.zeros((Nt + 1, Nx, Ny))
    zC = np.zeros((Nt,     Nx, Ny))
    for n in range(Nt - 1, -1, -1):
        un, Cn, Sn = u[n], C[n], S[n]
        gS  = g_fun(Sn, p.gform)
        gpS = gp_fun(Sn, p.gform)
        zu = apply_sym_2d(pu[n + 1], 1.0 / Au)
        zc = apply_sym_2d(pC[n + 1], 1.0 / AC)
        zC[n] = zc
        pu[n] = (2 * dt * q * un + apply_sym_2d(zu, Bu) + dt * (-p.a + fp_fun(un, p) - p.k * gS * Cn) * zu)
        pC[n] = (apply_sym_2d(zc, BC) - dt * p.gamma * zc - dt * p.k * gS * un * zu + dt * p.alpha * pS[n + 1])
        pS[n] = (2 * dt * p.w3 * Sn + (1 - dt * p.beta) * pS[n + 1] - dt * p.k * gpS * Cn * un * zu)
    return pu, pC, pS, zC

def gradient_2d(W, p):
    u, C, S = forward_2d(W, p)
    pu, pC, pS, zC = adjoint_2d(W, u, C, S, p)
    return p.dt * p.dx * p.dy * (p.eps * W + zC), cost_2d(W, u, S, p)

def save_and_copy(fig, filename):
    p1 = os.path.join(OUT_DIR, filename)
    fig.savefig(p1, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved figure: {filename}")

# =========================================================================
# 1. Figure 1: Stimulus & DCT Eigenvalue Spectrum
# =========================================================================
print("Generating Figure 1: Stimulus and DCT Spectral Eigenvalues...")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
X, Y = p.XY
im0 = axes[0].pcolormesh(p.y, p.x, stim_profile_2d(p), shading='auto', cmap='magma')
axes[0].set_title(r"2D Stimulus $I_s(x,y) = I_0 \exp(-[(x-x_s)^2+(y-y_s)^2]/2\sigma^2)$")
axes[0].set_xlabel('y')
axes[0].set_ylabel('x')
plt.colorbar(im0, ax=axes[0], label='Amplitude')

lam2d = neumann_eigs_2d(p)
im1 = axes[1].pcolormesh(np.arange(p.Ny), np.arange(p.Nx), -lam2d, shading='auto', cmap='viridis')
axes[1].set_title(r"2D DCT Spectral Eigenvalue Magnitude $-\Lambda_{k,\ell}$")
axes[1].set_xlabel(r"Wavenumber $\ell$ (along $y$)")
axes[1].set_ylabel(r"Wavenumber $k$ (along $x$)")
plt.colorbar(im1, ax=axes[1], label=r"$-\Lambda_{k,\ell}$")
save_and_copy(fig, "fig_1_stimulus_and_spectrum.png")

# =========================================================================
# 2. Figure 2: Gradient Verification (Taylor Remainder Test)
# =========================================================================
print("Running Taylor remainder gradient test...")
p_test = replace(p, Nx=12, Ny=12, Nt=30, T=2.0, ton=0.2, toff=1.2)
rng = np.random.default_rng(10)
Wt = rng.uniform(0.5, 2.0, (p_test.Nt, p_test.Nx, p_test.Ny))
dW = rng.standard_normal((p_test.Nt, p_test.Nx, p_test.Ny))

grad_t, J0 = gradient_2d(Wt, p_test)
adj_dd = (grad_t * dW).sum()

def J_val(W_in):
    u_, _, S_ = forward_2d(W_in, p_test)
    return cost_2d(W_in, u_, S_, p_test)

fd_step = 1e-4
fd_dd = (J_val(Wt + fd_step * dW) - J_val(Wt - fd_step * dW)) / (2 * fd_step)
rel_err_fd = abs(adj_dd - fd_dd) / abs(adj_dd)

etas = np.array([1e-1, 5e-2, 2.5e-2, 1.25e-2, 6.25e-3, 3.125e-3])
rem = np.array([abs(J_val(Wt + eta * dW) - J0 - eta * adj_dd) for eta in etas])
slopes = np.log2(rem[:-1] / rem[1:])
print(f"FD vs Adjoint relative error: {rel_err_fd:.3e}")
print(f"Taylor remainder observed slopes: {slopes.round(3)} (ideal is 2.0)")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.loglog(etas, rem, 'o-', color='#1f77b4', lw=2, label=r'Adjoint Taylor remainder $|J(W+\eta \delta W) - J(W) - \eta \langle \nabla J, \delta W \rangle|$')
ax.loglog(etas, rem[0] * (etas / etas[0])**2, 'k--', lw=1.5, label=r'Theoretical slope 2 ($\mathcal{O}(\eta^2)$)')
ax.set_xlabel(r'Perturbation scale $\eta$')
ax.set_ylabel('Remainder magnitude')
ax.set_title(f'2D Discrete Adjoint Verification\nFD Rel Error = {rel_err_fd:.2e}, Slopes: {list(slopes.round(2))}')
ax.legend(framealpha=0.9)
save_and_copy(fig, "fig_2_gradient_taylor_test.png")

# =========================================================================
# 3. Figure 3: Baseline Simulation (W=0)
# =========================================================================
print("Simulating uncontrolled baseline (W=0)...")
W_zero = np.zeros((p.Nt, p.Nx, p.Ny))
u_base, C_base, S_base = forward_2d(W_zero, p)
J_base = cost_2d(W_zero, u_base, S_base, p)
print(f"Baseline: peak u = {u_base.max():.4f}, final u max = {u_base[-1].max():.4f}, cost J = {J_base:.5f}")

t_snaps = [int(p.Nt * 0.15), int(p.Nt * 0.35), int(p.Nt * 0.55), int(p.Nt * 0.85)]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
umax_b = u_base.max()
for i, ti in enumerate(t_snaps):
    im = axes[i].pcolormesh(p.y, p.x, u_base[ti], shading='auto', cmap='hot', vmin=0, vmax=umax_b)
    axes[i].set_title(f"Baseline $u$, $t={p.t[ti]:.2f}$ s")
    axes[i].set_xlabel('y')
    axes[i].set_ylabel('x')
    plt.colorbar(im, ax=axes[i])
fig.suptitle(r"Uncontrolled Nociceptive Dynamics $u(x,y,t)$ ($W \equiv 0$)", fontsize=13, y=1.03)
save_and_copy(fig, "fig_3_baseline_dynamics.png")

# =========================================================================
# 4. Optimal Control via L-BFGS-B
# =========================================================================
print("Solving 2D Optimal Control Problem with L-BFGS-B...")
sc = 1.0 / (p.dt * p.dx * p.dy)
eval_ctr = [0]
def fun_and_grad(x_flat):
    W_curr = x_flat.reshape(p.Nt, p.Nx, p.Ny)
    grad_curr, J_curr = gradient_2d(W_curr, p)
    eval_ctr[0] += 1
    if eval_ctr[0] % 10 == 0:
        print(f"  Iteration/Eval {eval_ctr[0]:3d}: cost J = {J_curr:.5f}")
    return float(J_curr * sc), (grad_curr * sc).ravel()

W_init = np.full((p.Nt, p.Nx, p.Ny), 0.5)
t_opt0 = time.time()
res = minimize(
    fun_and_grad,
    W_init.ravel(),
    jac=True,
    method='L-BFGS-B',
    bounds=[(0.0, p.Wmax)] * (p.Nt * p.Nx * p.Ny),
    options=dict(maxiter=80, ftol=1e-12, gtol=1e-8)
)
opt_time = time.time() - t_opt0
W_opt = res.x.reshape(p.Nt, p.Nx, p.Ny)
u_opt, C_opt, S_opt = forward_2d(W_opt, p)
J_opt = cost_2d(W_opt, u_opt, S_opt, p)
cost_reduction = 100 * (1 - J_opt / J_base)
print(f"Optimization finished in {opt_time:.2f} s: {res.nit} iterations, message: {res.message}")
print(f"Cost: Baseline J = {J_base:.5f} --> Optimal J = {J_opt:.5f} (Reduction: {cost_reduction:.1f}%)")
print(f"Peak activity: Baseline = {u_base.max():.4f} --> Optimal = {u_opt.max():.4f}")

# =========================================================================
# 5. Figure 4: Comprehensive Comparison (Baseline vs Optimal)
# =========================================================================
print("Generating Figure 4: Comprehensive Baseline vs Optimal Analysis...")
fig = plt.figure(figsize=(16, 12))
gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.38, wspace=0.32)

# Row 0: Optimal activity field u(x,y,t)
for col, ti in enumerate(t_snaps):
    ax = fig.add_subplot(gs[0, col])
    im = ax.pcolormesh(p.y, p.x, u_opt[ti], shading='auto', cmap='hot', vmin=0, vmax=umax_b)
    ax.set_title(f"$u_{{opt}}(x,y)$ at $t={p.t[ti]:.2f}$ s")
    ax.set_xlabel('y')
    ax.set_ylabel('x')
    plt.colorbar(im, ax=ax)

# Row 1: Optimal control W(x,y,t) + control footprint
for col, ti in enumerate(t_snaps[:3]):
    ax = fig.add_subplot(gs[1, col])
    im = ax.pcolormesh(p.y, p.x, W_opt[ti], shading='auto', cmap='Blues', vmin=0, vmax=p.Wmax)
    ax.set_title(f"$W_{{opt}}(x,y)$ at $t={p.t[ti]:.2f}$ s")
    ax.set_xlabel('y')
    ax.set_ylabel('x')
    plt.colorbar(im, ax=ax)

ax_fp = fig.add_subplot(gs[1, 3])
fp = p.dt * W_opt.sum(axis=0)
im_fp = ax_fp.pcolormesh(p.y, p.x, fp, shading='auto', cmap='cividis')
ax_fp.set_title(r"Total Dose Footprint $\int_0^T W\,dt$")
ax_fp.set_xlabel('y')
ax_fp.set_ylabel('x')
plt.colorbar(im_fp, ax=ax_fp)

# Row 2: Metrics over time
ax_u = fig.add_subplot(gs[2, 0:2])
ax_u.plot(p.t, u_base.max(axis=(1,2)), 'r-', lw=2.2, label=r'Baseline $\max_{x,y} u$')
ax_u.plot(p.t, u_opt.max(axis=(1,2)), 'b-', lw=2.2, label=r'Optimal $\max_{x,y} u$')
ax_u.axvline(p.ton, color='gray', ls=':', label=r'Stimulus $t_{on}$')
ax_u.axvline(p.toff, color='gray', ls='--', label=r'Stimulus $t_{off}$')
ax_u.set_xlabel('Time $t$ (s)')
ax_u.set_ylabel('Peak activity')
ax_u.set_title('Spatiotemporal Peak Pain Suppression')
ax_u.legend(loc='upper right')

ax_w = fig.add_subplot(gs[2, 2])
total_dose_t = p.dx * p.dy * W_opt.sum(axis=(1,2))
ax_w.plot(p.t[:-1], total_dose_t, color='#2ca02c', lw=2)
ax_w.set_xlabel('Time $t$ (s)')
ax_w.set_ylabel(r'$\iint W(x,y,t)\,dx\,dy$')
ax_w.set_title('Spatially Integrated Control Effort')

ax_s = fig.add_subplot(gs[2, 3])
ax_s.plot(p.t, S_base.max(axis=(1,2)), 'r--', lw=1.8, label=r'Baseline $S$')
ax_s.plot(p.t, S_opt.max(axis=(1,2)), 'purple', lw=2, label=r'Optimal $S$')
ax_s.set_xlabel('Time $t$ (s)')
ax_s.set_ylabel(r'Fatigue $\max_{x,y} S$')
ax_s.set_title('Inhibitory Fatigue Evolution')
ax_s.legend()

fig.suptitle(f"2D PDE-Constrained Optimal Control Results (Cost Reduction: {cost_reduction:.1f}%)", fontsize=14, fontweight='bold', y=1.01)
save_and_copy(fig, "fig_4_optimal_control_summary.png")

print("All figures successfully produced and saved!")
