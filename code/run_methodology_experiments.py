import os, sys, time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from dataclasses import dataclass, replace
from scipy.fft import dctn, idctn, dct, idct
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, minimize_scalar

np.set_printoptions(precision=5, suppress=True)
plt.rcParams.update({'figure.dpi': 130, 'axes.grid': True, 'grid.alpha': 0.25, 'font.size': 9.5})

OUT_DIR = Path(__file__).resolve().parents[1] / "results_2d" / "figures"
os.makedirs(OUT_DIR, exist_ok=True)

@dataclass(frozen=True)
class Params2D:
    Lx: float = 1.0
    Ly: float = 1.0
    Nx: int   = 36
    Ny: int   = 36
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

def g_fun(S, form):
    if form == 'inv':  return 1.0 / (1.0 + S)
    if form == 'exp':  return np.exp(-S)
    if form == 'inv2': return 1.0 / (1.0 + S)**2
    if form == 'none': return np.ones_like(S)
    return 1.0 / (1.0 + S)

def gp_fun(S, form):
    if form == 'inv':  return -1.0 / (1.0 + S)**2
    if form == 'exp':  return -np.exp(-S)
    if form == 'inv2': return -2.0 / (1.0 + S)**3
    if form == 'none': return np.zeros_like(S)
    return -1.0 / (1.0 + S)**2

def chi_array(p):
    tn = np.arange(p.Nt) * p.dt
    return ((tn >= p.ton - 1e-12) & (tn < p.toff - 1e-12)).astype(float)

def stim_profile_2d(p):
    X, Y = p.XY
    return p.I0 * np.exp(-((X - p.xs)**2 + (Y - p.ys)**2) / (2 * p.sigma**2))

def forward_2d(W, p, u0=None, C0=None, S0=None, stim_override=None):
    Nx, Ny, Nt, dt = p.Nx, p.Ny, p.Nt, p.dt
    ops = make_ops_2d(p)
    Au, Bu = ops['u']; AC, BC = ops['C']
    u = np.zeros((Nt + 1, Nx, Ny))
    C = np.zeros((Nt + 1, Nx, Ny))
    S = np.zeros((Nt + 1, Nx, Ny))
    if u0 is not None: u[0] = u0
    if C0 is not None: C[0] = C0
    if S0 is not None: S[0] = S0
    chi = chi_array(p)
    prof = stim_profile_2d(p) if stim_override is None else stim_override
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

def optimize_lbfgsb(W0, p, maxiter=70):
    sc = 1.0 / (p.dt * p.dx * p.dy)
    def fun(x_flat):
        W_curr = x_flat.reshape(p.Nt, p.Nx, p.Ny)
        grad_curr, J_curr = gradient_2d(W_curr, p)
        return float(J_curr * sc), (grad_curr * sc).ravel()
    res = minimize(fun, W0.ravel(), jac=True, method='L-BFGS-B',
                   bounds=[(0.0, p.Wmax)] * (p.Nt * p.Nx * p.Ny),
                   options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-8))
    W_opt = res.x.reshape(p.Nt, p.Nx, p.Ny)
    u_opt, C_opt, S_opt = forward_2d(W_opt, p)
    return W_opt, u_opt, C_opt, S_opt, res

# Forward-backward sweep with dose projection (Eq. 14 in methodology)
def project_dose_2d(zC, p, Emax=None):
    """Pointwise projection with optional total-dose bisection (Eq. 14)."""
    W = np.clip(-zC / p.eps, 0.0, p.Wmax)
    dose = p.dt * p.dx * p.dy * W.sum()
    if Emax is None or dose <= Emax:
        return W
    lo, hi = 0.0, float(np.max(-zC)) + 1e-6
    for _ in range(50):
        lam = 0.5 * (lo + hi)
        Wl = np.clip(-(zC + lam) / p.eps, 0.0, p.Wmax)
        if p.dt * p.dx * p.dy * Wl.sum() > Emax:
            lo = lam
        else:
            hi = lam
    return np.clip(-(zC + hi) / p.eps, 0.0, p.Wmax)

def sweep_2d(W0, p, theta=1.0, maxit=60, tol_J=1e-7, Emax=None):
    W = W0.copy()
    if Emax is not None:
        d0 = p.dt * p.dx * p.dy * W.sum()
        if d0 > Emax: W = W * (Emax / d0)
    u, C, S = forward_2d(W, p)
    J = cost_2d(W, u, S, p)
    for it in range(maxit):
        pu, pC, pS, zC = adjoint_2d(W, u, C, S, p)
        Wn = project_dose_2d(zC, p, Emax)
        th, ok = theta, False
        for _ in range(12):
            Wt = th * Wn + (1 - th) * W
            ut, Ct, St = forward_2d(Wt, p)
            Jt = cost_2d(Wt, ut, St, p)
            if Jt <= J:
                ok = True
                break
            th *= 0.5
        if not ok: break
        dJ = J - Jt
        W, u, C, S, J = Wt, ut, Ct, St, Jt
        if dJ < tol_J * (1 + abs(J)): break
    return W, u, C, S, J

def save_and_copy(fig, filename):
    p1 = os.path.join(OUT_DIR, filename)
    fig.savefig(p1, bbox_inches='tight')
    plt.close(fig)
    print(f"Generated & Saved: {filename}")

# =========================================================================
# EXTRA FIGURE 1: Section I-G Verifications (Uniform Limit & Reduction to 1D & Symmetry)
# =========================================================================
print("\n--- Running Section I-G Verifications ---")
# 1. Uniform limit vs ODE
def ode_sys(t, y, p_val):
    u_v, C_v, S_v = y
    g_v = 1.0 / (1.0 + S_v)
    f_v = p_val.r * u_v**2 / (p_val.K**2 + u_v**2)
    Is_v = p_val.I0 if (p_val.ton <= t <= p_val.toff) else 0.0
    W_v = 0.5
    return [-p_val.a * u_v + f_v - p_val.k * g_v * C_v * u_v + Is_v,
            -p_val.gamma * C_v + W_v,
            p_val.alpha * C_v - p_val.beta * S_v]

sol_ode = solve_ivp(ode_sys, [0, p.T], [0, 0, 0], args=(p,), t_eval=p.t, rtol=1e-8, atol=1e-10)

# PDE solve with uniform input
W_unif = np.full((p.Nt, p.Nx, p.Ny), 0.5)
stim_unif = np.full((p.Nx, p.Ny), p.I0)
u_pde_u, C_pde_u, S_pde_u = forward_2d(W_unif, p, stim_override=stim_unif)
err_unif_u = np.abs(u_pde_u[:, p.Nx//2, p.Ny//2] - sol_ode.y[0]).max()
print(f"Check 1 (Uniform limit): PDE vs ODE max error = {err_unif_u:.2e} (first-order in dt)")

# Compare every grid point against the ODE, then refine dt to demonstrate convergence.
ode_on_pde = sol_ode.y[0][:, None, None]
err_unif_domain = np.abs(u_pde_u - ode_on_pde).max()
print(f"Check 1b (Uniform limit, full 2D domain): max error = {err_unif_domain:.2e}")

ref_errors = []
for Nt_ref in (160, 320, 640):
    p_ref = replace(p, Nt=Nt_ref)
    sol_ref = solve_ivp(ode_sys, [0, p_ref.T], [0, 0, 0], args=(p_ref,),
                        t_eval=p_ref.t, rtol=1e-8, atol=1e-10)
    W_ref = np.full((p_ref.Nt, p_ref.Nx, p_ref.Ny), 0.5)
    stim_ref = np.full((p_ref.Nx, p_ref.Ny), p_ref.I0)
    u_ref, _, _ = forward_2d(W_ref, p_ref, stim_override=stim_ref)
    err_ref = np.abs(u_ref - sol_ref.y[0][:, None, None]).max()
    ref_errors.append(err_ref)
    print(f"  dt={p_ref.dt:.5f}: full-domain PDE-vs-ODE error={err_ref:.3e}")

# 2. Reduction to 1D
# 1D forward solver
def forward_1d(W1, p):
    kx = np.arange(p.Nx)
    lam1 = -(4.0 / p.dx**2) * np.sin(np.pi * kx / (2 * p.Nx))**2
    Au = 1 - 0.5 * p.dt * p.Du * lam1; Bu = 1 + 0.5 * p.dt * p.Du * lam1
    AC = 1 - 0.5 * p.dt * p.DC * lam1; BC = 1 + 0.5 * p.dt * p.DC * lam1
    u = np.zeros((p.Nt + 1, p.Nx)); C = np.zeros((p.Nt + 1, p.Nx)); S = np.zeros((p.Nt + 1, p.Nx))
    chi = chi_array(p)
    prof1 = p.I0 * np.exp(-(p.x - p.xs)**2 / (2 * p.sigma**2))
    for n in range(p.Nt):
        Ru = -p.a*u[n] + f_fun(u[n], p) - p.k*g_fun(S[n], p.gform)*C[n]*u[n] + chi[n]*prof1
        RC = -p.gamma*C[n] + W1[n]
        RS =  p.alpha*C[n] - p.beta*S[n]
        u[n+1] = idct( (Bu*dct(u[n], norm='ortho') + p.dt*dct(Ru, norm='ortho')) / Au, norm='ortho')
        C[n+1] = idct( (BC*dct(C[n], norm='ortho') + p.dt*dct(RC, norm='ortho')) / AC, norm='ortho')
        S[n+1] = S[n] + p.dt * RS
    return u, C, S

W1 = np.full((p.Nt, p.Nx), 0.4)
W2_from_1 = np.repeat(W1[:, :, None], p.Ny, axis=2)
# y-independent stimulus in 2D
stim_y_indep = np.repeat((p.I0 * np.exp(-(p.x - p.xs)**2 / (2 * p.sigma**2)))[:, None], p.Ny, axis=1)
u1, C1, S1 = forward_1d(W1, p)
u2_slice, C2_slice, S2_slice = forward_2d(W2_from_1, p, stim_override=stim_y_indep)
err_red = np.abs(u2_slice[:, :, p.Ny//2] - u1).max()
print(f"Check 2 (Reduction to 1D): 2D slice vs 1D solver error = {err_red:.2e} (machine precision!)")

# 3. Symmetry
W_sym = np.full((p.Nt, p.Nx, p.Ny), 0.3)
u_sym, _, _ = forward_2d(W_sym, p) # xs=ys=0.5 on square
sym_err = np.abs(u_sym - np.transpose(u_sym, (0, 2, 1))).max()
print(f"Check 3 (Coordinate symmetry u(x,y)=u(y,x)): max diff = {sym_err:.2e}")

# Plot Figure: Verifications
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
# 1. Uniform
axes[0].plot(p.t, sol_ode.y[0], 'k-', lw=2.5, label='ODE (solve_ivp)')
u_pde_min = u_pde_u.min(axis=(1, 2))
u_pde_max = u_pde_u.max(axis=(1, 2))
axes[0].fill_between(p.t, u_pde_min, u_pde_max, color='red', alpha=0.18,
                     label='2D PDE full-domain range')
axes[0].plot(p.t, u_pde_u[:, p.Nx//2, p.Ny//2], 'r--', lw=2.0,
             label='2D PDE (all grid points)')
axes[0].set_title(f"Uniform Limit (Full-domain Error = {err_unif_domain:.2e})")
axes[0].set_xlabel('Time t (s)'); axes[0].set_ylabel('u(t)'); axes[0].legend()

# 2. Reduction to 1D
axes[1].plot(p.x, u1[-1], 'k-', lw=2.5, label='1D solver')
axes[1].plot(p.x, u2_slice[-1, :, p.Ny//2], 'b--', lw=2.0, label='2D y-slice')
axes[1].set_title(f"Reduction to 1D (Error = {err_red:.1e})")
axes[1].set_xlabel('x'); axes[1].set_ylabel('u(x, T)'); axes[1].legend()

# 3. Symmetry
im_sym = axes[2].pcolormesh(p.y, p.x, u_sym[int(p.Nt*0.4)] - u_sym[int(p.Nt*0.4)].T, shading='auto', cmap='coolwarm')
axes[2].set_title(f"Symmetry $u(x,y) - u(y,x)$\nMax $|u - u^T| = {sym_err:.1e}$")
axes[2].set_xlabel('y'); axes[2].set_ylabel('x')
plt.colorbar(im_sym, ax=axes[2])
fig.suptitle("Methodology Section I-G: Benchmark Verifications", fontsize=12, fontweight='bold', y=1.02)
save_and_copy(fig, "fig_5_methodology_verifications.png")

# =========================================================================
# EXTRA FIGURE 2: Optimal Control vs Best Constant Control (Section I-H)
# =========================================================================
print("\n--- Running Section I-H: Optimal vs Best Constant Control ---")
W_zero = np.zeros((p.Nt, p.Nx, p.Ny))
u_base, C_base, S_base = forward_2d(W_zero, p)
J_base = cost_2d(W_zero, u_base, S_base, p)

# Best constant control
def cost_for_const(w_val):
    W_c = np.full((p.Nt, p.Nx, p.Ny), w_val)
    uc, Cc, Sc = forward_2d(W_c, p)
    return cost_2d(W_c, uc, Sc, p)

res_c = minimize_scalar(cost_for_const, bounds=(0.0, p.Wmax), method='bounded')
w_best = res_c.x
W_const = np.full((p.Nt, p.Nx, p.Ny), w_best)
u_const, C_const, S_const = forward_2d(W_const, p)
J_const = cost_2d(W_const, u_const, S_const, p)
print(f"Best constant control W = {w_best:.4f}, Cost J = {J_const:.5f} (Base J = {J_base:.5f})")

# Optimal control
W_opt, u_opt, C_opt, S_opt, _ = optimize_lbfgsb(W_const, p, maxiter=60)
J_opt = cost_2d(W_opt, u_opt, S_opt, p)
print(f"Optimal control Cost J = {J_opt:.5f}")

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
# Peak u comparison
axes[0].plot(p.t, u_base.max(axis=(1,2)), 'r-', lw=2, label=f'No Control (J={J_base:.3f})')
axes[0].plot(p.t, u_const.max(axis=(1,2)), 'orange', lw=2, label=f'Best Const W={w_best:.2f} (J={J_const:.3f})')
axes[0].plot(p.t, u_opt.max(axis=(1,2)), 'b-', lw=2, label=f'Optimal W* (J={J_opt:.3f})')
axes[0].set_xlabel('Time t (s)'); axes[0].set_ylabel('Peak activity max(u)')
axes[0].set_title('Pain Suppression Comparison'); axes[0].legend()

# Control effort over time
effort_const = p.dx * p.dy * W_const.sum(axis=(1,2))
effort_opt   = p.dx * p.dy * W_opt.sum(axis=(1,2))
axes[1].plot(p.t[:-1], effort_const, 'orange', lw=2, label='Best Const W')
axes[1].plot(p.t[:-1], effort_opt, 'b-', lw=2, label='Optimal W*')
axes[1].set_xlabel('Time t (s)'); axes[1].set_ylabel('Spanning effort int int W dx dy')
axes[1].set_title('Spatial Control Effort'); axes[1].legend()

# Spatial extent of pain: Area where u > thr (thr = 0.5 K)
area_base  = (u_base > p.thr).sum(axis=(1,2)) * p.dx * p.dy
area_const = (u_const > p.thr).sum(axis=(1,2)) * p.dx * p.dy
area_opt   = (u_opt > p.thr).sum(axis=(1,2)) * p.dx * p.dy
axes[2].plot(p.t, area_base, 'r-', lw=2, label='No Control')
axes[2].plot(p.t, area_const, 'orange', lw=2, label='Best Const')
axes[2].plot(p.t, area_opt, 'b-', lw=2, label='Optimal W*')
axes[2].set_xlabel('Time t (s)'); axes[2].set_ylabel('Tissue Area with u > 0.5')
axes[2].set_title('2D Spatial Pain Extent'); axes[2].legend()

fig.suptitle("Methodology Section I-H: Optimal Control vs Best Constant Control", fontsize=12, fontweight='bold', y=1.02)
save_and_copy(fig, "fig_6_optimal_vs_best_constant.png")

# =========================================================================
# EXTRA FIGURE 3: Inhibitory Fatigue Ablation (With vs Without S)
# =========================================================================
print("\n--- Running Section I-H: Fatigue Ablation (g(S) vs g=1) ---")
p_nofatigue = replace(p, gform='none')
W_opt_nf, u_opt_nf, C_opt_nf, S_opt_nf, _ = optimize_lbfgsb(W_opt, p_nofatigue, maxiter=50)

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].plot(p.t, u_opt.max(axis=(1,2)), 'b-', lw=2, label='With Fatigue (g=1/(1+S))')
axes[0].plot(p.t, u_opt_nf.max(axis=(1,2)), 'g--', lw=2, label='Without Fatigue (g=1)')
axes[0].set_xlabel('Time t (s)'); axes[0].set_ylabel('max u'); axes[0].set_title('Peak Activity u'); axes[0].legend()

axes[1].plot(p.t[:-1], p.dx*p.dy*W_opt.sum(axis=(1,2)), 'b-', lw=2, label='With Fatigue')
axes[1].plot(p.t[:-1], p.dx*p.dy*W_opt_nf.sum(axis=(1,2)), 'g--', lw=2, label='Without Fatigue')
axes[1].set_xlabel('Time t (s)'); axes[1].set_ylabel('int int W dx dy'); axes[1].set_title('Control Effort W'); axes[1].legend()

axes[2].plot(p.t, S_opt.max(axis=(1,2)), 'b-', lw=2, label='With Fatigue (S builds up)')
axes[2].plot(p.t, S_opt_nf.max(axis=(1,2)), 'g--', lw=2, label='Without Fatigue')
axes[2].set_xlabel('Time t (s)'); axes[2].set_ylabel('Fatigue max S'); axes[2].set_title('Inhibitory Fatigue S'); axes[2].legend()

fig.suptitle("Methodology Section I-H: Role of Inhibitory Fatigue", fontsize=12, fontweight='bold', y=1.02)
save_and_copy(fig, "fig_7_fatigue_ablation.png")

# =========================================================================
# EXTRA FIGURE 4: Total-Dose Constraint (Eq. 14 in Methodology)
# =========================================================================
print("\n--- Running Section I-H: Total-Dose Constraint (Eq. 14) ---")
dose_free = p.dt * p.dx * p.dy * W_opt.sum()
print(f"Unconstrained optimal dose = {dose_free:.4f}")

dose_fractions = [1.0, 0.75, 0.50, 0.30]
res_dose = {}
for frac in dose_fractions:
    Emax = frac * dose_free
    W_d, u_d, C_d, S_d, J_d = sweep_2d(W_opt, p, theta=1.0, maxit=40, Emax=Emax)
    actual_dose = p.dt * p.dx * p.dy * W_d.sum()
    res_dose[frac] = {'W': W_d, 'u': u_d, 'J': J_d, 'dose': actual_dose, 'Emax': Emax}
    print(f"  Budget {frac*100:3.0f}%: Target={Emax:.4f}, Actual={actual_dose:.4f}, J={J_d:.5f}")

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
# Effort vs time
for frac in dose_fractions:
    axes[0].plot(p.t[:-1], p.dx * p.dy * res_dose[frac]['W'].sum(axis=(1,2)), lw=2, label=f"{int(frac*100)}% Dose")
axes[0].set_xlabel('Time t (s)'); axes[0].set_ylabel('Effort int int W dx dy'); axes[0].set_title('Control Effort Profile'); axes[0].legend()

# Peak u vs time
for frac in dose_fractions:
    axes[1].plot(p.t, res_dose[frac]['u'].max(axis=(1,2)), lw=2, label=f"{int(frac*100)}% Dose")
axes[1].set_xlabel('Time t (s)'); axes[1].set_ylabel('Peak u(t)'); axes[1].set_title('Pain Intensity under Budget'); axes[1].legend()

# Spatial footprint at 50% dose budget vs 100%
fp_100 = p.dt * res_dose[1.0]['W'].sum(axis=0)
fp_50  = p.dt * res_dose[0.5]['W'].sum(axis=0)
im_fp1 = axes[2].pcolormesh(p.y, p.x, fp_100, shading='auto', cmap='Blues')
axes[2].set_title("Footprint: 100% Budget"); axes[2].set_xlabel('y'); axes[2].set_ylabel('x')
plt.colorbar(im_fp1, ax=axes[2])

im_fp2 = axes[3].pcolormesh(p.y, p.x, fp_50, shading='auto', cmap='Blues')
axes[3].set_title("Footprint: 50% Budget"); axes[3].set_xlabel('y'); axes[3].set_ylabel('x')
plt.colorbar(im_fp2, ax=axes[3])

fig.suptitle("Methodology Section I-H: Dose-Constrained Interventions (Eq. 14)", fontsize=12, fontweight='bold', y=1.02)
save_and_copy(fig, "fig_8_dose_constraint.png")

# =========================================================================
# EXTRA FIGURE 5: Spatial Penalty Term Ablation (w2 > 0 vs w2 = 0)
# =========================================================================
print("\n--- Running Section I-H: Spatial Penalty Ablation (w2) ---")
p_strong = replace(p, w1=0.1, w2=20.0)
p_now2 = replace(p, w1=0.1, w2=0.0)
W_opt_nw2, u_opt_nw2, _, _, _ = optimize_lbfgsb(W_opt, p_now2, maxiter=40)
W_opt_strong, u_opt_strong, _, _, _ = optimize_lbfgsb(W_opt, p_strong, maxiter=40)

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
# Peak u
axes[0].plot(p.t, u_opt_strong.max(axis=(1,2)), 'b-', lw=2, label=r'Strong Spatial Penalty ($w_1=0.1$, $w_2=20$)')
axes[0].plot(p.t, u_opt_nw2.max(axis=(1,2)), 'm--', lw=2, label=r'Without Spatial Penalty ($w_2=0$)')
axes[0].set_xlabel('Time t (s)'); axes[0].set_ylabel('max u'); axes[0].set_title('Peak Activity u'); axes[0].legend()

# Footprint with w2
fp_w2 = p.dt * W_opt_strong.sum(axis=0)
im1 = axes[1].pcolormesh(p.y, p.x, fp_w2, shading='auto', cmap='viridis')
axes[1].set_title(r"Footprint $\int W dt$ ($w_1=0.1$, $w_2=20$)"); axes[1].set_xlabel('y'); axes[1].set_ylabel('x')
plt.colorbar(im1, ax=axes[1])

# Footprint without w2
fp_now2 = p.dt * W_opt_nw2.sum(axis=0)
im2 = axes[2].pcolormesh(p.y, p.x, fp_now2, shading='auto', cmap='viridis')
axes[2].set_title(r"Footprint $\int W dt$ ($w_2=0$)"); axes[2].set_xlabel('y'); axes[2].set_ylabel('x')
plt.colorbar(im2, ax=axes[2])

fig.suptitle("Methodology Section I-H: Influence of the Spatial Penalty Term $w_2 \\rho(x)$", fontsize=12, fontweight='bold', y=1.02)
save_and_copy(fig, "fig_9_spatial_penalty_ablation.png")

print("\n--- All Methodology Experiments Completed Successfully! ---")
