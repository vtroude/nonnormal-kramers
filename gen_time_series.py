import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "axes.labelsize": 16,   # x/y axis labels
    "xtick.labelsize": 14,   # x tick labels
    "ytick.labelsize": 14,   # y tick labels
    "axes.titlesize": 16,   # subplot titles
    "legend.fontsize": 14, # legend
    "font.size": 14,       # default text size
})

# ============================================================
# Non-normal double-well model used for Figure 1
#
# phi(u) = (omega/8) * u^2 * (u^2 - 2)
# psi(u) = (beta /6) * u * (3 - u^2)
#
# d x = [ -(omega/2) x (x^2 - 1) + kappa * (beta/2)(1 - y^2) ] dt + sqrt(2 delta) dW_x
# d y = [ -(omega/2) y (y^2 - 1) + kappa^{-1} * (beta/2)(1 - x^2) ] dt + sqrt(2 delta) dW_y
#
# Numerical scheme: Euler-Maruyama with dt = 0.1
# ============================================================

def drift(x, y, omega, beta, kappa):
    fx = -0.5 * omega * x * (x**2 - 1.0) + 0.5 * kappa * beta * (1.0 - y**2)
    fy = -0.5 * omega * y * (y**2 - 1.0) + 0.5 * (beta / kappa) * (1.0 - x**2)
    return fx, fy

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def smooth_ramp(t, t0, t1, v0, v1, log10=False):
    """C1 smooth interpolation from v0 to v1 on [t0, t1]."""
    t_  = (t - t0) / (t1 - t0)
    s   = sigmoid(30.0 * (t_ - 0.5))

    if log10:
        return 10**(np.log10(v1)*s + np.log10(v0)*(1.0 - s))
    
    return v1 * s + v0 * (1.0 - s)

def simulate_time_dependent(
    T=6000.0,
    dt=0.1,
    omega=1.0,
    delta=0.01,
    x0=-1.0,
    y0=-1.0,
    beta_func=None,
    kappa_func=None,
    seed=0
):
    rng = np.random.default_rng(seed)
    n = int(T / dt)
    t = np.arange(n + 1) * dt

    x = np.empty(n + 1)
    y = np.empty(n + 1)
    beta_vals = np.empty(n + 1)
    kappa_vals = np.empty(n + 1)
    kappac_vals = np.empty(n + 1)

    x[0] = x0
    y[0] = y0

    noise_scale = np.sqrt(2.0 * delta * dt)

    for i in range(n):
        ti = t[i]
        beta = beta_func(ti)
        kappa = kappa_func(ti)

        fx, fy = drift(x[i], y[i], omega=omega, beta=beta, kappa=kappa)

        x[i + 1] = x[i] + fx * dt + noise_scale * rng.normal()
        y[i + 1] = y[i] + fy * dt + noise_scale * rng.normal()

        beta_vals[i] = beta
        kappa_vals[i] = kappa
        kappac_vals[i] = omega / beta

    beta_vals[-1] = beta_func(t[-1])
    kappa_vals[-1] = kappa_func(t[-1])
    kappac_vals[-1] = omega / beta_vals[-1]

    return t, x, y, beta_vals, kappa_vals, kappac_vals


# ============================================================
# Parameters
# ============================================================

omega = 1.0
delta = 0.01
dt = 0.1
T = 6000.0

# Transition window
t0 = 2000.0
t1 = 4000.0
t_cross = 0.5 * (t0 + t1)

# ============================================================
# TOP PANEL: criticality
# fixed kappa = 1
# vary beta so that kappac = omega/beta crosses 1
# ============================================================

kappa_top_fixed = 1.0
kappac_top_start = 3.
kappac_top_end   = 1./3

beta_top_start = omega / kappac_top_start
beta_top_end   = omega / kappac_top_end

def beta_top_func(t):
    return smooth_ramp(t, 0, T, beta_top_start, beta_top_end, log10=True)

def kappa_top_func(t):
    return kappa_top_fixed

t_top, x_top, y_top, beta_top, kappa_top, kappac_top = simulate_time_dependent(
    T=T,
    dt=dt,
    omega=omega,
    delta=delta,
    x0=-1.0,
    y0=-1.0,
    beta_func=beta_top_func,
    kappa_func=kappa_top_func,
    seed=1
)

# Right-axis variable for top: threshold crossed at 0
top_control = kappac_top - 1.0

# ============================================================
# BOTTOM PANEL: pseudo-criticality
# fixed kappac > 1
# vary kappa through kappac
# ============================================================

kappac_bottom_fixed = 10.0
beta_bottom_fixed = omega / kappac_bottom_fixed

kappa_bottom_start = 5.0
kappa_bottom_end   = 20.0

def beta_bottom_func(t):
    return beta_bottom_fixed

def kappa_bottom_func(t):
    return kappac_bottom_fixed*smooth_ramp(t, 0, T, kappa_bottom_start/kappac_bottom_fixed, kappa_bottom_end/kappac_bottom_fixed, log10=True)

t_bot, x_bot, y_bot, beta_bot, kappa_bot, kappac_bot = simulate_time_dependent(
    T=T,
    dt=dt,
    omega=omega,
    delta=delta,
    x0=-1.0,
    y0=-1.0,
    beta_func=beta_bottom_func,
    kappa_func=kappa_bottom_func,
    seed=2
)

# Right-axis variable for bottom: threshold crossed at 0
bottom_control = kappa_bot / kappac_bottom_fixed

# ============================================================
# Helper to make 0 on right axis align nicely with the vertical threshold crossing
# (0 is on the y-scale of the control curve, not on the x time-axis of course)
# ============================================================

def symmetric_ylim_around_zero(values, pad=0.1):
    vmax = np.max(np.abs(values))
    vmax *= (1.0 + pad)
    return -vmax, vmax


# ============================================================
# Plot
# ============================================================

fig, axes = plt.subplots(2, 1, figsize=(8, 4), sharex=True)

# ------------------ TOP: criticality ------------------
ax = axes[0]
ax.plot(t_top*dt, x_top, lw=0.9, label=r"$x(t)$", color="k")
ax.axvline(t_cross*dt, ls='--', lw=2.5, color='k')
ax.axhline(-1.0, ls='--', lw=2.0, color='gray')
ax.axhline(0.0,  ls='--', lw=2.0, color='gray', alpha=0.8)
ax.axhline(1.0,  ls='--', lw=2.0, color='gray')
ax.set_ylabel(r"$x(t)$")
ax.set_ylim(-1.6, 1.6)

ax2 = ax.twinx()
ax2.plot(t_top*dt, kappac_top, lw=1.8, alpha=0.9, color='tab:red')
ax2.axhline(1.0, ls=':', lw=2.0, color='tab:red')
ax2.set_ylabel("$\kappa_c(t)$", color='tab:red')
ax2.tick_params(axis='y', colors='tab:red')
ax2.set_yscale("log")
ax2.set_ylim(0.1, 10)

ax.text(
    0.01, 1.15,
    rf"Criticality: fixed $\kappa=1$, $\kappa_c: {kappac_top_start:.0f}\to {kappac_top_end:.1f}$",
    transform=ax.transAxes, ha='left', va='top'
)

# ------------------ BOTTOM: pseudo-criticality ------------------
ax = axes[1]
ax.plot(t_bot*dt, x_bot, lw=0.9, label=r"$x(t)$", color="k")
ax.axvline(t_cross*dt, ls='--', lw=2.5, color='k')
ax.axhline(-1.0, ls='--', lw=2.0, color='gray')
ax.axhline(0.0,  ls='--', lw=2.0, color='gray', alpha=0.8)
ax.axhline(1.0,  ls='--', lw=2.0, color='gray')
ax.set_ylabel(r"$x(t)$")
ax.set_xlabel("time")
ax.set_ylim(-1.6, 1.6)

ax2 = ax.twinx()
ax2.plot(t_bot*dt, bottom_control, lw=1.8, alpha=0.9, color='tab:red')
ax2.axhline(1.0, ls=':', lw=2.0, color='tab:red')
ax2.set_ylabel("$\kappa(t)/\kappa_c$", color='tab:red')
ax2.tick_params(axis='y', colors='tab:red')
ax2.set_ylim(2.6e-1, 1e1/2.6)
ax2.set_yscale("log")

ax.text(
    0.01, 1.15,
    rf"Pseudo-criticality: fixed $\kappa_c={kappac_bottom_fixed:.0f}$, $\kappa/\kappa_c: {kappa_bottom_start/kappac_bottom_fixed:.1f}\to {kappa_bottom_end/kappac_bottom_fixed:.0f}$",
    transform=ax.transAxes, ha='left', va='top'
)

for ax in axes:
    ax.set_xlim(150, T*dt)

fig.subplots_adjust(left=0.088, bottom=0.14, right=0.88, top=0.925, hspace=0.25)
plt.show()