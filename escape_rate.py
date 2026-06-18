import numpy    as np
import pylab    as pl
import pandas   as pd

import multiprocessing  as mp

from measure_escape import estimate_escape_rates

pl.rc('font', size=12)           
pl.rc('axes', titlesize=18, labelsize=22)
pl.rc('xtick', labelsize=18)
pl.rc('ytick', labelsize=18)
pl.rc('legend', fontsize=18)
pl.rc('figure', titlesize=24)

N       = 10000
delta   = 0.01
dt      = 1./10
eps     = 10

#################################################

def A(k):
    return np.array([[-1., k/eps], [1/k/eps, -1.]])

def dev_U(x):
    return x*(x*x - 1)/2

def grad_U_sym(A, x):
    return A.dot(dev_U(x))

def grad_U_asym(kappa, x):
    return np.array([
                        -x[0]*(x[0]*x[0] - 1)/2 + kappa*x[1]/eps,
                        -x[1] + (x[0]*x[0] - 1)/kappa/eps/2
                    ])

def grad_U_main(kappa, x):
    return np.array([
                        -x[0]*(x[0]*x[0] - 1)/2 + (kappa/eps)*(1-x[1]*x[1])/2,
                        -x[1]*(x[1]*x[1] - 1)/2 + (1/eps/kappa)*(1-x[0]*x[0])/2
    ])

def grad_U_sub(kappa, x, omega_1=1., omega_2=1., beta=1./10, x0 = [0.9, 0.5, 0.1]):
    return np.array([
                        -omega_1*x[0] + beta*(x[1] - x0[0])*(x[1]-x0[-1])/kappa,
                        -omega_2*(x[1] - x0[0])*(x[1]-x0[-1])*(x[1]- x0[1]) + beta*kappa*x[0]
    ])

#################################################

# (1) First, factor out the per‐k computation into a standalone function.
def compute_rate_for_k(args):
    k, delta, dt, N, sym, nrep, base_seed = args

    rates = []
    stds = []

    for r in range(nrep):
        np.random.seed(base_seed + r)

        if sym:
            x0 = [1, 1]
            f = lambda x: grad_U_main(k, x)
        else:
            x0 = [0, -0.6]
            f = lambda x: grad_U_sub(
                k, x, omega_1=1., omega_2=1., beta=1./10, x0=[0.6, -0.2, -0.6]
            )

        x = simulation(f, x0=x0, delta=delta, dt=dt, N=N)

        if not sym:
            x -= -0.2

        e1 = estimate_escape_rates(x[:, 0])
        rate = 0.5 * (e1["rate_plus_to_minus"] + e1["rate_minus_to_plus"]) / dt

        # floor to avoid log(0)
        rate = max(rate, 1.0 / (N * dt))

        rates.append(rate)
        stds.append(np.std(x[:, 0]))

    rates = np.array(rates, dtype=float)
    stds = np.array(stds, dtype=float)

    # --- escape-rate uncertainty in log space ---
    log_rates = np.log(rates)
    mu_log = log_rates.mean()
    se_log = log_rates.std(ddof=1) / np.sqrt(nrep) if nrep > 1 else 0.0

    rate_mean = np.exp(mu_log)
    rate_err_low = rate_mean - np.exp(mu_log - se_log)
    rate_err_high = np.exp(mu_log + se_log) - rate_mean

    # --- standard deviation uncertainty in linear space ---
    std_mean = stds.mean()
    std_err = stds.std(ddof=1) / np.sqrt(nrep) if nrep > 1 else 0.0

    return {
        "rate": rate_mean,
        "rate_err_low": rate_err_low,
        "rate_err_high": rate_err_high,
        "std": std_mean,
        "std_err": std_err,
    }

def compute_rate_for_k_dnmt(args):
    k, delta, dt, N, K, base_seed = args

    xm0 = [0, -0.6]
    xp0 = [0, 0.6]

    f = lambda x: grad_U_sub(
        k, x, omega_1=1., omega_2=1., beta=1./10, x0=[0.6, -0.2, -0.6]
    )

    dtm, dtp = [], []

    for r in range(K):
        np.random.seed(base_seed + 2*r)
        xm = simulation(
            f, x0=xm0, delta=delta, dt=dt, N=N,
            add_break=True, pos=1, xb=-0.2, index=1
        )

        np.random.seed(base_seed + 2*r + 1)
        xp = simulation(
            f, x0=xp0, delta=delta, dt=dt, N=N,
            add_break=True, pos=-1, xb=-0.2, index=1
        )

        if len(xm) < N:
            dtm.append(len(xm))
        if len(xp) < N:
            dtp.append(len(xp))

    # Convert first-passage times to rates
    rate_m_samples = 1.0 / (dt * np.array(dtm)) if len(dtm) > 0 else np.array([np.nan])
    rate_p_samples = 1.0 / (dt * np.array(dtp)) if len(dtp) > 0 else np.array([np.nan])

    rate_m = np.nanmean(rate_m_samples)
    rate_p = np.nanmean(rate_p_samples)

    err_m = np.nanstd(rate_m_samples, ddof=1) / np.sqrt(np.sum(~np.isnan(rate_m_samples))) if len(rate_m_samples) > 1 else np.nan
    err_p = np.nanstd(rate_p_samples, ddof=1) / np.sqrt(np.sum(~np.isnan(rate_p_samples))) if len(rate_p_samples) > 1 else np.nan

    return {
        "kappa": k/10,
        "rate_p": rate_p,
        "rate_p_err": err_p,
        "rate_m": rate_m,
        "rate_m_err": err_m
    }

#################################################

def get_linear_fit(x, y):
    C   = np.cov(x,y)
    a   = C[0,1]/C[0,0]
    b   = np.mean(y) - np.mean(x)*a

    return a*x + b

#################################################

def simulation(grad_U, x0=[0,0], delta=0.01, dt=1, N=1000, add_break=False, pos=1., xb=0., index=0):
    x   = np.random.normal(size=(N, 2))*np.sqrt(2.*delta*dt)
    x[0]= x0
    for i in range(N-1):
        x[i+1]  += x[i] + dt*grad_U(x[i])
        if add_break and pos*(x[i+1, index] - xb)>0:
            return x[:i+2]
    
    return x

def quick_test(sym=True):
    if sym:
        x0  = [1,1]
        f1  = lambda x: grad_U_main(0.1*eps, x)   #grad_U_sym(A(1), x)
        f2  = lambda x: grad_U_main(5*eps, x)    #grad_U_sym(A(5*eps), x)
    else:
        x0  = [1,0]
        f1  = lambda x: grad_U_asym(1, x)
        f2  = lambda x: grad_U_asym(5*eps, x)

    x1  = simulation(f1, x0=x0, delta=delta, dt=dt, N=N)
    x2  = simulation(f2, x0=x0, delta=delta, dt=dt, N=N)

    # Create a 2D grid of points
    x = np.linspace(-2, 2, 300)
    if sym:
        y = np.linspace(0.5, 1.5, 300)
    else:
        y = np.linspace(-0.5, 0.5, 300)
    X, Y = np.meshgrid(x, y)

    def f_0(x, y):
        a   = f1(np.array([x, y]))
        return a[0], a[1]

    def f_1(x, y):
        a   = f2(np.array([x, y]))
        return a[0], a[1]

    # Vectorize the user function so it can act on arrays
    vec_f   = np.vectorize(f_0, signature='(),()->(),()')
    U0, V0  = vec_f(X, Y)

    vec_f   = np.vectorize(f_1, signature='(),()->(),()')
    U1, V1  = vec_f(X, Y)

    fig, ax = pl.subplots(2, 2, figsize=(16, 12))
    ax  = ax.flatten()

    ax[0].plot(x1[:,0], x1[:,1], "k.", markersize=1)
    ax[1].plot(x2[:,0], x2[:,1], "k.", markersize=1)

    ax[0].streamplot(X, Y, U0, V0, density=1.1, linewidth=None, color="b")
    ax[1].streamplot(X, Y, U1, V1, density=1.1, linewidth=None, color="b")

    if sym:
        ax[0].plot([-1], [1], "r.", markersize=20)
        ax[0].plot([1], [1], "r.", markersize=20)
        ax[0].axvline(0, color="r", linestyle="--")

        ax[1].plot([-1], [1], "r.", markersize=20)
        ax[1].plot([1], [1], "r.", markersize=20)
        ax[1].axvline(0, color="r", linestyle="--")
    else:
        ax[0].plot([-1], [0], "r.", markersize=20)
        ax[0].plot([1], [0], "r.", markersize=20)
        ax[0].axvline(0, color="r", linestyle="--")

        ax[1].plot([-1], [0], "r.", markersize=20)
        ax[1].plot([1], [0], "r.", markersize=20)
        ax[1].axvline(0, color="r", linestyle="--")

    ax[2].plot(np.arange(N)*dt, x1[:,0], "k-")
    ax[3].plot(np.arange(N)*dt, x2[:,0], "k-")

    ax[0].set_title("$\kappa/\kappa_c = 0.1$", fontsize=30)
    ax[1].set_title("$\kappa/\kappa_c = 5$", fontsize=30)

    ax[2].axhline(1, color = "r")
    ax[3].axhline(1, color = "r")
    ax[2].axhline(-1, color = "r")
    ax[3].axhline(-1, color = "r")
    ax[2].axhline(0, color = "r", linestyle="--")
    ax[3].axhline(0, color = "r", linestyle="--")

    ax[0].set_xlim(-2, 2)
    ax[1].set_xlim(-2, 2)

    ax[2].set_ylim(-1.5, 1.5)
    ax[3].set_ylim(-1.5, 1.5)

    ax[2].set_xlim(0, N*dt)
    ax[3].set_xlim(0, N*dt)

    ax[0].set_xlabel("Reaction")
    ax[1].set_xlabel("Reaction")

    ax[2].set_xlabel("time")
    ax[3].set_xlabel("time")

    ax[0].set_ylabel("Non-Normal Mode")
    ax[1].set_ylabel("Non-Normal Mode")

    ax[2].set_ylabel("Reaction")
    ax[3].set_ylabel("Reaction")

    for a in ax:
        a.grid()

    fig.subplots_adjust(left=0.096, bottom=0.08, right=0.98, top=0.95, wspace=0.2)

def quick_test_dnmt():
    xs      = [0.6, -0.2, -0.6]
    omega   = 1.
    beta    = 1./10

    x0  = [0, xs[-1]]
    f1  = lambda x: grad_U_sub(0.1/beta, x, x0=xs, omega_1=omega, omega_2=omega, beta=beta)
    f2  = lambda x: grad_U_sub(4/beta, x, x0=xs, omega_1=omega, omega_2=omega, beta=beta)

    x1  = simulation(f1, x0=x0, delta=delta/10, dt=dt, N=N)
    x2  = simulation(f2, x0=x0, delta=delta/10, dt=dt, N=N)

    # Create a 2D grid of points
    x = np.linspace(0, 1, 300)
    y = np.linspace(0, 1, 300)
    X, Y = np.meshgrid(x, y)

    def f_0(x, y):
        a   = f1(np.array([(x+y-1)/np.sqrt(2), (x-y)/np.sqrt(2)]))
        return (a[0]+a[1])/np.sqrt(2), (a[0]-a[1])/np.sqrt(2)

    def f_1(x, y):
        a   = f2(np.array([(x+y-1)/np.sqrt(2), (x-y)/np.sqrt(2)]))
        return (a[0]+a[1])/np.sqrt(2), (a[0]-a[1])/np.sqrt(2)

    # Vectorize the user function so it can act on arrays
    vec_f   = np.vectorize(f_0, signature='(),()->(),()')
    U0, V0  = vec_f(X, Y)

    vec_f   = np.vectorize(f_1, signature='(),()->(),()')
    U1, V1  = vec_f(X, Y)

    fig, ax = pl.subplots(2, 2, figsize=(16, 12))
    ax  = ax.flatten()

    y1  = np.array([[x1[:,0] + x1[:,1]], [x1[:,0] - x1[:,1]]]).reshape(2,-1).T/np.sqrt(2) + 0.5
    y2  = np.array([[x2[:,0] + x2[:,1]], [x2[:,0] - x2[:,1]]]).reshape(2,-1).T/np.sqrt(2) + 0.5

    ax[0].plot(y1[:,0], y1[:,1], "k.", markersize=1)
    ax[1].plot(y2[:,0], y2[:,1], "k.", markersize=1)

    ax[0].streamplot(X, Y, U0, V0, density=1.1, linewidth=None, color="b")
    ax[1].streamplot(X, Y, U1, V1, density=1.1, linewidth=None, color="b")

    ax[0].plot([xs[0]/np.sqrt(2) + 0.5], [-xs[0]/np.sqrt(2) + 0.5], "r.", markersize=20)
    ax[0].plot([xs[-1]/np.sqrt(2) + 0.5], [-xs[-1]/np.sqrt(2) + 0.5], "r.", markersize=20)
    ax[0].plot([0, 1], np.array([0,1]) + 0.2*np.sqrt(2), "r--")
    ax[0].plot([0, 1], np.array([1,0]), "b--")

    ax[1].plot([xs[0]/np.sqrt(2) + 0.5], [-xs[0]/np.sqrt(2) + 0.5], "r.", markersize=20)
    ax[1].plot([xs[-1]/np.sqrt(2) + 0.5], [-xs[-1]/np.sqrt(2) + 0.5], "r.", markersize=20)
    ax[1].plot([0, 1], np.array([0,1]) +  0.2*np.sqrt(2), "r--")
    ax[1].plot([0, 1], np.array([1,0]), "b--")

    ax[2].plot(np.arange(N)*dt, x1[:,1], "k-")
    ax[3].plot(np.arange(N)*dt, x2[:,1], "k-")

    ax[0].set_title("$\kappa/\kappa_c = 0.1$", fontsize=30)
    ax[1].set_title("$\kappa/\kappa_c = 4$", fontsize=30)

    ax[2].axhline(xs[0], color = "r")
    ax[3].axhline(xs[0], color = "r")
    ax[2].axhline(xs[-1], color = "r")
    ax[3].axhline(xs[-1], color = "r")
    ax[2].axhline(xs[1], color = "r", linestyle="--")
    ax[3].axhline(xs[1], color = "r", linestyle="--")

    ax[0].set_xlim(0, 1)
    ax[1].set_xlim(0, 1)

    ax[0].set_ylim(0, 1)
    ax[1].set_ylim(0, 1)

    ax[2].set_ylim(-1, 1)
    ax[3].set_ylim(-1, 1)

    ax[2].set_xlim(0, N*dt)
    ax[3].set_xlim(0, N*dt)

    ax[0].set_xlabel("$y_3$")
    ax[1].set_xlabel("$y_3$")

    ax[2].set_xlabel("time")
    ax[3].set_xlabel("time")

    ax[0].set_ylabel("$y_1$")
    ax[1].set_ylabel("$y_1$")

    ax[2].set_ylabel("$z_3$")
    ax[3].set_ylabel("$z_3$")

    for a in ax:
        a.grid()

    fig.subplots_adjust(left=0.096, bottom=0.08, right=0.98, top=0.95, wspace=0.2)

def test_escape_rate(sym=True):
    N = 1000000
    nrep = 10   # change to 10 if runtime is acceptable

    kappa = np.linspace(1, 50, 100)
    tasks = [(k, delta, dt, N, sym, nrep, 10000*i) for i, k in enumerate(kappa)]

    with mp.Pool(processes=10) as pool:
        result = pool.map(compute_rate_for_k, tasks)

    result = pd.DataFrame(
        result,
        columns=["rate", "rate_err_low", "rate_err_high", "std", "std_err"]
    )

    k = kappa / eps

    theory1 = np.exp(-(1./8 - 1./3/eps/eps) / (1.+k*k) / delta)
    C = np.sum(theory1 * result["rate"]) / np.sum(theory1 * theory1)
    print((C * 2 * np.pi)**2)
    theory1 = C * theory1

    fig, ax = pl.subplots(2, 1, figsize=(8, 5), sharex=True)

    # Escape rate with asymmetric error bars for log scale
    ax[0].errorbar(
        k,
        result["rate"],
        yerr=[result["rate_err_low"], result["rate_err_high"]],
        fmt="k.",
        capsize=2,
        elinewidth=1
    )
    ax[0].plot(k, theory1, "r-")

    # Standard deviation with ordinary SEM bars
    ax[1].errorbar(
        k,
        result["std"],
        yerr=result["std_err"],
        fmt="k.",
        capsize=2,
        elinewidth=1
    )

    ax[0].set_yscale("log")
    ax[0].set_ylim(1./N/dt, 0.1)

    ax[1].axhline(np.sqrt(delta), color="k", lw=2, ls='--')
    ax[1].axhline(1, color="k", lw=2, ls='--')

    ax[0].set_ylabel("Escape Rate $\\Gamma$")
    ax[1].set_ylabel("Stand. Dev.")

    for a in ax:
        a.axvline(1, color="k", linestyle="--", lw=2.5)
        a.set_xlim(kappa[0]/eps, kappa[-1]/eps)
        a.grid()

    ax[-1].set_xlabel("Degree of Non-Normality $\\kappa/\\kappa_c$")

    fig.subplots_adjust(left=0.15, bottom=0.167, right=0.97, top=0.93, hspace=0.124)

def test_escape_rate_dnmt():
    N = 100000

    beta = 1./10
    kappa = np.linspace(1./beta/10, 10./beta, 100)
    tasks = [(k, delta/10, dt, N, 20, 20000*i) for i, k in enumerate(kappa)]

    with mp.Pool(processes=10) as pool:
        result = pool.map(compute_rate_for_k_dnmt, tasks)

    result = pd.DataFrame(
        result,
        columns=["kappa", "rate_p", "rate_p_err", "rate_m", "rate_m_err"]
    )

    print(result)
    fig, ax = pl.subplots(1, 1, figsize=(8, 3))

    ax.errorbar(
        result["kappa"], result["rate_p"],
        yerr=result["rate_p_err"],
        fmt="k.", capsize=2, elinewidth=1
    )
    ax.errorbar(
        result["kappa"], result["rate_m"],
        yerr=result["rate_m_err"],
        fmt="k+", capsize=2, elinewidth=1
    )

    ax.set_yscale("log")
    ax.set_ylim(1./N/dt, None)

    ax.set_ylabel("Escape Rate $\\Gamma$")
    ax.set_xlabel("Degree of Non-Normality $\\kappa/\\kappa_c$")
    ax.set_xlim(result["kappa"].min(), result["kappa"].max())
    ax.grid()

    fig.subplots_adjust(left=0.15, bottom=0.14, right=0.98, top=0.95, wspace=0.2)

if __name__ == "__main__":
    np.random.seed(505)

    #quick_test(sym=True)
    test_escape_rate(sym=True)

    #quick_test(sym=False)
    #test_escape_rate(sym=False)

    #quick_test_dnmt()
    #test_escape_rate_dnmt()

    pl.show()
    


