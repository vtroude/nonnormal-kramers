import numpy    as np
import pylab    as pl

from concurrent.futures import ProcessPoolExecutor

def evolution(n, r, wr, wn, kappa, k0, delta, dt):
    n_  = n - wn*dt*n + r/kappa*dt + np.sqrt(2*dt*delta)*np.random.normal()
    r_  = r - wr*r*(1 - r/k0)*dt + kappa*dt*n + np.sqrt(2*dt*delta)*np.random.normal()

    return n_, r_

def simulation(wr, wn, kappa, k0, delta, dt, N, r_thresh):
    n   = np.zeros(N)
    r   = np.zeros(N)

    for k in range(1, N):
        n[k], r[k] = evolution(n[k-1], r[k-1], wr, wn, kappa, k0, delta, dt)
        if r[k] >= r_thresh:
            return k*dt

    return N*dt

#def mont_carlo(wr, wn, kappa, k0, delta, dt, N, r_thresh, N_sim):
#    t_mean  = np.array([simulation(wr, wn, kappa, k0, delta, dt, N, r_thresh) for _ in range(N_sim)])
#
#    return 1./t_mean.mean()

def single_simulation(args):
    wr, wn, kappa, k0, delta, dt, N, r_thresh = args
    return simulation(wr, wn, kappa, k0, delta, dt, N, r_thresh)


def mont_carlo(wr, wn, kappa, k0, delta, dt, N, r_thresh, N_sim):
    # Pack arguments into tuples for parallelization
    args = (wr, wn, kappa, k0, delta, dt, N, r_thresh)
    with ProcessPoolExecutor(max_workers=14) as executor:
        t_mean = np.array(list(executor.map(single_simulation, [args] * N_sim)))
    
    return 1. / t_mean.mean()

def theroetical_rate(wn, wr, r_thresh, kappa, delta):
    Delta_U     = wr*r_thresh*r_thresh/6

    return np.abs(wr)*np.exp(-Delta_U/delta/(1 + 0.5*kappa*kappa/wn))   # *0.5/np.pi

def fit_renormalization(Gamma, kappa):
    y   = kappa*kappa*np.log(Gamma) - np.log(Gamma[0])
    x   = np.log(Gamma/Gamma[0])
    z   = kappa*kappa - 1

    a   = np.mean(x*x)
    b   = np.mean(z*z)
    c   = np.mean(x*z)
    d   = np.mean(x*y)
    e   = np.mean(y*z)

    b2  = (b*d - c*e)/(a*b - c*c)
    c   = np.exp((c*d - a*e)/(a*b - c*c))

    return ((Gamma[0]/c)**((b2 + 1)/(b2 + kappa*kappa)))*c

if __name__ == "__main__":
    pl.rcParams['font.size']        = 20
    pl.rcParams['axes.labelsize']   = 30
    pl.rcParams['xtick.labelsize']  = 24
    pl.rcParams['ytick.labelsize']  = 24

    Time    = 1e5
    N       = int(1e6)
    dt      = Time/N
    N_sim   = 200

    wn      = 1
    wr      = 12
    delta   = np.sqrt(1e0)
    k0      = 10*np.sqrt(delta)

    Delta_U = wr*k0*k0/6

    kappa   = np.logspace(0, 3, 20)
    k_rate  = [mont_carlo(wr, wn, k, k0, delta, dt, N, k0, N_sim) for k in kappa]
    k_th    = theroetical_rate(wn, wr, k0, kappa, delta)
    #k_th    = fit_renormalization(k_rate, kappa)

    fig, ax = pl.subplots(1, 1, figsize=(10, 7))
    ax.plot(kappa, k_rate, "k-o")
    ax.plot(kappa, k_th, "r")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Degree of Non-Normality $\kappa$")
    ax.set_ylabel("Escaping Rate")
    ax.grid()

    fig.subplots_adjust(left=0.147, bottom=0.127, right=0.98, top=0.97)
    pl.show()






