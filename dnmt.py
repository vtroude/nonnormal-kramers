import numpy    as np
import pylab    as pl

pl.rcParams['font.size']        = 16
pl.rcParams['axes.labelsize']   = 20
pl.rcParams['xtick.labelsize']  = 16
pl.rcParams['ytick.labelsize']  = 16

def U1(x, k11, k12, k31, k32, C, D):
    U   = (k32 + k12)*x*x*x*x/4
    U   += C*k32*x*x*x/3
    U   -= (k11 + k31 + D/2)*x*x/2
    U   += C*(k31 + D/2)*x

    return U

def U2(x, k42, k22, k21, k41, C, D):
    U   = (k42 - k22)*x*x*x*x/4
    U   += C*k22*x*x*x/3
    U   -= (k21 + k41 + D)*x*x/2
    U   += C*k21*x

    return U

def DeltaNN(xf, xi, y, k21):
    mu  = xi + k21*y
    var = k21*k21/6
    print(mu)
    print(var)

    return np.exp(-(xf - mu)**2/(2*var)) * np.sqrt(2*np.pi*var)

def check_value():
    D   = 1
    C   = 100

    k11 = 2.1
    k12= 2e-5
    k21 = 10
    k22 = 1e-2
    k31 = 1
    k32 = 1e-2
    k41 = 4
    k42 = 2e-4

    xf  = 60

    print(U1(xf, k11, k12, k31, k32, C, D))
    print(U2(xf, k42, k22, k21, k41, C, D)*np.log10(np.exp(1)))
    print(DeltaNN(xf, 0, 100, k21))

def characteristic_time(kappa, delta_x, x0, delta, zq):
    t0  = 9*zq/x0 *np.sqrt(delta/kappa/6)

    return ((np.sqrt(t0*t0 + 36*delta_x/x0) - t0)**(2/3))/kappa

if __name__ == "__main__":
    kappa   = 10
    x0      = 100
    delta_x = [10]  #, 50, 100]
    dx_label    = ["$\Delta x_3=10 x_{1i}$"]    #, "$\Delta x_3=50 x_{1i}$", "$\Delta x_3=100 x_{1i}$"]

    delta = np.logspace(-5, -1, 100)

    zq          = [1.28, 1.64, 2.33]
    zq_label    = ["$z_{0.9} = 1.28$", "$z_{0.95}$=1.64", "$z_{0.99}$=2.33"]

    fig, ax = pl.subplots(1,1, figsize=(10,6))
    for dx, dxl, line in zip(delta_x, dx_label, ["k", "b", "r"]):
        for z, zl, color in zip(zq, zq_label, ["-", ":", "--"]):
            time    = characteristic_time(kappa, dx, x0, delta, z)
            ax.plot(delta, time, line + color, label = f"{zl}")   #, {dxl}
    
    ax.set_ylabel("Characteristic Methylation Time [1/D]")
    ax.set_xlabel("Noise Amplitude $\delta$ [D]")

    ax.set_xscale("log")
    #ax.set_yscale("log")
    ax.grid()
    ax.legend()

    fig.subplots_adjust(left=0.147, bottom=0.127, right=0.98, top=0.97)

    pl.show()
