import numpy    as np
import pylab    as pl

from escape_rate    import N, delta, dt, simulation

pl.rc('font', size=12)           
pl.rc('axes', titlesize=18, labelsize=22)
pl.rc('xtick', labelsize=18)
pl.rc('ytick', labelsize=18)
pl.rc('legend', fontsize=18)
pl.rc('figure', titlesize=24)

k21 = 10

C   = 10000
wp  = 1 + k21
wm  = 1 - k21
k   = 1

delta   /= C**(1.5)

def f1(z3, z1):
    return -((z1+1)**2 + z3*z3)*z1 - ((wp+k)*z1 + k)/C

def f3(z3, z1):
    return -2*(z1+1)*z1*z3 - (wm*z1 + k*z3)/C


def force(z):
    return np.array([f3(z[0], z[1]), f1(z[0],z[1])])

if __name__ == "__main__":
    x0  = [2, 0]
    x  = simulation(force, x0=x0, delta=delta, dt=dt, N=N)

    def f(z3, z1):
        return f3(z3,z1), f1(z3,z1)

    # Create a 2D grid of points
    X = np.linspace(-2, 2, 100)
    Y = np.linspace(-0.02, 0.02, 100)
    X, Y = np.meshgrid(X, Y)

    # Vectorize the user function so it can act on arrays
    #vec_f   = np.vectorize(f, signature='(),()->(),()')
    #U, V    = vec_f(X, Y)
    U, V    = f(X, Y)

    fig, ax = pl.subplots(1, 1, figsize=(10, 8))

    ax.streamplot(X, Y, U, V, density=10, linewidth=None, color="b")
    ax.plot(x[:,0], x[:,1], "k.", markersize=3)
    #ax.quiver(X, Y, U, V, color='blue', alpha=0.1)

    ax.grid()

    ax.set_xlim(-2,2)
    ax.set_ylim(-0.02,0.02)

    pl.show()
