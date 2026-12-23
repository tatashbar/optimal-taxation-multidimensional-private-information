"""The best separate tax T1(y1)+T2(y2) for two sources (numerical value in Proposition 17), in floating point.

By uniqueness the optimum is symmetric, and each source raises R/2. First-order system for one source, theta in [1,2]:
    v'           = theta/(1+tau)^2 ,            v(1)=0        (v = u - u(1))
    (theta*tau)' = 2*(kappa*exp(-v) - 1),       tau(1)=tau(2)=0
with kappa = exp(-u(1))/E[exp(-u)].  Solved by shooting on kappa. Writes out/separable.npz.
"""
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
import json, sys

def rhs(th, s, kappa):
    v, phi = s
    tau = phi/th
    return [th/(1+tau)**2, 2*(kappa*np.exp(-v)-1)]

def shoot(kappa, dense=False):
    sol = solve_ivp(rhs, [1, 2], [0, 0], args=(kappa,), rtol=1e-12, atol=1e-13, dense_output=dense)
    return sol

def solve_1d(R1):
    f = lambda k: shoot(k).y[1, -1]
    kappa = brentq(f, 1.0001, 3.0, xtol=1e-14)
    sol = shoot(kappa, dense=True)
    v = lambda th: sol.sol(th)[0]
    tau = lambda th: sol.sol(th)[1]/th
    y = lambda th: th**2/(1+tau(th))
    surplus = lambda th: y(th) - 0.5*(y(th)/th)**2
    Es = quad(surplus, 1, 2, epsabs=1e-13, epsrel=1e-13)[0]
    Ev = quad(v, 1, 2, epsabs=1e-13, epsrel=1e-13)[0]
    Eexp = quad(lambda th: np.exp(-v(th)), 1, 2, epsabs=1e-13, epsrel=1e-13)[0]
    u1 = Es - Ev - R1
    A = np.exp(-u1)*Eexp
    return dict(kappa=kappa, u1=u1, A=A, Es=Es, Ev=Ev, Eexp=Eexp, sol=sol)

if __name__ == "__main__":
    R = 0.5
    r = solve_1d(R/2)
    sol = r['sol']
    th = np.linspace(1, 2, 2001)
    v = sol.sol(th)[0]; tau = sol.sol(th)[1]/th
    y = th**2/(1+tau)
    dy = np.gradient(y, th)
    mtr = tau/(1+tau)
    W_sep = -r['A']**2
    print("kappa=exp(-u(1))/A = %.10f (check 1/E[e^-v] = %.10f)" % (r['kappa'], 1/r['Eexp']))
    print("u_i(1) = %.10f, u_i(2) = %.10f" % (r['u1'], r['u1']+v[-1]))
    print("A_i = %.12f ;  W_sep = -A^2 = %.12f ; lambda_sep = A^2" % (r['A'], W_sep))
    print("max tau = %.6f at theta=%.4f ; max MTR = %.6f" % (tau.max(), th[tau.argmax()], mtr.max()))
    print("min dy/dtheta = %.6f  (strictly increasing => no pooling in 1D)" % dy.min())
    print("min tau = %.3e" % tau.min())
    # laissez-faire + lump sum benchmark
    from scipy.integrate import dblquad
    Wlf = -(quad(lambda t: np.exp(-(t**2/2 - R/2)), 1, 2)[0])**2
    print("W lump-sum (laissez faire, T=1/2) = %.12f" % Wlf)
    np.savez("out/separable.npz", theta=th, v=v, tau=tau, y=y, u1=r['u1'], A=r['A'], W_sep=W_sep, kappa=r['kappa'], W_lumpsum=Wlf)
