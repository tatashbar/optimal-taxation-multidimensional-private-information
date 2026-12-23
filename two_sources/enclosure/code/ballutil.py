"""Helpers for prove_convexity.py in ball arithmetic (Arb through python-flint): rounding, Taylor coefficients of
Chebyshev polynomials, an eigenvalue bound, and verified upper barriers for the flux
v_i = theta_i tau_i/(1-tau_i) of the solution of the first-order system.
"""
import numpy as np
from flint import arb, arb_mat

PM1 = arb(0, 1)                # the ball [-1, 1]
ZERO, ONE = arb(0), arb(1)


def up(x):
    return x.upper()


def lo(x):
    return x.lower()


def aup(x):
    return x.abs_upper()


def amax(a, b):
    """maximum of two exact upper bounds"""
    return a if (a - b).lower() >= 0 else (b if (b - a).lower() >= 0 else a.union(b).upper())


def amin(a, b):
    return a if (b - a).lower() >= 0 else (b if (a - b).lower() >= 0 else a.union(b).lower())


def eig_lower(m1, m2, z):
    """rigorous lower bound for the smallest eigenvalue of [[m1, z], [z, m2]] (balls): the smallest eigenvalue is
    non-decreasing in m1 and in m2 and non-increasing in |z|, so it is bounded below by its value at the lower ends
    of m1, m2 and the upper end of |z|"""
    a1, a2 = lo(m1), lo(m2)
    d = (a1 - a2) / 2
    return lo((a1 + a2) / 2 - (d * d + aup(z) ** 2).sqrt())


def taylor_rows(c, J, D):
    """t[j][k] = coefficient of (theta - c)^k in T_j(2 theta - 3),  j <= J, k <= D"""
    x0 = 2 * c - 3
    t = [[arb(0) for _ in range(D + 1)] for _ in range(J + 1)]
    t[0][0] = arb(1)
    if J >= 1:
        t[1][0] = x0
        if D >= 1:
            t[1][1] = arb(1)
    for j in range(1, J):
        tj, tm, tn = t[j], t[j - 1], t[j + 1]
        for k in range(D + 1):
            v = 2 * x0 * tj[k] - tm[k]
            if k >= 1:
                v += 2 * tj[k - 1]
            tn[k] = v
    return [[t[j][k] * (2 ** k) for k in range(D + 1)] for j in range(J + 1)]


# ------------------------------------------------------------------ barriers for the flux
class Barrier:
    """an upper bound v_i^r(theta) <= b(theta_i) on equal subintervals of [1,2]: balls for b, and the resulting bounds
    for d_i U^r >= P = theta^3/(theta+b)^2 and for the functions of (theta, p) at p = P"""

    def __init__(self, bballs):
        n = len(bballs)
        self.th = [1 + (arb(2 * i + 1) + PM1) / (2 * n) for i in range(n)]
        self.b = bballs
        self.P = [lo(t ** 3 / (t + up(b)) ** 2) for t, b in zip(self.th, bballs)]
        self.pc = ZERO + 10
        self.A1 = self.B1 = self.bmax = ZERO
        for t, b in zip(self.th, bballs):
            bu = up(b)
            self.pc = amin(self.pc, lo(t ** 3 / (t + bu) ** 2))
            self.A1 = amax(self.A1, up(0.75 * (t + bu) ** 3 / t ** 4))       # (3/4) th^(1/2) p^(-3/2) at p = th^3/(th+b)^2
            self.B1 = amax(self.B1, up(0.75 * (t + bu) ** 5 / t ** 6))       # (3/4) th^(3/2) p^(-5/2)
            self.bmax = amax(self.bmax, up((t + bu) ** 3 / (2 * t ** 3)))    # beta = (th+b)^3/(2 th^3)
        self.chi = up((self.bmax - arb(1) / 2) / (self.bmax * self.bmax + arb(1) / 4).sqrt())

    def Pi_lower(self):
        """lower bounds of Pi(theta) = int_1^theta P at the left ends of the subintervals"""
        n = len(self.P)
        out, acc = [], ZERO
        for i in range(n):
            out.append(acc)
            acc = lo(acc + self.P[i] / n)
        return out


def parabola_barrier(K, n=256):
    th = [1 + (arb(2 * i + 1) + PM1) / (2 * n) for i in range(n)]
    res = Barrier([K * (t - 1) * (2 - t) for t in th])
    res.slope = [K * (2 - t) for t in th]                            # balls for b(theta)/(theta-1)
    return res


def ode_barrier(gbar, alpha="1", margins=(0.03, 0.08, 0.2), nq=28, sub=8):
    """Looks for a polynomial b = (theta-1)(2-theta) q(theta) with
           -b''(theta) > 2 alpha gbar_i theta^3/(theta+b)^2     on the i-th of the len(gbar) subintervals of [1,2],
    where gbar_i >= sup of g^r over {theta_1 in the i-th subinterval}.  By a comparison argument,
    such a b satisfies v_i^r <= b(theta_i).  The polynomial is found in floating point (Chebyshev collocation for the
    equation with the right-hand side inflated by a margin); the inequality is then VERIFIED in ball arithmetic on
    len(gbar)*sub subintervals.  Returns a Barrier, or None if no verification succeeds."""
    from numpy.polynomial import chebyshev as Ch
    n = len(gbar)
    al = float(alpha)
    cen = 1 + (np.arange(n) + 0.5) / n
    lg = np.log(np.array([float(g.upper()) for g in gbar]))
    lgc = Ch.chebfit(2 * cen - 3, lg, 12)                             # smooth fit of log(gbar)
    xk = np.cos(np.pi * (np.arange(nq + 1) + 0.5) / (nq + 1))
    tk = (xk + 3) / 2
    V = Ch.chebvander(xk, nq)
    V1 = np.stack([2 * Ch.chebval(xk, Ch.chebder(np.eye(nq + 1)[jj])) for jj in range(nq + 1)], axis=1)
    V2 = np.stack([4 * Ch.chebval(xk, Ch.chebder(np.eye(nq + 1)[jj], 2)) if jj >= 2 else np.zeros(nq + 1) for jj in range(nq + 1)], axis=1)
    wk = (tk - 1) * (2 - tk)
    B0 = wk[:, None] * V
    B2 = -2 * V + (2 * (3 - 2 * tk))[:, None] * V1 + wk[:, None] * V2
    for margin in margins:
        Rk = 2 * al * (1 + margin) * np.exp(Ch.chebval(2 * tk - 3, lgc))
        qc = np.zeros(nq + 1)
        ok = False
        for it in range(200):                                          # damped Newton
            bk = B0 @ qc
            Fv = -(B2 @ qc) - Rk * tk ** 3 / (tk + bk) ** 2
            Jm = -B2 + (2 * Rk * tk ** 3 / (tk + bk) ** 3)[:, None] * B0
            dq = np.linalg.solve(Jm, -Fv)
            stp = 1.0
            while stp > 1e-6 and (tk + B0 @ (qc + stp * dq)).min() <= 0:
                stp /= 2
            qc = qc + stp * dq
            if np.abs(dq).max() < 1e-12:
                ok = True
                break
        if not ok:
            continue
        res = _verify_barrier(qc, gbar, sub, arb(alpha))
        if res is not None:
            return res
    return None


def _verify_barrier(qc, gbar, sub, ALPHA):
    n, J = len(gbar), len(qc) - 1
    qa = [arb(float(c)) for c in qc]
    hh = arb(1) / (2 * n)
    balls, slopes = [], []
    for i in range(n):
        c = 1 + arb(2 * i + 1) / (2 * n)
        tr = taylor_rows(c, J, J)
        t = [sum((qa[j] * tr[j][k] for j in range(J + 1)), ZERO) for k in range(J + 1)]        # q = sum_k t_k (theta - c)^k
        bi = si = None
        for s_ in range(sub):
            dz = hh * (arb(2 * s_ + 1 - sub) + PM1) / sub
            q0 = q1 = q2 = ZERO
            for k in range(J, -1, -1):                               # Horner (integer powers of a ball containing 0)
                q0 = q0 * dz + t[k]
                if k >= 1:
                    q1 = q1 * dz + k * t[k]
                if k >= 2:
                    q2 = q2 * dz + k * (k - 1) * t[k]
            th = c + dz
            w = (th - 1) * (2 - th)
            bb = w * q0
            b2 = -2 * q0 + 2 * (3 - 2 * th) * q1 + w * q2
            if not (th + bb > 0):
                return None
            rhs = 2 * ALPHA * gbar[i] * th ** 3 / (th + bb) ** 2
            if not ((-b2) - rhs > 0):
                return None
            bi = bb if bi is None else bi.union(bb)
            sl = (2 - th) * q0                                       # b(theta)/(theta-1)
            si = sl if si is None else si.union(sl)
        balls.append(bi)
        slopes.append(si)
    res = Barrier(balls)
    res.slope = slopes                                               # balls for b(theta)/(theta-1) on the subintervals
    return res
