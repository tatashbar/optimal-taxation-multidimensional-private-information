"""Two sources: enclosure of the optimum with two derivatives (Appendix C; Proposition 8).

The bounds of Parts A to C are computed in ball arithmetic (Arb, through python-flint) with 192 bits.

Uhat is an explicit polynomial,
        Uhat = (theta_1^2+theta_2^2)/2 + sum_{j,l<=N} a_jl psi_j(x_1) psi_l(x_2),      x = 2 theta - 3,
with double-precision coefficients (exact binary numbers) in ../out/c2_candidate.npz. It satisfies the boundary
conditions d_i U = theta_i on the faces theta_i in {1,2} identically. With
        a(th,p) = th^(3/2) p^(-1/2) - th,   beta(th,p) = th^(3/2) p^(-3/2)/2,   ghat = exp(-Uhat)/int exp(-Uhat),
its residual in the first-order system is
        rbar = sum_i d_i[ a(theta_i, d_i Uhat) ] + 2 (1 - ghat) .
U^r is the solution of the first-order system and e = U^r - Uhat - const is the error.

Part A: norms of the residual and of its derivative, derivatives of Uhat up to order 3, the range of ghat and the
        smallest eigenvalue of the curvature matrix of Uhat.
Part B: the chain of inequalities in Appendix C, which bounds sup|grad e| and sup|D^2 e| and shows that the
        curvature matrix of U^r is positive definite.
Part C: bounds for the exact optimum: marginal rates, taxes, the Jacobian of earnings, and the values at the corners.
Part D: lower bounds for the elasticities A and B in Proposition 37. The inputs are enclosures from Part B; the final
        sums are in double precision with a relative margin of 1e-9, which exceeds the rounding error by far.

Usage (in this folder):  python prove_convexity.py
It writes ../out/convexity_proof.json. The options for another degree or another inequality aversion are not used
in the text, and the files that they need are not part of this repository.
"""
import json, os, sys, time
import numpy as np
from flint import arb, arb_mat, ctx

ctx.prec = 192
N_MAIN = 32
N_DEG = int(sys.argv[1]) if len(sys.argv) > 1 else N_MAIN
ALPHA_STR = sys.argv[2] if len(sys.argv) > 2 else "1"      # coefficient of absolute risk aversion (welfare -E exp(-alpha U))
ALPHA = arb(ALPHA_STR)
BASE = ALPHA_STR == "1"
RHO = 4                        # Bernstein parameter of the quadrature remainder
KQ, MQ = (16, 20) if N_DEG <= 24 else ((32, 16) if N_DEG <= 40 else (64, 16))   # quadrature: boxes per dimension, Gauss nodes per box and dimension
KC = 32                        # coarse boxes per dimension for bounds on third derivatives / Lipschitz constants
NF = 256                       # fine cells per dimension for ranges of the fields
SUBR = 32                      # subdivision of the fine cells on which the eigenvalue bound is refined
FALL = [[(1 if d == 0 else (k if d == 1 else k * (k - 1))) for k in range(80)] for d in range(3)]   # k!/(k-d)!
PNUM, PDEN = 11, 5             # the exponent p = 11/5 of the L^p estimates

from ballutil import PM1, ZERO, ONE, up, lo, aup, amax, amin, eig_lower, taylor_rows, Barrier, parabola_barrier, ode_barrier
t00 = time.time()


def log(*a):
    print(f"[{time.time()-t00:6.0f}s]", *a, flush=True)


# ------------------------------------------------------------------ candidate
def get_candidate(N):
    if BASE:
        f = "../out/c2_candidate.npz" if N == N_MAIN else f"../out/c2_candidate_N{N}.npz"
    else:
        f = f"../out/c2_candidate_alpha_{ALPHA_STR}.npz"
    if os.path.exists(f):
        Z = np.load(f)
        if int(Z["N"]) == N:
            return Z["A"]
    from model import solve
    a0 = None
    if not BASE:                                            # continuation in alpha for the Newton iteration
        for al in np.linspace(1.0, float(ALPHA_STR), max(2, int(round((float(ALPHA_STR) - 1) / 0.25)) + 1))[:-1]:
            sp, a0, info = solve(N, sym=True, alpha=float(al), a0=a0)
    sp, a, info = solve(N, sym=True, alpha=float(ALPHA_STR), a0=a0)
    A = sp.coef_matrix(a)
    A = 0.5 * (A + A.T)
    A[0, 0] = 0.0
    np.savez(f, A=A, N=N)
    return A


def cheb_coeffs(A):
    """exact tensor Chebyshev coefficients of Z = sum a_jl psi_j psi_l, psi_m = T_m - (m/(m+2))^2 T_{m+2}"""
    n = A.shape[0]
    Cc = [[arb(0) for _ in range(n + 2)] for _ in range(n + 2)]
    fac = [-(arb(m) ** 2) / (arb(m + 2) ** 2) for m in range(n)]
    for m in range(n):
        for q in range(n):
            if A[m, q] == 0.0:
                continue
            a = arb(float(A[m, q]))
            Cc[m][q] += a
            Cc[m + 2][q] += a * fac[m]
            Cc[m][q + 2] += a * fac[q]
            Cc[m + 2][q + 2] += a * fac[m] * fac[q]
    return arb_mat(n + 2, n + 2, [Cc[j][l] for j in range(n + 2) for l in range(n + 2)])


FACT = [1, 1, 2, 6]


def eval_tables(points, J):
    """Td[d] : len(points) x (J+1) matrix of d^d/dtheta^d T_j(2 theta - 3), d = 0..3"""
    rows = [taylor_rows(c, J, 3) for c in points]
    return [arb_mat(len(points), J + 1, [rows[i][j][d] * FACT[d] for i in range(len(points)) for j in range(J + 1)]) for d in range(4)]


DERIVS = [(0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1), (3, 0), (2, 1), (1, 2), (0, 3)]


def grid_fields(Cc, pts, orders=DERIVS):
    """derivatives of Uhat on the tensor grid pts x pts: dict (d1,d2) -> arb_mat"""
    J = Cc.nrows() - 1
    Td = eval_tables(pts, J)
    L = {d: Td[d] * Cc for d in range(4)}
    R_ = {d: Td[d].transpose() for d in range(4)}
    n = len(pts)
    F = {}
    for (d1, d2) in orders:
        F[(d1, d2)] = L[d1] * R_[d2]
    return F


def U_from_Z(F, pts, i, j):
    """values of U and its derivatives at grid point (i, j) from the fields of Z"""
    t1, t2 = pts[i], pts[j]
    o = {}
    o["U"] = (t1 * t1 + t2 * t2) / 2 + F[(0, 0)][i, j]
    o["U1"] = t1 + F[(1, 0)][i, j]
    o["U2"] = t2 + F[(0, 1)][i, j]
    o["U11"] = 1 + F[(2, 0)][i, j]
    o["U22"] = 1 + F[(0, 2)][i, j]
    o["U12"] = F[(1, 1)][i, j]
    for key, d in (("U111", (3, 0)), ("U112", (2, 1)), ("U122", (1, 2)), ("U222", (0, 3))):
        if d in F:
            o[key] = F[d][i, j]
    return o


# ------------------------------------------------------------------ the residual and its derivative
def residual(t1, t2, U1, U2, U11, U22, g):
    s1, s2, q1, q2 = t1.sqrt(), t2.sqrt(), U1.sqrt(), U2.sqrt()
    return (1.5 * s1 / q1 - 1 - t1 * s1 / (2 * U1 * q1) * U11) + (1.5 * s2 / q2 - 1 - t2 * s2 / (2 * U2 * q2) * U22) + 2 - 2 * g


def d1_residual(t1, t2, U1, U2, U11, U22, U12, U111, U122, g):
    s1, s2, q1, q2 = t1.sqrt(), t2.sqrt(), U1.sqrt(), U2.sqrt()
    athth1 = 0.75 / (s1 * q1)
    athp1 = -0.75 * s1 / (U1 * q1)
    athp2 = -0.75 * s2 / (U2 * q2)
    bep1 = -0.75 * t1 * s1 / (U1 * U1 * q1)
    bep2 = -0.75 * t2 * s2 / (U2 * U2 * q2)
    be1 = t1 * s1 / (2 * U1 * q1)
    be2 = t2 * s2 / (2 * U2 * q2)
    return (athth1 + 2 * athp1 * U11 + athp2 * U12 - bep1 * U11 * U11 - bep2 * U12 * U22 + 2 * ALPHA * g * U1 - be1 * U111 - be2 * U122)


# ------------------------------------------------------------------ local Taylor expansions on boxes
class Boxes:
    """local Taylor coefficients of Uhat at the centres of K x K boxes; enclosures on real boxes and on polydiscs"""

    def __init__(self, Cc, K):
        self.K = K
        self.h = arb(1) / (2 * K)
        self.J = Cc.nrows() - 1
        J = self.J
        self.c = [1 + arb(2 * b + 1) / (2 * K) for b in range(K)]
        TA = [arb_mat(J + 1, J + 1, [x for row in taylor_rows(c, J, J) for x in row]) for c in self.c]      # TA[j][k]
        self.left = [ta.transpose() * Cc for ta in TA]            # (k, i)
        self.TA = TA
        self._cache = {}

    def coeffs(self, a, b):
        """local coefficient matrix of U (not Z) at box (a, b): C[k][l] multiplies (th1-c1)^k (th2-c2)^l; returns (centre values, abs matrix)"""
        key = (a, b)
        if key in self._cache:
            return self._cache[key]
        Cl = self.left[a] * self.TA[b]
        J = self.J
        c1, c2 = self.c[a], self.c[b]
        M = [[Cl[k, l] for l in range(J + 1)] for k in range(J + 1)]
        M[0][0] += (c1 * c1 + c2 * c2) / 2
        M[1][0] += c1
        M[2][0] += arb(1) / 2
        M[0][1] += c2
        M[0][2] += arb(1) / 2
        Ab = arb_mat(J + 1, J + 1, [aup(M[k][l]) for k in range(J + 1) for l in range(J + 1)])
        self._cache = {key: (M, Ab)}                              # keep only the last one (memory)
        return M, Ab

    def pvec(self, d, r):
        """p[n] = n!/(n-d)! r^(n-d) for n >= d"""
        J = self.J
        v = []
        for n in range(J + 1):
            if n < d:
                v.append(arb(0))
            else:
                f = 1
                for s in range(d):
                    f *= (n - s)
                v.append(arb(f) * r ** (n - d))
        return v

    def enclosure(self, a, b, d1, d2, r, pv=None):
        """(centre value, radius) of d1^d1 d2^d2 U on the polydisc of radius r around the centre of box (a, b)"""
        M, Ab = self.coeffs(a, b)
        J = self.J
        p1 = pv[(d1, r)] if pv else self.pvec(d1, r)
        p2 = pv[(d2, r)] if pv else self.pvec(d2, r)
        row = arb_mat(1, J + 1, p1)
        col = arb_mat(J + 1, 1, p2)
        tot = (row * Ab * col)[0, 0]                              # sum over ALL (k,l) of |coefficient| r^(k+l)
        cen = M[d1][d2] * FACT[d1] * FACT[d2]
        rad = (tot - Ab[d1, d2] * FACT[d1] * FACT[d2]).abs_upper()  # the same sum without the (0,0) term (Ab entries are exact)
        return cen, rad


# ------------------------------------------------------------------ Part A: certified data of the candidate
def part_A(A):
    N = A.shape[0] - 1
    assert np.array_equal(A, A.T) and A[0, 0] == 0.0
    Cc = cheb_coeffs(A)
    out = {}
    # ---------- A1. quadrature grid
    roots = [arb.legendre_p_root(MQ, k, weight=True) for k in range(MQ)]
    hq = arb(1) / (2 * KQ)
    pts, wts = [], []
    for b in range(KQ):
        c = 1 + arb(2 * b + 1) / (2 * KQ)
        for (x, w) in roots:
            pts.append(c + hq * x)
            wts.append(hq * w)
    n = len(pts)
    log(f"degree {N}; quadrature grid {n} x {n}")
    F = grid_fields(Cc, pts)
    log("fields on the quadrature grid done")
    # ---------- A2. analytic bounds on polydiscs (for the quadrature remainders)
    BQ = Boxes(Cc, KQ)
    Rq = up(hq * (arb(RHO) + 1 / arb(RHO)) / 2)
    pvq = {(d, Rq): BQ.pvec(d, Rq) for d in range(4)}
    remfac = 2 * hq * hq * 8 * arb(RHO) ** (-(2 * MQ - 1)) / (RHO - 1)       # per box: remfac * (M_1 + M_2) <= remfac * 2 M
    ME, MR0, Mr_pre, Mdr_pre = ZERO, ZERO, [], []
    for a in range(KQ):
        for b in range(KQ):
            enc = {d: BQ.enclosure(a, b, d[0], d[1], Rq, pvq) for d in DERIVS}
            c1, c2 = BQ.c[a], BQ.c[b]
            Th1, Th2 = up(c1 + Rq), up(c2 + Rq)                    # |theta_i| on the disc
            th1m, th2m = lo(c1 - Rq), lo(c2 - Rq)
            assert th1m > 0 and th2m > 0
            Ucen, Urad = enc[(0, 0)]
            p1m, p2m = lo(enc[(1, 0)][0] - enc[(1, 0)][1]), lo(enc[(0, 1)][0] - enc[(0, 1)][1])
            assert p1m > 0 and p2m > 0, "d_i Uhat not bounded away from 0 on a complex disc: increase KQ"
            ab = {d: up(aup(enc[d][0]) + enc[d][1]) for d in DERIVS}
            Emax = up((-ALPHA * (Ucen - Urad)).exp())               # |exp(-alpha U)| <= exp(-alpha Re U)
            ME = up(ME + Emax)
            # |sqrt(theta^3 p)| <= Th^(3/2) |p|^(1/2);  |theta p| <= Th |p|
            MR0 = up(MR0 + Th1 * Th1.sqrt() * ab[(1, 0)].sqrt() + Th1 * ab[(1, 0)] / 2 + Th2 * Th2.sqrt() * ab[(0, 1)].sqrt() + Th2 * ab[(0, 1)] / 2 + up(aup(Ucen) + Urad))
            # pieces of the bounds for |rbar| and |d_1 rbar| that do not involve lambda
            s1, s2, q1, q2 = Th1.sqrt(), Th2.sqrt(), p1m.sqrt(), p2m.sqrt()
            r_nog = (1.5 * s1 / q1 + 1 + Th1 * s1 / (2 * p1m * q1) * ab[(2, 0)]) + (1.5 * s2 / q2 + 1 + Th2 * s2 / (2 * p2m * q2) * ab[(0, 2)]) + 2
            dr_nog = (0.75 / (th1m.sqrt() * q1) + 1.5 * s1 / (p1m * q1) * ab[(2, 0)] + 0.75 * s2 / (p2m * q2) * ab[(1, 1)]
                      + 0.75 * Th1 * s1 / (p1m * p1m * q1) * ab[(2, 0)] ** 2 + 0.75 * Th2 * s2 / (p2m * p2m * q2) * ab[(1, 1)] * ab[(0, 2)]
                      + Th1 * s1 / (2 * p1m * q1) * ab[(3, 0)] + Th2 * s2 / (2 * p2m * q2) * ab[(1, 2)])
            Mr_pre.append((up(r_nog), Emax))
            Mdr_pre.append((up(dr_nog), Emax, ab[(1, 0)]))
    log("polydisc bounds done")
    # ---------- A3. lambda = int exp(-Uhat) and R(Uhat)
    W2 = [[wts[i] * wts[j] for j in range(n)] for i in range(n)]
    E = [[None] * n for _ in range(n)]
    lamQ, R0Q = ZERO, ZERO
    for i in range(n):
        t1 = pts[i]
        for j in range(n):
            t2 = pts[j]
            U = (t1 * t1 + t2 * t2) / 2 + F[(0, 0)][i, j]
            U1, U2 = t1 + F[(1, 0)][i, j], t2 + F[(0, 1)][i, j]
            e = (-ALPHA * U).exp()
            E[i][j] = e
            lamQ += W2[i][j] * e
            R0Q += W2[i][j] * ((t1 * t1 * t1 * U1).sqrt() - t1 * U1 / 2 + (t2 * t2 * t2 * U2).sqrt() - t2 * U2 / 2 - U)
    lam = lamQ + PM1 * up(remfac * 2 * ME)
    R0 = R0Q + PM1 * up(remfac * 2 * MR0)
    assert lam > 0
    lam_lo = lo(lam)
    out["lambda"] = lam
    out["R0"] = R0
    log("lambda =", lam.str(25), " R(Uhat) =", R0.str(20))
    # ---------- A4. L^2 norms of the residual and of its derivative
    Mr2, Mdr2 = ZERO, ZERO
    for (rn, Em) in Mr_pre:
        Mr2 = up(Mr2 + (rn + 2 * Em / lam_lo) ** 2)
    for (dn, Em, U1m) in Mdr_pre:
        Mdr2 = up(Mdr2 + (dn + 2 * ALPHA * Em / lam_lo * U1m) ** 2)
    r2Q, d2Q = ZERO, ZERO
    for i in range(n):
        t1 = pts[i]
        for j in range(n):
            t2 = pts[j]
            U1, U2 = t1 + F[(1, 0)][i, j], t2 + F[(0, 1)][i, j]
            U11, U22, U12 = 1 + F[(2, 0)][i, j], 1 + F[(0, 2)][i, j], F[(1, 1)][i, j]
            g = E[i][j] / lam
            r = residual(t1, t2, U1, U2, U11, U22, g)
            dr = d1_residual(t1, t2, U1, U2, U11, U22, U12, F[(3, 0)][i, j], F[(1, 2)][i, j], g)
            r2Q += W2[i][j] * r * r
            d2Q += W2[i][j] * dr * dr
    r2 = up(r2Q + remfac * 2 * Mr2)
    d2 = up(d2Q + remfac * 2 * Mdr2)
    out["rho2"] = up(r2.sqrt())
    out["sig2"] = up(d2.sqrt())
    out["quad_remainders"] = dict(r2=float(up(remfac * 2 * Mr2)), d2=float(up(remfac * 2 * Mdr2)), lam=float(up(remfac * 2 * ME)))
    log("||rbar||_2 <=", out["rho2"].str(6), "  ||d_k rbar||_2 <=", out["sig2"].str(6), "  remainders", out["quad_remainders"])
    del F, E
    # ---------- A5. coarse boxes: sup of third derivatives, Lipschitz constants of the lower-order fields
    BC = Boxes(Cc, KC)
    hc = BC.h
    pvc = {(d, hc): BC.pvec(d, hc) for d in range(4)}
    coarse = {}
    S3 = ZERO
    for a in range(KC):
        for b in range(KC):
            enc = {d: BC.enclosure(a, b, d[0], d[1], hc, pvc) for d in DERIVS}
            sup = {d: up(aup(enc[d][0]) + enc[d][1]) for d in DERIVS}
            ball = {d: enc[d][0] + PM1 * enc[d][1] for d in DERIVS if d[0] + d[1] == 3}
            coarse[(a, b)] = (sup, ball)
            for d in DERIVS:
                if d[0] + d[1] == 3:
                    S3 = amax(S3, sup[d])
    out["S3"] = S3
    log("coarse boxes done; sup of third derivatives <=", S3.str(6))
    # ---------- A6. fine cells: balls for U, U_i, U_ii, U_12
    hf = arb(1) / (2 * NF)
    cf = [1 + arb(2 * b + 1) / (2 * NF) for b in range(NF)]
    Ff = grid_fields(Cc, cf, orders=[d for d in DERIVS if d[0] + d[1] <= 2])
    per = NF // KC
    cells = {}
    for i in range(NF):
        for j in range(NF):
            sup, ball3 = coarse[(i // per, j // per)]
            o = U_from_Z(Ff, cf, i, j)
            t1, t2 = cf[i] + PM1 * hf, cf[j] + PM1 * hf
            c = dict(t1=t1, t2=t2)
            c["U"] = o["U"] + PM1 * up((sup[(1, 0)] + sup[(0, 1)]) * hf)
            c["U1"] = o["U1"] + PM1 * up((sup[(2, 0)] + sup[(1, 1)]) * hf)
            c["U2"] = o["U2"] + PM1 * up((sup[(1, 1)] + sup[(0, 2)]) * hf)
            c["U11"] = o["U11"] + PM1 * up((sup[(3, 0)] + sup[(2, 1)]) * hf)
            c["U22"] = o["U22"] + PM1 * up((sup[(1, 2)] + sup[(0, 3)]) * hf)
            c["U12"] = o["U12"] + PM1 * up((sup[(2, 1)] + sup[(1, 2)]) * hf)
            c["U111"], c["U112"], c["U122"], c["U222"] = ball3[(3, 0)], ball3[(2, 1)], ball3[(1, 2)], ball3[(0, 3)]
            cells[(i, j)] = c
    del Ff
    log("fine cells done")
    # ---------- A7. global constants of the candidate
    S1, S2, S12, iota, gmax, Gam, rinf, dinf = ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO
    gmin, mu, U1min = arb(10), arb(10), arb(10)
    for (i, j), c in cells.items():
        t1, t2, U1, U2 = c["t1"], c["t2"], c["U1"], c["U2"]
        assert U1 > 0 and U2 > 0
        U1min = amin(U1min, amin(lo(U1), lo(U2)))
        S1 = amax(S1, amax(up(U1), up(U2)))
        S2 = amax(S2, amax(aup(c["U11"]), aup(c["U22"])))
        S12 = amax(S12, aup(c["U12"]))
        iota = amax(iota, amax(up(U1 / t1 - 1), up(U2 / t2 - 1)))
        g = (-ALPHA * c["U"]).exp() / lam
        c["g"] = g
        gmax = amax(gmax, up(g))
        gmin = amin(gmin, lo(g))
        Gam = amax(Gam, amax(up(g * t1), up(g * t2)))
        m1, m2 = 3 * U1 / t1 + c["U11"], 3 * U2 / t2 + c["U22"]
        ev = eig_lower(m1, m2, c["U12"])
        c["mu"] = ev
        mu = amin(mu, ev)
        rinf = amax(rinf, aup(residual(t1, t2, U1, U2, c["U11"], c["U22"], g)))
        dinf = amax(dinf, aup(d1_residual(t1, t2, U1, U2, c["U11"], c["U22"], c["U12"], c["U111"], c["U122"], g)))
    out["mu_unrefined"] = mu
    # ---------- A7b. sharper eigenvalue bound: the curvature matrix is smallest at the lowest type and grows slowly along
    # the two faces through it; on the cells whose bound is below that corner value the cell is cut into SUBR x SUBR
    # pieces and the fields are enclosed there from the Taylor expansion of Uhat at the centre of the cell.
    J = Cc.nrows() - 1
    P1 = taylor_rows(arb(1), J, 2)
    row = {d: arb_mat(1, J + 1, [P1[j][d] * FACT[d] for j in range(J + 1)]) for d in range(3)}
    val = lambda d1, d2: (row[d1] * Cc * row[d2].transpose())[0, 0]
    m_corner = 3 + 1 + val(2, 0)                                     # 3 Uhat_1/theta_1 + Uhat_11 at (1,1), where Uhat_1 = 1
    target = lo(m_corner) - abs(lo(m_corner)) / 100 - arb("0.0005")
    todo = [k for k, c in cells.items() if not (c["mu"] > target)]
    nref = 0
    assert len(todo) <= 4000
    if todo:
        newmu = {}
        for (i, j) in todo:
            c1, c2 = cf[i], cf[j]
            T1 = arb_mat(J + 1, J + 1, [x for r_ in taylor_rows(c1, J, J) for x in r_])
            T2 = T1 if i == j else arb_mat(J + 1, J + 1, [x for r_ in taylor_rows(c2, J, J) for x in r_])
            Cl = T1.transpose() * Cc * T2                            # Z = sum Cl[k,l] (th1-c1)^k (th2-c2)^l
            best = arb(10)
            for a in range(SUBR):
                dz1 = hf * (arb(2 * a + 1 - SUBR) + PM1) / SUBR
                pw1 = [ONE]
                for k in range(J):
                    pw1.append(pw1[-1] * dz1)
                for b in range(SUBR):
                    dz2 = hf * (arb(2 * b + 1 - SUBR) + PM1) / SUBR
                    pw2 = [ONE]
                    for k in range(J):
                        pw2.append(pw2[-1] * dz2)

                    def ev_(d1, d2):
                        r1 = arb_mat(1, J + 1, [ZERO] * d1 + [FALL[d1][k] * pw1[k - d1] for k in range(d1, J + 1)])
                        r2 = arb_mat(J + 1, 1, [ZERO] * d2 + [FALL[d2][k] * pw2[k - d2] for k in range(d2, J + 1)])
                        return (r1 * Cl * r2)[0, 0]
                    t1, t2 = c1 + dz1, c2 + dz2
                    U1, U2 = t1 + ev_(1, 0), t2 + ev_(0, 1)
                    e_ = eig_lower(3 * U1 / t1 + 1 + ev_(2, 0), 3 * U2 / t2 + 1 + ev_(0, 2), ev_(1, 1))
                    best = amin(best, e_)
            newmu[(i, j)] = best
            nref += 1
        for k, v in newmu.items():                                   # both are valid lower bounds: keep the larger
            if (v - cells[k]["mu"]).lower() >= 0:
                cells[k]["mu"] = v
    mu = arb(10)
    for c in cells.values():
        mu = amin(mu, c["mu"])
    out["refined_cells"] = nref
    log("eigenvalue bound refined on", nref, "cells:", out["mu_unrefined"].str(6), "->", mu.str(8), " (value at the lowest type", m_corner.str(8), ")")
    out.update(S1=S1, S2=S2, S12=S12, iota=iota, gmax=gmax, gmin=gmin, Gam=Gam, mu=mu, rinf=rinf, dinf=dinf, U1min=U1min)
    log("candidate: sup U_i", S1.str(6), " sup|U_ii|", S2.str(6), " sup|U_12|", S12.str(6), " iota", iota.str(4), " g in [", gmin.str(6), ",", gmax.str(6),
        "] sup g*theta", Gam.str(6), " min eig M", mu.str(6), " sup|rbar| <=", rinf.str(4), " sup|d rbar| <=", dinf.str(4))
    assert gmin > 0
    # the lowest type: there d_i Uhat = 1 exactly, so the curvature matrix of Uhat is (3 + Uhat_11(1,1)) I + off-diagonal Uhat_12(1,1)
    J = Cc.nrows() - 1
    P1 = taylor_rows(arb(1), J, 2)
    row = {d: arb_mat(1, J + 1, [P1[j][d] * FACT[d] for j in range(J + 1)]) for d in range(3)}
    val = lambda d1, d2: (row[d1] * Cc * row[d2].transpose())[0, 0]
    out["g_corner"] = (-ALPHA * (1 + val(0, 0))).exp() / lam           # ghat at (1,1)
    out["U_corner"] = 1 + val(0, 0)                                   # Uhat at (1,1)
    out["m_corner"] = 3 + 1 + val(2, 0)                               # 3 Uhat_1/theta_1 + Uhat_11 at (1,1)
    log("lowest type: ghat =", out["g_corner"].str(10), " curvature entry of Uhat =", out["m_corner"].str(10))
    return out, cells, Cc, coarse


def range_constants(cells, widen):
    """sup over the cells of the functions of (theta, p) that enter the estimates, for p in d_i Uhat +- widen (and of the
    Cordes quantities for the coefficients beta(theta_i, p_i))"""
    A1 = A2 = A3 = B1 = B2 = chi = gam = bmax = ZERO
    w = PM1 * widen
    for c in cells.values():
        be = []
        for t, U in ((c["t1"], c["U1"]), (c["t2"], c["U2"])):
            p = U + w
            assert p > 0
            s, q = t.sqrt(), p.sqrt()
            A1 = amax(A1, up(0.75 * s / (p * q)))                    # |a_theta,p| = |beta_theta| = (3/4) th^(1/2) p^(-3/2)
            A2 = amax(A2, up(1.125 * s / (p * p * q)))               # |a_theta,p,p| = (9/8) th^(1/2) p^(-5/2)
            A3 = amax(A3, up(0.375 / (s * p * q)))                   # |a_theta,theta,p| = (3/8) th^(-1/2) p^(-3/2)
            B1 = amax(B1, up(0.75 * t * s / (p * p * q)))            # |beta_p| = (3/4) th^(3/2) p^(-5/2)
            B2 = amax(B2, up(1.875 * t * s / (p * p * p * q)))       # |beta_pp| = (15/8) th^(3/2) p^(-7/2)
            b = t * s / (2 * p * q)
            be.append(b)
            bmax = amax(bmax, up(b))
        b1, b2 = be
        chi = amax(chi, up(abs(b1 - b2) / (b1 * b1 + b2 * b2).sqrt()))
        gam = amax(gam, up((b1 + b2) / (b1 * b1 + b2 * b2)))
    return dict(A1=A1, A2=A2, A3=A3, B1=B1, B2=B2, chi=chi, gam=gam, bmax=bmax)


# ------------------------------------------------------------------ Part B: the chain of estimates
def part_B(D, cells):
    P = arb(PNUM) / PDEN
    Pc = P / (P - 1)                                                 # conjugate exponent
    TH = 2 - 4 / P                                                   # interpolation parameter between p = 2 and p = 4
    sqrt2 = arb(2).sqrt()
    # || |D^2 u|_F ||_p <= K_p ||Lap u||_p on the torus:  |D^2u|_F^2 = (|f|^2 + |Sf|^2)/2 with f = Lap u and S a
    # Beurling-Ahlfors transform; ||S||_2 = 1, ||S||_4 <= 2 (4-1) = 6 (Nazarov-Volberg), Riesz-Thorin in between.
    KP = up((7 / sqrt2) ** TH)
    KP1 = KP                                                         # the same bound is used for (u_11^2 + u_22^2)^(1/2)

    def CM(p):                                                       # Morrey: |f - mean| <= CM(p) ||grad f||_p on the unit square
        q = p / (p - 1)
        return up((2 * arb.pi() ** (q / 2) / (2 - q)) ** (1 / q))
    CMP, CM4 = CM(P), CM(arb(4))
    rho2, sig2, S1, S2, S12, S3 = D["rho2"], D["sig2"], D["S1"], D["S2"], D["S12"], D["S3"]
    o = dict(p=f"{PNUM}/{PDEN}", KP1=KP1, KP=KP, CMP=CMP, CM4=CM4)

    # ---- B0. monotonicity:  beta_seg ||grad e||^2 + 2 g_low ||e||^2 <= rho2 ||e||
    bseg = lo((1 + D["iota"]) ** (-arb(3) / 2) / 2)

    def mono(glow):
        return up(rho2 / (2 * ALPHA * glow)), up(rho2 / (8 * ALPHA * glow * bseg).sqrt())
    d0, d1 = mono(lo((-3 * ALPHA).exp()))                            # a priori: g^r >= exp(-3 alpha)
    o.update(d0_crude=d0, d1_crude=d1)
    # a priori bounds (see the text):  g^r <= G0,  v_i <= 2 alpha G0 (th-1)(2-th),  d_i U^r >= pc
    if BASE:
        G0, pc = arb("3.1701"), arb("0.31")
    else:
        x = ALPHA / 2
        I1 = x.exp() * (arb.pi() / (4 * x)).sqrt() * ((2 * x.sqrt()).erf() - x.sqrt().erf())   # int_1^2 exp(-alpha (th^2-1)/2) dth
        G0 = up(1 / (lo(I1) ** 2))
        K1 = up(2 * ALPHA * G0)
        bar = parabola_barrier(K1, NF)                                   # see the text
        for it in range(6):                                          # improve it: g^r(theta) <= G0 exp(-alpha Pi_b(theta_1))
            Pi = bar.Pi_lower()
            new = ode_barrier([up(G0 * (-ALPHA * Pi[i]).exp()) for i in range(NF)], ALPHA_STR)
            if new is None or not (new.bmax < bar.bmax):
                break
            bar = new
        pc = bar.pc
        o.update(apriori_bmax=bar.bmax, apriori_iterations=it)
    o.update(G0=G0, pc=pc)

    # ---- B1. crude Cordes estimate (p = 2) with the a priori range 0.31 <= d_i U^r <= theta_i
    assert D["U1min"] > pc
    if BASE:
        A1c = up(0.75 * sqrt2 / (pc * pc.sqrt()))
        B1c = up(0.75 * 2 * sqrt2 / (pc * pc * pc.sqrt()))
        bmaxc = up(2 * sqrt2 / (2 * pc * pc.sqrt()))
        chic = up((bmaxc - arb(1) / 2) / (bmaxc * bmaxc + arb(1) / 4).sqrt())
    else:
        rc00 = range_constants(cells, ZERO)
        A1c, B1c, chic = amax(bar.A1, rc00["A1"]), amax(bar.B1, rc00["B1"]), bar.chi
    gs = amax(G0, D["gmax"])                                         # g^r <= G0
    F0 = up((A1c + B1c * S2) * sqrt2 * d1 + 2 * ALPHA * gs * d0 + rho2)
    e2c = up(2 * F0 / (1 - chic))                                    # gamma <= 1/beta_min = 2
    ell = up((2 * d1 * e2c + d1 * d1).sqrt())                        # ||e_i||_4  (Ladyzhenskaya on the unit square)
    m1 = up(d0 + CM4 * 2 * ell)                                      # sup|e|
    o.update(e2_crude=e2c, m1=m1, chi_crude=chic, sup_e=m1, stage="crude")
    try:
        return _part_B_rest(D, cells, o, dict(P=P, TH=TH, sqrt2=sqrt2, KP=KP, KP1=KP1, CMP=CMP, CM4=CM4, rho2=rho2, sig2=sig2, S1=S1, S2=S2,
                                              S12=S12, S3=S3, mono=mono, m1=m1))
    except AssertionError as err:                                    # the chain stops here; what has been proved so far stays valid
        o["stopped"] = str(err) or "assertion"
        return o


def _part_B_rest(D, cells, o, c):
    P, TH, sqrt2, KP, KP1, CMP, CM4 = c["P"], c["TH"], c["sqrt2"], c["KP"], c["KP1"], c["CMP"], c["CM4"]
    rho2, sig2, S1, S2, S12, S3, mono, m1 = c["rho2"], c["sig2"], c["S1"], c["S2"], c["S12"], c["S3"], c["mono"], c["m1"]

    # ---- B2. barrier: v_i^r <= K_b (theta_i-1)(2-theta_i),  K_b >= sup g^r theta_i,  g^r <= exp(m1) ghat
    Kb = up(ALPHA * (ALPHA * m1).exp() * D["Gam"])
    if BASE:
        A1b = B1b = bb = ZERO
        nb = 4096
        for s in range(nb):
            th = 1 + (arb(2 * s + 1) + PM1) / (2 * nb)
            b = Kb * (th - 1) * (2 - th)
            A1b = amax(A1b, up(0.75 * (th + b) ** 3 / th ** 4))      # (3/4) th^(1/2) p^(-3/2) at p = th^3/(th+b)^2
            B1b = amax(B1b, up(0.75 * (th + b) ** 5 / th ** 6))
            bb = amax(bb, up((th + b) ** 3 / (2 * th ** 3)))
        chib = up((bb - arb(1) / 2) / (bb * bb + arb(1) / 4).sqrt())
    else:                                                            # g^r <= exp(alpha m1) ghat: a sharper, theta-dependent barrier
        em = up((ALPHA * m1).exp())
        gbar = [ZERO] * NF
        for (i, j), c in cells.items():
            gbar[i] = amax(gbar[i], up(em * c["g"]))
        bar2 = ode_barrier(gbar, ALPHA_STR)
        assert bar2 is not None, "no barrier verified"
        A1b, B1b, bb, chib = bar2.A1, bar2.B1, bar2.bmax, bar2.chi
        o.update(barrier_bmax=bb)
    rc0 = range_constants(cells, ZERO)                               # the candidate's own range
    A1s, B1s = amax(A1b, rc0["A1"]), amax(B1b, rc0["B1"])            # segments between d_i U^r and d_i Uhat
    glow = lo((-ALPHA * m1).exp() * D["gmin"])
    gs = up((ALPHA * m1).exp() * D["gmax"])
    d0, d1 = mono(glow)
    o.update(Kb=Kb, A1_barrier=A1s, B1_barrier=B1s, chi_barrier=chib, d0=d0, d1=d1)

    def step3(A1, B1, chi, gam, gs):
        """Cordes estimates for e with p = 2 and p = P; returns ||D^2e||_2, ||D^2e||_p, sup|grad e|, sup|e|, ||e_i||_p, ||e||_p"""
        F0 = up((A1 + B1 * S2) * sqrt2 * d1 + 2 * ALPHA * gs * d0 + rho2)
        assert chi < 1
        e2 = up(gam * F0 / (1 - chi))
        li = up((2 * d1 * e2 + d1 * d1).sqrt())
        l0 = up((2 * d0 * d1 + d0 * d0).sqrt())
        d1p = up(d1 ** (1 - TH) * li ** TH)
        d0p = up(d0 ** (1 - TH) * l0 ** TH)
        rhop = up(rho2 ** (2 / P) * D["rinf"] ** (1 - 2 / P))
        F0p = up((A1 + B1 * S2) * 2 * d1p + 2 * ALPHA * gs * d0p + rhop)
        den = lo(1 - chi * KP1)
        assert den > 0, "Cordes condition fails in L^p"
        e2p = up(gam * KP * F0p / den)
        einf = up(d1 + CMP * e2p)
        m = up(d0 + CMP * 2 * d1p)
        return e2, e2p, einf, m, d1p, d0p

    # ---- B3. with the barrier range (gamma <= 2 because beta >= 1/2)
    e2, e2p, einf, m, d1p, d0p = step3(A1s, B1s, chib, arb(2), gs)
    o.update(e2_barrier=e2, e2p_barrier=e2p, einf_barrier=einf, sup_e=amin(m, m1), stage="barrier")

    # ---- B4. sharp range d_i U^r in d_i Uhat +- einf; iterate once more
    for it in range(2):
        rc = range_constants(cells, einf)
        gs = up((ALPHA * m).exp() * D["gmax"])
        d0, d1 = mono(lo((-ALPHA * m).exp() * D["gmin"]))
        e2, e2p, einf_new, m, d1p, d0p = step3(rc["A1"], rc["B1"], rc["chi"], rc["gam"], gs)
        assert einf_new <= einf
        einf = einf_new
    o.update(e2=e2, e2p=e2p, einf=einf, m=m, d1p=d1p, d0p=d0p, d0_final=d0, d1_final=d1, sup_e=amin(m, o["sup_e"]), stage="sharp",
             **{k + "_sharp": v for k, v in rc.items()})

    # ---- B5. the differentiated equation:  sum_i beta_i d_ii(e_k) = F_k
    A1, A2, A3, B1, B2, chi, gam = rc["A1"], rc["A2"], rc["A3"], rc["B1"], rc["B2"], rc["chi"], rc["gam"]
    sigp = up(sig2 ** (2 / P) * D["dinf"] ** (1 - 2 / P))
    Tfix = up(A3 * d1p                                               # a_theta,theta
              + A1 * (arb(3) / 2).sqrt() * e2p + A2 * d1p * (S2 + S12)   # sum_i a_theta,p(theta_i, U_i) U_ik
              + A1 * e2p + A2 * S2 * d1p                             # beta_theta U_kk
              + B1 * (2 * S2 + S12 + S2 / sqrt2) * e2p + B2 * d1p * (S2 * S2 + S12 * S2)   # sum_i beta_p U_ik U_ii (terms linear in D^2e)
              + 2 * ALPHA * gs * (d1p + ALPHA * S1 * d0p)            # 2 alpha g U_k
              + B1 * 2 * S3 * d1p                                    # (beta_i - betahat_i) Uhat_iik
              + sigp)                                                # d_k rbar
    den = lo(1 - chi * KP1)
    assert den > 0
    cC = up(gam * KP / den)
    a = up(e2 / sqrt2 + CMP * cC * Tfix)                             # eta <= a + b eta
    b = up(CMP * cC * 2 * B1 * e2p)
    assert b < 1
    eta = up(a / (1 - b))
    o.update(sigp=sigp, Tfix=Tfix, cC=cC, a=a, b=b, eta=eta)

    # ---- B6. curvature matrix of U^r:  M^r = Mhat + [[3 e_1/th_1 + e_11, e_12], [e_12, 3 e_2/th_2 + e_22]]
    mur = lo(D["mu"] - 3 * einf - 2 * eta)
    o.update(mu_candidate=D["mu"], mu_relaxed=mur, stage="closed")
    return o


# ------------------------------------------------------------------ Part C: certified description of the exact optimum
NFC = 1024                     # cells per dimension for the ranges reported in Part C


def part_C(D, B, Cc, coarse):
    """ranges over Theta of the objects of the exact optimum U* = U^r, from the enclosure
           U* in Uhat + (R(Uhat) - 1/2) +- level,   d_i U* in d_i Uhat +- einf,   d_ij U* in d_ij Uhat +- eta.
    The cells (NFC per dimension) are processed row block by row block."""
    einf, eta = B["einf"], B["eta"]
    # level: R(U^r) = 1/2 and |R(U^r) - R(Uhat + s)| <= sup|v_i/2| (||e_1||_1 + ||e_2||_1) + ||e||_1
    lvl = up(B["m"] + (arb("0.6") * 2 * B["d1_final"] + B["d0_final"]))
    shift = D["R0"] - arb(1) / 2                                      # U* = Uhat + shift + (error of size <= lvl)
    keys = ("tau", "T", "dy1_dth1", "dy1_dth2", "detJ", "eig_t", "eig_M", "flux")
    lo_min = {k: arb(1000) for k in keys}
    hi_max = {k: -arb(1000) for k in keys}
    lo_max = {k: -arb(1000) for k in keys}
    w1, w2 = PM1 * einf, PM1 * eta
    J = Cc.nrows() - 1
    hf = arb(1) / (2 * NFC)
    cf = [1 + arb(2 * b + 1) / (2 * NFC) for b in range(NFC)]
    rows = [taylor_rows(c, J, 2) for c in cf]
    fact = [1, 1, 2]
    Rm = [arb_mat(NFC, J + 1, [rows[i][j][d] * fact[d] for i in range(NFC) for j in range(J + 1)]).transpose() for d in range(3)]
    per = NFC // KC
    orders = [(0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1)]
    for a in range(KC):
        blk = range(a * per, (a + 1) * per)
        Lm = [arb_mat(per, J + 1, [rows[i][j][d] * fact[d] for i in blk for j in range(J + 1)]) * Cc for d in range(3)]
        F = {d: Lm[d[0]] * Rm[d[1]] for d in orders}
        for ii, i in enumerate(blk):
            t1c = cf[i]
            t1 = t1c + PM1 * hf
            for j in range(NFC):
                sup, _ = coarse[(a, j // per)]
                t2c = cf[j]
                t2 = t2c + PM1 * hf
                U = (t1c * t1c + t2c * t2c) / 2 + F[(0, 0)][ii, j] + PM1 * up((sup[(1, 0)] + sup[(0, 1)]) * hf) + shift + PM1 * lvl
                U1 = t1c + F[(1, 0)][ii, j] + PM1 * up((sup[(2, 0)] + sup[(1, 1)]) * hf) + w1
                U2 = t2c + F[(0, 1)][ii, j] + PM1 * up((sup[(1, 1)] + sup[(0, 2)]) * hf) + w1
                U11 = 1 + F[(2, 0)][ii, j] + PM1 * up((sup[(3, 0)] + sup[(2, 1)]) * hf) + w2
                U22 = 1 + F[(0, 2)][ii, j] + PM1 * up((sup[(1, 2)] + sup[(0, 3)]) * hf) + w2
                U12 = F[(1, 1)][ii, j] + PM1 * up((sup[(2, 1)] + sup[(1, 2)]) * hf) + w2
                y1, y2 = (t1 ** 3 * U1).sqrt(), (t2 ** 3 * U2).sqrt()
                tau = 1 - y1 / (t1 * t1)
                flux = t1 ** 3 / y1 - t1
                T = y1 - t1 * U1 / 2 + y2 - t2 * U2 / 2 - U
                j11 = (3 * t1 * t1 * U1 + t1 ** 3 * U11) / (2 * y1)
                j22 = (3 * t2 * t2 * U2 + t2 ** 3 * U22) / (2 * y2)
                j12 = t1 ** 3 * U12 / (2 * y1)
                j21 = t2 ** 3 * U12 / (2 * y2)
                det = j11 * j22 - j12 * j21
                ev = eig_lower(3 * U1 / t1 + U11, 3 * U2 / t2 + U22, U12)
                tm = amin(lo(t1), lo(t2))
                eigt = ev * tm ** 6 / 4                               # Hessian in t is D M D with D = diag(theta_i^3/2)
                for k, v in (("tau", tau), ("T", T), ("dy1_dth1", j11), ("dy1_dth2", j12), ("detJ", det), ("eig_t", eigt), ("eig_M", ev), ("flux", flux)):
                    l, h = lo(v), up(v)
                    if l < lo_min[k]:
                        lo_min[k] = l
                    if h > hi_max[k]:
                        hi_max[k] = h
                    if l > lo_max[k]:
                        lo_max[k] = l
        del F, Lm
    res = {k: dict(min_ge=lo_min[k], max_le=hi_max[k], max_ge=lo_max[k]) for k in keys}
    res["level_radius"] = lvl
    assert hi_max["flux"] < arb("1.2") and lo_min["flux"] > -arb("1.2")   # |v_i|/2 <= 0.6, used in the level radius
    # exact values at the corners: there d_i U* = theta_i, so y_i = theta_i^2 and T* = sum_i theta_i^2/2 - U*
    cor = {}
    for name, (c1, c2) in (("11", (1, 1)), ("12", (1, 2)), ("22", (2, 2))):
        P1, P2 = taylor_rows(arb(c1), J, 0), taylor_rows(arb(c2), J, 0)
        Z = (arb_mat(1, J + 1, [P1[j][0] for j in range(J + 1)]) * Cc * arb_mat(J + 1, 1, [P2[j][0] for j in range(J + 1)]))[0, 0]
        Uh = arb(c1 * c1 + c2 * c2) / 2 + Z
        Us = Uh + shift + PM1 * lvl
        g = (-(Uh + PM1 * B["m"])).exp() / D["lambda"]
        cor[name] = dict(U=Us, T=arb(c1 * c1 + c2 * c2) / 2 - Us, g=g)
    res["corners"] = cor
    res["G_bar"] = cor["11"]["U"] + arb(1) / 2                         # participation binds for G above this value
    res["corner_margin"] = (3 - cor["11"]["g"]) / 2                    # smallest eigenvalue of the Hessian in t at the lowest type
    return res


# ------------------------------------------------------------------ Part D: the elasticities A and B of Proposition 37
def part_D(D, B, cells):
    """A(p) > 0 and B(p) > 0 on [1,2] x [1/2,1] for the nominal schedule built from the exact optimum.
    With e = p o theta, Phi_i(p) = int_{[p1,2p1] x [p2,2p2]} y_i(e) de and X_i = Phi_i/(p1 p2 p_i):
        A = p1 d/dp1 (log Phi_1 - log Phi_2) - 1,        B = p2 d/dp2 (log Phi_2 - log Phi_1) - 1,
        dPhi_i/dp1 = 2 G_i(2 p1) - G_i(p1),  G_i(s) = int_{p2}^{2p2} y_i(s, e2) de2   (and H_i for p2),
    where y(e) is the earnings map extended to e in [1,4] x [1/2,2] (zero marginal rates outside [1,2]^2).
    Lower and upper sums on a grid of e-cells of size 1/NF; floating point with outward rounding."""
    import math
    n = NF
    dn = lambda x: np.nextafter(x, -np.inf)
    upf = lambda x: np.nextafter(x, np.inf)
    y1lo, y1hi, y2lo, y2hi = [np.zeros((n, n)) for _ in range(4)]
    w = PM1 * B["einf"]
    for (i, j), c in cells.items():
        y1 = (c["t1"] ** 3 * (c["U1"] + w)).sqrt()
        y2 = (c["t2"] ** 3 * (c["U2"] + w)).sqrt()
        y1lo[i, j], y1hi[i, j] = float(y1.lower()), float(y1.upper())
        y2lo[i, j], y2hi[i, j] = float(y2.lower()), float(y2.upper())
    y1lo, y2lo, y1hi, y2hi = dn(y1lo), dn(y2lo), upf(y1hi), upf(y2hi)   # conversions to double are rounded to nearest
    n1, n2 = 3 * n, 3 * n // 2                                         # e1 in [1,4], e2 in [1/2,2]
    E1lo, E1hi, E2lo, E2hi = [np.zeros((n1, n2)) for _ in range(4)]
    e1 = 1 + np.arange(n1 + 1) / n                                     # exact in binary floating point
    e2 = 0.5 + np.arange(n2 + 1) / n
    half = n // 2
    for i1 in range(n1):
        a = min(i1, n - 1)                                             # type cell (the last one contains the face theta_1 = 2)
        for (blo, bhi, b) in ((0, half, 0), (half, n2, None)):
            if b == 0:                                                 # e2 < 1: the second source is on the zero-rate branch
                E2lo[i1, blo:bhi] = dn(e2[blo:bhi] ** 2)
                E2hi[i1, blo:bhi] = upf(e2[blo + 1:bhi + 1] ** 2)
                E1lo[i1, blo:bhi], E1hi[i1, blo:bhi] = (y1lo[a, 0], y1hi[a, 0]) if i1 < n else (dn(e1[i1] ** 2), upf(e1[i1 + 1] ** 2))
            else:
                E2lo[i1, blo:bhi], E2hi[i1, blo:bhi] = y2lo[a, :], y2hi[a, :]
                if i1 < n:
                    E1lo[i1, blo:bhi], E1hi[i1, blo:bhi] = y1lo[a, :], y1hi[a, :]
                else:
                    E1lo[i1, blo:bhi], E1hi[i1, blo:bhi] = dn(e1[i1] ** 2), upf(e1[i1 + 1] ** 2)
    MARG = 1e-9                                                        # covers the rounding of the (at most 1200-term) sums below
    def prefix(Mx):                                                    # P[i, j] = sum of Mx[:i, :j]
        P = np.zeros((Mx.shape[0] + 1, Mx.shape[1] + 1)); P[1:, 1:] = Mx.cumsum(0).cumsum(1); return P
    def csum(Mx, axis):                                                # prefix sums along one axis
        P = np.zeros((Mx.shape[0] + (axis == 0), Mx.shape[1] + (axis == 1)))
        if axis == 0: P[1:, :] = Mx.cumsum(0)
        else: P[:, 1:] = Mx.cumsum(1)
        return P
    P2 = {k: prefix(v) for k, v in (("1lo", E1lo), ("1hi", E1hi), ("2lo", E2lo), ("2hi", E2hi))}
    Cv = {k: csum(v, 1) for k, v in (("1lo", E1lo), ("1hi", E1hi), ("2lo", E2lo), ("2hi", E2hi))}   # along e2 (for G)
    Ch = {k: csum(v, 0) for k, v in (("1lo", E1lo), ("1hi", E1hi), ("2lo", E2lo), ("2hi", E2hi))}   # along e1 (for H)
    d = 1.0 / n
    Amin, Bmin = math.inf, math.inf
    arg = {}
    for k in range(n // 2):                                            # p1 in [1 + 2k/n, 1 + (2k+2)/n]
        c_in, c_out = (2 * k + 2, n + 4 * k), (2 * k, n + 4 * k + 4)
        p1 = arb(1) + (arb(2 * k + 1) + PM1) / n
        for j in range(n // 2):                                        # p2 in [1/2 + j/n, 1/2 + (j+1)/n]
            r_in, r_out = (j + 1, half + 2 * j), (j, half + 2 * j + 2)
            p2 = arb(1) / 2 + (arb(2 * j + 1) + PM1) / (2 * n)
            q = {}
            for s in ("1", "2"):
                Pl, Ph = P2[s + "lo"], P2[s + "hi"]
                philo = (Pl[c_in[1], r_in[1]] - Pl[c_in[0], r_in[1]] - Pl[c_in[1], r_in[0]] + Pl[c_in[0], r_in[0]]) * d * d * (1 - MARG)
                phihi = (Ph[c_out[1], r_out[1]] - Ph[c_out[0], r_out[1]] - Ph[c_out[1], r_out[0]] + Ph[c_out[0], r_out[0]]) * d * d * (1 + MARG)
                q["Phi" + s] = arb(float(philo)).union(arb(float(phihi)))
                # G at s = p1 (columns 2k, 2k+1) and at s = 2 p1 (columns n+4k .. n+4k+3)
                for nm, cols in (("Ga", range(2 * k, 2 * k + 2)), ("Gb", range(n + 4 * k, n + 4 * k + 4))):
                    glo = min((Cv[s + "lo"][c, r_in[1]] - Cv[s + "lo"][c, r_in[0]]) for c in cols) * d * (1 - MARG)
                    ghi = max((Cv[s + "hi"][c, r_out[1]] - Cv[s + "hi"][c, r_out[0]]) for c in cols) * d * (1 + MARG)
                    q[nm + s] = arb(float(glo)).union(arb(float(ghi)))
                # H at s = p2 (row j) and at s = 2 p2 (rows n/2+2j, n/2+2j+1)
                for nm, rws in (("Ha", range(j, j + 1)), ("Hb", range(half + 2 * j, half + 2 * j + 2))):
                    hlo = min((Ch[s + "lo"][c_in[1], r] - Ch[s + "lo"][c_in[0], r]) for r in rws) * d * (1 - MARG)
                    hhi = max((Ch[s + "hi"][c_out[1], r] - Ch[s + "hi"][c_out[0], r]) for r in rws) * d * (1 + MARG)
                    q[nm + s] = arb(float(hlo)).union(arb(float(hhi)))
            assert q["Phi1"] > 0 and q["Phi2"] > 0
            Aval = p1 * ((2 * q["Gb1"] - q["Ga1"]) / q["Phi1"] - (2 * q["Gb2"] - q["Ga2"]) / q["Phi2"]) - 1
            Bval = p2 * ((2 * q["Hb2"] - q["Ha2"]) / q["Phi2"] - (2 * q["Hb1"] - q["Ha1"]) / q["Phi1"]) - 1
            al, bl = float(Aval.lower()), float(Bval.lower())
            if al < Amin: Amin, arg["A"] = al, (float(p1.mid()), float(p2.mid()))
            if bl < Bmin: Bmin, arg["B"] = bl, (float(p1.mid()), float(p2.mid()))
    return dict(A_min_ge=Amin, B_min_ge=Bmin, argmin_boxes=arg, p_boxes=f"{n//2} x {n//2}", e_cells=f"{n1} x {n2}")


def tofloat(x):
    if isinstance(x, arb):
        if x.rad() == 0:
            return float(x)
        return [float(x.lower()), float(x.upper())]
    if isinstance(x, dict):
        return {k: tofloat(v) for k, v in x.items()}
    return x


if __name__ == "__main__":
    A = get_candidate(N_DEG)
    D, cells, Cc, coarse = part_A(A)
    B = part_B(D, cells)
    log("chain:", {k: (v.str(5) if isinstance(v, arb) else v) for k, v in B.items()})
    if not BASE:
        # verdict for this alpha.  (a) convex: the curvature matrix of U^r is >= mu_relaxed I > 0 on Theta.
        # (b) not convex: a relaxed solution that is convex in t has g^r(1,1) <= 3 (corner bound, Proposition 10), and
        #     g^r(1,1) >= ghat(1,1) exp(-alpha sup|e|).
        g_corner_lo = lo(D["g_corner"] * (-ALPHA * B["sup_e"]).exp())
        g_corner_hi = up(D["g_corner"] * (ALPHA * B["sup_e"]).exp())
        # participation: U^r = Uhat + s + e with R(U^r) = 1/2, R(Uhat + s) = R(Uhat) - s and
        #   |R(U^r) - R(Uhat + s)| <= sup|v|/2 (||e_1||_1 + ||e_2||_1) + ||e||_1,   sup|v|/2 <= sqrt(2)/sqrt(min d_i U),
        # so U^r(1,1) >= Uhat(1,1) + R(Uhat) - 1/2 - eps_R - sup|e|  (see Appendix C)
        pmin = amin(B["pc"], D["U1min"])
        eps_R = up(arb(2).sqrt() / pmin.sqrt() * arb(2).sqrt() * B["d1_crude"] + B["d0_crude"])
        U_bot = lo(D["U_corner"] + D["R0"] - arb(1) / 2 - eps_R - B["sup_e"])
        convex = bool("mu_relaxed" in B and B["mu_relaxed"] > 0 and U_bot > 0)
        not_convex = bool(g_corner_lo > 3)
        verdict = "convex" if convex else ("not convex" if not_convex else "undecided")
        log(f"alpha = {ALPHA_STR}: stage {B['stage']}, sup|e| <= {B['sup_e'].str(5)}, g^r(1,1) in [{g_corner_lo.str(8)}, {g_corner_hi.str(8)}], "
            f"U^r(1,1) >= {U_bot.str(6)}, verdict: {verdict}")
        json.dump(dict(N=N_DEG, alpha=ALPHA_STR, verdict=verdict, g_corner=[float(g_corner_lo), float(g_corner_hi)], U_bottom_lower=float(U_bot),
                       eps_R=float(eps_R), data=tofloat(D), chain=tofloat(B),
                       seconds=time.time() - t00), open(f"../out/convexity_alpha_{ALPHA_STR}.json", "w"), indent=1)
        print(f"alpha = {ALPHA_STR}: the relaxed solution is {verdict.upper()} in t")
        sys.exit(0)
    ok = bool(B.get("stage") == "closed" and B["mu_relaxed"] > 0)
    assert ok, "the chain does not close"
    log("RESULT: smallest eigenvalue of the curvature matrix of U^r >=", B["mu_relaxed"].str(8), " (candidate:", B["mu_candidate"].str(8), ")",
        " sup|D^2(U^r-Uhat)| <=", B["eta"].str(6), " sup|grad(U^r-Uhat)| <=", B["einf"].str(6))
    if N_DEG != N_MAIN:                                               # robustness run: the chain only
        json.dump(dict(N=N_DEG, data=tofloat(D), chain=tofloat(B), strictly_convex=ok, seconds=time.time() - t00),
                  open(f"../out/convexity_proof_N{N_DEG}.json", "w"), indent=1)
        print("U^r is strictly convex in t: PROVED (degree %d)" % N_DEG)
        sys.exit(0)
    Dres = part_D(D, B, cells)
    log("elasticity condition:", Dres)
    assert Dres["A_min_ge"] > 0 and Dres["B_min_ge"] > 0
    del cells
    Cres = part_C(D, B, Cc, coarse)
    log("exact optimum:", {k: tofloat(v) for k, v in Cres.items()})
    out = dict(N=N_DEG, prec_bits=ctx.prec, KQ=KQ, MQ=MQ, RHO=RHO, KC=KC, NF=NF, NFC=NFC, data=tofloat(D), chain=tofloat(B), optimum=tofloat(Cres),
               elasticity=Dres, strictly_convex=ok, seconds=time.time() - t00)
    json.dump(out, open("../out/convexity_proof.json", "w"), indent=1)
    print("U^r is strictly convex in t: PROVED" if ok else "FAILED")
