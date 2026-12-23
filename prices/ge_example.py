"""The numerical values of the example with two equilibria (Proposition 22), in floating point. Run separable.py first.

One source, theta uniform on [1,2], effective input x, earnings y = p x, effort cost (x/theta)^2/2.
Technology F(X) = K - B/X, wage p = F'(X) = B/X^2, B chosen so that the planner's optimum has the wage 1.
The planner's optimum is then the one-source optimum of separable.py, with earnings y*(theta) in [1,4].

Nominal schedule  T_N(y)   = y - C(min(y,4)),        C(y) = min_a { u(a) + a y^2 }   (capped at the top)
Indexed schedule  T_I(y;p) = y - C(min(y/p,4)).

Under T_N a worker of type theta behaves like the type omega = p*theta at the wage 1:
omega in [1,2] -> y*(omega);   omega > 2 -> y = 4;   omega < 1 -> y = 0.
Equilibria are the fixed points of  p -> F'(X(p)),  X(p) = E[y(p theta)]/p.
"""
import numpy as np, json
from scipy.optimize import brentq

s = np.load("out/separable.npz"); th = s["theta"]; ystar = s["y"]; v = s["v"]; u1 = float(s["u1"])
ustar = u1 + v                                             # indirect utility of the intended allocation
cstar = ustar + 0.5 * (ystar / th) ** 2
trap = lambda f: float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(th)))
Xss = trap(ystar); eta = 2.0; B = Xss**eta
C_top = cstar[-1]; C_zero = ustar[0]                       # C(4) and C(0)

def nominal_response(p):
    om = p * th
    y = np.where(om > 2, 4.0, np.where(om < 1, 0.0, np.interp(np.clip(om, 1, 2), th, ystar)))
    c = np.where(om > 2, C_top, np.where(om < 1, C_zero, np.interp(np.clip(om, 1, 2), th, cstar)))
    return y, c

def phi(p):                                                # wage implied by behaviour at wage p
    y, _ = nominal_response(p)
    return B / (trap(y) / p) ** eta

ps = np.exp(np.linspace(np.log(0.75), np.log(6.0), 2000)); ph = np.array([phi(p) for p in ps])
g = np.log(ph) - np.log(ps); roots = []
for i in np.nonzero(np.sign(g[1:]) != np.sign(g[:-1]))[0]:
    roots.append(brentq(lambda p: np.log(phi(p)) - np.log(p), ps[i], ps[i + 1], xtol=1e-13))
W0 = -trap(np.exp(-ustar)); out = []
print(f"X** = {Xss:.6f}, B = {B:.6f}; equilibria of the NOMINAL schedule:")
for p in roots:
    y, c = nominal_response(p); x = y / p; X = trap(x)
    U = c - 0.5 * (x / th) ** 2; W = -trap(np.exp(-U))
    dF = -B / X + B / Xss                                  # F(X) - F(X**)
    budget = dF - (trap(c) - trap(cstar))                  # change in real resources left for the government
    share_cap = trap((p * th > 2).astype(float))
    out.append(dict(p=p, X=X, W=W, budget_change=budget, share_capped=share_cap, nominal_tax=trap(y - c)))
    print(f"  p = {p:.6f}  X = {X:.6f}  welfare(one source) = {W:.6f} (intended {W0:.6f})  nominal E[T] = {trap(y-c):.4f}  "
          f"real budget change = {budget:+.4f}  share of types at the cap = {share_cap:.3f}")
print("INDEXED schedule: every type chooses x*(theta) at every p, so X = X** and p = F'(X**) = 1 is the unique equilibrium.")
json.dump(dict(Xss=Xss, B=B, eta=eta, equilibria=out, W_intended=W0), open("out/ge_example.json", "w"), indent=1)
np.savez("out/ge_map.npz", p=ps, phi=ph, roots=np.array(roots))
