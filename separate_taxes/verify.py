#!/usr/bin/env python3
"""The best separate tax for two sources (Theorem 5): bounds with rational numbers and one-sided rounding.

Usage: python verify.py [witness.json]. The reduction to the two integrals is in Appendix G.1. In the output J* is
the optimal certainty equivalent before the revenue requirement is subtracted. The lower bound comes from a separate
tax; the upper bound holds for all taxes.
"""
from fractions import Fraction as F
from pathlib import Path
import json
import sys

UNIT = 10**20


def require(pred, msg):
    if not pred:
        raise ValueError(msg)


def ceil_ratio(p, q):
    require(q > 0, "nonpositive denominator")
    return -((-p) // q)


def up(x):
    return F(ceil_ratio(UNIT*x.numerator, x.denominator), UNIT)


def exp_box(s):
    """Enclose exp(s) by two Taylor polynomials for exp(-abs(s))."""
    a = abs(s)
    require(a <= 8, "outside the range of this numerical verifier")
    # The remainder after degree k has sign (-1)^(k+1).
    v = term = F(1)
    for k in range(1, 65):
        term *= -a / k
        v += term
    high = v
    low = v - term*a/65
    require(low > 0, "positive exponential lower bound required")
    if s > 0:
        low, high = 1/high, 1/low
    return -up(-low), up(high)


def log_upper(x):
    """Rational upper bound via the series for twice atanh(z)."""
    require(x > 0, "nonpositive logarithm argument")
    z = (x-1)/(x+1)
    z2 = z*z
    power, v = z, F(0)
    for k in range(1, 122, 2):
        v += power / k
        power *= z2
    # First omitted exponent is 123. A geometric tail also bounds
    # the absolute error when z is negative.
    return up(2*(v + abs(power)/(123*(1-z2))))


def lower(n, scale, y):
    """Exact receipts, trapezoid upper enclosure of E exp(-f)."""
    f = revenue = trap = F(0)
    prev_exp = F(1)
    for i, pay in enumerate(y):
        t, t1 = F(n+i, n), F(n+i+1, n)
        income = F(pay, scale)
        q = income**2 / 2
        c = f + q/t**2
        revenue += income-c
        f = c - q/t1**2
        # f is concave on this bin. exp(-f) is convex.
        # Rounding -f upward *before* enclosing exp is safe by monotonicity.
        next_exp = exp_box(up(-f))[1]
        trap += prev_exp + next_exp
        prev_exp = next_exp
    return 2*(revenue/n - log_upper(trap/(2*n)))


def upper(n, scale, w):
    """Product entropy bound with a zero-boundary flux in each direction."""
    entropy = sum(F(z,scale)*log_upper(F(z,scale)) for z in w)/n
    run = total = 0
    for i in range(n+1):
        # t=(n+i)/n, A(t)=run/(n*scale), with A'=w-1.
        require(run >= 0, "flux sign")
        num = UNIT * (n+i)**3 * scale**2
        subtotal = 0
        for z in w:
            den = 2*n*n*((n+i)*scale**2 + run*(scale+z))
            # Pointwise social surplus bound t^3/[2(t+A(t)(1+w(r)))].
            subtotal += ceil_ratio(num, den)
        total += subtotal if i in (0,n) else 2*subtotal
        if i < n:
            run += w[i]-scale
    require(run == 0, "flux at right boundary")
    return 2*(entropy + F(total, 2*n*n*UNIT))


def outward(x, upper_side=False, digits=7):
    d = 10**digits
    p, q = x.numerator*d, x.denominator
    z = ceil_ratio(p, q) if upper_side else p//q
    a, b = divmod(abs(z), d)
    return ("-" if z < 0 else "") + str(a) + "." + str(b).zfill(digits)


def verify(data):
    n, scale, y, w = (data[k] for k in ("n","scale","y","w"))
    require(type(n) is type(scale) is int and n > 0 and scale > 0, "invalid grid")
    require(type(y) is type(w) is list and len(y) == len(w) == n, "wrong array size")
    require(all(type(z) is int for z in y+w), "scaled integers required")
    require(min(y) >= 0 and y == sorted(y), "IC of output schedule")
    require(min(w) > 0 and w == sorted(w, reverse=True), "invalid weights")
    require(sum(w) == n*scale, "weights must have mean one")
    lo, hi = lower(n, scale, y), upper(n, scale, w)
    require(lo <= hi, "inconsistent certificate")
    print("Checked both continuum integrals with rational bounds, n =", n)
    print(outward(lo), "<= J* <=", outward(hi, True))
    print("CE gap <=", outward(hi-lo, True))
    for G in (0, 1):
        wl = -exp_box(G-lo)[1]
        wh = -exp_box(G-hi)[0]
        print(outward(wl), "<= W*(G=%d) <=" % G, outward(wh, True),
              "  welfare gap <=", outward(wh-wl, True))
    return lo, hi


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("witness.json")
    verify(json.loads(target.read_text(encoding="utf-8")))
