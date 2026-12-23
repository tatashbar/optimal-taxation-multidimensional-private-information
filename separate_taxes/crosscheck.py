#!/usr/bin/env python3
"""A second exact verification of the bounds of verify.py and policy.py.

Only integer data are taken from witness.json. Uses exact Simpson and closed Newton-Cotes quadratures for
polynomials, power-series enclosures for the tilted moments and the square root, and positive series for elementary
functions. Run python crosscheck.py [witness.json].
"""
from fractions import Fraction as F
import json
from pathlib import Path
from math import isqrt
import sys
from math import ceil, floor

UNIT = 10**24

def require(condition, reason):
    if not condition:
        raise ArithmeticError(reason)

def up(x):
    return F(ceil(x*UNIT),UNIT)

def outward(x, higher=False, digits=7):
    scale = 10**digits
    k = (ceil if higher else floor)(x*scale)
    return ('-' if k<0 else '')+str(abs(k)//scale)+'.'+str(abs(k)%scale).zfill(digits)

def exp_box(s):
    # Compute exp(|s|/8) by its positive series and bound the remaining
    # terms by a geometric tail with ratio at most z/22 after term 21.
    z = abs(F(s))/8
    require(0 <= z <= 1, "exponential range")
    term = total = F(1)
    for j in range(1,21):
        term = term*z/j
        total += term
    left = (-up(-total))**8
    right = up(total+term*z/21/(1-z/22))**8
    if s < 0:
        left,right = 1/right,1/left
    return -up(-left), up(right)

def log_upper(x):
    # For x<=1 the truncated log(1-u) is already an upper bound.
    # For x>1 use -log(1-u) and bound the remaining positive terms.
    x = F(x)
    require(x>0, "logarithm range")
    u = 1-min(x,1/x)
    power = u
    series = F(0)
    for j in range(1,181):
        series += power/j
        power *= u
    return up(-series if x<=1 else series+power/(181*(1-u)))

LAM = F(2,25)
ROUND = 10**8
NODE_WEIGHTS = [989,5888,-928,10496,-4540,10496,-928,5888,989]
NORM = sum(NODE_WEIGHTS)


def table(data):
    n, scale, weights = (data[key] for key in ("n","scale","w"))
    require(type(n) is type(scale) is int and n > 0 and scale > 0, "grid")
    require(type(weights) is list and len(weights) == n, "weights")
    require(all(type(v) is int and v > 0 for v in weights), "weight entries")
    require(weights == sorted(weights, reverse=True), "weight ordering")
    require(sum(weights) == n*scale, "mean one")
    w = [F(v,scale) for v in weights]
    t = [1 + F(i,n) for i in range(n+1)]
    A = [F(0)]
    for v in w:
        A.append(A[-1] + (v-1)/n)
    require(A[-1] == 0 and min(A) >= 0, "flux")
    z = [F(round(ROUND*u/(u+2*a)), ROUND) for u,a in zip(t,A)]
    require(0 < min(z) and max(z) <= 1, "z bound")
    return n,w,t,A,z


def separate(n,w,t,A):
    # With one-dimensional entropy weights, the upper integrand is
    # t^3/[2(t+2A)]. Its denominator is positive affine on each bin.
    vals = [u**3/(2*(u+2*a)) for u,a in zip(t,A)]
    ent = sum(v*log_upper(v) for v in w)/n
    return 2*ent + sum(up(a)+up(b) for a,b in zip(vals,vals[1:]))/n

def unrestricted(n,w,t,A):
    # Integrate over r bins first. At each endpoint in t this gives a
    # sum of n exact reciprocal bounds. Trapezoids are upper bounds.
    weights = [1]+[2]*(n-1)+[1]
    total = F(0)
    for u,a,k in zip(t,A,weights):
        total += k*sum(up(u**3/(2*(u+a*(1+v)))) for v in w)
    return 2*sum(v*log_upper(v) for v in w)/n+total/(n*n)

def separate_lower(data,n,t):
    entries = data["y"]
    require(len(entries)==n and all(type(v) is int and v>=0 for v in entries)
            and entries==sorted(entries), "step income monotonicity")
    f = money = area = F(0)
    previous = F(1)
    for a,b,entry in zip(t,t[1:],entries):
        y = F(entry,data["scale"])
        money += (b-a)*(y-f-y*y/(2*a*a))
        f += y*y*(1/a**2-1/b**2)/2
        current = exp_box(up(-f))[1]
        area += (b-a)*(previous+current)/2
        previous = current
    return 2*(money-log_upper(up(area)))


def primitive(node_a, za, node_b, zb):
    # Simpson integrates t z(t)^2 exactly over a whole or partial bin.
    return (node_b-node_a)*(node_a*za**2 + (node_a+node_b)*(za+zb)**2/2
                             + node_b*zb**2)/6


def policies(n,t,z):
    for degree in range(9):
        require(sum(v*F(j,8)**degree for j,v in enumerate(NODE_WEIGHTS)) ==
                F(NORM,degree+1), "polynomial quadrature check")
    ff = F(0)
    mf = mf2 = cost = income = F(0)
    samples = []
    ratio = None
    for i in range(n):
        a,b,r,s = t[i], t[i+1], z[i], z[i+1]
        slope = (s-r)/(b-a)
        require(abs(slope) <= F(6,5), "bound for f second derivative")
        # Numerator of q'/q^2 is affine. Bound denominator separately.
        qratio = 2*min(2*r+a*slope,2*s+b*slope)/(b**2*max(r,s)**3)
        ratio = qratio if ratio is None else min(ratio,qratio)
        for j,v in enumerate(NODE_WEIGHTS):
            x = a+(b-a)*F(j,8)
            u = r+(s-r)*F(j,8)
            val = ff+primitive(a,r,x,u)
            # Degrees at most 4, 8, 4 and 3. Exact despite negative weights.
            mf += v*val
            mf2 += v*val**2
            cost += v*(x*u)**2
            income += v*x*x*u
            samples.append((v,val))
        ff += primitive(a,r,b,s)
    norm = n*NORM
    mf, mf2, cost, income = (v/norm for v in (mf,mf2,cost,income))
    require(mf <= F(3,5) and ff-mf <= 1, "h range")
    require(ratio >= F(7,20) and ratio*(1-LAM*mf) > LAM, "joint convexity")
    variance = mf2-mf**2
    require(variance >= 0 and income > 0, "moments")
    return mf,variance,cost,income,samples,ratio


def tilted(n,samples,mf):
    """Enclose the integrals by the same nine nodes, with a tail bound.

    On each cell expand in the displacement from its midpoint. Use the norm
    sum |a_j| R^j of power-series coefficients, R=1/4. It is submultiplicative.
    The norm of f minus its constant term is at most
       R (2+R) (1 + 6R/5)^2 < 1
    by f'=t*z^2 and termwise integration. Thus h has norm <=2, exp(-f)
    has norm <=e<3 since the constant term of f is nonnegative, and
    exp(-f)*h^k has norm <= 3*2^k. The binomial series for sqrt(1+lam*h)
    has norm <= 1/(1-2*lam) < 2 by absolute values of its coefficients.
    At displacement <=1/(2n), the tail after degree eight is bounded by
    the respective norm times (2/n)^9. Exactness on polynomials and the
    absolute weight sum control both the integral and quadrature errors.
    """
    require(n >= 2 and 2*LAM < F(1,2), "power series radii")
    R = F(1,4)
    require(R*(2+R)*(1+F(6,5)*R)**2 < 1, "primitive norm")
    error = (1+F(sum(map(abs,NODE_WEIGHTS)),NORM))*F(2,n)**9
    low, high = [F(0)]*5, [F(0)]*5
    sl = sh = F(0)
    for weight,f in samples:
        require(f >= 0, "nonnegative f")
        a,b = exp_box(-up(f))
        b += F(1,UNIT) # exp(-x) is 1-Lipschitz for x>=0.
        h = f-mf
        for k in range(5):
            v = weight*h**k
            low[k] += min(a*v,b*v)
            high[k] += max(a*v,b*v)
        r = 1+LAM*h
        l = F(isqrt((r.numerator*UNIT**2)//r.denominator),UNIT)
        u = l+F(1,UNIT)
        require(l**2 <= r < u**2, "square root")
        sl += min(weight*l,weight*u)
        sh += max(weight*l,weight*u)
    for k in range(5):
        err = 3*2**k*error
        low[k] = low[k]/(n*NORM) - err
        high[k] = high[k]/(n*NORM) + err
    return low, high, sl/(n*NORM)-2*error, sh/(n*NORM)+2*error


def joint(data):
    n,w,t,A,z = table(data)
    separate_ce = separate(n,w,t,A)
    overall_ce = unrestricted(n,w,t,A)
    separate_floor = separate_lower(data,n,t)
    mf,var,cost,income,samples,ratio = policies(n,t,z)
    low,high,sqrt_lo,sqrt_hi = tilted(n,samples,mf)
    # Independence gives sum_{k>=0} (-lambda)^k m_k^2 / k!.
    # Since |h|<=1, all |m_k| for k>=4 are <= m_4.
    require(high[1] < 0 and high[3] < 0, "odd tilted moment signs")
    require(4*high[3]**2 > LAM*high[4]**2/(1-LAM/5), "series tail")
    moment = high[0]**2 - LAM*high[1]**2 + LAM**2*high[2]**2/2
    require(0 < moment < 1, "exponential integral")
    # 1/(8*(1-.6*lambda)^(3/2)) <= .14, checked after squaring.
    penalty = F(7,50)
    require(64*penalty**2*(1-LAM*F(3,5))**3 >= 1, "root Taylor bound")
    simple_shift = 2*income*(1-penalty*LAM**2*var)-cost-2*mf
    shift_low = 2*income*sqrt_lo-cost-2*mf
    shift_high = 2*income*sqrt_hi-cost-2*mf
    # Rational intercept used in the reported joint policy for this witness.
    proposed = F(25335534605648446591,20000000000000000000)
    require(proposed <= shift_low and shift_high-proposed < F(1,10**11),
            "reported policy budget check")
    require(simple_shift-log_upper(up(moment)) > F(219745,100000),
            "coarse square-root estimate")
    lower = proposed - log_upper(up(moment))
    require(lower > F(219745,100000) and lower > separate_ce, "strict comparisons")
    require(F('2.1970999') <= separate_floor <= separate_ce <= F('2.197119874'),
            "published separate enclosure")
    require(F('2.197570597') <= lower <= overall_ce <= F('2.197752090'),
            "published joint enclosure")
    require(lower-separate_ce >= F('0.0004507') and overall_ce-lower <= F('0.0001815'),
            "published differences")
    print("Joint policy check, n =",n, "and nine quadrature nodes per bin")
    print("q'/q^2 >=",outward(ratio))
    print("Mean of f in",outward(mf),outward(mf,True))
    for k,(a,b) in enumerate(zip(low,high)):
        print(outward(a),"<= m_%d <="%k,outward(b,True))
    print("Separate CE lower =", outward(separate_floor,False,9))
    print("Separate CE upper =", outward(separate_ce,True,9))
    print("Joint policy CE lower =", outward(lower,False,9))
    print("Unrestricted CE upper =", outward(overall_ce,True,9))
    print("Strict CE advantage >=",outward(lower-separate_ce,False,9))
    print("Feasible utility shift before G >=",outward(shift_low,False,15))
    for g,lo,hi in [(0,'-0.111072672','-0.111052514'),(1,'-0.301926824','-0.301872031')]:
        wl,wh = -exp_box(up(g-lower))[1],-exp_box(-up(overall_ce-g))[0]
        require(F(lo)<=wl<=wh<=F(hi),"published welfare enclosure")
        print("Welfare at G=%d in"%g,outward(wl,False,9),outward(wh,True,9))
    return lower,separate_ce


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("witness.json")
    joint(json.loads(path.read_text(encoding="utf-8")))
