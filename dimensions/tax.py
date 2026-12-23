"""Evaluate the explicit tax for two sources (Proposition 6) and enclose the optimal one.
The error bound is proved in the text and uses certify.py.
Examples: python tax.py type 6/5 9/5
          python tax.py bill 5/4 2.9
"""
from fractions import Fraction as F
from math import isqrt
from decimal import Decimal as Dec, localcontext
from functools import lru_cache
import sys
from certify import polynomial,D,n,ceil
K=F("1.697673342456")
# Sup error in unshifted levels <= 0.000060. Use 1e-10 for the shift.
ERR=F("0.0000600001")
GRADERR=F("0.00011")
A=polynomial()
def display(a,b,d=11):
    assert a<=b
    def decimal(x):
        s=str(abs(x)).zfill(d+1)
        return ('-' if x<0 else '')+s[:-d]+'.'+s[-d:]
    return '['+decimal(a*10**d//1)+', '+decimal(-(-b*10**d//1))+']'
def horner(row,x):
    t=0
    for a in reversed(row): t=t*x+a
    return t
@lru_cache(None)
def matrix(i,j):
    if i: return [[k*v for v in row] for k,row in enumerate(matrix(i-1,j)) if k]
    if j: return [[k*v for k,v in enumerate(row) if k] for row in matrix(i,j-1)]
    return A
def value(a,b,i=0,j=0):
    if not isinstance(a,Dec): a,b=F(a),F(b)
    return horner([horner(row,b-1) for row in matrix(i,j)],a-1)/D
def sqrt_bounds(a):
    assert a>=0
    m=10**20
    r=isqrt(a.numerator*m*m//a.denominator)
    return F(r,m),F(r+1,m)
def profile(a,b):
    assert 1<=a<=2 and 1<=b<=2
    u=value(a,b)+K
    p=(value(a,b,1,0),value(a,b,0,1))
    cost=(a*p[0]+b*p[1])/2
    print('utility  trial',display(u,u),'optimal',display(u-ERR,u+ERR))
    print('consumption  trial',display(u+cost,u+cost),'optimal',
          display(u+cost-ERR-2*GRADERR,u+cost+ERR+2*GRADERR))
    for j,(x,v) in enumerate(zip((a,b),p)):
        q=x**3*v
        lo,hi=sqrt_bounds(q)
        e=GRADERR*x**3 if x not in (1,2) else F(0)
        print('earnings',j+1,' trial',display(lo,hi),'optimal',
              display(max(1,sqrt_bounds(q-e)[0]),min(4,sqrt_bounds(q+e)[1])))
def locate(q,d):
    # Decimal Newton only proposes a point. The final interval uses exact
    # rational evaluation of the convex function and its supporting plane.
    with localcontext() as ctx:
        ctx.prec=max(100,2*d+70)
        target=[Dec(x.numerator)/Dec(x.denominator) for x in q]
        a,b=[(2*v).sqrt().sqrt() for v in target]
        for _ in range(35):
            p=value(a,b,1,0)
            r=value(a,b,0,1)
            h=value(a,b,1,1)
            A0=value(a,b,2,0)+3*p/a
            B0=value(a,b,0,2)+3*r/b
            f=p-2*target[0]/a**3
            g=r-2*target[1]/b**3
            if max(abs(f),abs(g))<Dec(10)**(-d-7): break
            det=A0*B0-h*h
            da=(B0*f-h*g)/det
            db=(A0*g-h*f)/det
            a=max(Dec(1),min(Dec(2),a-da))
            b=max(Dec(1),min(Dec(2),b-db))
        return round(F(a),d+10),round(F(b),d+10)
def plane(q,a,b):
    x=[-1/a**2,-1/b**2]
    grad=[a**3*value(a,b,1,0)/2-q[0],b**3*value(a,b,0,1)/2-q[1]]
    high=value(a,b)+K-sum(t*w for t,w in zip(x,q))
    low=high+sum(min(g*(-1-t),g*(-F(1,4)-t)) for t,g in zip(x,grad))
    return low,high
def net(y1,y2,d=12):
    assert min(y1,y2)>=0
    if min(y1,y2)<1 or max(y1,y2)>4: return F(0),F(0)
    q=[y1*y1/2,y2*y2/2]
    l,u=plane(q,*locate(q,d))
    if u-l<=F(1,10**d): return l,u
    # Fallback by exact support bounds, no reliance on Newton convergence.
    N=2
    while True:
        for i in range(N+1):
            for j in range(N+1):
                a,b=plane(q,1+F(i,N),1+F(j,N))
                l,u=max(a,l),min(b,u)
                if u-l<=F(1,10**d): return l,u
        N*=2
def bill(a,b):
    l,u=net(a,b)
    e=ERR if l>0 else F(0)
    print('consumption  trial',display(l,u),'optimal',display(l-e,u+e))
    print('tax  trial',display(a+b-u,a+b-l),'optimal',display(a+b-u-e,a+b-l+e))
if __name__=='__main__':
    mode,x,y=sys.argv[1:]
    {'type':profile,'bill':bill}[mode](F(x),F(y))
