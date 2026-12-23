"""The bounds of Proposition 20 for given numbers of sources, in rational arithmetic.
Usage: python highdim.py [dimension ...] [--gamma 1] [--G 0]
G is required revenue per person. The displayed quantities per source are before subtracting G.
"""
from fractions import Fraction as Q
from math import isqrt,ceil,floor
import argparse

D=10**24
def lo(x):
    return Q(floor(D*x), D)
def hi(x):
    return Q(ceil(D*x), D)
def root(x):
    x=Q(x)
    n=isqrt(floor(x*D*D))
    return Q(n,D),Q(n+1,D)

def log_unit(x):
    # 1 <= x <= 2. Use 2 atanh((x-1)/(x+1)), with a geometric tail.
    if not 1<=x<=2:
        raise ArithmeticError("unit interval")
    z=(x-1)/(x+1)
    p=z
    value=Q(0)
    for i in range(1,60,2):
        value+=2*p/i
        p*=z*z
    return lo(value),hi(value+2*p/(61*(1-z*z)))
log2=log_unit(Q(2))
def logbox(x):
    x=Q(x)
    if x<1:
        raise ArithmeticError("logarithm below one")
    k=x.numerator.bit_length()-x.denominator.bit_length()
    if (1<<k)>x:
        k-=1
    u,v=log_unit(x/(1<<k))
    return k*log2[0]+u,k*log2[1]+v

def icbrt(n):
    a,b=0,1<<((n.bit_length()+2)//3)
    while a+1<b:
        v=(a+b)//2
        if v**3<=n:
            a=v
        else:
            b=v
    return a

def bounds(d,gamma):
    if type(d)!=int or d<2 or gamma<=0:
        raise ValueError("d >= 2, gamma > 0")
    gamma=Q(gamma)
    A,a,first=Q(17*d,90),Q(5,12),Q(7*d,6)
    l,L=logbox(d)
    r0=root(A*l)[0]
    r=root(A*L)[1]
    c0=A-5*r
    c1=A-5*r0
    if c0<Q(9*d,64):
        raise ValueError("dimension too small for the speed bound")
    T=root(c0*l)[0]
    K=3/root(c0)[0]
    sd=root(d)[1]
    z0,z1=r0/A,r/A
    s0,s1=z0/(1+2*z0/9),z1/(1+2*z1/9)
    fee=lo(first-r-L/9)
    if T<=1 or s1>1 or fee<=0:
        raise ValueError("outside theorem hypotheses")
    p=hi(Q(1,d*d)+root(a+3*s1/16)[1]/((A-r)*s0))
    if p>=1:
        raise ValueError("probability bound vacuous")
    rebate=lo(fee*(1-p))
    B=lo(T-1-2*root(A+r*r)[1]/icbrt(d)
         -a*K*root(A)[1]/2-2*c1/T*logbox(1+a*K*sd)[1]
         -logbox(1+a*d*K*sd)[1]/gamma)
    ceiling=first-max(0,B)
    if not 0<rebate<=ceiling or not 0<p<1:
        raise ArithmeticError("inconsistent bounds")
    return fee,rebate,ceiling

def decimal(x,upper=False):
    k=(ceil if upper else floor)(x*10**12)
    return ("-" if k<0 else "")+str(abs(k)//10**12)+"."+str(abs(k)%10**12).zfill(12)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("d",nargs="*",type=int,default=[10**5,10**8,10**12])
    ap.add_argument("--gamma",type=Q,default=Q(1))
    ap.add_argument("--G",type=Q,default=Q(0))
    args=ap.parse_args()
    for d in args.d:
        fee,rebate,upper=bounds(d,args.gamma)
        print("dimension",d,"gamma",args.gamma,"G",args.G)
        print("tax at zero",args.G-rebate)
        print("tax at positive total income",args.G-rebate+fee)
        print("optimal CE per activity before G in",decimal(rebate/d),
              decimal(upper/d,True))
        print("fee policy CE loss per activity at most",decimal((upper-rebate)/d,True))
