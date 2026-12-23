"""Exact tests, at finitely many points, of identities used in the proof of Theorem 6.

Nothing here estimates the number of sources at which the asymptotic statements apply.
"""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from math import sqrt, log, pi, exp

def moment(j):
    return F(2**(j+1)-1, j+1)

mu = moment(2)/2
var = moment(4)/4-mu**2
assert mu == F(7,6) and var == F(17,90)
c0=float(mu)/sqrt(2*pi*float(var))
for t in [-1,1]:
    assert .05 < (c0*exp(t)/(1+c0*exp(t)))**2 < .75

def b(x):
    return (x-1)*(2-x)*(x+3)/6

def bp(x):
    return (2-x)*(x+3)/6-(x-1)*(x+3)/6+(x-1)*(2-x)/6

# Scalar optimum of the pointwise loss including information rents.
n=0
for sp,B,z in product(range(1,15),range(1,10),range(20)):
    sp,B,z = F(sp), F(B,10), F(z,7)
    a=sp/(sp+B)
    assert sp*(1-z)**2+B*z*z == sp*B/(sp+B)+(sp+B)*(z-a)**2
    H=B/sp
    assert H/(1+H)-H*z/(1+H*z) == H*(1-z)/(1+H)**2+H**2*(z-1)**2/((1+H)**2*(1+H*z))
    # Mixed distortion and utility transport minimization.
    assert (1-z)**2+H*z*z == H/(1+H)+(1+H)*(z-1/(1+H))**2
    n+=1
print(n,'scalar distortion and moving-density identities passed')

# Varying-width endpoint field with parameter derivative.
def cutoff(t):
    return min(t,F(1))**2*(3-2*min(t,F(1)))

def slope(t):
    return 6*t*(1-t) if t<1 else F(0)

def field(x,delta):
    a=(x-1)/delta
    c=(2-x)/delta
    z=cutoff(a)*cutoff(c)
    za=slope(a)*cutoff(c)
    zc=slope(c)*cutoff(a)
    return x*z,z+x*(za-zc)/delta,-x*(a*za+c*zc)/delta

n=0
for delta in [F(1,8), F(1,6), F(1,4)]:
    for u in product([F(i,12) for i in [13,14,17,21,23]],repeat=3):
        d=len(u)
        S=sum(x*x/2 for x in u)
        g,gp,gw=map(list,zip(*(field(x,delta) for x in u)))
        C=sum(x*y for x,y in zip(u,g))
        Cw=sum(x*y for x,y in zip(u,gw))
        D=sum(gp)/C-sum(a*(a+x*c) for x,a,c in zip(u,g,gp))/C**2
        direct=0
        for x,a,c,e in zip(u,g,gp,gw):
            param=delta*x/2
            direct+=(c+param*e)/C-a*(a+x*c+Cw*param)/C**2
        assert direct==D
        beta=[2*S*y/x/C for x,y in zip(u,g)]
        assert sum(x*x*z/2 for x,z in zip(u,beta))==S
        # Signed first variation at a scalar earnings ratio.
        h=F(3,2)
        A=var*d
        r=A/h
        t=(S-d*mu+r)/h
        C1=sum(x*b(x) for x in u)
        assert sum(bp(x) for x in u)+C1*(1/S-1/h)==-h*t+(A-C1)/h+C1/S
        n+=1
print(n,'cutoff derivatives, normalizations and signed drift identities passed')

# Count by convolution, compare actual bins with the direct product law.
def add(a,b):
    return tuple(x+y for x,y in zip(a,b))
bins=[F(2*i+1,16)+1 for i in range(8)]
labels=[(x*x/2,max(F(0),x-F(7,4))) for x in bins]
def winner(z):
    return max([(F(0),F(0),F(0)),(F(1,3),F(1,2),F(-1)),(F(1),F(0),F(-5))],
               key=lambda a:a[0]*z[0]+a[1]*z[1]+a[2])
def statistic(x,z):
    a,b,c=winner(z)
    q=x**4/2*(a+b*(x>F(7,4))/x)
    return (a*z[0]+b*z[1]+c,q)

counts={(F(0),F(0)):1}
for d in range(1,5):
    explicit=defaultdict(int)
    for ids in product(range(len(bins)),repeat=d):
        z=(F(0),F(0))
        for i in ids:
            z=add(z,labels[i])
        explicit[statistic(bins[ids[0]],z)]+=1
    dyn=defaultdict(int)
    nxt=defaultdict(int)
    for z,count in counts.items():
        for x,y in zip(bins,labels):
            total=add(z,y)
            nxt[total]+=count
            dyn[statistic(x,total)]+=count
    assert dyn==explicit and sum(dyn.values())==len(bins)**d
    counts=nxt
print('Two-sum quadrature matched exact choice and first-coordinate slope laws in dimensions 1 through 4')
