"""Exact tests, at finitely many points, of identities used in the proof of Theorem 6.
These checks do not evaluate a limiting welfare gap.
"""
from fractions import Fraction as F
from itertools import product

def mul(p,q):
    out=[F(0)]*(len(p)+len(q)-1)
    for i,a in enumerate(p):
        for j,b in enumerate(q): out[i+j]+=a*b
    return out

def integral(p,l,r):
    return sum(c*(r**(i+1)-l**(i+1))/(i+1) for i,c in enumerate(p))

def deriv(p):
    return [(i+1)*v for i,v in enumerate(p[1:])]

def at(p,x):
    return sum(c*x**i for i,c in enumerate(p))

count=0
for n in range(1,14):
    l,r=F(1)+F(n,39),F(2)+F(n,17)
    raw=[F(1),F(n,21),F(1,n)]
    rho=[x/integral(raw,l,r) for x in raw]
    k=[F(0),F(0),F(1,2)]
    mu=integral(mul(rho,k),l,r)
    var=integral(mul(mul(k,k),rho),l,r)-mu**2
    h=mul(rho,[mu,F(0),-F(1,2)])
    hb=[F(0)]+[a/(i+1) for i,a in enumerate(h)]
    hb[0]=-at(hb,l)
    assert at(hb,l)==at(hb,r)==0 and deriv(hb)==h
    assert integral([F(0)]+hb,l,r)==var>0
    for j in range(1,10):
        u=l+(r-l)*j/10
        b=at(hb,u)/at(rho,u)
        db=(at(deriv(hb),u)-b*at(deriv(rho),u))/at(rho,u)
        assert b>0 and db+b*at(deriv(rho),u)/at(rho,u)==mu-u**2/2
        count+=1
print("Weighted one-coordinate divergences and variances:",count)
count=0
chi=[F(0),F(0),F(0),F(10),-F(15),F(6)]
for j in [1,2,3]:
    assert at(chi,F(0))==0 and at(chi,F(1))==int(j==1)
    chi=deriv(chi)
for i,j in product(range(0,27),repeat=2):
    x,y=F(i,7),F(j,9)
    phi=lambda z:z/(1+z)
    assert phi(x)+(y-x)/(1+x)**2-phi(y)==(y-x)**2/(1+x)**2/(1+y)
    count+=1
print("Tangent loss identities:",count)
count=0
for d in range(2,9):
    u=[F(1)+F(i,d+1) for i in range(1,d+1)]
    S=sum(x*x/2 for x in u)
    pi=[x*x/(2*S) for x in u]
    mean=lambda a:sum(x*y for x,y in zip(a,pi))
    assert sum(pi)==1
    for j in range(1,18):
        k=[F(min(i,j,d+1-i),j) for i in range(1,d+1)]
        C=2*S*mean(k)
        for D in [F(0),F(4,7),F(11)]:
            alpha=F(j,j+3)
            Q=2*D/C
            q=[Q*x for x in k]
            P=[alpha*Q*(1-x) for x in k]
            R=[1-alpha-alpha*x for x in q]
            assert mean(q)==D/S and mean(R)==1-alpha-alpha*D/S
            z=[F(i*j%11,5) for i in range(d)]
            w=[x-alpha for x in z]
            assert mean([a*b for a,b in zip(R,w)])==mean(R)*mean(w)+mean([a*(b-mean(z)) for a,b in zip(P,z)])
            for x,t,v,p in zip(z,w,q,R):
                assert (1-x)**2+v*x*x==(1-alpha)**2+v*alpha**2-2*p*t+(1+v)*t*t
                assert (1-x)**2+v*x*x==v/(1+v)+(1+v)*(x-1/(1+v))**2
            count+=1
print("Weighted mix and lottery square decompositions:",count)
print("PASS")
