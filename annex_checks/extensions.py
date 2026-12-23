"""Exact arithmetic for the rational constants in the proofs of Proposition 30, Proposition 31, Proposition 34 and Proposition 36.
"""
from fractions import Fraction as F
from math import factorial,isqrt
if not __debug__: raise RuntimeError('Use assertions')

def e(a,n=55):
    a=F(a)
    assert 0<=a<n+2
    s=sum(a**i/factorial(i) for i in range(n+1))
    return s,s+(a**(n+1)/factorial(n+1))/(1-a/(n+2))

def atoms():
    assert e('3.5')[0]>16 # F positive at d=8, then increasing
    assert 1-1/e('0.05')[0]>1/e('3.1')[0]
    assert 1+F('3.1')+1/e(1)[0]<F('4.5')
    t,u,y=F(3,2),F(7,3),F(26,5)
    k=3*t*t/(2*y*y*(y/u-1))
    assert k==F(23625,232544)
    a=3*t*t/(2*y)-F(1,2)+k*(y*y/(2*u)-y-F(1,10))
    b=3*t/y
    c=k*(y/u)**2/2
    moment=lambda j:F(2**(j+1)-1,j+1)
    assert (moment(1),moment(2))==(t,u)
    z=(-b*t+c*u,b,-c)
    assert sum(s*moment(j) for j,s in enumerate(z))==0
    v=sum(s*r*moment(j+i) for j,s in enumerate(z) for i,r in enumerate(z))
    assert v==b*b/12+F(34,45)*c*c-b*c/2==F(327105,244985104)
    h=8*a-1-F(9,2)*k
    assert a==F(92671,465088) and h==F(63655,465088)>0 and h*h>8*v
    print('PASS  total atom bound. Variance',v,'strict squared margin',h*h-8*v)

def mass():
    # log(2)=2atanh(1/3)
    lo=2*sum(F(1,(2*i+1)*3**(2*i+1)) for i in range(8))
    hi=lo+F(2,17*3**17)*F(9,8)
    assert 7-10*lo<F(4,15)**2 and hi-F(1,2)<F(4,15)
    assert F(141,100)**2<2 and 2*(2-F(141,100))**2<F(4,5)
    assert e(F(9,5))[1]*F(165,1000)<1
    assert 2*F(22,7)*e(1)[1]<25 and e(4)[1]<60
    assert F(3,4)/60/200==F(1,16000)
    for p in (F(1,3),F(4,5),F(3,2)):
        for t in (F(1),F(7,5),F(2)):
            for u in (F(11,10),F(3,2),F(19,10)):
                r=t/u
                deriv=t*p/u-t*t/(2*u*u)-F(1,2)
                assert r**3/p+F(1,2)-3*r*r/2==-deriv+r*(p-r)**2/p
    print('PASS  separated fraction, inverse identity and list constants')

def queries():
    assert e(2)[1]<8
    for d,s in ((4097,1),(5001,3),(6401,1),(16385,1)):
        n=d-1;r=s*isqrt(n)
        h=F(1,10**12*s**4); step=F(1,1000*s**2); gap=F(1,10**8*s**4)
        assert d<=4*r*r and (F(1,4*s)-4*h)**2/2>step
        assert 2*(1-h)-F(3,2)>F(49,100)
        assert (1-h)*F(49,100)**2/320>gap
        dx=step/(2*(1+h)*(1+step+h))
        assert dx>F(49,100000*s**2) and F(95,100)*dx*F(3,2)**2/2>F(1,2000*s**2)
        assert (1-h)*F(1,4000*s**2)**2/4>gap
        assert gap-8*h>F(1,10**9*s**4)
        lower=F(r,5)**n*h/((n+1)*(n*r+1))-1
        bitlower=(lower.numerator//lower.denominator).bit_length()-1
        assert bitlower>3*n
        print('r',r,'s',s,'d',d,'query lower bound exceeds 2^'+str(bitlower))
    print('PASS  CE gap, grant, private bit and packing margins')

def kernel(A):
    """Construct an extreme point in [-1,1]^n meeting exact homogeneous probes."""
    rows=[list(map(F,a)) for a in A]
    n=len(rows[0]);rows.append([F(1)]*n)
    x=[F(0)]*n
    while True:
        ids=[j for j in range(n) if abs(x[j])<1]
        m=[[row[j] for j in ids] for row in rows]
        piv=[]
        for j in range(len(ids)):
            k=len(piv)
            i=next((i for i in range(k,len(m)) if m[i][j]),None)
            if i is None: continue
            m[i],m[k]=m[k],m[i]
            m[k]=[v/m[k][j] for v in m[k]]
            for i in range(len(m)):
                if i!=k:m[i]=[u-m[i][j]*v for u,v in zip(m[i],m[k])]
            piv.append(j)
        if len(piv)==len(ids):break
        v=[F(0)]*len(ids)
        j=next(j for j in range(len(v)) if j not in piv);v[j]=F(1)
        for i,p in enumerate(piv):v[p]=-m[i][j]
        step=min(((1 if t>0 else -1)-x[a])/t for a,t in zip(ids,v) if t)
        assert step>0
        for a,t in zip(ids,v):x[a]+=step*t
    assert max(map(abs,x))<=1 and len(ids)<=len(rows)
    assert all(sum(a*b for a,b in zip(row,x))==0 for row in rows)
    return x

if __name__=='__main__':
    atoms();mass();queries()
    A=[[(i*j+j**i+3)%37 for j in range(32)] for i in range(1,6)]
    x=kernel(A)
    print('PASS  exact kernel example. Saturated labels',sum(abs(t)==1 for t in x),'of',len(x))
