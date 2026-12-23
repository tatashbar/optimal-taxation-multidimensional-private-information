"""Five to nine sources: interval verification of the inequality in Proposition 15 for one explicit function.
The multipliers are in slabs5.json to slabs9.json. The search for them is optional and makes no decisions.
"""
from math import isqrt,factorial
from functools import lru_cache
from pathlib import Path
import sys,json
from fractions import Fraction as F
if not __debug__: raise RuntimeError('Use assertions')
U=10**15
def ceil(x,y):return -(-x//y)
def bounds(x):return x*U//1,-(-x*U//1)
def plus(x,y):return x[0]+y[0],x[1]+y[1]
def neg(x):return -x[1],-x[0]
def scale(x,k,b=1):
    a,c=x[0]*k,x[1]*k
    return min(a,c)//b,ceil(max(a,c),b)
def mul(x,y):
    z=[x[0]*y[0],x[0]*y[1],x[1]*y[0],x[1]*y[1]]
    return min(z)//U,ceil(max(z),U)
def exp0(x):
    # exp(x/U) by Taylor at x/(128U) followed by seven squarings
    assert -128*U<=x<=128*U and 3*U<factorial(21)
    v=U
    for k in range(20,0,-1):v=U+x*v//(128*k*U)
    a,b=max(0,v-4),v+4
    for _ in range(7):a,b=a*a//U,ceil(b*b,U)
    return a,b
def decay(x,c,b=1):
    a,e=scale(x,-c,b)
    return exp0(a)[0],exp0(e)[1]
def derive(P):return [i*v for i,v in enumerate(P) if i]
L=list(map(F,['0','0','1/2','-1','609/400','-127/100','113/300']))
def horner(P,x):
    s=F(0)
    for c in reversed(P):s=c+x*s
    return s
M=horner(L,1)
assert M==F(31,240)
def ran(P,i,h):
    # exact Taylor polynomial at midpoint, with absolute tail
    s=F(2*i+1,2*h);x=horner(P,s)
    r=F(0)
    for k in range(1,len(P)):
        P=derive(P)
        r+=abs(horner(P,s))/((2*h)**k*factorial(k))
    return bounds(x-r)[0],bounds(x+r)[1]
@lru_cache(None)
def line(i,h):
    a,b=F(i,h),F(i+1,h)
    t=(bounds(1+a)[0],bounds(1+b)[1])
    l=(bounds(horner(L,a))[0],bounds(horner(L,b))[1])
    return t,l,ran(derive(L),i,h),ran(derive(derive(L)),i,h),bounds(a+a*a/2)[0]
def slab(d,k,n):
    s=(bounds(d*M*k/n)[0],bounds(d*M*(k+1)/n)[1])
    A=scale(decay(s,48),34,100)
    B=scale(decay(s,253,100),382,100)
    # g(S) is increasing
    g=ceil(s[1],100)+ceil(34*U//100-A[0],48)+ceil((382*U//100-B[0])*100,253)
    gp=plus((U//100,U//100),plus(A,B))
    gpp=neg(plus(scale(A,48),scale(B,253,100)))
    return s,g,gp,gpp
def verify(d,k,n,be,la):
    S,g,v,w=slab(d,k,n)
    mx=bounds((d-1)*M)[1]
    def cell(i,h):
        t,l,lp,lpp,e=line(i,h)
        assert lp[0]>=-U//2
        if l[0]>S[1] or l[1]+mx<S[0]:return 1
        p=plus(t,neg(mul(v,lp)))
        if p[0]>=U//100 and p[1]<=10*U:
            j=plus((U,U),neg(plus(mul(v,lpp),mul(w,mul(lp,lp)))))
            f=t[0]*U//p[1],ceil(t[1]*U,p[0])
            root=isqrt(f[0]*U),1+isqrt(f[1]*U)
            left=(2-d)*U//2+scale(mul(root,plus((3*U,3*U),neg(mul(f,j)))),d,4)[0]
            q=plus(scale(l,d),neg(S))
            expo=g-d*e+scale(q,be,1000)[1]
            if -128*U<expo<128*U and left-scale(q,la,1000)[1]>ceil(((d+1)*10**10+1)*exp0(expo)[1],10**10):
                return 1
        if h>=max(128,8*n):raise ArithmeticError
        return cell(2*i,h*2)+cell(2*i+1,h*2)
    return cell(0,1)
def candidate(d,k,n):
    import numpy as np
    S=float(d*M)*(k+.5)/n
    y=np.linspace(0,1,2501)
    l=np.polynomial.polynomial.polyval(y,list(map(float,L)))
    y=y[(l<=S)&(l+(d-1)*float(M)>=S)]
    y=np.r_[y, np.interp([max(0,S-(d-1)*float(M)),min(S,float(M))],l,np.linspace(0,1,2501))]
    l,lp,lpp=[np.polynomial.polynomial.polyval(y,list(map(float,p))) for p in (L,derive(L),derive(derive(L)))]
    t=1+y
    a=.34*np.exp(-48*S);b=3.82*np.exp(-2.53*S)
    g=.01*S+(.34-a)/48+(3.82-b)/2.53
    p=t-(.01+a+b)*lp;j=1-(.01+a+b)*lpp+(48*a+2.53*b)*lp**2
    z=1+d*((t/p)**.5*(.75-.25*t/p*j)-.5)
    q=d*l-S
    # subgradient maximization of the minimum of the affine/exponential bounds
    # in the two dual parameters
    from scipy.optimize import minimize
    A=(d+1)*np.exp(g-d*(y+.5*y*y))
    def obj(x):
        E=A*np.exp(x[0]*q)
        r=x[1]*q+E-z
        i=r.argmax()
        return r[i],np.array([E[i]*q[i],q[i]])
    r=minimize(obj,[9,-8],jac=True,method='L-BFGS-B',bounds=[(-2,24),(-150,50)])
    # Nelder Mead with non-tiny simplex gives a second, derivative-free fit
    r2=minimize(lambda x:obj(x)[0],r.x,method='Nelder-Mead',bounds=[(-2,24),(-150,50)],options={'maxiter':140})
    return tuple(round(float(x)*1000) for x in (r2.x if r2.fun<r.fun else r.x))
def one(d,read=None):
    ret=[];cnt=0
    def rec(k,n):
        nonlocal cnt
        if read is not None:
            i,h,b,l=next(read)
            assert h>=n
            if h==n:
                assert i==k and type(b)==type(l)==int
                cnt+=verify(d,k,n,b,l);ret.append((k,n,b,l))
                return
            read.back()
        elif n>=16:
            b,l=candidate(d,k,n)
            try:
                cnt+=verify(d,k,n,b,l);ret.append((k,n,b,l))
                return
            except ArithmeticError:
                if n>=4096:raise RuntimeError((d,k,n,b,l))
        rec(2*k,2*n);rec(2*k+1,2*n)
    rec(0,1)
    print('dimension',d,'slabs',len(ret),'rectangles',cnt,'max denominator',max(x[1] for x in ret),flush=True)
    return ret
class Stream:
    def __init__(self,a):self.a=a;self.i=0
    def __next__(self):self.i+=1;return self.a[self.i-1]
    def back(self):self.i-=1
if __name__=='__main__':
    # Bernstein positivity of 1-2y+4.09y^2-2.26y^3 on [0,1]
    assert min(1,F(1,3),1-F(4,3)+F(409,300),F(83,100))>0
    if len(sys.argv)>1:
        d=int(sys.argv[1]);json.dump(one(d),open('slabs%d.json'%d,'w'))
    else:
        for d in range(5,10):
            data=Stream(json.loads(Path(__file__).with_name('slabs%d.json'%d).read_text()))
            one(d,data)
            assert data.i==len(data.a)
        print('PASS  scalar supersolutions including extra 1e-10 and derivative bounds')
