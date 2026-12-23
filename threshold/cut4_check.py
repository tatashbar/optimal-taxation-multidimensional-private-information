"""A second verification of the bounds in Theorem 2(c), and the two scalar inequalities in its proof.

Only the coefficients in corner_polynomials.json are shared with weight_box.py. The scalar inequalities use
Bernstein positivity. The bounds on the square check algebraic and radial differential residuals of auxiliary
polynomials. All decisions are integer or Fraction inequalities.
"""
from fractions import Fraction as Q
from itertools import combinations_with_replacement
from math import comb, factorial, isqrt, lcm
from pathlib import Path
import json

def ensure(ok):
    if not ok:
        raise ArithmeticError('Invalid cutoff certificate')

def scalar_signs():
    # Logarithmic derivative t*d/dt on polynomials in A.
    def add(x,y):
        a=[Q(0)]*max(len(x),len(y))
        for p in (x,y):
            for i,r in enumerate(p):
                a[i]+=r
        return a
    def mul(x,y):
        a=[Q(0)]*(len(x)+len(y)-1)
        for i,r in enumerate(x):
            for j,s in enumerate(y):
                a[i+j]+=r*s
        return a
    def dot(x):
        return mul([7,-2],[i*x[i] for i in range(1,len(x))]) if len(x)>1 else [Q(0)]
    def second(x,slope):
        # g=x(A)F, dot F = slope(A)*F. Return g_ss/(F*(h/t)^2).
        first=add(dot(x),mul(x,slope))
        return add(dot(first),mul(first,add([2,-1],slope)))
    # sqrt(K) is proportional to t^(3/4) h^(-1/4).
    mu=[3,-1]
    b=add([Q(3,4)],mul([-Q(1,4)],mu))
    first=second([1],b)
    second_sign=mul([-1],second(add([3],mu),mul([Q(1,2)],add([1],mu))))
    ensure(first==[Q(7,4),0,Q(-3,16)])
    ensure(second_sign==[1,Q(13,2),Q(-9,2),Q(3,4)])
    def bernstein(x,a,b):
        n=len(x)-1
        shifted=[sum(x[j]*comb(j,k)*a**(j-k)*(b-a)**k for j in range(k,n+1))
                 for k in range(n+1)]
        return [sum(shifted[k]*comb(i,k)/comb(n,k) for k in range(i+1))
                for i in range(n+1)]
    for name,x in [('sqrt(K)',first),('-4f',second_sign)]:
        ends=[Q(0),Q(21,16),Q(21,8)]
        m=min(min(bernstein(x,a,b)) for a,b in zip(ends,ends[1:]))
        ensure(m>0)
        print(name,'normalized second derivative at least',m)
    ensure(sum(second_sign[k]*Q(21,8)**k for k in range(4))*4==Q(1271,512))
    ensure(3-Q(21,8)==Q(3,8))
    # The product rule and tilted Hessian variation have matching coefficients.
    # Multiply K(U_iiee + 4c U_iie + 2c^2 U_ii) with c=K_e/(2K).
    ensure(4*Q(1,2)==2 and 2*Q(1,2)**2==Q(1,2))

N=15
DEN=lcm(*range(1,N+1))
ZDEN=2*10**12*DEN**2
scale=10**17
M=5
exps=[(i,n-i) for n in range(M+1) for i in range(n+1)]
zero=(0,0)
def trials(c):
    # T_k(2x-1) is the real part of (sqrt(x)+i sqrt(1-x))^(2k).
    # Integrate after multiplying by x(1-x).
    basis=[{0:DEN}]
    for k in range(13):
        p={}
        for j in range(k+1):
            for l in range(k-j+2):
                i=j+l+2
                coef=(-1)**(k-j+l)*comb(2*k,2*j)*comb(k-j+1,l)
                p[i]=p.get(i,0)+coef*(DEN//i)
        ensure(p.get(1,0)==0 and sum(i*r for i,r in p.items())==0)
        basis.append(p)
    ensure(len(c)==105 and all(type(v)==int for v in c))
    z={(1,0):ZDEN,(0,1):ZDEN,(0,2):ZDEN//2,(2,0):ZDEN//2}
    for (a,b),w in zip(combinations_with_replacement(range(14),2),c):
        for i,r in basis[a].items():
            for j,s in basis[b].items():
                z[i,j]=z.get((i,j),0)+w*r*s
                z[j,i]=z.get((j,i),0)+w*r*s
    ensure(z[zero]==0 and all(z[i,j]==z[j,i] for i,j in z))
    return z

def shift(z,a,b,n):
    # Pull back directly to [(a-1)/n,(a+1)/n] times the analogous b interval.
    def one(p,a):
        q={}
        table=[[comb(i,h)*a**(i-h)*n**(N-i) for h in range(i+1)] for i in range(N+1)]
        for (i,j),v in p.items():
            for h,m in enumerate(table[i]):
                q[j,h]=q.get((j,h),0)+m*v
        return q
    return one(one(z,a),b),ZDEN*n**(2*N)

def mul(x,y):
    p={}
    for (i,j),v in x.items():
        if v:
            for (a,b),w in y.items():
                k=(i+a,j+b)
                p[k]=p.get(k,0)+v*w
    return p

def lin(*args):
    p={}
    for c,x in args:
        for ij,v in x.items():
            p[ij]=p.get(ij,0)+v*c
    return p
def norm(p):
    return sum(map(abs,p.values()))
def minimum(p):
    return p[zero]-sum(abs(x) for k,x in p.items() if k!=zero)
def part(p,d):
    x={}
    for (i,j),v in p.items():
        if d==0 and i:
            x[i-1,j]=i*v
        elif d==1 and j:
            x[i,j-1]=j*v
    return x
def rad(p):
    return {(i,j):(i+j)*v for (i,j),v in p.items() if i+j}
def approx_root(p,t):
    # Coefficient recursion via algebraic residual, solving p*r^2=t.
    r0=isqrt(scale**2*t[zero]//p[zero])
    if r0==0:raise ArithmeticError
    r={zero:r0}
    for total in range(1,M+1):
        sq=mul(r,r)
        for i in range(total+1):
            j=total-i
            old=sum(v*p.get((i-a,j-b),0) for (a,b),v in sq.items())
            r[i,j]=(scale**2*t.get((i,j),0)-old)//(2*p[zero]*r0)
    return r

def flux(z,den,a,n,d):
    p=lin((n,part(z,d)))
    j=lin((n,part(p,d)))
    t={zero:den+a*(den//n),(1-d,d):den//n}
    if minimum(p)<=0:raise ArithmeticError
    r=approx_root(p,t)
    if minimum(r)<=0:raise ArithmeticError
    r2=mul(r,r)
    defect=lin((1,mul(p,r2)),(-scale**2,t))
    # |sqrt(t/p)-r| <= |t-pr^2|/(p*r) after undoing scaling.
    err=Q(norm(defect),scale*minimum(p)*minimum(r))
    lip=Q(3,4)*(1+Q(norm(j),den)*(Q(norm(r),scale)+err)**2)
    value=lin((3*scale**2*den,r),(-1,mul(mul(r,r2),j)))
    return value,lip*err  # denominator 4*scale^3*den

def exp_poly(z,den,g):
    # Approximant for exp(-g*z), controlled by integration along a radius.
    w=lin((-g.numerator,z))
    base=den*g.denominator
    if 4*(norm(w)-abs(w[zero]))>base or not -8*base<=w[zero]<=0:
        raise ArithmeticError
    # Use alternating odd/even Taylor sums at the center, rounded to a scale^-1 grid.
    L=57
    m=w[zero]
    acc=0
    for i in range(L+1):
        acc+=m**i*base**(L-i)*(factorial(L)//factorial(i))
    d0=base**L*factorial(L)
    r0=acc*scale//d0
    c_error=Q(1,scale)+Q(abs(m)**L,d0)
    p={zero:r0}
    dw=rad(w)
    for i,j in exps[1:]:
        p[i,j]=sum(v*dw.get((i-a,j-b),0) for (a,b),v in p.items())//(base*(i+j))
    # D = u*d/du+v*d/dv. Dp-(Dw)p has zero constant. Radial integration
    # costs at most its coefficient norm times exp(1/2) < 2.
    defect=lin((base,rad(p)),(-1,mul(dw,p)))
    return p,2*(c_error+Q(norm(defect),base*scale))

def box(z,n,a,b,g,bounds):
    P,den=shift(z,a,b,n)
    f,e=flux(P,den,a,n,0)
    q,j=flux(P,den,b,n,1)
    w,k=exp_poly(P,den,g)
    for sign,r in bounds:
        h=lin((sign*r.denominator,f),(sign*r.denominator,q),
              (-sign*r.numerator*4*scale**2*den,w))
        if Q(minimum(h),r.denominator*4*scale**3*den)<=e+j+r*k:
            raise ArithmeticError

def cover(z,g,bounds):
    # Start with four intervals on each axis. Triangular symmetry is optional.
    stack=[(8,a,b) for a in range(1,8,2) for b in range(1,a+1,2)]
    sizes={}
    while stack:
        n,a,b=stack.pop()
        try:
            box(z,n,a,b,g,bounds)
        except ArithmeticError:
            if n>=256:raise
            for u in (2*a-1,2*a+1):
                for v in (2*b-1,2*b+1):
                    if u>=v:stack.append((2*n,u,v))
        else:
            sizes[n]=sizes.get(n,0)+(1 if a==b else 2)
    ensure(sum(Q(4*count,n*n) for n,count in sizes.items())==1)
    print('gamma',g,'verified comparisons',[(s,str(v)) for s,v in bounds],
          'full-square cell counts by inverse radius',sorted(sizes.items()),flush=True)

if __name__=='__main__':
    scalar_signs()
    data=json.loads(Path(__file__).with_name('corner_polynomials.json').read_text())
    for key,limits in [('1/3',[(-1,Q(3,2))]),('1.0',[(1,Q(247,100)),(-1,Q(249,100))]),
                       ('1.324',[(-1,Q(3))]),('1.326',[(1,Q(3))])]:
        cover(trials(data[key]),Q(key),limits)
    print('Independent comparison and scalar tests passed.')
