"""Bounds on the weight of the lowest type in the relaxed solution for two sources (Theorem 2(c)).

The polynomials in corner_polynomials.json are comparison functions and not proposed taxes. All decisions use
integer arithmetic with explicit propagation of remainders. No equation is solved here.
"""
from math import isqrt,comb,lcm,factorial
from pathlib import Path
from collections import Counter
import json
N=15
S=lcm(*range(1,N+1))
D=2*10**12*S*S
U=10**22
K=4
terms=[(i,k-i) for k in range(K+1) for i in range(k+1)]
index={t:h for h,t in enumerate(terms)}
B=len(terms)
pairs=[(i,j,index[a+c,b+d]) for i,(a,b) in enumerate(terms)
       for j,(c,d) in enumerate(terms) if a+b+c+d<=K]
def ceil(a,b): return -(-a//b)
def basis():
    # S times the antiderivatives of x(1-x) T_k(2x-1), plus the constant.
    q=[[S]+[0]*N]
    past,t=[0]*16,[1]+[0]*15
    for k in range(13):
        q.append([0,0]+[(t[i-2]-(t[i-3] if i>=3 else 0))*(S//i) for i in range(2,N+1)])
        if k==0:
            past,t=t,[-1,2]+[0]*14
        else:
            past,t=t,[(4*t[i-1] if i else 0)-2*t[i]-past[i] for i in range(16)]
    for v in q:
        assert v[1]==0 and sum(i*a for i,a in enumerate(v))==0
    return q

def coefficients(c):
    assert len(c)==105 and c[0]==0
    q=basis()
    z=[[0]*16 for i in range(16)]
    h=0
    for i in range(14):
        for j in range(i,14):
            for a,w in enumerate(q[i]):
                if w:
                    for b,y in enumerate(q[j]):
                        v=w*y*c[h]
                        z[a][b]+=v
                        z[b][a]+=v
            h+=1
    z[1][0]+=D
    z[0][1]+=D
    z[2][0]+=D//2
    z[0][2]+=D//2
    assert z[0][0]==0 and z==list(map(list,zip(*z)))
    return z

def change(A,a,b):
    # Taylor coefficients under substitution x=(a+u)/b, multiplied by b^N.
    return [[sum(comb(j,i)*a**(j-i)*row[j]*b**(N-j)
                 for j in range(i,16)) for i in range(16)] for row in A]

def split(A,sgn):
    # Substitute local variable (sgn+u)/2.
    return [list(row) for row in zip(*[[
        sum(x*row[j] for j,x in ops) for ops in matrices[sgn]] for row in A])]
matrices={s:[[(j,comb(j,i)*s**(j-i)*2**(N-j)) for j in range(i,16)]
             for i in range(16)] for s in [-1,1]}

# A pair (p,e) encloses p(u,v)/U plus a pointwise error e/U, |u|,|v|<=1.
def constant(a,e=0): return [a]+[0]*(B-1),e
def norm(p): return sum(map(abs,p))
def add(x,y):
    return [a+b for a,b in zip(x[0],y[0])],x[1]+y[1]
def scale(x,a,b=1):
    return [p*a//b for p in x[0]],ceil(abs(a)*x[1],b)+(B if b!=1 else 0)
def mul(x,y):
    p,e=x
    q,f=y
    r=[0]*B
    l=norm(p)
    h=norm(q)
    omitted=l*h
    for i,j,k in pairs:
        v=p[i]*q[j]
        r[k]+=v
        omitted-=abs(v)
    return [v//U for v in r],ceil(omitted+e*h+f*l+e*f,U)+B

def series(x,kind):
    # Coefficients are those of exp or (1+x)^(+/- 1/2).
    m=norm(x[0])+x[1]
    if m>=U: raise ArithmeticError
    r=constant(U)
    for i in range(K,0,-1):
        num,den=(1,i) if kind==0 else (kind-2*(i-1),2*i)
        r=add(constant(U),scale(mul(r,x),num,den))
    return r[0],r[1]+ceil(m**(K+1),U**(K-1)*(U-m))

def relative(p):
    a=p[0][0]
    if a<=0: raise ArithmeticError
    return scale(([0]+p[0][1:],p[1]),U,a)

def flux(t,p,j):
    # 3/4 sqrt(t/p) - 1/4 (t/p)^(3/2) j
    r=mul(series(relative(t),1),series(relative(p),-1))
    root=isqrt(t[0][0]*U**2//p[0][0])
    r=mul(constant(root,1),r)
    return scale(mul(r,add(constant(3*U),scale(mul(mul(r,r),j),-1))),1,4)

assert 8**81*U<factorial(81)
def exponential(z):
    a=z[0][0]
    if not -8*U<=a<=0: raise ArithmeticError
    acc=U
    for k in range(80,0,-1): acc=U+a*acc//(k*U)
    # Horner rounding error at most exp(8) < 3^8, remainder < one unit.
    return mul(constant(acc,7000),series(([0]+z[0][1:],z[1]),0))

def prove(z,ga,lo,hi):
    counts=Counter()
    def tile(A,a,b,h):
        # Global point (t1,t2)=(1+(a+u)/h,1+(b+v)/h).
        den=D*h**(2*N)
        def jet(dx,dy):
            p=[0]*B
            tail=0
            for i in range(dx,16):
                for j in range(dy,16):
                    x=A[i][j]
                    if dx: x*=i*h
                    if dx==2: x*=(i-1)*h
                    if dy: x*=j*h
                    if dy==2: x*=(j-1)*h
                    if i+j-dx-dy<=K:
                        p[index[i-dx,j-dy]]=x*U//den
                    else: tail+=abs(x)
            return p,ceil(tail*U,den)+B
        def coordinate(a,k):
            r=constant(U+a*U//h,2)
            r[0][k]=U//h
            return r
        try:
            v=jet(0,0)
            f=add(flux(coordinate(a,2),jet(1,0),jet(2,0)),
                  flux(coordinate(b,1),jet(0,1),jet(0,2)))
            e=exponential(scale(v,-ga[0],ga[1]))
            for sign,w in [(1,lo),(-1,hi)]:
                if w is None: continue
                p,err=add(scale(f,100),scale(e,-w))
                if sign*p[0]<=norm(p[1:])+err: raise ArithmeticError
            counts[h]+=1
            return
        except ArithmeticError:
            if h>=2048: raise RuntimeError((ga,a,b,h))
        for s in (-1,1):
            Z=split(A,s)
            for t in (-1,1):
                if 2*a+t<2*b+s: continue
                tile(split(Z,t),2*a+t,2*b+s,h*2)
    first=change(list(zip(*change(z,1,2))),1,2)
    # Cross-check dyadic translation against direct expansion off the diagonal.
    for s in (-1,1):
        for t in (-1,1):
            expected=change(list(zip(*change(z,2+t,4))),2+s,4)
            assert split(split(first,s),t)==expected
    tile(first,1,1,2)
    print('gamma ratio',ga,'corner limits in hundredths',lo,hi,
          'symmetric tiles by inverse radius',sorted(counts.items()),flush=True)
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    data=json.loads(Path(__file__).with_name('corner_polynomials.json').read_text())
    for key,ga,lo,hi in [('1/3',(1,3),None,150),('1.0',(1,1),247,249),('1.324',(331,250),None,300),('1.326',(663,500),300,None)]:
        prove(coefficients(data[key]),ga,lo,hi)
