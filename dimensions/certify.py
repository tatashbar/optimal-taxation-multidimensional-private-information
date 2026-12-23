"""Two sources: exact bounds on the polynomial of trial.json, on its error in the first-order system and on the
optimal value (Theorem 1 and Proposition 6). Integer arithmetic, no numerical libraries.
The polynomial is split by exact affine substitution. Taylor models on each square are scaled by U, with an
absolute uniform error in matching units.
"""
import json
from math import comb, factorial, isqrt, lcm
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
if not __debug__: raise RuntimeError("Run without -O")
m=26
n=m+2
S=lcm(*range(1,n+1))
D=2*10**14*S*S
U=10**24
degree=11
indices=[(j,k-j) for k in range(degree+1) for j in range(k+1)]
pos={t:i for i,t in enumerate(indices)}
size=len(indices)
products=[(i,j,pos[a+c,b+d]) for i,(a,b) in enumerate(indices)
          for j,(c,d) in enumerate(indices) if a+b+c+d<=degree]
def ceil(x,y): return -(-x//y)
def polynomial():
    coeff=json.loads(Path(__file__).with_name("trial.json").read_text())
    assert len(coeff)==(m+1)*(m+2)//2 and all(type(x)==int for x in coeff)
    L=[[S]+[0]*n]
    a,b=[0]*(n+1),[1]+[0]*n
    for k in range(m):
        L.append([0,0]+[(b[j-2]-(b[j-3] if j>=3 else 0))*(S//j) for j in range(2,n+1)])
        a,b=b,([-1,2]+[0]*(n-1) if k==0 else
               [(4*b[j-1] if j else 0)-2*b[j]-a[j] for j in range(n+1)])
    assert all(v[1]==0 and sum(j*x for j,x in enumerate(v))==0 for v in L)
    A=[[0]*(n+1) for _ in range(n+1)]
    h=0
    for i in range(m+1):
        for j in range(i,m+1):
            for x,s in enumerate(L[i]):
                if s:
                    for y,r in enumerate(L[j]):
                        A[x][y]+=s*r*coeff[h]
                        A[y][x]+=s*r*coeff[h]
            h+=1
    for i in (1,2):
        A[i][0]+=D//i
        A[0][i]+=D//i
    assert A==list(map(list,zip(*A)))
    return A

# Each call substitutes (sign+new_variable)/2 for the COLUMN variable,
# multiplies by 2**n and transposes. Two calls retain the original order.
mat={s:[[(j,comb(j,i)*s**(j-i)*2**(n-j)) for j in range(i,n+1)]
        for i in range(n+1)] for s in [-1,1]}
def shift(A,s):
    return list(zip(*[[sum(v*row[j] for j,v in op) for op in mat[s]] for row in A]))
def cn(a,e=0): return [a]+[0]*(size-1),e
def add(x,y): return [a+b for a,b in zip(x[0],y[0])],x[1]+y[1]
def scale(x,a,b=1):
    return [v*a//b for v in x[0]],ceil(x[1]*abs(a),b)+(size if b!=1 else 0)
def mag(a): return sum(map(abs,a))
def times(x,y):
    p,e=x
    q,f=y
    r=[0]*size
    l,h=mag(p),mag(q)
    dropped=l*h
    for i,j,k in products:
        z=p[i]*q[j]
        r[k]+=z
        dropped-=abs(z)
    return [v//U for v in r],ceil(dropped+e*h+f*l+e*f,U)+size
def power(x,s):  # s = -1,1 for binomial s/2, 0 for exponential
    norm=mag(x[0])+x[1]
    if norm>=U: raise ArithmeticError
    y=cn(U)
    for j in range(degree,0,-1):
        a,b=(s-2*(j-1),2*j) if s else (1,j)
        y=add(cn(U),scale(times(x,y),a,b))
    return y[0],y[1]+ceil(norm**(degree+1),U**(degree-1)*(U-norm))
def relative(x):
    if x[0][0]<=0: raise ArithmeticError
    return scale(([0]+x[0][1:],x[1]),U,x[0][0])
def term(t,p,j):
    root=isqrt(t[0][0]*U**2//p[0][0])
    r=times(cn(root,1),times(power(relative(t),1),power(relative(p),-1)))
    return scale(times(r,add(cn(3*U),scale(times(times(r,r),j),-1))),1,4)
def expneg(z):
    a=-z[0][0]
    if abs(a)>2*U: raise ArithmeticError
    assert 9*2**61*U<factorial(61)
    val=U
    for j in range(60,0,-1): val=U+(a*val)//(j*U)
    return times(cn(val,10),power(([0]+[-x for x in z[0][1:]],z[1]),0))
def lower(x): return x[0][0]-mag(x[0][1:])-x[1]
def upper(x): return x[0][0]+mag(x[0][1:])+x[1]
def absolute(x): return mag(x[0])+x[1]
def require(condition):
    if not condition: raise ArithmeticError
def average(x):
    value=sum(F(v,(i+1)*(j+1)) for v,(i,j) in zip(x[0],indices) if i%2==j%2==0)
    return (value-x[1])/U,(value+x[1])/U
def surplus(t,p):
    rt=isqrt(t[0][0]*p[0][0])
    r=times(cn(rt,1),times(power(relative(t),1),power(relative(p),1)))
    return times(t,add(r,scale(p,-1,2)))
def inspect(A,a,b,h):
    # Local coordinates in [-1,1]^2, productivities 1+(a+u)/h and 1+(b+v)/h.
    den=D*h**(2*n)
    def jet(dx,dy):
        p=[0]*size
        tail=0
        for i in range(dx,n+1):
            cx=comb(i,dx)*factorial(dx)*h**(dx+dy)
            for j in range(dy,n+1):
                v=A[i][j]*cx*comb(j,dy)*factorial(dy)
                if i+j-dx-dy<=degree:
                    p[pos[i-dx,j-dy]]=v*U//den
                else: tail+=abs(v)
        return p,ceil(tail*U,den)+size
    def coordinate(x,k):
        p,e=cn(U+x*U//h,2)
        p[k]=U//h
        return p,e
    z=jet(0,0)
    require(lower(z)>=-95*U//100 and upper(z)<=155*U//100)
    require(absolute(jet(1,1))*5<=U)
    f=cn(0)
    surplus_less_z=scale(z,-1)
    for i in (0,1):
        t=coordinate((a,b)[i],pos[1-i,i])
        p,j=jet(1-i,i),jet(2-2*i,2*i)
        require(lower(p)*100>=82*U)
        require(lower(add(scale(p,100),scale(t,-65)))>=0)
        require(upper(add(scale(p,100),scale(t,-101)))<=0)
        require(lower(j)*10>=-21*U and upper(j)<=4*U)
        require(lower(add(times(t,add(j,cn(-U))),scale(p,3)))>=0)
        f=add(f,term(t,p,j))
        surplus_less_z=add(surplus_less_z,surplus(t,p))
    for i in range(4):
        require(absolute(jet(3-i,i))<=1000*U)
    wt=expneg(z)
    R=absolute(add(f,scale(wt,-1)))
    require(R*10**5<=U)
    # Spend more subdivisions on squares with larger residuals.
    if h<128: require(R*10**7<=3*U)
    if h<512: require(R*10**6<=2*U)
    require(surplus_less_z[1]*10**13<2*U and wt[1]*10**13<2*U)
    return R,average(surplus_less_z),average(wt)

def verify():
    count=Counter()
    summary=[0,F(0),F(0)]
    moments=[F(0)]*4
    def visit(A,a,b,h):
        try:
            R,pair1,pair2=inspect(A,a,b,h)
        except ArithmeticError:
            if h>=4096: raise RuntimeError((a,b,h))
            for t in (-1,1):
                B=shift(A,t)
                for s in (-1,1):
                    if 2*a+s>=2*b+t: visit(shift(B,s),2*a+s,2*b+t,2*h)
            return
        count[h]+=1
        mass=F(4 if a==b else 8,h*h)
        summary[0]=max(summary[0],R)
        summary[1]+=mass*F(R,U)**2
        summary[2]+=mass
        for i,x in enumerate(pair1+pair2): moments[i]+=mass*x
    visit(shift(shift(polynomial(),1),1),1,1,2)
    print('Tiles by inverse half-width',sorted(count.items()))
    print('Area',summary[2], 'residual sup x 10^12 <=',ceil(summary[0]*10**12,U))
    ms=summary[1]*10**24
    print('Residual L2 x 10^12 <=',isqrt(ms.numerator//ms.denominator)+1)
    assert summary[2]==1 and summary[0]*10**5<=U
    assert summary[1]<=F(3,10**7)**2
    print('PASS  continuum trial and residual bounds')
    l,r,w1,w2=moments
    def show(name,a,b):
        print(name,'x 10^15 in',a*10**15//1,-((-b)*10**15//1))
    show('Trial CE shift',l-F(1,2),r-F(1,2))
    show('Trial normalization',w1,w2)
    lo=l+F(1,2)-w2
    hi=r+F(1,2)-w1+5*F(3,10**7)**2
    show('Optimal CE',lo,hi)
    def ex(x):
        assert 0 < x < 2
        s=F(1)
        for j in range(40,0,-1): s=1-x*s/j
        return s
    show('Optimal welfare',-ex(lo),-ex(hi)+F(2**41,factorial(41)))
    # Verify all reported enclosures directly, before any decimal presentation.
    assert F("1.697673342456099")<=l-F(1,2)<=r-F(1,2)<=F("1.697673342456130")
    assert F("1.000000000005266")<=w1<=w2<=F("1.000000000005267")
    assert F("1.6976733424508")<=lo<=hi<=F("1.6976733424514")
    assert F("-0.1831090609004")<=-ex(lo)
    assert -ex(hi)+F(2**41,factorial(41))<=F("-0.1831090609002")
    trial=F("1.697673342456")
    assert l-F(1,2)>=trial
    assert hi-trial+w2-1<F(7,10**13)
    assert max(abs(lo-trial),abs(hi-trial))<F(1,10**10)
    assert summary[0]*10**12<=8038397*U and summary[1]<=F(231934,10**12)**2
    assert lo-F(".95")-F(".00006")>F(".74")
    print('PASS  reported allocation, CE, trial budget, regret and welfare enclosures')
    return l,r,w1,w2
if __name__=='__main__': verify()
