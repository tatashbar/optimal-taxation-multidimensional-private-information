"""Two sources: the upper bound for all separate taxes (Theorem 5), and an explicit joint tax that does better.
Run python policy.py [theta1 theta2 [G]] to evaluate that joint tax at a rational type.
"""
import json, sys
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
from verify import require, up, exp_box, log_upper, outward, verify
lam=F(2,25)
def plus(*polys):
    return [sum(p[i] for p in polys if i<len(p)) for i in range(max(map(len,polys)))]
def times(*polys):
    result=[F(1)]
    for p in polys:
        out=[F(0)]*(len(p)+len(result)-1)
        for i,a in enumerate(p):
            for j,b in enumerate(result):
                out[i+j]+=a*b
        result=out
    return result
def scale(p,s):
    return [s*v for v in p]
def primitive(p,c=0):
    return [F(c)]+[F(v)/(i+1) for i,v in enumerate(p)]
def avg(p):
    return sum(primitive(p))
def val(p,x):
    ans=F(0)
    for v in reversed(p):
        ans=v+x*ans
    return ans
def root(x,precision=10**20):
    return F(isqrt((x.numerator*precision**2)//x.denominator),precision)
def build(n,w):
    nodes=[]
    A=F(0)
    for i in range(n+1):
        t=1+F(i,n)
        nodes.append(F(round(10**8*t/(t+2*A)),10**8))
        if i<n: A+=(w[i]-1)/n
    require(min(nodes)>0 and max(nodes)<=1,'z range')
    cells=[]
    f0=F(0)
    for i in range(n):
        t=[1+F(i,n),F(1,n)]
        z=[nodes[i],nodes[i+1]-nodes[i]]
        for u in [F(0),F(1)]:
            require(2*val(z,u)+val(t,u)*z[1]*n>=F(4,5),'curvature')
        f=primitive(scale(times(t,z,z),F(1,n)),f0)
        cells.append((t,z,f))
        f0=sum(f)
    return cells
def moment_bounds(cells,mean):
    n=len(cells)
    moments=[F(0)]*5
    sq=F(0)
    for t,z,f in cells:
        h=plus(f,[-mean])
        d=[F(0)]+f[1:]
        poly=term=[F(1)]
        for k in range(1,5):
            term=scale(times(term,d),-F(1,k))
            poly=plus(poly,term)
        mid=exp_box(up(-f[0]))[1]
        low=exp_box(-up(f[0]))[0]
        require(mid-low <= F(1,10**18),'endpoint exponential')
        for j in range(5):
            moments[j]+=mid*avg(times(poly,*([h]*j)))/n
        a=scale(h,lam)
        term=poly=[F(1)]
        for k in range(1,12):
            term=scale(times(term,a),F(3-2*k,2*k))
            poly=plus(poly,term)
        sq+=avg(poly)/n
    err=F(2,n)**5/120+F(1,10**18)
    return sq,[up(v+err) for v in moments]
def separate(n,w):
    entropy=sum(a*log_upper(a) for a in w)/n
    A=F(0); total=F(0)
    for i in range(n+1):
        t=1+F(i,n)
        total+=(1 if i in (0,n) else 2)*up(t**3/(2*(t+2*A)))
        if i<n: A+=(w[i]-1)/n
    return 2*entropy+total/n
def certificate(data):
    base,upper=verify(data)
    n=data['n']; w=[F(a,data['scale']) for a in data['w']]
    sep=separate(n,w)
    cells=build(n,w)
    mean=sum(avg(f) for t,z,f in cells)/n
    require(0<=mean<=F(3,5) and sum(cells[-1][2])-mean<=1,'h range')
    sq,(m0e,m1e,m2e,m3e,m4e)=moment_bounds(cells,mean)
    require(m1e<0,'negative first moment')
    require(m3e<0 and 4*m3e**2>lam*m4e**2/(1-lam/5),'cubic dominates tail')
    Z=m0e**2-lam*m1e**2+lam**2*m2e**2/2
    ey=sum(avg(times(t,t,z)) for t,z,f in cells)/n
    cost=sum(avg(times(t,t,z,z)) for t,z,f in cells)/n
    err=lam**12/(1-lam)
    shift= -up(-(2*ey*(sq-err)-cost-2*mean))
    require(2*ey*(sq+err)-cost-2*mean-shift < F(1,10**11),'revenue precision')
    lower=shift-log_upper(Z)
    print('Joint policy guaranteed shift before G:',shift)
    print('Separate upper:',outward(sep,True,9))
    print('Joint lower:',outward(lower,False,9))
    print('Joint advantage over all separate taxes >=',outward(lower-sep,False,9))
    print('Unrestricted upper:',outward(upper,True,9))
    print('Joint CE regret <=',outward(upper-lower,True,9))
    require(base<=sep<lower<=upper,'value order')
    for g in (0,1):
        wl=-exp_box(g-lower)[1]
        wh=-exp_box(g-upper)[0]
        print('G',g, 'welfare:',outward(wl,False,9),outward(wh,True,9),
              'regret <=',outward(wh-wl,True,9))
    return cells,mean,shift,lower,upper
def query(cells,mean,shift,args):
    n=len(cells)
    g=F(args[2]) if len(args)==3 else F(1)
    f=[]; y0=[]
    for item in args[:2]:
        x=F(item)
        require(1<=x<=2,'productivity outside [1,2]')
        i=min(n-1,int((x-1)*n)); r=(x-1)*n-i
        _,z,p=cells[i]
        f.append(val(p,r)); y0.append(x*x*val(z,r))
    factors=[1+lam*(f[1-i]-mean) for i in range(2)]
    ysq=[y0[i]**2*factors[i] for i in range(2)]
    c=sum(f)+lam*(f[0]-mean)*(f[1]-mean)+shift-g
    c+=sum(ysq[i]/(2*F(args[i])**2) for i in range(2))
    print('Exact squared outputs:',*ysq)
    print('Exact consumption:',c)
    print('Tax interval:',outward(sum(map(root,ysq))-c,False,15),
          outward(sum(map(root,ysq))+F(2,10**20)-c,True,15))
if __name__=='__main__':
    cells,mean,shift,lower,upper=certificate(json.loads(Path(__file__).with_name('witness.json').read_text()))
    if len(sys.argv) in [3,4]: query(cells,mean,shift,sys.argv[1:])
