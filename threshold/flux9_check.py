"""Comparison functions of one variable, in integer arithmetic: the table in Proposition 13 for two to ten sources,
and five sources with inequality aversion between 1 and 1.08 (Corollary 1).
"""
S=10**16
N=8192
assert S%N==0
def up(a,b): return -((-a)//b)
def expup(z):
    # exp(z) <= (1-z/2**20)**(-2**20) via exp(-z/n)>=1-z/n
    assert abs(z)<=4*S
    n=2**20
    r=up(S*S*n,S*n-z)
    for _ in range(20): r=up(r*r,S)
    return r
def shoot(a,G,C=0):
    # -q'' = K, K is an upper bound on target over this cell
    Q=lo=hi=mass=0
    V=a*N
    rec=[]
    for i in range(N):
        t=S+i*(S//N)
        u=t+S//N
        qm=Q//(2*N*N)+min(0,V//N-up(4*G*max(S,C),N*S))//N
        qp=up(Q,2*N*N)+up(max(0,V),N*N)
        assert t+2*qm>0 and qp>0
        p=up(u**3,(u+2*qm)**2)
        assert p<=4*S
        if C:
            rate=up(G*expup(-(G*lo//S)),S) if G*lo<=S*S else up(S*expup(-S),lo)
            K=up(rate*C*p,S*S)
        else: K=up(G*p,S)
        assert K*S<4*G*max(S,C) and t+6*qm>0
        # Exact quadratic propagation in units 1/(2*N*N*S), 1/(N*S)
        l=lo
        Q+=2*V-K
        V-=K
        mass+=expup(-(G*lo//S))
        lo+=t**3//(N*(t+2*qp)**2)
        hi+=up(p,N)
        rec.append((t,u,max(qm,0),qp,l,hi))
    return Q//(2*N*N),up(mass,N),rec
def corrected(d,H,rec):
    C=d+1
    mass=inv=prefix=lost=0
    for t,u,q,Q,l,h in rec:
        mass+=expup(-(H*l//S))
        inv+=expup(up(H*h,S))
    Z=up(mass,N)
    I=up(inv,N)
    Zp=up(Z**(d-1),S**(d-2))
    Ip=up(I**(d-1),S**(d-2))
    for t,u,q,Q,l,h in rec:
        prefix+=expup(-(H*l//S))
        b=up(C*Zp*prefix,N*S)-(t-S)
        D=max(0,q-b)
        old=lost
        if D:
            k=4*S*t**3//(t+2*Q)**3
            A=up(Q*Ip,S)
            lost+=k*D**2//(S*A)
        e=S*S//expup(up(H*h,S))
        r=up(u*u-S*S,2*S)-l
        c=H*(2*S*S-H*r)//(2*S*S)
        assert c>=0
        yield e*c*old//(S*S)

rows=[(2,104,681,156,1300),(3,79,547,130,1467),(4,65,467,117,1631),(5,55,406,108,1779),(6,48,362,100,1897),(7,43,329,100,2088),(8,39,302,96,2211),(9,36,282,91,2303),(10,33,261,87,2393)]
def verify(d,g,A,h,a):
    R=135*S//100
    G=g*S//100
    H=h*S//100
    A=A*S//1000
    b=shoot(A,G*R//S)[0]
    C=up(R*expup(up((S+d*A)*S,R)-S),S)
    q=shoot(9999*S//10000,G,C)[0]
    y,m,f=shoot(a*S//1000,H,(d+1)*S)
    P=sum(corrected(d,H,f))//(N*N)
    assert min(b,q,y)>0 and (d+1)*(m**d-P*S**(d-1)) < S**d
    print("PASS",d,g,h,"minimum endpoint (1e-16 units)",min(b,q,y),"mass upper (1e-16 units)",up((d+1)*m**d,S**(d-1))-(d+1)*P)
def fifth(h,T,a):
    # Under separation at gamma in [h,T] (in 1/1000 units).
    y,_,rec=shoot(a*S//10000,T*S//1000,6*S)
    H=h*S//1000
    assert y>0
    lo=hi=mass=0
    def cells():
        nonlocal lo,hi,mass
        for t,u,q,Q,l,b in rec:
            q=min(q,t-S)
            Q=min(Q,u-S)
            prev=lo
            lo+=t**3//(N*(t+2*Q)**2)
            hi+=up(u**3,N*(u+2*q)**2)
            mass+=expup(-(H*prev//S))
            yield (t,u,q,Q,prev,hi)
    f=list(cells())
    m=up(mass,N)
    P=sum(corrected(5,H,f))//(N*N)
    cap=up(6*m**5,S**4)-6*P
    assert cap<S
    print("PASS dimension five, rates in 1/1000 units",h,T,"endpoint, mass cap (1e-16 units)",y,cap)

if __name__=='__main__':
    if not __debug__: raise SystemExit("Run without -O")
    assert 12*79**11<100**11 and 200*(3840-1920+480-80+10-1)>121*3840
    for row in rows: verify(*row)
    fifth(1000,1010,17087)
    fifth(1010,1080,17790)
