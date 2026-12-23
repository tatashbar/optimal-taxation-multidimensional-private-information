"""Convert the symmetric integrated Chebyshev series of three.json or four.json into exact integer monomials.
"""
import itertools as it, json, sys, math
from pathlib import Path
def expand(name):
    with open(Path(__file__).with_name(name+'.json')) as f: data=json.load(f)
    d,n,g,c=[data[i] for i in ['d','n','deg','c']]
    assert (d,n,g) in [(3,32,42),(4,9,14)] and all(type(a)==int for a in c)
    N=n+2
    S=math.lcm(*range(1,N+1))
    den=S**d*math.factorial(d)*10**14
    T=[1]+[0]*N; old=[0]*(N+1)
    L=[[(0,S)]]
    for k in range(n):
        v=[(i,(T[i-2]-(T[i-3] if i>2 else 0))*(S//i)) for i in range(2,N+1)]
        assert sum(i*x for i,x in v)==0
        L.append([(i,x) for i,x in v if x])
        old,T=T,([-1,2]+[0]*(N-1) if k==0 else
            [(4*T[i-1] if i else 0)-2*T[i]-old[i] for i in range(N+1)])
    rows=[I for I in it.combinations_with_replacement(range(n+1),d) if sum(I)<=g]
    assert len(rows)==len(c)
    # Compute only sorted monomials. Symmetric extension is exact.
    C={}
    for I,a in zip(rows,c):
        for ind in it.product(*(L[i] for i in I)):
            powers,vals=zip(*ind)
            key=tuple(sorted(powers))
            C[key]=C.get(key,0)+a*math.prod(vals)
    print(d,N,g+2*d,den)
    for e in (1,2):
        key=(0,)*(d-1)+(e,)
        C[key]=C.get(key,0)+den//(math.factorial(d-1)*e)
    for key,x in sorted(C.items()):
        factor=math.prod(math.factorial(key.count(i)) for i in set(key))
        if x: print(*key,x*factor)
if __name__=='__main__': expand(sys.argv[1])
