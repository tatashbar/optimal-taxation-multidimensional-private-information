"""Exact margins in the stability proof for three sources (Appendix F.2) and in the proof of Proposition 40.
"""
from fractions import Fraction as F
from math import factorial
from tax import value,K,ERR
if not __debug__:raise RuntimeError("Enable assertions")
def e(x,n=90):
    x=F(x)
    s=sum(x**j/factorial(j) for j in range(n+1))
    return s,s+x**(n+1)/factorial(n+1)/(1-x/(n+2))
def c(x):return F(str(x))
pi=c(3.14)
assert e('1.351')[1]<c(3.9) and e('2.301')[1]*c(.099)<1
assert c(.099)*(c(.0006)-c(.0006)**2/2)>F(5,10**5)
assert (4*c(.24))**2*c(1.02)**3<1 and (4*c(.54))**2*c(.60)**3>1
assert c(1.65)**2*3<c(2.86)**2
assert c(1.65)**2+(c(.81)*c(.65)/c(.79))**2<(c(2.2)-c(.81)*c(.25)/c(.79))**2
# Units of 10^-6
assert c(3.9)/c(.999)<4
D=c(.26)+2*c(.03)
assert D/(pi*c(.24))<c(.43)
b2=(D/pi)**2/(4*c(.24))+c(.03)**2/c(.999)
assert b2*c(3.9)<c(.22)**2 and b2<c(.099)*c(.35)**2
assert c(1.733)**2>3
assert c(.26)+c(.22)+c(2.86)*c(.43)<(c(.39)-c(.15)*c(1.733))*c(13.5)
assert 52/pi**4<c(.75)**2 and c(.35)+c(.75)*c(13.5)<11
assert (F(26,3)/pi**2)**2/(8*pi*c(.24))<c(.65)**4
assert c(.815)**2*2*pi*c(.24)>1
r=c(.004)
assert c(.0632)**2<r
assert 2/c(.48)<c(3)**2 # one derivative, integrated from zero
assert 3*c(1.08)/c(.48)<9
assert 2/c(.48)**2<9 and 2*3*c(1.08)/c(.48)**2<c(5.31)**2
h=F(135,10**7)
base=F(5,10**5)+c(3.9)*F(11,10**6)
g=(c(.65)*h/c(.0632)+3*r*base+3*c(1.65)*r**2)/(1-3*r*c(2.86))
f=base+c(2.86)*g
assert g<c(.00024) and f<c(.0008)
assert e(45)[0]>r*r*10**24
assert h*h*(1+c(.815)/r)**3<c(.040)**2
bound=c(.040)+2*c(5.31)*(c(1.65)*r+F(1,10**5))+3*c(.0008)*45
assert bound<c(.22)
assert c(.29)-c(.25)-3*c(.01)>0
assert c(.774)**2<c(.6) and c(.77)<3*((2*c(.774)-c(.6))*F(7,6)-c(1.02)*F(2,3))-F(1,2)
assert e(5)[1]+1<160 and 160*5**71*10**16<factorial(71)
print('PASS  three-source energy, heat and participation margins')
# Revenue test in the closed-graph market
t=5-(value(F(1),F(2))+K+F(5,2))
assert t-ERR>c(.555) and t+ERR<c(.556)
b=F(1,10000);p=1-b
assert c(.8)**2<=c(.65)-c(.00011)
assert F(7,6)*F(1,25)+(1-p*p)**2/(2*p*p)<c(.047)
assert 2*c(.555)-40*b>c(.556)+c(.047)+F(1,2)
assert (4+c(.3)+3*c(1.02))/c(.8)<10
print('PASS  standard-wage nonattainment margins')
