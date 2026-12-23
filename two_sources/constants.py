"""Exact arithmetic for the numerical inequalities in the estimates of Appendix B, and for the constants with one
source and with ten or more sources (Theorem 3).
The line on the core rectangle and the line on the earnings-only selection check examples that the text does not use.
"""
from fractions import Fraction as F
from math import factorial
if not __debug__: raise RuntimeError('Enable assertions')
def exp_pos(x,n=40):
    s=sum(x**j/factorial(j) for j in range(n+1))
    return s,s+x**(n+1)/factorial(n+1)/(1-x/(n+2))
def c(x): return F(str(x))
r=c(.00006)
assert exp_pos(c(1.55)+r)[1]<5 and exp_pos(c(.95)+r)[1]<c(2.6)
assert (r-r*r/2)/5>c(.00001)
assert 2*c(.30)*r<c(.007)**2
assert c(.82)-c(.007)>c(.80)
assert c(.65)-c(.007)>=c(.64) and c(1.01)+c(.007)<c(1.02)
assert (4*c(.24))**2*c(1.02)**3<1 and (4*c(.50))**2*c(.64)**3>1
assert c(.75)/c(.8)*max(4-c(.64),c(2.1)+c(1.02))<c(3.2)
assert c(.75)**2*((1+c(4.3)/c(.8))**2+(c(.5)/c(.8))**2)<25
assert 4*c(2.3)**2*c(.24)*c(.2)>1
assert c(3.61)**2>13 and c(4.6)**2>2*c(3.2)**2
assert 1+c(3.61)+c(4.6)*c(2.3)<c(15.2)
assert c(1.415)**2>2 and 83*(c(.37)-c(.13)*c(1.415))>c(15.2)
delta=F(3,10**7)
assert 83*delta<c(.000025)
assert exp_pos(F(7))[0]>1000 and exp_pos(F(33),90)[0]>10**14
assert 8*(1+14+F(1,2))/9<16
assert 4*c(.000025)+c(.000001)<c(.00011)
assert c(.00001)+c(2.6)*r+2*c(3.2)*c(.00011)<c(.0009)
assert c(.48)*3>c(1.415) and c(.48)*c(4.2)>2
assert c(.999)**2*6*c(.24)>1
est=c(.025)+2*c(4.2)*(3*c(.001)+10**5*F(1,10**10))+3*33*c(.0009)
assert est<c(.14)
assert 1-c(.2)-2*c(.30)-3*c(.007)>c(.17)
assert 5*delta**2==F(45,10**14)
print('PASS  numerical inequalities. Hessian upper estimate',est,'< 0.14')
from tax import value
a,b=F(6,5),F(9,5)
interaction=value(a,a)+value(b,b)-2*value(a,b)
assert interaction>c(.0561) and c(.0561)-4*r>c(.055)
u=c(.055)/4
assert c(.183)*c(.2)*c(.04)*4*(u*u/2-u**3/6)>c(.00000054)
print('PASS  core rectangle and welfare separation bound')
# Alternative selection in the earnings-only two-price example.
p=F(99,50)
assert value(F(2),F(2))+c(1.697673342456)+c(.0000600001)<c(3.203)
assert exp_pos(c(3.203))[1]<25
assert exp_pos(p*p-F(1,2))[0]>F(1000,33)
assert 124999-500000/c(2.001)**2>100
assert exp_pos(F(10))[0]**10>10**30
assert c(.033)*((c(2.001)-p)/p)**2+F(1,10**30)<F(4,10**6)<c(.04)*((2-p)/p)**2
print('PASS  earnings-only selection counterexample')
b=F(151,192)
assert b==1-F(1,4)+F(7,192)
assert 11*b**10<1 and F(12,11)*b<1
assert exp_pos(F(2,3))[1]<2 and F(21,25)*F(7,6)-F(2,3)>F(1,4)
print('PASS  dimension and one-source constants')
