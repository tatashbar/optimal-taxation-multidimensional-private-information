"""Four sources: the margins in Proposition 16. The integrals that enter are verified by dimension.cpp with DIM=4.
The second and third line of the output concern bundles of positive probability and are not used in the text.
"""
from fractions import Fraction as F
from math import factorial, comb
if not __debug__: raise RuntimeError('Enable assertions')
def check():
    h=F('.026'); b=F('.03')
    def moment(j):
        return h**(4+j)/(24*comb(j+4,4)*b**3)
    assert h<b
    R=F('.000447')
    assert F('.7')-18*(1+3*b)*h*h>F('.82')**2
    assert F('.7')>F('.83')**2
    assert (1+h)**3<F('1.02')**4 and 2**3<F('1.69')**4
    sq=6*16*36*moment(6)
    assert sq<F('.000002')**2
    spread=4*18**2*moment(4)*(F('1.02')+3*b*F('1.69'))**2
    cost=spread/(2*F('.83')*(F('.83')+F('.82'))**2)
    gap=R**2/F('1.8')+R*F('.000002')+sq/2+cost
    assert cost<F('1.82e-9') and gap<F('1.15e-7')
    assert F('3.897516')-F('1.15e-7')>F('3.8975158')
    assert F('3.897532')+R**2/F('1.8')<F('3.8975322')
    # A_e = exp(-z) > .04. Trial CE before adding the budget translation.
    assert 1-R*2-F('.000002')*2>F('.99')
    assert -F('1.722')+F('3.8975158')-F('.02')>2
    print('PASS  four sources: CE in (3.8975158,3.8975322), feasible shape gap < 1.15e-7')
    lam=F('.02')
    assert 1+lam/(2*(1-lam))<F('1.011')
    assert F(9,8)*lam==F(9,400)
    upper=(F('3.84e-6')+F('1.15e-7')/lam)/F('.36')
    assert upper<F('.000027')
    assert upper**2<F('7.29e-10')
    print('PASS  all four-source atoms together < 27 ppm, collision < 7.29e-10')
    # Additional small-ball certificate for every near-optimal feasible schedule
    # Score for s in [0,1] is the minimum of three affine functions.
    a=F('.37')/7; c=F('1.17')/5
    def area(t):
        x=min(t,a); y=min(t,c)
        return 6*x*x-F('.34')*x+F('2.5')*(y*y-x*x)+F('.03')*(y-x)+F('1.2')*(t-y)
    w=F('.21')
    r=F('.048')
    assert a<w<c and area(w)>2*r
    assert F(16)*F('1.01')<F('4.03')**2
    err=F('1.5e-7')
    assert w**4+2*F('4.03')*(err+F('1.15e-7'))/r**2<F('.003')
    print('PASS  no atom of mass .003 for any feasible schedule within 1.5e-7 of optimal CE')
if __name__=='__main__':check()
