from local_ring2 import PJ,fn,par
import sympy as s
I=((3,0),(2,1),(1,2)); P=PJ[I]
Js=[((3,0),(2,1),(0,3)),((3,0),(2,1),(5,0)),((3,0),(1,2),(0,3)),((3,0),(2,1),(4,1)),((3,0),(1,2),(5,0)),((2,1),(1,2),(0,3)),((3,0),(2,1),(3,2)),((3,0),(1,2),(4,1))]
p=dict(zip(par,[1,2,3,4,5]));print('P_I=',P,' sample=',P.subs(p))
for i,J in enumerate(Js,1): print('z'+str(i),s.factor(PJ[J]/P),s.factor((PJ[J]/P).subs(p)))
z=[s.factor((PJ[J]/P).subs(p)) for J in Js]
a,b,c=z[0],z[2],z[5]; r=s.factor((9*c-a*b)/(2*(a*a-3*b))); print('r=',r,'cub=',s.expand(r**3+a*r*r+b*r+c),'cubic=',s.factor(s.Symbol('T')**3+a*s.Symbol('T')**2+b*s.Symbol('T')+c));print('first Phi',z[1]*z[7]-z[3]*z[4]); den=2*z[6]-z[7]; num=z[2]*(2*z[3]-z[4]); print('T3=',num,den,num/den, 'first relation',z[4]*z[5]+2*z[3]*z[5]-s.Rational(2,3)*z[2]*z[7]+s.Rational(4,9)*z[1]*z[2]**2-s.Rational(1,9)*z[0]*z[2]*z[4]-s.Rational(2,9)*z[0]*z[2]*z[3]-s.Rational(4,3)*z[0]*z[1]*z[5]+s.Rational(2,9)*z[0]**2*z[7])
