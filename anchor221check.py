from normal.local_ring2 import PJ, par, lab
import pickle
import sympy as s
from itertools import combinations
aa,bb,d,b,g=par
u=s.Symbol('u')
I=((3,0),(2,1),(5,0));z=pickle.load(open('normal/p221_allgens.pkl','rb'))
y=(aa,bb,b,g,u);pt=dict(zip(par,[1,2,3,4,5])); dy=dict(zip(y,[1,2,4,5,s.Rational(1,3)]))
def ratio(j):
 q=s.Poly(PJ[j],d);return -(q.coeff_monomial(1)*u+q.coeff_monomial(d))
n=[ratio(j) for j,_ in z[:8]]
print('P_I:',PJ[I],PJ[I].subs(pt))
print('P_J near:',[PJ[j].subs(pt) for j,_ in z[:8]])
print('sample y and near ratios:',[(str(k),str(v)) for k,v in dy.items()],[f.subs(dy) for f in n])
print('far ratios:',[f.subs(dy) for j,_ in z[8:] for f in [ratio(j)]])
D=s.Matrix(n).jacobian(y)
for ind in combinations(range(8),5):
 m=D[list(ind),:].det().factor()
 if m.subs(dy):print('Jacobian rows',[i+1 for i in ind],'columns',y,'minor',m,'at point',m.subs(dy));break
n1,n2,n3,n4,n5,n6,n7,n8=n
R=n1**2*(n3**2-n6)-n2**4
print('sample relation n1²(n3²-n6)-n2⁴:',s.expand(R))
T=s.cancel(n1*n5/n2)
print('T2:',T,'at point',T.subs(dy))
A=2*n4-4*n3;B=n4**2-4*n3*n4+4*n6
print('T2 quadratic coefficients at point:',A.subs(dy),B.subs(dy),'universal remainder:',s.expand(T**2+A*T+B))
ss,w=s.symbols('s w');a=s.symbols('n1:9');vals=[0,0,ss/3,2*ss/3,w,ss**2/9,ss**2/3,ss*w]
G=s.groebner([x-h for x,h in zip(a,vals)],[ss,w,*a],order='lex')
e=[k.as_expr() for k in G.polys if not (k.as_expr().has(ss) or k.as_expr().has(w))]
print('surface elimination lex Gröbner basis:',e)
G=s.groebner(e,*a,order='grevlex',domain=s.QQ)
x1,x2,x3,x4,x5,x6,x7,x8=a
f=[x1,x2,x4-2*x3,x6-x3*x3,x7-3*x3*x3,x8-3*x3*x5]
H=s.groebner(f,*a,order='grevlex',domain=s.QQ)
print('kernel equals six triangular equations both containments:',all(G.reduce(k)[1]==0 for k in f),all(H.reduce(k)[1]==0 for k in e))
print('surface example s=3,w=2:',[s.sympify(h).subs({ss:3,w:2}) for h in vals])
