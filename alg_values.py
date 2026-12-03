from fractions import Fraction as F
import numpy as np, sympy as sp
import dunkl as D, mackey as M, predict as P, hecke as H, trinh_test as T, calibrated as C, monodromy as Mo
h=F(1,2)
tau=D.TauB(2,(2,),()); V=D.Verma(2,tau,h,h)
for k in [1,2,3]:
 pi=np.eye(1,dtype=int) if k==1 else prev
 stack=np.vstack([pi@V.Y(k,i)%D.P for i in (0,1)])
 prev=D.rref(stack)[0]
 print('stack',k,np.where(stack>D.P//2,stack-D.P,stack).tolist(),'pi',prev.tolist())
for b in [(2,1),(3,1),(1,1)]:
 print('dd',b,D.divdiff(b,0,1),D.divdiff_minus(b,0,1))
print('h',[(l,D.h_value(2,*l,h,h)) for l in D.bipartitions(2)])
for c in [lambda h:1,lambda h:int(np.prod(h[1]))]:
 gens,N=M.induced(2,(-1,-1),c)
 print('s', [gens[i].tolist() for i in range(3)])
for r in range(3):
 J=[i for i in range(3) if i!=r]; print('J',r,len(P.affine_group(2,J)))
N,sig,b0,nurho=C.setup(2)
for t,vs in C.zero_dim_alcoves(2,3).items():
 if t not in [(frozenset({(0,0)}),frozenset()),(frozenset(),frozenset({(1,1)}))]:continue
 b=C.x_of_v(vs[0],2,sig); w,lam=C.decompose_bary(b,b0,2); z=C.inv_aff(w,lam,nurho)
 print('alcove',t,vs,b,w,lam,z,[str(C.alpha(i,z,2)) for i in range(3)])
for kind in ['q1','q2']:
 G=Mo.gens(2,kind,[1,2]);print('monod',kind,Mo.points(kind,[1,2]),G['tau'].tolist())
print('coeffs',T.delta_coefficients(2,(2,),(),h,h))
print('group',sorted(H.weyl_B(2)[1].items(),key=lambda t:t[1]))
