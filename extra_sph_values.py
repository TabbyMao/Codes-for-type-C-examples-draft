from fractions import Fraction as F
import numpy as np,pickle
from collections import Counter
import sph1d as S,fdcrit as C,fdcrit_gen as G,ray
from trinh_test import delta_coefficients
p=(1,)*5; c=F(3,2); cm=S.modfrac(c)
print('base',S.base_beta(p,cm,cm,-1))
old=S.rank_mod
def show(A):
 if len(A)<=5: print('matrix',A.shape,A.tolist(),'rank',old(A))
 return old(A)
S.rank_mod=show
S.spherical_dims(5,c,c,-1,3)
s1=C.dom_level(1)[0];a,k=C.buckets(s1); print('first orbit',s1,'A,K',a[p],k[p], 'scaled r1',C.stab(p)*(2*a[p]+3*k[p]))
print('s0 through s3', [len(C.dom_level(i)) for i in range(4)])
print('F₀χ5',G.fd_test(5,'chi',F(1,2)),'χ3-M1',G.fd_test(3,'chi',c),'chi5-M1',G.fd_test(5,'chi',c),'triv3-M1',G.fd_test(3,'triv',c))
n=pickle.load(open('nchi_chi5.pkl','rb'));print('nchi',len(n),sum(abs(x) for x in n.values()), n)
cf,dims=delta_coefficients(5,(),(5,),F(1,2),F(1,2));print('coeffs',cf,'dim',dims)
