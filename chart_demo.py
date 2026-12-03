import quot_degrees as q,quot_sections as qs,sympy as sp,numpy as np,itertools,collections
ch=q.chain_plus_generator(5); pt=dict(zip(ch['params'],[1,2,3,4,5]))
print('field',qs.P,'point',pt)
for k in ('U','W','V','xb','yb'):print(k,ch[k].subs(pt).tolist())
print('W2=UV',ch['U']*ch['V']==(ch['W']**2).applyfunc(sp.expand))
A=q.plucker_matrix(ch); lab=q.odd_monomials(5)
print('shape',A.shape,'rank',A.subs(pt).rank())
for ij in [(1,0),(0,1),(3,0),(2,1),(1,2),(0,3),(5,0),(2,3),(7,0)]: print(ij,A.row(lab.index(ij)).subs(pt))
for ij in [[(1,0),(0,1),(3,0),(5,0),(7,0)],[(1,0),(0,1),(2,1),(2,3),(7,0)],[(1,0),(0,1),(0,3),(2,3),(7,0)]]:
 t=sp.expand(A.extract([lab.index(e) for e in ij],range(5)).det());print('minor',ij,t,t.subs(pt))
Ms=np.array([[[1,0],[0,1]],[[0,1],[1,0]],[[1,2],[2,4]]]);print(qs.det_mod(Ms))
B=np.array([[1,1,1],[1,2,3],[2,3,4]]); print(qs.basis_rows(B))
mons=[ij for ij in lab if sum(ij) in [3,5,7]]
idx=collections.defaultdict(list)
for J in itertools.combinations(mons,3):
 if sum(sum(e)==3 for e in J)!=1:continue
 f=sp.expand(A.extract([lab.index(e) for e in J],[1,2,3]).det())
 if f!=0:idx[sum(a-b for a,b in J)].append(f)
out=[]
for w,fs in sorted(idx.items()):
 polys=[sp.Poly(f,*ch['params']) for f in fs]; ms=sorted({m for p in polys for m in p.monoms()})
 rank=sp.Matrix([[p.coeff_monomial(m) for m in ms] for p in polys]).rank()
 print('weight',w,len(fs),rank);out.append(rank)
print('one cubic determinant span',sum(out),len(out),sum(map(len,idx.values())))
