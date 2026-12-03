import sympy as s
from pathlib import Path
z=s.symbols('z1:9');names=dict(zip(map(str,z),z))
def read(f):
 return [s.sympify(q.replace('^','**'),locals=names) for q in Path(f).read_text().split('=',1)[1].strip().strip(';').split(',')]
rels=read('rel_p23_D12.sing'); sec=read('phi_p23.sing')
R=s.Rational
pt=[2,R(3,4),1,-R(1,4),1,0,-R(5,4),-1]
surf=[3,2,3,2,4,1,2,4];orig=[0]*8
for label,coords in [('chart',pt),('surface',surf),('vertex',orig)]:
 d=dict(zip(z,coords)); print(label,'coordinates',coords,'q values',[q.subs(d) for q in rels], 'phi_1',sec[0].subs(d),'Phi nonzero',sum(f.subs(d)!=0 for f in sec),'jac rank',s.Matrix(rels).jacobian(z).subs(d).rank())
# Use cubic coefficients (a,b,c)=(0,-3,2), in HF stratum, outside Sing.
d=dict(zip(z,[0,0,-3,0,0,2,0,0]));print('HF non-singular point',list(d.values()),'q =',[q.subs(d) for q in rels], 'jac rank',s.Matrix(rels).jacobian(z).subs(d).rank(), 'all Phi zero',all(f.subs(d)==0 for f in sec))
