import runpy,sys,os,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent; os.chdir(here.parent);sys.path.insert(0,str(here.parent))
d=runpy.run_path(str(here/'verify_and_phi.py'))
fmt=lambda x:str(x).replace('**','^')
jp,pI,js=d['PJ'],d['PI'],d['Js']
s=['ring r=0,(al1,al2,al3,beta,gam),dp;',f'poly den={fmt(pI)};']+[f'poly n{i+1}={fmt(jp[j])};' for i,j in enumerate(js)]
for j,(target,poly) in enumerate(zip(d['basis'],d['polys'])):
 deg=max(sum(al) for al in poly)
 def term(al,c):
  factors=[f'({c})']+[f'n{i+1}^{a}' for i,a in enumerate(al) if a]
  if sum(al)<deg:factors.append(f'den^{deg-sum(al)}')
  return '*'.join(factors)
 expr='+'.join(term(al,c) for al,c in poly.items())
 s.append(f'"phi {j+1}";({expr})-({fmt(jp[target])})*den^{deg-1}==0;')
s.append('quit;');f=here/'p23_verify_all_phi_symbolically.sing';f.write_text('\n'.join(s)+'\n')
subprocess.run(['Singular','-q',f.name],cwd=here,check=True)
