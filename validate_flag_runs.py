from pathlib import Path
import pickle, time
import lattice_fast as f
jobs=['n4p11split','n4p11sq','n4p13ns','n4p13sq']
for i,key in enumerate(jobs):
 n,p,c,b,V,I,S=pickle.load(open('data_'+key+'.pkl','rb'))
 C=next(cn[0] for _,P,cn in V if P==(-2,0,0,2))
 lab=(((0,0),),((3,3),))
 v=next(cn for _,T,cn in I if T==lab)
 iso=f.isotypic_traces(v,S,4)
 assert (len(V),len(I),sum(m for m,*_ in I),C,iso[(0,0,0,0)])==(30,29,72,[8,16,8,16][i],[19680,19680,36960,36232][i])
 print(f'{key}: V={len(V)}, I={len(I)}, alcoves={sum(m for m,*_ in I)}, C={C}, type5={iso[(0,0,0,0)]}')
