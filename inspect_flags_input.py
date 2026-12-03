import inspect, lattice_fast as F, lattice_fixed as G
import itertools, numpy as np
# Reuse the printed admissibility test exactly, changing only how the accepted t is recorded.
s=inspect.getsource(F.alcove_types).replace('types[(Z2, Z1)] = types.get((Z2, Z1), 0) + 1', 'types.setdefault((Z2,Z1), []).append(t)')
ns=dict(F.__dict__)
exec(s,ns)
x=ns['alcove_types'](2,3)
for z,tt in x.items():
 if z in {(frozenset(),frozenset()),(frozenset({(0,0)}),frozenset()),(frozenset(),frozenset({(1,1)}))}: print(z,tt)
for r in range(3): print('twists',r,G.run(2,r,7,[1,2],6)[0])
E=F.Engine(2,7)
print('nonsquare and masks',F.nonsquare(7),E.mask({(0,0)},set()),E.mask(set(),{(1,1)}))
for e in [(0,0),(1,0)]:
 print('hist',e,E.patterns([a*3**b%7 for a,b in zip((1,2),e)], [a*pow(3,-b,7)%7 for a,b in zip((1,2),e)]))
print('rank4 flag counts',[F.flag_count(4,p) for p in (11,13)])
