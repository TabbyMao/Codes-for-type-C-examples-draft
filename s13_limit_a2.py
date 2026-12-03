# Theorem 9.4: limits along a2 -> infinity; membership in Z; HF type; dimension of the family; vertices; carriers
import sys, os; HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
import sympy as sp, itertools, random, numpy as np
import quot_degrees as QD
from scipy.spatial import ConvexHull
ch = QD.chain_plus_generator(5); par = ch['params']; a0, a1, a2, be, ga = par
def img(a, b): return [sp.expand(x) for x in QD.image(ch['U'], ch['W'], ch['V'], ch['xb'], ch['yb'], a, b)]
mons = [(a, d - a) for d in (3, 5, 7) for a in range(d, -1, -1)]
I = {m: [img(*m)[i] for i in (1, 2, 3)] for m in mons}
PJ = {J: sp.expand(sp.Matrix([I[m] for m in J]).det()) for J in itertools.combinations(mons, 3)}
PJ = {J: f for J, f in PJ.items() if f != 0}
lab = lambda J: (sum(m[0] for m in J), sum(m[1] for m in J)); deg3 = lambda J: sum(1 for m in J if m[0] + m[1] == 3)
print(len(PJ), "nonzero Pluecker coordinates on the chart")
dmax = max(sp.Poly(f, a2).degree() for f in PJ.values())
lead = {J: sp.expand(sp.Poly(f, a2).coeff_monomial(a2 ** dmax)) for J, f in PJ.items() if sp.Poly(f, a2).degree() == dmax}
lead = {J: c for J, c in lead.items() if c != 0}
print("max a2-degree:", dmax, "| attained by", len(lead), "| Phi-type among them:", [J for J in lead if deg3(J) == 1])
print("types:", sorted(set((deg3(J), 3 - deg3(J)) for J in lead)), "| m^2Q != 0 at limit:", any(deg3(J) < 3 for J in lead))
vars4 = [a0, a1, be, ga]; L = sp.Matrix([lead[J] for J in sorted(lead)]); Jac = L.jacobian(vars4); rnd = random.Random(1)
pt = {v: sp.Rational(rnd.randrange(2, 97), rnd.randrange(1, 13)) for v in vars4}
print("projective dimension of the limit family:", sp.Matrix.hstack(L.subs(pt), Jac.subs(pt)).rank() - 1)
labels = sorted(set(lab(J) for J in lead)); hull = ConvexHull(np.array(labels, dtype=float))
verts = sorted(tuple(map(int, np.array(labels)[i])) for i in hull.vertices); print("vertices of the limit polygon:", verts)
for v in verts: print(" carriers of", v, ":", [J for J in PJ if lab(J) == v])
