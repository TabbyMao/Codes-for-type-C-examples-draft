"""Restrict all Pluecker ratios to the non-normal surface S (near p'_23); moment polygon and fixed points of its closure."""
import sys, os, pickle, random, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from normal.local_ring2 import PJ, fn, lab, par, rank, nullspace, ratrec, P
import numpy as np
from scipy.spatial import ConvexHull
gens, minimal, hilb = pickle.load(open('normal/rel_p23_D12.pkl', 'rb'))
Iv = ((3, 0), (2, 1), (1, 2)); Js = [J for J, w in gens]; gl = [w for J, w in gens]
wI = lab(Iv); ef = lambda L: ((L[0] - wI[0] + L[1] - wI[1]) // 2, (L[0] - wI[0] - (L[1] - wI[1])) // 2)
deg = lambda e, f: 5 * e - f
rnd = random.Random(3); pts = []
while len(pts) < 500:
    p = [rnd.randrange(-10**6, 10**6) for _ in par]
    if fn[Iv](*p) % P: pts.append(p)
inv = [pow(fn[Iv](*p) % P, P - 2, P) for p in pts]
val = lambda J: np.array([fn[J](*p) % P * iv % P for p, iv in zip(pts, inv)], dtype=np.int64)
zv = [val(J) for J in Js]
def monomials_of(e, f):
    out = []
    def rec(i, el, fl, cur):
        if i == len(gl):
            if el == 0 and fl == 0: out.append(tuple(cur))
            return
        ei, fi = gl[i]; k = 0
        while True:
            ee, ff = el - k * ei, fl - k * fi
            if ee < 0 or deg(ee, ff) < 0: break
            rec(i + 1, ee, ff, cur + [k]); k += 1
    rec(0, e, f, []); return out
def ev(al):
    out = np.ones(len(pts), dtype=np.int64)
    for a, v in zip(al, zv):
        for _ in range(a): out = out * v % P
    return out
inv3, inv9, inv27 = pow(3, P - 2, P), pow(9, P - 2, P), pow(27, P - 2, P)
# S-parametrisation: z = (z1, z2, z1^2/3, z1 z2/3, 2 z1 z2/3, z1^3/27, z1^2 z2/9, 2 z1^2 z2/9); restricted monomial = coeff * z1^a z2^b
Scoef = [(1, (1, 0)), (1, (0, 1)), (inv3, (2, 0)), (inv3, (1, 1)), (2 * inv3 % P, (1, 1)), (inv27, (3, 0)), (inv9, (2, 1)), (2 * inv9 % P, (2, 1))]
def restrict(al):
    c = 1; a = b = 0
    for k, (cf, (da, db)) in zip(al, Scoef):
        c = c * pow(cf, k, P) % P; a += k * da; b += k * db
    return c, (a, b)
support = {Iv: 1}; coef = {Iv: 1}
for J in PJ:
    if J == Iv: continue
    e, f = ef(lab(J)); ms = monomials_of(e, f)
    ns = nullspace([ev(al)[:len(ms) + 10] for al in ms] + [val(J)[:len(ms) + 10]])
    v = next(x for x in ns if x[-1] % P); lead = pow(int(v[-1]), P - 2, P)
    tot = {}
    for al, c in zip(ms, v[:-1]):
        if c:
            cc, ab = restrict(al); tot[ab] = (tot.get(ab, 0) + (-int(c)) * lead % P * cc) % P
    assert len([x for x in tot.values() if x]) <= 1
    nz = [x for x in tot.values() if x]
    coef[J] = ratrec(nz[0]) if nz else 0
    if nz: support[J] = 1
labels = sorted(set(lab(J) for J in support))
hull = ConvexHull(np.array(labels, dtype=float))
verts = sorted(tuple(map(int, np.array(labels)[i])) for i in hull.vertices)
print(f"Pluecker coordinates nonzero on S: {len(support)} (of {len(PJ)}), labels: {len(labels)}")
print("moment polygon of the closure of S, vertices:", verts)
for v in verts: print(" vertex", v, "carriers on S:", [J for J in support if lab(J) == v])
print("p'_221 = {x^3,x^2y,x^5} (label (10,1)) in support:", (((3, 0), (2, 1), (5, 0)) in support))
import pickle
pickle.dump(coef, open('normal/restriction_to_S.pkl', 'wb'))
print('nonzero restriction coefficients:', sum(1 for v in coef.values() if v), '| all reconstructed:', all(v is not None for v in coef.values()))
print('sample:', [(J, coef[J]) for J in list(support)[:6]])
