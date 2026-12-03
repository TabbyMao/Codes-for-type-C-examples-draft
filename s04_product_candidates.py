# Section 4.2: the two product descriptions of Phi (28-dimensional, graded Sym^15 + Sym^11)
import sys, os; HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
import sympy as sp, itertools
from collections import defaultdict
import quot_degrees as QD
ch = QD.chain_plus_generator(5); P_ = ch['params']
def imgs(d, rows):
    out = []
    for a in range(d, -1, -1):
        b = d - a; v = QD.image(ch['U'], ch['W'], ch['V'], ch['xb'], ch['yb'], a, b)
        out.append(([sp.expand(v[i]) for i in rows], a - b))
    return out
def minors(mon_degs, rows):
    vecs = [x for d in mon_degs for x in imgs(d, rows)]; r = len(rows); out = []
    for S in itertools.combinations(range(len(vecs)), r):
        f = sp.expand(sp.Matrix([vecs[i][0] for i in S]).det())
        if f != 0: out.append((f, sum(vecs[i][1] for i in S)))
    return out
def graded_span(fl):
    byw = defaultdict(list)
    for f, w in fl: byw[w].append(f)
    res = {}
    for w, fs in byw.items():
        polys = [sp.Poly(f, *P_) for f in fs]; ms = sorted({m for p in polys for m in p.monoms()})
        res[w] = sp.Matrix([[p.coeff_monomial(m) for m in ms] for p in polys]).rank()
    return [res[w] for w in sorted(res)], sum(res.values())
def products(A, B): return [(sp.expand(f * g), w1 + w2) for (f, w1) in A for (g, w2) in B]
G1 = [(f[0], w) for f, w in imgs(3, [1])]
G3 = [(f[0], w) for f, w in imgs(7, [3])]
det_m2 = minors([5, 7], [2, 3]); det_m1m3 = minors([3, 5], [1, 2])
for name, fl in [("G1 * det(m^2Q)", products(G1, det_m2)), ("det(mQ/m^3Q) * G3", products(det_m1m3, G3))]:
    g, tot = graded_span(fl); print(f"{name:20s}: dim {tot}, graded {g}")
