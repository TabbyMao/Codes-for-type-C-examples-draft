"""Sections of det(F) for a sub/quotient F of the tautological quotient, given by minors of the images of odd monomials.
F = m^k Q (span of images of odd monomials of degree >= 2k+1) restricted to the chart basis vectors spanning m^ k Q."""
import sympy as sp, itertools
from collections import defaultdict
import quot_degrees as QD
def graded_minor_span(ch, rows_idx, mon_degrees, weights):
    """rows_idx: basis indices spanning the subspace F (must be invariant & spanned by the monomial images);
    returns Euler-graded dims of span of all |rows_idx|-minors of the images of odd monomials of the given degrees"""
    mons = [(a, d - a) for d in mon_degrees for a in range(d, -1, -1)]
    vecs = []
    for (a, b) in mons:
        v = QD.image(ch['U'], ch['W'], ch['V'], ch['xb'], ch['yb'], a, b)
        vecs.append(([sp.expand(v[i]) for i in rows_idx], a - b))
    r = len(rows_idx); byw = defaultdict(list)
    for S in itertools.combinations(range(len(vecs)), r):
        M = sp.Matrix([vecs[i][0] for i in S]); f = sp.expand(M.det())
        if f != 0: byw[sum(vecs[i][1] for i in S)].append(f)
    out = {}
    for wt, fs in byw.items():
        polys = [sp.Poly(f, *ch['params']) for f in fs]
        ms = sorted({m for p in polys for m in p.monoms()})
        out[wt] = sp.Matrix([[p.coeff_monomial(m) for m in ms] for p in polys]).rank()
    return dict(sorted(out.items()))
if __name__ == "__main__":
    import sys
    ch5 = QD.chain_plus_generator(5) # basis e0,e1,e2,e3,f ; m Q = <e1,e2,e3>, m^2 Q = <e2,e3>
    g = graded_minor_span(ch5, [1, 2, 3], [3, 5, 7], None)
    print("C_(2,1^3): det(mQ) minor sections:", sum(g.values()), list(g.values()), flush=True)
    g = graded_minor_span(ch5, [2, 3], [5, 7], None)
    print("C_(2,1^3): det(m^2Q) minor sections:", sum(g.values()), list(g.values()), flush=True)
    ch4 = QD.chain_plus_generator(4) # basis e0,e1,e2,f ; m Q = <e1,e2>
    g = graded_minor_span(ch4, [1, 2], [3, 5], None)
    print("C_(2,1,1): det(mQ) minor sections:", sum(g.values()), list(g.values()), flush=True)
