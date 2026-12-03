# Section 4.2: layer products G1^5, G2^3, G1G2G3 on C_(2,1^3) (graded spans by symbolic linear algebra)
import sys, os; HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
import sympy as sp, itertools
import quot_degrees as QD
from collections import defaultdict
ch = QD.chain_plus_generator(5)
def layer_secs(k):
    secs = []
    for a in range(2*k+1, -1, -1):
        b = 2*k+1-a
        v = QD.image(ch['U'], ch['W'], ch['V'], ch['xb'], ch['yb'], a, b)
        secs.append((sp.expand(v[k]), a - b)) # section, Euler weight of the monomial x^a y^b
    return secs
def span_graded(factor_lists):
    byw = defaultdict(list)
    for combo in itertools.product(*factor_lists):
        f = sp.expand(sp.Mul(*[c[0] for c in combo])); wt = sum(c[1] for c in combo)
        if f != 0: byw[wt].append(f)
    out = {}
    for wt, fs in byw.items():
        polys = [sp.Poly(f, *ch['params']) for f in fs]
        mons = sorted({m for p in polys for m in p.monoms()})
        out[wt] = sp.Matrix([[p.coeff_monomial(m) for m in mons] for p in polys]).rank()
    return dict(sorted(out.items()))
L1, L2, L3 = layer_secs(1), layer_secs(2), layer_secs(3)
for name, fl in [("G1^5", [L1]*5), ("G2^3", [L2]*3), ("G1 G2 G3", [L1, L2, L3])]:
    g = span_graded(fl); print(f"{name:9s}: dim {sum(g.values())}, Euler-graded {list(g.values())}")
