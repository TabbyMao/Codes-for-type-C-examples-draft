"""(1) symbolic proof of the 9 relations at p'_23; (2) express a basis of Phi (Pluecker coords with exactly one cubic) as polynomials in z_1..z_8 (reconstructed mod p, verified exactly at rational points); write Singular input."""
import sys, os, pickle, random, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from normal.local_ring2 import PJ, fn, lab, par, rank, nullspace, ratrec, P
import sympy as sp, numpy as np
from fractions import Fraction as Fr
t0 = time.time()
gens, minimal, hilb = pickle.load(open('normal/rel_p23_D12.pkl', 'rb'))
Iv = ((3, 0), (2, 1), (1, 2)); PI = PJ[Iv]; Js = [J for J, w in gens]
# (1) symbolic verification: sum_c c * prod (P_Ji/P_I)^a_i == 0 <=> sum c * prod P_Ji^a_i * P_I^(d - |a|) == 0
allok = True
for (w, q) in minimal:
    d = max(sum(al) for al in q)
    expr = 0
    for al, c in q.items():
        term = sp.Rational(c.numerator, c.denominator) * PI ** (d - sum(al))
        for a, J in zip(al, Js): term *= PJ[J] ** a
        expr += term
    z = sp.expand(expr) == 0; allok &= z
    print(f" relation in bidegree {w}: identically zero: {z}", flush=True)
print(f"(1) all 9 relations hold identically: {allok} [{time.time()-t0:.0f}s]", flush=True)
# (2) Phi basis in terms of z
wI = lab(Iv); ef = lambda L: ((L[0] - wI[0] + L[1] - wI[1]) // 2, (L[0] - wI[0] - (L[1] - wI[1])) // 2)
deg = lambda e, f: 5 * e - f
gl = [w for J, w in gens]
rnd = random.Random(5); pts = []
while len(pts) < 400:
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
phiJ = [J for J in PJ if sum(1 for m in J if sum(m) == 3) == 1 and all(sum(m) in (3, 5, 7) for m in J)]
basis, rows = [], []
for J in sorted(phiJ, key=lambda J: deg(*ef(lab(J)))):
    v = val(J)
    if rank(rows + [v]) > len(rows): rows.append(v); basis.append(J)
print(f"(2) Phi-type coordinates: {len(phiJ)}, basis of their span on the chart: {len(basis)}", flush=True)
polys = []; rv = random.Random(11)
for J in basis:
    e, f = ef(lab(J)); ms = monomials_of(e, f)
    ns = nullspace([ev(al)[:len(ms) + 10] for al in ms] + [val(J)[:len(ms) + 10]])
    v = next(x for x in ns if x[-1] % P) # coefficient of g_J nonzero
    lead = pow(int(v[-1]), P - 2, P)
    q = {al: ratrec((-int(c)) * lead % P) for al, c in zip(ms, v[:-1]) if c}
    assert all(x is not None for x in q.values())
    # exact check at rational points: g_J == sum q_al z^al
    for _ in range(2):
        p = [Fr(rv.randrange(-40, 41), rv.randrange(1, 7)) for _ in par]; den = Fr(fn[Iv](*p))
        z = [Fr(fn[Jj](*p)) / den for Jj in Js]; lhs = Fr(fn[J](*p)) / den; rhs = Fr(0)
        for al, c in q.items():
            t = c
            for a, zi in zip(al, z): t *= zi ** a
            rhs += t
        assert lhs == rhs, J
    polys.append(q)
print(f" all {len(polys)} expressions verified exactly at rational points [{time.time()-t0:.0f}s]")
def ps(q):
    terms = []
    for al, c in q.items():
        mon = "*".join(f"z{i+1}^{a}" if a > 1 else f"z{i+1}" for i, a in enumerate(al) if a) or "1"
        terms.append(f"({c.numerator}/{c.denominator})*{mon}" if c.denominator != 1 else f"({c.numerator})*{mon}")
    return " + ".join(terms)
open('normal/phi_p23.sing', 'w').write("ideal PHI =\n" + ",\n".join(ps(q) for q in polys) + ";\n")
print("written normal/phi_p23.sing")
