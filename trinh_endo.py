"""Endoscopic Trinh identity for the j2 block (n=4): endoscopic group SO_8 (split D_4), nu=1/2.
Prediction: coefficient of [Delta^{B_4}_{(1/2,0)}(alpha,beta)] in
   [E_j2] = [L(triv)_66] + [L(0,(4))_66] - 2[L((3),(1))_15] - 2[L((1),(3))_15]
equals Deg^{D_4}_{{alpha,beta}}(-1) (alpha != beta), resp. Deg_+(-1)+Deg_-(-1) (alpha = beta)."""
import itertools, sympy as sp
from fractions import Fraction
import dunkl as D
from trinh_test import delta_coefficients, q
def symbol_D(al, be, m):
    a = list(al) + [0]*(m-len(al)); b = list(be) + [0]*(m-len(be))
    return sorted(a[m-1-i]+i for i in range(m)), sorted(b[m-1-i]+i for i in range(m))
def deg_D(al, be, n):
    m = max(len(al), len(be), 1)
    S, T = symbol_D(al, be, m); N = len(S)+len(T)
    num = (q**n - 1)*sp.prod([q**(2*i)-1 for i in range(1, n)])
    for x, y in itertools.combinations(S, 2): num *= (q**y - q**x)
    for x, y in itertools.combinations(T, 2): num *= (q**y - q**x)
    for x in S:
        for y in T: num *= (q**x + q**y)
    c = (N-2)//2 if S != T else N//2
    den = sp.Integer(2)**c * q**sum(sp.binomial(N-2*k, 2) for k in range(1, N//2+1))
    for x in S+T:
        for h in range(1, x+1): den *= (q**(2*h)-1)
    return sp.factor(sp.cancel(num/den))
n = 4
tab, sizes, reps = D.irr_characters(n)
dimB = {lab: ch[((1,)*n, ())] for lab, ch in tab.items()}
pairs = {}
for (al, be) in tab:
    key = tuple(sorted([al, be]))
    pairs.setdefault(key, []).append((al, be))
degD = {}; dimD = 0
GB = (q**n-1)*sp.prod([q**(2*i)-1 for i in range(1, n)])/(q-1)**n
tot = 0
for key, labs in pairs.items():
    al, be = key
    d = deg_D(al, be, n); degD[key] = d
    if al != be: tot += dimB[labs[0]]*d # W(D_4)-irrep of dim = dim (al,be)
    else: tot += 2*(dimB[labs[0]]//2)*d # two irreps of half dimension, equal degrees
assert sp.simplify(tot - GB) == 0, ("D_4 degree normalisation", sp.factor(tot-GB))
print("D_4 generic degrees: sum dim*Deg = [G:B] check passed")
blocks = [(((4,), ()), 1), (((), (4,)), 1), (((3,), (1,)), -2), (((1,), (3,)), -2)]
lhs = {}
for lab, coef in blocks:
    cf, dims = delta_coefficients(n, lab[0], lab[1], Fraction(1, 2), Fraction(0))
    print(" L", lab, "dim", sum(dims))
    for chi, (v, t) in cf.items(): lhs[chi] = lhs.get(chi, 0) + coef*v
ok = True
for key, labs in sorted(pairs.items()):
    al, be = key
    pred = int(degD[key].subs(q, -1)) * (1 if al != be else 2)
    obs = [lhs.get(l, 0) for l in labs]
    good = all(o == pred for o in obs)
    ok &= good
    print(f" {{{al},{be}}}: Deg^D4(q) = {str(degD[key]):45s} predicted coeff {pred:4d} observed {obs}{'' if good else ' <-- MISMATCH'}")
print("ENDOSCOPIC IDENTITY", "HOLDS" if ok else "FAILS")
