"""
Trinh (1.1) / Trinh-Xue (5.4): [E_{nu,gamma}] = sum_{chi in Irr W} Deg_chi(e^{2 pi i nu}) [Delta_nu(chi)] in K_0(W)[[t]].
Here G = Sp_{2n}, nu = 1/2, so e^{2 pi i nu} = -1. Observed (this project):
   n=2: [E] = [L(triv)]
   n=3: [E] = [L(triv)] - 2 [L(0,(3))] (H^1(E): rank 2, odd)
   n=4: [E] = [L(triv)] - 2 [L(0,(4))] + 5 [L((2,2),0)] (H^1(C)^tw odd rank 2; K3 piece even rank 5)
Coefficient of [Delta(chi)] in [L(tau)] (L f.d.): coefficient of chi in [L]*sum_j (-1)^j t^j [wedge^j h].
Generic degrees: Lusztig's symbol formula (Carter, Finite groups of Lie type, 13.8) for defect-1 symbols.
"""
import itertools, sys
import numpy as np, sympy as sp
import dunkl as D
from fractions import Fraction
q = sp.symbols('q')
def symbol(al, be, n):
    m = max(len(al) - 1, len(be), 0)
    a = list(al) + [0] * (m + 1 - len(al)); b = list(be) + [0] * (m - len(be))
    S = sorted(a[m - i] + i for i in range(m + 1)); T = sorted(b[m - 1 - i] + i for i in range(m))
    return S, T
def generic_degree(al, be, n):
    S, T = symbol(al, be, n); N = len(S) + len(T)
    num = sp.prod([q ** (2 * i) - 1 for i in range(1, n + 1)])
    for x, y in itertools.combinations(S, 2): num *= (q ** y - q ** x)
    for x, y in itertools.combinations(T, 2): num *= (q ** y - q ** x)
    for x in S:
        for y in T: num *= (q ** x + q ** y)
    den = sp.Integer(2) ** ((N - 1) // 2)
    c = sum(sp.binomial(N - 2 * k, 2) for k in range(1, N // 2 + 1))
    den *= q ** c
    for x in list(S) + list(T):
        for h in range(1, x + 1): den *= (q ** (2 * h) - 1)
    return sp.factor(sp.cancel(num / den))
def wedge_char(M, j):
    ev = np.linalg.eigvals(M.astype(float))
    coeffs = np.poly(-ev)[::-1] # prod (x + ev_i) = sum e_j x^{n-j} ...
    # e_j(ev) = coefficient of x^{n-j} in prod(x + ev_i)
    n = M.shape[0]
    val = np.real(np.poly(-ev))[j] if j <= n else 0.0
    return int(round(val))
def delta_coefficients(n, al, be, kap, d):
    st, dims, chars = D.solve(n, al, be, kap, d, want_char=True)
    assert st == "fd"
    tab, sizes, reps = D.irr_characters(n)
    W = {c: M for c, M in reps.items()}
    wedge = {j: {c: wedge_char(M, j) for c, M in W.items()} for j in range(n + 1)}
    total = {}
    for k, ck in enumerate(chars):
        for j in range(n + 1):
            prod = {c: ck[c] * wedge[j][c] * (-1) ** j for c in W}
            dec = D.decompose(prod, tab, sizes)
            for lab, mlt in dec.items():
                total.setdefault(lab, {}); total[lab][k + j] = total[lab].get(k + j, 0) + mlt
    out = {}
    for lab, byt in total.items():
        nz = {t: v for t, v in byt.items() if v}
        if nz:
            assert len(nz) == 1, ("chi appears in several degrees", lab, nz)
            (t, v), = nz.items(); out[lab] = (v, t)
    return out, dims
if __name__ == "__main__":
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    data = {2: [(((2,), ()), 1)],
            3: [(((3,), ()), 1), (((), (3,)), -2)],
            4: [(((4,), ()), 1), (((), (4,)), -2), (((2, 2), ()), 5)]}
    for n in range(2, nmax + 1):
        # sanity: sum_chi dim(chi) Deg_chi(q) = [G:B]
        tab, sizes, reps = D.irr_characters(n)
        dimchi = {lab: ch[((1,) * n, ())] for lab, ch in tab.items()}
        degs = {lab: generic_degree(lab[0], lab[1], n) for lab in tab}
        GB = sp.prod([(q ** (2 * i) - 1) for i in range(1, n + 1)]) / (q - 1) ** n
        assert sp.simplify(sum(dimchi[l] * degs[l] for l in tab) - GB) == 0, "Deg normalisation check failed"
        lhs = {}
        for (lab, coef) in data[n]:
            cf, dims = delta_coefficients(n, lab[0], lab[1], Fraction(1, 2), Fraction(1, 2))
            for chi, (v, t) in cf.items(): lhs[chi] = lhs.get(chi, 0) + coef * v
        ok = True
        print(f"=== Sp_{2*n}, nu=1/2 === (sum dim*Deg = [G:B] check passed)")
        for lab in tab:
            dm1 = int(degs[lab].subs(q, -1)); obs = lhs.get(lab, 0)
            flag = "" if dm1 == obs else " <-- MISMATCH"
            ok &= (dm1 == obs)
            print(f" chi={str(lab):22s} Deg(q)={str(degs[lab]):38s} Deg(-1)={dm1:4d} observed coeff={obs:4d}{ flag}")
        print(" IDENTITY", "HOLDS" if ok else "FAILS")
