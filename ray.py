"""
Hypothesis [H] (ray invariance): [L_c(tau)] = sum_chi n_chi [Delta_c(chi)] with n_chi independent of c = M + 1/2.
Then dim (e L_{M+1/2}(tau))_k = sum_chi n_chi < chi, C[h]_{k - Dh_chi(M)} >, Dh_chi(M) = h_c(chi) - h_c(tau),
and the sum must be a finite (palindromic) polynomial -- itself a test. n_chi are computed at c = 1/2 from the graded
W-character of L_{1/2}(tau) (dunkl.py) by the Koszul complex (trinh_test.delta_coefficients).
<chi, C[h]_k> = (1/|W|) sum_w chi(w) [t^k] 1/det(1 - t w), det(1 - t w) = prod_{pos cycles}(1 - t^l) prod_{neg}(1 + t^l).
"""
import sys
from fractions import Fraction as Fr
import numpy as np
import dunkl as D
from trinh_test import delta_coefficients
def inv_det_series(cls, maxdeg):
    pos, neg = cls
    s = np.zeros(maxdeg + 1, dtype=object); s[0] = 1
    for l in pos: # multiply by 1/(1 - t^l)
        for k in range(l, maxdeg + 1): s[k] += s[k - l]
    for l in neg: # multiply by 1/(1 + t^l)
        for k in range(l, maxdeg + 1): s[k] -= s[k - l]
    return s
def chi_series(n, tab, sizes, maxdeg):
    order = sum(sizes.values())
    ser = {c: inv_det_series(c, maxdeg) for c in sizes}
    out = {}
    for lab, ch in tab.items():
        tot = sum(sizes[c] * ch[c] * ser[c] for c in sizes)
        assert all(int(x) % order == 0 for x in tot)
        out[lab] = [int(x) // order for x in tot]
    return out
def ray_prediction(n, tau, Ms, nchi=None, maxdeg=None):
    al, be = tau
    if nchi is None:
        cf, dims = delta_coefficients(n, al, be, Fr(1, 2), Fr(1, 2))
        nchi = {chi: v for chi, (v, t) in cf.items()}
        # consistency: shifts equal h_{1/2}(chi) - h_{1/2}(tau)
        for chi, (v, t) in cf.items():
            assert t == D.h_value(n, chi[0], chi[1], Fr(1, 2), Fr(1, 2)) - D.h_value(n, al, be, Fr(1, 2), Fr(1, 2)), chi
    tab, sizes, reps = D.irr_characters(n)
    out = {}
    for M in Ms:
        c = Fr(2 * M + 1, 2)
        hT = D.h_value(n, al, be, c, c); top = int(-2 * hT)
        md = top + 12 if maxdeg is None else maxdeg
        S = chi_series(n, tab, sizes, md)
        H = [0] * (md + 1)
        for chi, v in nchi.items():
            sh = D.h_value(n, chi[0], chi[1], c, c) - hT
            assert sh.denominator == 1
            sh = int(sh)
            for k in range(sh, md + 1): H[k] += v * S[chi][k - sh]
        tail_ok = all(x == 0 for x in H[top + 1:])
        nonneg = all(x >= 0 for x in H)
        out[M] = (sum(H[:top + 1]), [x for x in H[:top + 1] if True], tail_ok, nonneg, top)
    return nchi, out
if __name__ == "__main__":
    n = int(sys.argv[1]); al = tuple(int(x) for x in sys.argv[2].split(',') if x); be = tuple(int(x) for x in sys.argv[3].split(',') if x)
    Ms = [int(x) for x in sys.argv[4].split(',')]
    nchi, out = ray_prediction(n, (al, be), Ms)
    print(f"n={n} tau=({al},{be}): Delta-expansion at c=1/2 has {len(nchi)} terms, sum |n| = {sum(abs(v) for v in nchi.values())}")
    for M, (dim, H, tail_ok, nonneg, top) in out.items():
        nz = [x for x in H if x]
        print(f" M={M}: predicted dim eL = {dim} (finite: {tail_ok}, nonneg: {nonneg}, top degree {top}) graded nonzero: {nz}")
