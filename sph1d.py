"""
dim (e L_{kappa,d}(tau))_k for one-dimensional tau of W(B_n) with tau(s_ij)=+1 (S_n-symmetric relative invariants),
tau(eps_i) = se in {+1,-1} (se=+1: tau=triv, invariants in C[x^2]^{S_n}; se=-1: tau=(0,(n)), x_1...x_n C[x^2]^{ S_n}).
Contravariant form beta on M(tau)=C[x]: beta(x_i f, g) = beta(f, D_i g), beta(1,1)=1, with
  D_i x^b = (b_i - d*se*(1-(-1)^{b_i})) x^{b-e_i} - kappa sum_{j!=i} [ (x^b - s_ij x^b)/(x_i-x_j) + (x^b - s^-_ij x^b)/(x_i+x_j) ].
beta is W-invariant, so dim (eL)_k = rank of beta on the relative invariants of degree k.
D_i shifts the (Z/2)^n parity class by e_i, so the relevant class pi (all odd / all even) is closed under D_0 ^2:
  G_k[a, .] = G_{k-2}[a - 2 e_0, .] @ D_0^2 (a dominant, a_0 >= 2+parity),
and S_n-equivariance G[wa, wb] = G[a, b] reconstructs non-dominant rows by permuting columns.
Arithmetic mod P.
"""
import itertools, sys, time, math
import numpy as np
from fractions import Fraction
from scipy import sparse
from dunkl import divdiff, divdiff_minus
P = 1000003
def comps(s, n):
    """compositions of s into n nonnegative parts"""
    if n == 1: yield (s,); return
    for a in range(s, -1, -1):
        for rest in comps(s - a, n - 1): yield (a,) + rest
def monos(par, s):
    """monomials of the parity class par with 'c-degree' s: a_i = par_i + 2 c_i, sum c = s"""
    return [tuple(par[i] + 2 * c[i] for i in range(len(par))) for c in comps(s, len(par))]
def modfrac(x):
    x = Fraction(x); return (x.numerator % P) * pow(x.denominator % P, P - 2, P) % P
def D0_matrix(src, tgt_index, kap, d, se):
    """sparse matrix (len tgt) x (len src) of D_0 restricted to these monomial sets"""
    rows, cols, vals = [], [], []
    k2 = kap
    for col, b in enumerate(src):
        acc = {}
        if b[0] > 0:
            e = list(b); e[0] -= 1; e = tuple(e)
            coef = b[0] - (2 * d * se if b[0] % 2 else 0)
            acc[e] = (acc.get(e, 0) + coef) % P
        n = len(b)
        for j in range(1, n):
            for e, cf in divdiff(b, 0, j): acc[e] = (acc.get(e, 0) - k2 * cf) % P
            for e, cf in divdiff_minus(b, 0, j): acc[e] = (acc.get(e, 0) - k2 * cf) % P
        for e, v in acc.items():
            if v % P:
                rows.append(tgt_index[e]); cols.append(col); vals.append(v % P)
    return sparse.csr_matrix((np.array(vals, dtype=np.int64), (np.array(rows), np.array(cols))),
                             shape=(len(tgt_index), len(src)))
def rank_mod(A):
    A = np.array(A, dtype=np.int64) % P; r = 0; rows, cols = A.shape
    for c in range(cols):
        if r == rows: break
        nz = np.nonzero(A[r:, c])[0]
        if len(nz) == 0: continue
        i = r + nz[0]
        if i != r: A[[r, i]] = A[[i, r]]
        A[r] = (A[r] * pow(int(A[r, c]), P - 2, P)) % P
        col = A[:, c].copy(); col[r] = 0; nzr = np.nonzero(col)[0]
        if len(nzr): A[nzr] = (A[nzr] - np.outer(col[nzr], A[r])) % P
        r += 1
    return r
def base_beta(par, kap, d, se):
    """beta(x^par, x^par) for the minimal monomial of the class (par in {0,1}^n): apply D_1..D_n generically."""
    n = len(par)
    if sum(par) == 0: return 1
    # generic Dunkl operator on dict polynomials
    def D(i, poly):
        out = {}
        for b, c in poly.items():
            if b[i] > 0:
                e = list(b); e[i] -= 1; e = tuple(e)
                coef = b[i] - (2 * d * se if b[i] % 2 else 0)
                out[e] = (out.get(e, 0) + c * coef) % P
            for j in range(n):
                if j == i: continue
                for e, cf in divdiff(b, i, j): out[e] = (out.get(e, 0) - c * kap * cf) % P
                for e, cf in divdiff_minus(b, i, j): out[e] = (out.get(e, 0) - c * kap * cf) % P
        return {e: v for e, v in out.items() if v}
    poly = {tuple(par): 1}
    # beta(x_{i1} ... x_{ir}, g) = const(D_{ir} ... D_{i1} g): peel x_i for each odd coordinate
    for i in range(n):
        if par[i]: poly = D(i, poly)
    return poly.get(tuple([0] * n), 0) % P
def spherical_dims(n, kap, d, se, smax=None, verbose=False):
    kapm, dm = modfrac(kap), modfrac(d)
    par = tuple([1] * n) if se == -1 else tuple([0] * n)
    par1 = tuple([1 - par[0]] + list(par[1:])) # class of D_0 image
    # top degree from h_c
    if se == -1: # tau = (0,(n))
        h = Fraction(n, 2) - kap * n * (n - 1) + d * n
    else: # triv
        h = Fraction(n, 2) - kap * n * (n - 1) - d * n
    D = int(-2 * h); k0 = sum(par)
    if smax is None: smax = (D - k0) // 2
    res = {}
    # level s: monomials, dominant rows
    mon_prev = monos(par, 0); idx_prev = {m: i for i, m in enumerate(mon_prev)}
    rows_prev = {mon_prev[0]: np.array([base_beta(par, kapm, dm, se)], dtype=np.int64)}
    res[k0] = 1 if rows_prev[mon_prev[0]][0] % P else 0
    if verbose: print(f" degree {k0}: dim 1 (beta={rows_prev[mon_prev[0]][0]})", flush=True)
    for s in range(1, smax + 1):
        t0 = time.time()
        mon = monos(par, s); idx = {m: i for i, m in enumerate(mon)}
        mon_mid = monos(par1, s - (1 - par[0]) if par[0] == 0 else s) # see below
        # degrees: class par at c-degree s has total degree k0+2s; D_0 lowers total degree by 1
        # class par1 elements of total degree k0+2s-1: for par0=1 -> a0 even: a0=2c0, total = 2*sum c + (k0-1): sum c = s
        # for par0=0 -> a0 odd: a0=1+2c0, total = 2*sum c + k0+1: sum c = s-1
        if par[0] == 1: mon_mid = monos(par1, s)
        else: mon_mid = monos(par1, s - 1)
        idx_mid = {m: i for i, m in enumerate(mon_mid)}
        D_hi = D0_matrix(mon, idx_mid, kapm, dm, se) # (mid) x (mon)
        D_lo = D0_matrix(mon_mid, idx_prev, kapm, dm, se) # (prev) x (mid)
        Dsq = (D_lo @ D_hi) # (prev) x (mon), entries < (#terms) P^2: reduce
        Dsq.data %= P
        Dsq_T = Dsq.T.tocsr()
        # dominant monomials at this level: c partition (decreasing)
        dom = [m for m in mon if all(m[i] >= m[i + 1] for i in range(n - 1))]
        rows = {}
        for a in dom:
            ap = list(a); ap[0] -= 2; ap = tuple(ap) # non-dominant in general
            order = sorted(range(n), key=lambda i: -ap[i]) # sigma: positions sorted by decreasing exponent
            apdom = tuple(ap[i] for i in order)
            base = rows_prev[apdom]
            # G[ap, b] = G[apdom, sigma b] where (sigma b)_t = b_{order[t]}
            perm = np.array([idx_prev[tuple(b[i] for i in order)] for b in mon_prev], dtype=np.int64)
            row_ap = base[perm]
            rows[a] = (Dsq_T @ row_ap) % P
        # Gram on orbit sums
        orbit_index = {}
        for i, m in enumerate(mon):
            key = tuple(sorted(m, reverse=True)); orbit_index.setdefault(key, []).append(i)
        keys = [tuple(a) for a in dom]
        B = np.array([[int(rows[a][orbit_index[mu]].sum() % P) for mu in keys] for a in dom], dtype=np.int64)
        res[k0 + 2 * s] = rank_mod(B)
        if verbose: print(f" degree {k0+2*s}: #mon={len(mon)} #dom={len(dom)} dim(eL)={res[k0+2*s]} ({time.time()-t0:.1f}s)", flush=True)
        mon_prev, idx_prev, rows_prev = mon, idx, rows
    return D, res
if __name__ == "__main__":
    n = int(sys.argv[1]); se = int(sys.argv[2]); M = int(sys.argv[3])
    c = Fraction(2 * M + 1, 2)
    D, res = spherical_dims(n, c, c, se, verbose=True)
    nz = {k: v for k, v in res.items() if v}
    print(f"n={n} tau={'triv' if se==1 else '(0,(n))'} c={c}: top degree {D}, dim eL = {sum(res.values())}, graded {nz}")
