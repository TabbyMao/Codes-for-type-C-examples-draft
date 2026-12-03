"""
Vectorised version of lattice_fixed.py, plus the Iwahori (affine flag) case.
All complete flags of F_p^n are generated once, in Bruhat-cell normal form g = Pi * L
(L unit lower triangular), with Gram matrices
   M2 = g^T Q2 g (entries q2(e'_i,e'_k)), M1 = g^{-1} Q1 g^{-T} (entries q1(e'^*_i,e'^*_k)).
A component is given by two up-closed sets of pairs (i<=k): Z2 (q2 vanishes) and Z1 (q1 vanishes).
 * vertex type r, jump positions p_1<=...<=p_n (r odd ones): Z2 = {p_i+p_k <= -3}, Z1 = {p_i+p_k >= 1};
   partial flags are counted as (#refining complete flags) / prod_a #Fl_{m_a}(F_p).
 * Iwahori: dominant alcove barycentres t (OY128 project, Claim 1.2): Z2 = {t_i+t_j > N}, Z1 = {t_i+t_j < -N}.
Element of g_1^rs: Q1 = diag(c), Q2 = diag(b); S_gamma-twist by e in {0,1}^n: c_i u^{e_i}, b_i u^{-e_i}.
"""
import itertools, sys, numpy as np
from math import prod
def nonsquare(p):
    return next(u for u in range(2, p) if pow(u, (p - 1) // 2, p) == p - 1)
def complete_flags(n, p):
    out = []
    for pi in itertools.permutations(range(n)):
        free = [] # (row j, col k) of L that are free
        for k in range(n):
            for j in range(k + 1, n):
                if pi[j] > pi[k]: free.append((j, k))
        F = len(free)
        vals = np.indices((p,) * F).reshape(F, -1).T if F else np.zeros((1, 0), dtype=np.int64)
        L = np.zeros((vals.shape[0], n, n), dtype=np.int64)
        for k in range(n): L[:, k, k] = 1
        for t, (j, k) in enumerate(free): L[:, j, k] = vals[:, t]
        Pm = np.zeros((n, n), dtype=np.int64)
        for k in range(n): Pm[pi[k], k] = 1 # row pi_k of g = row k of L
        out.append((Pm, L))
    return out
def inv_unit_lower(L, p):
    N, n, _ = L.shape
    X = np.zeros_like(L)
    for k in range(n):
        X[:, k, k] = 1
        for j in range(k + 1, n):
            s = np.zeros(N, dtype=np.int64)
            for m in range(k, j): s += L[:, j, m] * X[:, m, k]
            X[:, j, k] = (-s) % p
    return X
def flag_count(n, p): return prod((p ** i - 1) // (p - 1) for i in range(1, n + 1))
class Engine:
    def __init__(self, n, p):
        self.n, self.p = n, p
        self.cells = []
        for Pm, L in complete_flags(n, p):
            g = (Pm @ L) % p # broadcast (n,n)@(N,n,n)
            ginv = (inv_unit_lower(L, p) @ Pm.T) % p
            self.cells.append((g, ginv))
        self.N = sum(c[0].shape[0] for c in self.cells)
        assert self.N == flag_count(n, p), (self.N, flag_count(n, p))
        self.pairs = [(i, k) for i in range(n) for k in range(i, n)]
    def patterns(self, c, b):
        """histogram of zero patterns: bit t (t < #pairs) <-> M2[pair_t]==0, bit #pairs+t <-> M1[pair_t]==0"""
        p, n = self.p, self.n; Q2 = np.diag(b); Q1 = np.diag(c)
        pats = []
        for g, ginv in self.cells:
            M2 = np.einsum('aji,jk,akl->ail', g, Q2, g) % p
            M1 = np.einsum('aij,jk,alk->ail', ginv, Q1, ginv) % p
            code = np.zeros(g.shape[0], dtype=np.int64)
            for t, (i, k) in enumerate(self.pairs):
                code |= (M2[:, i, k] == 0).astype(np.int64) << t
                code |= (M1[:, i, k] == 0).astype(np.int64) << (len(self.pairs) + t)
            pats.append(code)
        u, cnt = np.unique(np.concatenate(pats), return_counts=True)
        return u, cnt
    def mask(self, Z2, Z1):
        m = 0
        for t, pr in enumerate(self.pairs):
            if pr in Z2: m |= 1 << t
            if pr in Z1: m |= 1 << (len(self.pairs) + t)
        return m
def count(u, cnt, m):
    return int(cnt[(u & m) == m].sum())
def vertex_components(n, L):
    out = []
    for P in itertools.combinations_with_replacement(range(-L, L + 1), n):
        dim = lambda j: sum(1 for x in P if x <= j)
        ok = True
        for j in range(-L - 4, L + 5):
            if dim(j) + dim(-3 - j) > n or dim(j) + dim(-1 - j) < n: ok = False; break
        if not ok: continue
        Z2 = {(i, k) for i in range(n) for k in range(i, n) if P[i] + P[k] <= -3}
        Z1 = {(i, k) for i in range(n) for k in range(i, n) if P[i] + P[k] >= 1}
        mult = [sum(1 for x in P if x == y) for y in sorted(set(P))]
        out.append((P, sum(1 for x in P if x % 2), Z2, Z1, mult))
    return out
def alcove_types(n, B):
    N = 2 * (n + 1); sig = [(-1) ** (n - i) for i in range(1, n + 1)]
    types = {}
    rng = [t for t in range(-N * B, N * B + 1) if (t - (n + 1)) % 2 == 0]
    for t in itertools.combinations(sorted(rng, reverse=True), n): # t_1 > ... > t_n
        m = [(sig[i] * t[i] + (n + 1) * (2 * (n - i - 1) + 1)) for i in range(n)]
        if any(x % 2 for x in m): continue
        m = [x // 2 for x in m]
        rho = [min(x % N, N - x % N) for x in m]
        if sorted(rho) != list(range(1, n + 1)): continue
        Z2 = frozenset((i, k) for i in range(n) for k in range(i, n) if t[i] + t[k] > N)
        Z1 = frozenset((i, k) for i in range(n) for k in range(i, n) if t[i] + t[k] < -N)
        types[(Z2, Z1)] = types.get((Z2, Z1), 0) + 1
    return types
def isotypic_traces(counts, S, n):
    out = {}
    for chi in itertools.product([0, 1], repeat=n):
        if sum(chi) % 2: continue
        tr = sum(((-1) ** sum(a * b for a, b in zip(chi, s))) * N for s, N in zip(S, counts))
        assert tr % len(S) == 0
        out[chi] = tr // len(S)
    return out
def run(n, p, c, b, mode, L=8, B=None):
    E = Engine(n, p); u0 = nonsquare(p)
    S = list(itertools.product([0, 1], repeat=n))
    hists = []
    for e in S:
        cc = [c[i] * pow(u0, e[i], p) % p for i in range(n)]
        bb = [b[i] * pow(pow(u0, e[i], p), p - 2, p) % p for i in range(n)]
        hists.append(E.patterns(cc, bb))
    res = []
    if mode == "vertex":
        for P, r, Z2, Z1, mult in vertex_components(n, L):
            den = prod(flag_count(m, p) for m in mult)
            cnts = []
            for (u, cnt) in hists:
                x = count(u, cnt, E.mask(Z2, Z1)); assert x % den == 0; cnts.append(x // den)
            if any(cnts): res.append((r, P, cnts))
    else:
        for (Z2, Z1), mult in sorted(alcove_types(n, B if B else n + 1).items(), key=lambda z: (len(z[0][0]) +
             len(z[0][1]))):
            cnts = [count(u, cnt, E.mask(Z2, Z1)) for (u, cnt) in hists]
            if any(cnts): res.append((mult, (tuple(sorted(Z2)), tuple(sorted(Z1))), cnts))
    return res, S
if __name__ == "__main__":
    n, p, mode = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    c = [int(x) for x in sys.argv[4].split(",")]; b = [int(x) for x in sys.argv[5].split(",")]
    res, S = run(n, p, c, b, mode, L=int(sys.argv[6]) if len(sys.argv) > 6 else 8)
    print(f"n={n} p={p} mode={mode} Q1=diag{c} Q2=diag{b}")
    for rec in res:
        iso = isotypic_traces(rec[2], S, n)
        print(" ", rec[0], rec[1], " #X=", rec[2][0], " iso:", {k: v for k, v in iso.items() if v})
