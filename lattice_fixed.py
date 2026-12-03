"""
G_m(nu)-fixed points of the partial affine Springer fibre of Sp_{2n}, slope nu = 1/2,
gamma = [[0, A],[tB, 0]], A = q1 in Sym^2 U, B = q2 in Sym^2 U^vee, U = k^n.
A G_m(nu)-fixed lattice Lambda with t Lambda^vee c Lambda c Lambda^vee (vertex type r:
dim Lambda^vee/Lambda = 2r) <-> an increasing exhaustive Z-filtration F_. of U with
F_{2k} = E_k, F_{2k+1} = D_{-k-1}^perp, having exactly r jumps (with multiplicity) at odd
positions. r = 0 : self-dual (affine Grassmannian Gr); r = n : t-modular.
gamma Lambda c Lambda <=> for all j: q2(F_j, F_{-3-j}) = 0 and q1(F_j^perp, F_{-1-j}^perp) = 0.
Isotypic decomposition under S = mu_2^n (centre (-1,...,-1) acts trivially) via Lang twists:
#X^{sF} = #X(g.x0)(F_p) with (q1,q2) -> (sum a_i u^{e_i} x_i^2, sum a_i u^{-e_i} xi_i^2),
u a non-square, e_i = [s_i = -1].
"""
import itertools, sys
import numpy as np
def rref_mod(M, p):
    M = M.copy() % p
    r = 0; rows, cols = M.shape; piv = []
    for c in range(cols):
        if r == rows: break
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0: continue
        i = r + nz[0]
        M[[r, i]] = M[[i, r]]
        M[r] = (M[r] * pow(int(M[r, c]), p - 2, p)) % p
        for i2 in range(rows):
            if i2 != r and M[i2, c]:
                M[i2] = (M[i2] - M[i2, c] * M[r]) % p
        piv.append(c); r += 1
    return M[:r], piv
def subspaces(n, d, p):
    """all d-dim subspaces of F_p^n as RREF row-bases (d x n)"""
    out = []
    for piv in itertools.combinations(range(n), d):
        free = [(i, c) for i in range(d) for c in range(n) if c > piv[i] and c not in piv]
        for vals in itertools.product(range(p), repeat=len(free)):
            M = np.zeros((d, n), dtype=np.int64)
            for i in range(d): M[i, piv[i]] = 1
            for (i, c), v in zip(free, vals): M[i, c] = v
            out.append(M)
    return out
def contains(Big, Small, p):
    # row space of Small c row space of Big
    if Small.shape[0] == 0: return True
    R, _ = rref_mod(np.vstack([Big, Small]), p)
    return R.shape[0] == Big.shape[0]
def annihilator(M, n, p):
    """basis (rows) of {xi in (F_p^n)^*: xi(v) = 0 for v in rowspace(M)}"""
    if M.shape[0] == 0: return np.eye(n, dtype=np.int64)
    R, piv = rref_mod(M, p)
    free = [c for c in range(n) if c not in piv]
    out = []
    for f in free:
        v = np.zeros(n, dtype=np.int64); v[f] = 1
        for i, c in enumerate(piv): v[c] = (-R[i, f]) % p
        out.append(v)
    return np.array(out, dtype=np.int64).reshape(len(out), n)
class Flags:
    def __init__(self, n, p):
        self.n, self.p = n, p
        self.subs = {d: subspaces(n, d, p) for d in range(n + 1)}
        self.ann = {d: [annihilator(M, n, p) for M in self.subs[d]] for d in range(n + 1)}
        self.incl = {}
        for d in range(n):
            for e in range(d + 1, n + 1):
                self.incl[(d, e)] = [[j for j, Big in enumerate(self.subs[e]) if contains(Big, Sm, p)]
                                     for Sm in self.subs[d]]
    def chains(self, dims):
        """chains of subspaces with the given strictly increasing dims (excluding 0, n allowed)"""
        dims = list(dims)
        def rec(k, prev_d, prev_i):
            if k == len(dims):
                yield []
                return
            d = dims[k]
            cand = range(len(self.subs[d])) if prev_d is None else self.incl[(prev_d, d)][prev_i]
            for i in cand:
                for rest in rec(k + 1, d, i):
                    yield [(d, i)] + rest
        yield from rec(0, None, None)
def count_component(FL, P, Q1, Q2):
    """number of F_p-points of the component with jump positions P (sorted, length n)"""
    n, p = FL.n, FL.p
    dset = sorted(set(sum(1 for x in P if x <= j) for j in range(min(P), max(P) + 1)))
    dset = [d for d in dset if 0 < d]
    lo, hi = min(P) - 5, max(P) + 5
    dimF = lambda j: sum(1 for x in P if x <= j)
    tot = 0
    for ch in FL.chains(dset):
        sub = {d: FL.subs[d][i] for d, i in ch}
        ann = {d: FL.ann[d][i] for d, i in ch}
        sub[0] = np.zeros((0, n), dtype=np.int64); ann[0] = np.eye(n, dtype=np.int64)
        ok = True
        for j in range(lo, hi + 1):
            a, b = dimF(j), dimF(-3 - j)
            if a and b:
                if np.any((sub[a] @ Q2 @ sub[b].T) % p): ok = False; break
            a, b = dimF(j), dimF(-1 - j)
            if a < n and b < n:
                if np.any((ann[a] @ Q1 @ ann[b].T) % p): ok = False; break
        if ok: tot += 1
    return tot
def nonsquare(p):
    for u in range(2, p):
        if pow(u, (p - 1) // 2, p) == p - 1: return u
def run(n, r, p, a, L):
    FL = Flags(n, p)
    u = nonsquare(p)
    S = list(itertools.product([0, 1], repeat=n)) # e_i = 1 <-> s_i = -1
    res = {}
    for P in itertools.combinations_with_replacement(range(-L, L + 1), n):
        if sum(1 for x in P if x % 2) != r: continue
        counts = []
        for e in S:
            Q1 = np.diag([a[i] * pow(u, e[i], p) % p for i in range(n)]).astype(np.int64)
            Q2 = np.diag([a[i] * pow(pow(u, e[i], p), p - 2, p) % p for i in range(n)]).astype(np.int64)
            counts.append(count_component(FL, P, Q1, Q2))
        if any(counts): res[P] = counts
    return res, S
def isotypic(counts, S, n):
    """traces of Frobenius on chi-isotypic parts, chi in characters of mu_2^n trivial on centre"""
    out = {}
    for chi in itertools.product([0, 1], repeat=n):
        if sum(chi) % 2: continue # nontrivial on (-1,...,-1)
        tr = sum(((-1) ** sum(c * e for c, e in zip(chi, s))) * N for s, N in zip(S, counts))
        assert tr % len(S) == 0
        out[chi] = tr // len(S)
    return out
if __name__ == "__main__":
    n, r, p = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    a = [int(x) for x in sys.argv[4].split(",")]
    L = int(sys.argv[5]) if len(sys.argv) > 5 else 2 * n + 2
    res, S = run(n, r, p, a, L)
    print(f"Sp_{2*n}, vertex type r={r}, p={p}, a={a}, window [-{L},{L}]")
    tot = {}
    for P, c in sorted(res.items()):
        iso = isotypic(c, S, n)
        nz = {k: v for k, v in iso.items() if v}
        print(" P =", P, " untwisted #X =", c[0], " isotypic traces:", nz)
        for k, v in iso.items(): tot[k] = tot.get(k, 0) + v
    print(" TOTAL isotypic traces:", {k: v for k, v in tot.items() if v})
