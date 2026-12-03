import itertools, sys
from fractions import Fraction
import numpy as np
P = 1000003
# ---------------- linear algebra mod P ----------------
def rref(M):
    M = np.array(M, dtype=np.int64) % P
    rows, cols = M.shape; r = 0; piv = []
    for c in range(cols):
        if r == rows: break
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0: continue
        i = r + nz[0]
        if i != r: M[[r, i]] = M[[i, r]]
        M[r] = (M[r] * pow(int(M[r, c]), P - 2, P)) % P
        col = M[:, c].copy(); col[r] = 0
        nzr = np.nonzero(col)[0]
        if len(nzr):
            M[nzr] = (M[nzr] - np.outer(col[nzr], M[r])) % P
        piv.append(c); r += 1
    return M[:r], piv
# ---------------- partitions, tableaux, Young seminormal form ----------------
def partitions(n, maxp=None):
    if maxp is None: maxp = n
    if n == 0: yield (); return
    for k in range(min(n, maxp), 0, -1):
        for rest in partitions(n - k, k): yield (k,) + rest
def syt(lam):
    n = sum(lam)
    if n == 0: return [()]
    out = []
    def rec(T, k):
        if k > n: out.append(tuple(tuple(r) for r in T)); return
        for i in range(len(lam)):
            if len(T[i]) < lam[i] and (i == 0 or len(T[i - 1]) > len(T[i])):
                T[i].append(k); rec(T, k + 1); T[i].pop()
    rec([[] for _ in lam], 1)
    return out
def pos(T, k):
    for i, row in enumerate(T):
        if k in row: return i, row.index(k)
def seminormal(lam):
    """matrices (over F_P) of the simple transpositions (k,k+1), k=1..m-1, on S^lam in Young's seminormal form """
    B = syt(lam); idx = {T: i for i, T in enumerate(B)}; N = len(B); m = sum(lam)
    mats = []
    for k in range(1, m):
        M = np.zeros((N, N), dtype=np.int64)
        for T in B:
            (r1, c1), (r2, c2) = pos(T, k), pos(T, k + 1)
            a = (c2 - r2) - (c1 - r1) # axial distance
            j = idx[T]
            if r1 == r2: M[j, j] = 1
            elif c1 == c2: M[j, j] = P - 1
            else:
                T2 = tuple(tuple((k + 1 if x == k else k if x == k + 1 else x) for x in row) for row in T)
                i2 = idx[T2]
                inv_a = pow(a % P, P - 2, P)
                M[j, j] = inv_a
                M[i2, j] = (1 - inv_a * inv_a) % P if a < 0 else 1
                # normalisation: the pair (T, T2) block is [[1/a, 1-1/a^2],[1, -1/a]] in a suitable order
        mats.append(M % P)
    # fix the 2x2 blocks consistently: use the standard form [[1/a, 1 - 1/a^2],[1, -1/a]] on (T,T2) with a(T)>0
    return B, mats
def perm_to_adjacent(perm):
    """write perm (tuple, perm[i] = image of i) as a product of adjacent transpositions s_k (0-based),
    returns list [k1, k2, ...] with perm = s_k1 s_k2 ..."""
    p = list(perm); word = []
    # bubble sort p to identity; record swaps acting on positions
    n = len(p)
    for i in range(n):
        for j in range(n - 1 - i):
            if p[j] > p[j + 1]:
                p[j], p[j + 1] = p[j + 1], p[j]; word.append(j)
    return word[::-1]
class SymRep:
    def __init__(self, lam):
        self.lam = lam; self.B, self.gens = seminormal(lam); self.N = len(self.B)
        for M in self.gens:
            assert np.all((M @ M) % P == np.eye(self.N, dtype=np.int64)), "seminormal generator not an involution"
        self.cache = {}
    def mat(self, perm):
        perm = tuple(perm)
        if perm in self.cache: return self.cache[perm]
        M = np.eye(self.N, dtype=np.int64)
        if len(perm) > 1:
            # perm as matrix acting on positions: compose generators
            for k in perm_to_adjacent(perm):
                M = (M @ self.gens[k]) % P
        self.cache[perm] = M
        return M
# ---------------- W(B_n) and its irreducibles ----------------
def spm(perm, signs):
    n = len(perm); M = np.zeros((n, n), dtype=np.int64)
    for i in range(n): M[perm[i], i] = signs[i]
    return M
def all_W(n):
    for perm in itertools.permutations(range(n)):
        for signs in itertools.product([1, -1], repeat=n):
            yield spm(perm, signs)
def class_of(M):
    """signed cycle type (positive cycle lengths, negative cycle lengths)"""
    n = M.shape[0]; seen = [False] * n; pc = []; nc = []
    for i in range(n):
        if seen[i]: continue
        j = i; L = 0; sgn = 1
        while not seen[j]:
            seen[j] = True; k = int(np.nonzero(M[:, j])[0][0]); sgn *= int(M[k, j]); j = k; L += 1
        (pc if sgn == 1 else nc).append(L)
    return (tuple(sorted(pc, reverse=True)), tuple(sorted(nc, reverse=True)))
class TauB:
    """irreducible W(B_n)-module (alpha, beta): eps acts by +1 on the alpha-part, -1 on the beta-part"""
    def __init__(self, n, al, be):
        self.n, self.al, self.be = n, al, be
        a = sum(al); self.a = a
        self.RA, self.RB = SymRep(al) if a else None, SymRep(be) if n - a else None
        dA = self.RA.N if a else 1; dB = self.RB.N if n - a else 1
        self.subsets = list(itertools.combinations(range(n), a))
        self.dA, self.dB = dA, dB; self.blk = dA * dB
        self.dim = len(self.subsets) * self.blk
        self.cache = {}
    def g(self, S):
        comp = [i for i in range(self.n) if i not in S]
        perm = [0] * self.n
        for k, s in enumerate(S): perm[k] = s
        for k, s in enumerate(comp): perm[self.a + k] = s
        return spm(perm, [1] * self.n)
    def rho(self, W):
        key = W.tobytes()
        if key in self.cache: return self.cache[key]
        n, a = self.n, self.a; R = np.zeros((self.dim, self.dim), dtype=np.int64)
        for si, S in enumerate(self.subsets):
            WgS = W @ self.g(S)
            img = sorted(int(np.nonzero(WgS[:, k])[0][0]) for k in range(a))
            S2 = tuple(img); s2i = self.subsets.index(S2)
            h = self.g(S2).T @ WgS # g^{-1} = g^T for permutation matrices
            # h in (Z/2)^n x| (S_a x S_b): block diagonal signed permutation
            signs = [int(h[int(np.nonzero(h[:, k])[0][0]), k]) for k in range(n)]
            permh = [int(np.nonzero(h[:, k])[0][0]) for k in range(n)]
            assert all(permh[k] < a for k in range(a)) and all(permh[k] >= a for k in range(a, n))
            chi = 1
            for k in range(a, n): chi *= signs[k] # beta block: eps -> -1
            # signs on alpha block act by +1; on beta block by -1 each
            MA = self.RA.mat(permh[:a]) if a else np.eye(1, dtype=np.int64)
            MB = self.RB.mat([p - a for p in permh[a:]]) if n - a else np.eye(1, dtype=np.int64)
            blkM = np.kron(MA, MB) * (chi % P)
            R[s2i * self.blk:(s2i + 1) * self.blk, si * self.blk:(si + 1) * self.blk] = blkM % P
        R %= P; self.cache[key] = R
        return R
# ---------------- polynomials and Dunkl operators ----------------
def monomials(n, k):
    return [m for m in itertools.product(range(k + 1), repeat=n) if sum(m) == k]
def subst(m, W):
    """W . x^m where W acts by x_i -> sum_j W[j,i] x_j (signed permutation): returns (monomial, sign)"""
    n = len(m); new = [0] * n; sgn = 1
    for i in range(n):
        j = int(np.nonzero(W[:, i])[0][0]); s = int(W[j, i])
        new[j] += m[i]
        if s == -1 and m[i] % 2: sgn = -sgn
    return tuple(new), sgn
def divdiff(m, i, j):
    p, q = m[i], m[j]
    if p == q: return []
    if p > q: base, L, sg = q, p - q - 1, 1
    else: base, L, sg = p, q - p - 1, -1
    out = []
    for u in range(L + 1):
        e = list(m); e[i] = base + u; e[j] = base + (L - u); out.append((tuple(e), sg))
    return out
def divdiff_minus(m, i, j):
    s0 = -1 if m[j] % 2 else 1
    return [(e, c * s0 * (-1 if e[j] % 2 else 1)) for e, c in divdiff(m, i, j)]
class Verma:
    def __init__(self, n, tau, kap, d):
        self.n, self.tau = n, tau
        self.kap, self.d = Fraction(kap), Fraction(d)
        self.k2 = (2 * self.kap.numerator * pow(self.kap.denominator, P - 2, P)) % P # 2 kappa mod P
        self.d2 = (2 * self.d.numerator * pow(self.d.denominator, P - 2, P)) % P
        I = np.eye(n, dtype=np.int64)
        self.S, self.Sm, self.E = {}, {}, {}
        for i in range(n):
            e = I.copy(); e[i, i] = -1; self.E[i] = e
            for j in range(n):
                if i != j:
                    s = I.copy(); s[[i, j]] = s[[j, i]]; self.S[(i, j)] = s
                    sm = np.zeros((n, n), dtype=np.int64); sm[:, :] = I
                    sm[i, i] = sm[j, j] = 0; sm[j, i] = -1; sm[i, j] = -1; self.Sm[(i, j)] = sm
        self.rS = {k: tau.rho(v) for k, v in self.S.items()}
        self.rSm = {k: tau.rho(v) for k, v in self.Sm.items()}
        self.rE = {k: tau.rho(v) for k, v in self.E.items()}
        self.mon = {}; self.midx = {}
    def basis(self, k):
        if k not in self.mon:
            self.mon[k] = monomials(self.n, k); self.midx[k] = {m: i for i, m in enumerate(self.mon[k])}
        return self.mon[k]
    def Y(self, k, i):
        """matrix of 2*y_i : M_k -> M_{k-1}"""
        n, dt = self.n, self.tau.dim
        src, tgt = self.basis(k), self.basis(k - 1); ti = self.midx[k - 1]
        A = np.zeros((len(tgt) * dt, len(src) * dt), dtype=np.int64)
        I = np.eye(dt, dtype=np.int64)
        for c, m in enumerate(src):
            blocks = {}
            def add(e, coef, R):
                r = ti[e]
                blocks[r] = (blocks.get(r, 0) + coef * R) % P
            if m[i] > 0:
                e = list(m); e[i] -= 1; add(tuple(e), 2 * m[i], I)
            for j in range(n):
                if j == i: continue
                for e, cf in divdiff(m, i, j): add(e, -cf * self.k2, self.rS[(i, j)])
                for e, cf in divdiff_minus(m, i, j): add(e, -cf * self.k2, self.rSm[(i, j)])
            if m[i] % 2:
                e = list(m); e[i] -= 1; add(tuple(e), -2 * self.d2, self.rE[i])
            for r, B in blocks.items():
                A[r * dt:(r + 1) * dt, c * dt:(c + 1) * dt] = B % P
        return A % P
    def Xmat(self, k, j):
        n, dt = self.n, self.tau.dim; src, tgt = self.basis(k), self.basis(k + 1); ti = self.midx[k + 1]
        A = np.zeros((len(tgt) * dt, len(src) * dt), dtype=np.int64)
        for c, m in enumerate(src):
            e = list(m); e[j] += 1; r = ti[tuple(e)]
            A[r * dt:(r + 1) * dt, c * dt:(c + 1) * dt] = np.eye(dt, dtype=np.int64)
        return A
    def Wmat(self, k, Wm):
        dt = self.tau.dim; src = self.basis(k); ti = self.midx[k]; R = self.tau.rho(Wm)
        A = np.zeros((len(src) * dt, len(src) * dt), dtype=np.int64)
        for c, m in enumerate(src):
            e, s = subst(m, Wm); r = ti[e]
            A[r * dt:(r + 1) * dt, c * dt:(c + 1) * dt] = (s * R) % P
        return A % P
def check_relations(n, al, be, kap, d, k=2):
    tau = TauB(n, al, be); V = Verma(n, tau, kap, d)
    for kk in (k, k + 1): V.basis(kk); V.basis(kk - 1); V.basis(kk + 1)
    ok = True
    dt = tau.dim; Id = np.eye(len(V.basis(k)) * dt, dtype=np.int64)
    for i in range(n):
        for j in range(n):
            lhs = (V.Y(k + 1, i) @ V.Xmat(k, j) - V.Xmat(k - 1, j) @ V.Y(k, i)) % P # [2 y_i, x_j] on M_k
            if i != j:
                rhs = (V.k2 * (V.Wmat(k, V.S[(i, j)]) - V.Wmat(k, V.Sm[(i, j)]))) % P
            else:
                rhs = 2 * Id
                for jj in range(n):
                    if jj != i: rhs = rhs - V.k2 * (V.Wmat(k, V.S[(i, jj)]) + V.Wmat(k, V.Sm[(i, jj)]))
                rhs = (rhs - 2 * V.d2 * V.Wmat(k, V.E[i])) % P
            ok &= bool(np.all(lhs == rhs))
    for i in range(n):
        for j in range(n):
            ok &= bool(np.all((V.Y(k, i) @ V.Y(k + 1, j) - V.Y(k, j) @ V.Y(k + 1, i)) % P == 0))
    return ok
def nstat(lam): return sum(i * l for i, l in enumerate(lam))
def conj(lam):
    return tuple(sum(1 for l in lam if l > j) for j in range(lam[0])) if lam else ()
def h_value(n, al, be, kap, d):
    kap, d = Fraction(kap), Fraction(d)
    return Fraction(n, 2) - 2 * kap * (nstat(conj(al)) - nstat(al) + nstat(conj(be)) - nstat(be)) - d * (sum( al) - sum(be))
def solve(n, al, be, kap, d, maxdeg=None, want_char=False):
    """returns (status, graded dims, graded W-characters (dict class->trace per degree) if want_char)"""
    h = h_value(n, al, be, kap, d)
    if h > 0 or h.denominator != 1: return ("inf-h", None, None) if h > 0 else ("inf-nonint", None, None)
    D = int(-2 * h)
    tau = TauB(n, al, be); V = Verma(n, tau, kap, d)
    Pi = np.eye(tau.dim, dtype=np.int64); dims = [tau.dim]; Pis = [Pi]
    top = D + 1 if maxdeg is None else maxdeg
    status = None
    for k in range(1, top + 1):
        C = np.vstack([(Pi @ V.Y(k, i)) % P for i in range(n)])
        R, piv = rref(C); Pi = R; dims.append(R.shape[0]); Pis.append(R)
        if k > D - k >= 0 and dims[k] != dims[D - k]: status = "inf-palindrome"; break
        if dims[k] == 0: status = "fd" if k == D + 1 else "fd?"; break
        if k > D: status = "inf"; break
    if status is None: status = "undecided"
    chars = None
    if want_char and status == "fd":
        reps = {}
        for Wm in all_W(n):
            c = class_of(Wm)
            if c not in reps: reps[c] = Wm
        chars = []
        for k, Pk in enumerate(Pis):
            if Pk.shape[0] == 0: break
            _, piv = rref(Pk)
            # L_k ~ row space; action A with Pk W = A Pk ; A = Pk W Pk^+ where Pk^+ = injection at pivots
            inj = np.zeros((Pk.shape[1], Pk.shape[0]), dtype=np.int64)
            for r, c in enumerate(piv): inj[c, r] = 1
            ck = {}
            for c, Wm in reps.items():
                A = (Pk @ V.Wmat(k, Wm) @ inj) % P
                t = int(np.trace(A) % P); ck[c] = t if t < P // 2 else t - P
            chars.append(ck)
    return status, dims, chars
def bipartitions(n):
    for a in range(n, -1, -1):
        for al in partitions(a):
            for be in partitions(n - a): yield (al, be)
def irr_characters(n):
    """character table of W(B_n) from our TauB models: dict (al,be) -> {class: value}"""
    reps = {}
    for Wm in all_W(n):
        c = class_of(Wm)
        if c not in reps: reps[c] = Wm
    sizes = {}
    for Wm in all_W(n):
        c = class_of(Wm); sizes[c] = sizes.get(c, 0) + 1
    tab = {}
    for al, be in bipartitions(n):
        tau = TauB(n, al, be)
        tab[(al, be)] = {c: (lambda t: t if t < P // 2 else t - P)(int(np.trace(tau.rho(W)) % P)) for c, W in reps.items()}
    return tab, sizes, reps
def decompose(char, tab, sizes):
    order = sum(sizes.values())
    out = {}
    for lab, ch in tab.items():
        s = sum(sizes[c] * ch[c] * char[c] for c in sizes)
        assert s % order == 0, (lab, s)
        if s: out[lab] = s // order
    return out
if __name__ == "__main__":
    n = int(sys.argv[1]); kap = Fraction(sys.argv[2]); d = Fraction(sys.argv[3])
    print(f"H_(kappa,d)(B_{n}) with kappa={kap}, d={d}")
    print("relation check (n, tau=first bipartitions):",
          all(check_relations(n, al, be, kap, d) for al, be in list(bipartitions(n))[:4]))
    tab, sizes, reps = irr_characters(n)
    # sanity: orthogonality
    order = sum(sizes.values())
    for l1 in tab:
        for l2 in tab:
            s = sum(sizes[c] * tab[l1][c] * tab[l2][c] for c in sizes)
            assert s == (order if l1 == l2 else 0), ("orthogonality fails", l1, l2, s)
    print("character table orthogonality: OK (", len(tab), "irreps )")
    for al, be in bipartitions(n):
        st, dims, chars = solve(n, al, be, kap, d, want_char=True)
        h = h_value(n, al, be, kap, d)
        if st.startswith("inf-h"): continue
        line = f" ({al},{be}) h={h}: {st} dims={dims}"
        if st == "fd":
            line += f" total={sum(dims)}"
            tot = {c: sum(ch[c] for ch in chars) for c in sizes}
            dec = decompose(tot, tab, sizes)
            line += "\n W-decomposition (all degrees): " + str(dec)
            line += "\n graded: " + str([decompose(ch, tab, sizes) for ch in chars])
        print(line)
