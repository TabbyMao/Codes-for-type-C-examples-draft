# Reconstructed from the seed and sample-size change described on report page 113.
"""k=1 saturation test on X = C_(2,1^3): S_m = {f in C[a] of weight in m*Pi : f*V1 in R_{m+1}} vs R_m,
and the same for the submodule Phi*R: S'_m = {f : f*V1 in (Phi R)_{m+1}} vs (Phi R)_m.
All objects T^2-bigraded by labels (sum of x-exponents, sum of y-exponents of the monomials used, x,y omitted).
     """
import sympy as sp, itertools, random, numpy as np, time, sys
from collections import defaultdict
import quot_degrees as QD
P = 32003
t0 = time.time()
ch = QD.chain_plus_generator(5); par = ch['params']
def imgs(d, rows):
    out = []
    for a in range(d, -1, -1):
        v = QD.image(ch['U'], ch['W'], ch['V'], ch['xb'], ch['yb'], a, d - a)
        out.append(([sp.expand(v[i]) for i in rows], (a, d - a)))
    return out
def minors(vecs):
    r = len(vecs[0][0]); out = []
    for S in itertools.combinations(range(len(vecs)), r):
        f = sp.expand(sp.Matrix([vecs[i][0] for i in S]).det())
        if f != 0: out.append((f, tuple(map(sum, zip(*[vecs[i][1] for i in S])))))
    return out
G1 = [(v[0], w) for v, w in imgs(3, [1])]
D2 = minors(imgs(5, [2, 3]) + imgs(7, [2, 3]))
V1f = minors(imgs(3, [1, 2, 3]) + imgs(5, [1, 2, 3]) + imgs(7, [1, 2, 3]))
K = int(sys.argv[1]) if len(sys.argv) > 1 else 400; mmax = int(sys.argv[2]) if len(sys.argv) > 2 else 2
rnd = random.Random(99); pts = np.array([[rnd.randrange(1, P) for _ in par] for _ in range(K)], dtype=np.int64)
def rref(M):
    M = np.array(M, dtype=np.int64) % P; r = 0; piv = []
    for c in range(M.shape[1]):
        if r == M.shape[0]: break
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0: continue
        i = r + nz[0]; M[[r, i]] = M[[i, r]]; M[r] = M[r] * pow(int(M[r, c]), P - 2, P) % P
        col = M[:, c].copy(); col[r] = 0; nzr = np.nonzero(col)[0]
        if len(nzr): M[nzr] = (M[nzr] - np.outer(col[nzr], M[r])) % P
        piv.append(c); r += 1
    return M[:r], piv
def ev(fs):
    f = sp.lambdify(par, fs, 'math')
    return np.array([[int(x) % P for x in f(*map(int, pt))] for pt in pts], dtype=np.int64).T % P
def graded(flist):
    by = defaultdict(list)
    for f, w in flist: by[w].append(f)
    return {w: rref(ev(fs))[0] for w, fs in by.items()}
def prod(A, B):
    out = defaultdict(list)
    for wa, Ba in A.items():
        for wb, Bb in B.items():
            out[(wa[0] + wb[0], wa[1] + wb[1])].append((Ba[:, None, :] * Bb[None, :, :] % P).reshape(-1, K))
    res = {}
    for w, bl in out.items():
        Rw = rref(np.vstack(bl))[0]
        if len(Rw): res[w] = Rw
    return res
V1b, G1b, D2b = graded(V1f), graded(G1), graded(D2)
R = {1: V1b}; F = {1: prod(G1b, D2b)}
for m in range(2, mmax + 2): R[m] = prod(R[m - 1], V1b); F[m] = prod(F[m - 1], V1b)
for m in R:
    print(f"m={m}: dim R_m={sum(len(b) for b in R[m].values())} ({len(R[m])} bigraded pieces, max {max(len(b) for b in R[m].values())}), " f"dim (Phi R)_m={sum(len(b) for b in F[m].values())} [{time.time()-t0:.0f}s]", flush=True)
# moment polygon of V1 labels
from scipy.spatial import ConvexHull
L1 = np.array(sorted(V1b), dtype=float); hull = ConvexHull(L1)
def inside(pt, m):
    return all(np.dot(eq[:2], pt) + m * eq[2] <= 1e-9 for eq in hull.equations)
# chart monomials by function weight
wts = np.array([(-1, 1), (-3, 1), (-5, 1), (-6, 2), (-7, 3)])
def monos_of_weight(A, B):
    out = []
    for kg in range(B // 3 + 1):
        for kb in range((B - 3 * kg) // 2 + 1):
            rest = B - 3 * kg - 2 * kb # k0+k1+k2 = rest ; k0+3k1+5k2 = -A -6kb -7kg
            S = -A - 6 * kb - 7 * kg
            for k2 in range(rest + 1):
                for k1 in range(rest - k2 + 1):
                    k0 = rest - k1 - k2
                    if k0 + 3 * k1 + 5 * k2 == S: out.append((k0, k1, k2, kb, kg))
    return out
def ev_monos(ms):
    e = np.ones((len(ms), K), dtype=np.int64)
    for r, k in enumerate(ms):
        for j, kk in enumerate(k):
            if kk: e[r] = e[r] * np.array([pow(int(x), kk, P) for x in pts[:, j]], dtype=np.int64) % P
    return e
def sat_test(m, Rnext, Rm, name):
    xs = [w[0] for w in L1]; ys = [w[1] for w in L1]
    extra = 0; checked = 0; tot_c = 0
    for A in range(int(m * min(xs)), int(m * max(xs)) + 1):
        for B in range(int(m * min(ys)), int(m * max(ys)) + 1):
            if not inside(np.array([A, B]), m): continue
            ms = monos_of_weight(A - 15 * m, B)
            if not ms: continue
            Mon = ev_monos(ms); c = len(ms); tot_c += c
            blocks = []
            for wv, Bv in V1b.items():
                tgt = (A + wv[0], B + wv[1]); Rt = Rnext.get(tgt)
                for v in Bv:
                    X = Mon * v % P
                    if Rt is not None:
                        Rr, piv = rref(Rt)
                        if len(Rr) + c >= K - 10: print(" WARNING K too small at", (A, B), flush=True)
                        X = (X - X[:, piv] @ Rr % P) % P
                    blocks.append(X)
            Res = np.hstack(blocks) if blocks else np.zeros((c, 0), dtype=np.int64)
            rk = len(rref(Res.T.copy())[0]) if Res.size else 0 # rank of residue matrix (c rows)
            dimS = c - rk; dimR = len(Rm.get((A, B), []))
            checked += 1
            if dimS != dimR:
                extra += dimS - dimR
                print(f" {name} m={m}: weight {(A, B)}: dim S={dimS} vs dim span={dimR} (candidates {c})", flush =True)
    print(f"{name}, degree m={m}: {checked} weights checked, {tot_c} candidate monomials, total extra = {extra} [{time.time()-t0:.0f}s]", flush=True)
for m in range(1, mmax + 1):
    sat_test(m, R[m + 1], R[m], "R_C")
    sat_test(m, F[m + 1], F[m], "Phi*R_C")
