"""(1) Hilbert series of Ntilde/N at p'_221; (2) are the 10 far ratios integral over N? Test n2*g_F in (U_1.. U_6)N weight by weight (evaluation at random points of (a0,a1,beta,gamma,u)-space, ranks mod 32003, exact float compression)."""
import sys, os, pickle, random, time
HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
import numpy as np, sympy as sp
from normal.local_ring2 import PJ, par
t0 = time.time()
# (1) Hilbert series of Ntilde/N from Singular's numerators (shift by deg c = lambda(n2) = 4)
t = sp.symbols('t')
N1 = [1,0,0,0,-1,0,0,0,0,0,0,0,-1,-1,-2,0,1,2,2,-1,-2,-2,2,4,6,2,-3,-5,-5,1,3,4,0,-5,-5,-4,2,4,5,1,-2,-2,-2,2, 2,2,0,-1,-2,-1,0,0,1,0]
N2 = [1,0,0,0,-1,0,0,0,0,-1,0,0,0,0,-1,0,0,1,1,1,-1,-1,0,1,3,1,-1,-2,-2,1,1,2,0,-2,-2,-2,1,1,2,-1,-1,-1,0,1,1,1,0,0,-1,0]
D = sum((a - (N2[i] if i < len(N2) else 0)) * t**i for i, a in enumerate(N1))
den = 1
for w in (3, 4, 5, 5, 6, 10, 10, 11): den *= (1 - t**w)
Q = sp.factor(sp.cancel(D / den * (1 - t**5) * (1 - t**6) / t**4))
print("(1) HS(Ntilde/N) * (1-t^5)(1-t^6) =", Q, " -> rank on S at generic point:", sp.limit(Q, t, 1), flush= True)
# (2) integrality of far generators
P = 32003; a0, a1, a2, be, ga = par; u = sp.Symbol('u'); Y = [a0, a1, be, ga, u]
allg = pickle.load(open('normal/p221_allgens.pkl', 'rb'))
def gpoly(J):
    Pp = sp.Poly(PJ[J], a2); return sp.expand(-(Pp.coeff_monomial(1) * u + Pp.coeff_monomial(a2)))
near = allg[:8]; far = allg[8:]
nw = [w for J, w in near]; nf = [sp.lambdify(Y, gpoly(J), 'math') for J, w in near]
K = 420; rnd = random.Random(7); pts = [[rnd.randrange(1, P) for _ in Y] for _ in range(K)]
nv = [np.array([f(*p) % P for p in pts], dtype=np.int64) for f in nf]
n = {i + 1: nv[i] for i in range(8)}
U = [(n[1] * n[8] % P, (0, 2)), (n[1] * n[5] % P, (1, 1)), ((n[1] * n[3] % P * n[3] - n[1] * n[6]) % P, (3, 1) ),
     ((9 * n[4] * n[5] % P * n[6] % P * n[6] - 12 * n[3] * n[5] % P * n[6] % P * n[7] + 4 * n[3] * n[5] % P * n [7] % P * n[7]
       - n[4] * n[5] % P * n[7] % P * n[7] - 6 * n[3] * n[4] % P * n[6] % P * n[8] + 3 * n[4] * n[4] % P * n[6] % P * n[8]
       + 8 * n[3] * n[3] % P * n[7] % P * n[8] - 6 * n[3] * n[4] % P * n[7] % P * n[8] + n[4] * n[4] % P * n[7] % P * n[8]) % P,
           (-9, 7)),
     ((9 * n[4] * n[4] % P * n[5] % P * n[6] - 3 * n[4] * n[4] % P * n[5] % P * n[7] - 12 * n[5] * n[6] % P * n [7]
       + 4 * n[5] * n[7] % P * n[7] - 6 * n[3] * n[4] % P * n[4] % P * n[8] + 3 * n[4] * n[4] % P * n[4] % P * n[8]
       + 8 * n[3] * n[7] % P * n[8] - 4 * n[4] * n[7] % P * n[8]) % P, (-8, 6)), (n[2], (2, 0))]
lam = lambda w: 2 * w[0] + 7 * w[1]
def monos(w):
    out = []
    def rec(i, rem, cur):
        if i == 8:
            if rem == (0, 0): out.append(tuple(cur))
            return
        k = 0; r = rem
        while lam(r) >= 0:
            rec(i + 1, r, cur + [k]); k += 1; r = (r[0] - nw[i][0], r[1] - nw[i][1])
    rec(0, w, []); return out
def ev(al):
    o = np.ones(K, dtype=np.int64)
    for i, a in enumerate(al):
        for _ in range(a): o = o * nv[i] % P
    return o
def rref_rank(M):
    M = np.array(M, dtype=np.int64) % P; r = 0
    for c in range(M.shape[1]):
        if r == M.shape[0]: break
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0: continue
        i = r + nz[0]; M[[r, i]] = M[[i, r]]; M[r] = M[r] * pow(int(M[r, c]), P - 2, P) % P
        col = M[:, c].copy(); col[r] = 0; nzr = np.nonzero(col)[0]
        if len(nzr): M[nzr] = (M[nzr] - np.outer(col[nzr], M[r])) % P
        r += 1
    return r
def compress(rows, cap):
    M = np.array(rows, dtype=np.float64)
    if len(rows) <= cap: return np.array(rows, dtype=np.int64)
    acc = np.zeros((cap, K))
    for s in range(0, len(rows), 3000):
        R = np.random.default_rng(len(rows) + s).integers(0, P, (cap, min(3000, len(rows) - s))).astype(np.float64)
        acc = np.mod(acc + np.mod(R @ M[s:s + 3000], P), P)
    return acc.astype(np.int64)
ok_all = True
for J, wF in far:
    gF = sp.lambdify(Y, gpoly(J), 'math'); target = np.array([gF(*p) % P for p in pts], dtype=np.int64) * n[2] % P
    wt = (wF[0] + 2, wF[1]); rows = []
    for Uj, wU in U:
        for al in monos((wt[0] - wU[0], wt[1] - wU[1])): rows.append(ev(al) * Uj % P)
    Mc = compress(rows, 380); r0 = rref_rank(Mc); r1 = rref_rank(np.vstack([Mc, target]))
    inside = (r1 == r0); ok_all &= inside
    print(f" far ratio {J} (label {(wF[0]+10, wF[1]+1)}): {len(rows)} spanning products, rank {r0}; n2*g_F in (U)N: {inside} [{time.time()-t0:.0f}s]", flush=True)
print("(2) all far generators integral over N (B' contained in Ntilde):", ok_all)
