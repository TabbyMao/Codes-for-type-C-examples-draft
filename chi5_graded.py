"""Euler-graded section spaces S_m = Phi * V1^{m-1} on C_(2,1^3), Phi = G1 * det(m^2 Q), V1 = det(mQ)-minors (= Pluecker span).
Each generator is torus-homogeneous; its label = sum of Euler weights (a-b) of the monomials x^a y^b used; products add labels."""
import sympy as sp, itertools, random, numpy as np, time, pickle, sys
from collections import defaultdict
import quot_degrees as QD
from quot_sections import basis_rows, P
t0 = time.time()
ch = QD.chain_plus_generator(5); par = ch['params']
def imgs(d, rows):
    out = []
    for a in range(d, -1, -1):
        v = QD.image(ch['U'], ch['W'], ch['V'], ch['xb'], ch['yb'], a, d - a)
        out.append(([sp.expand(v[i]) for i in rows], 2 * a - d))
    return out
def minors(vecs):
    r = len(vecs[0][0]); out = []
    for S in itertools.combinations(range(len(vecs)), r):
        f = sp.expand(sp.Matrix([vecs[i][0] for i in S]).det())
        if f != 0: out.append((f, sum(vecs[i][1] for i in S)))
    return out
G1 = [(v[0], w) for v, w in imgs(3, [1])]
D2 = minors(imgs(5, [2, 3]) + imgs(7, [2, 3]))
V1f = minors(imgs(3, [1, 2, 3]) + imgs(5, [1, 2, 3]) + imgs(7, [1, 2, 3]))
K = int(sys.argv[1]) if len(sys.argv) > 1 else 180
mmax = int(sys.argv[2]) if len(sys.argv) > 2 else 4
rnd = random.Random(11); pts = [[rnd.randrange(P) for _ in par] for _ in range(K)]
def ev(fs):
    f = sp.lambdify(par, fs, 'math')
    return np.array([[int(x) % P for x in f(*pt)] for pt in pts], dtype=np.int64).T % P
def graded_basis(flist):
    by = defaultdict(list)
    for f, w in flist: by[w].append(f)
    return {w: basis_rows(ev(fs)) for w, fs in sorted(by.items())}
G1b, D2b, V1b = graded_basis(G1), graded_basis(D2), graded_basis(V1f)
print("V1 graded:", [V1b[w].shape[0] for w in sorted(V1b)], "total", sum(b.shape[0] for b in V1b.values()), f"[{time.time()-t0:.0f}s]", flush=True)
def prod_graded(A, B):
    out = defaultdict(list)
    for wa, Ba in A.items():
        for wb, Bb in B.items():
            if Ba.shape[0] == 0 or Bb.shape[0] == 0: continue
            out[wa + wb].append((Ba[:, None, :] * Bb[None, :, :] % P).reshape(-1, K))
    res = {}
    for w, blocks in sorted(out.items()):
        M = np.vstack(blocks); bas = basis_rows(M)
        if bas.shape[0] >= K - 5: print(" WARNING: piece", w, "saturates K", flush=True)
        if bas.shape[0]: res[w] = bas
    return res
S = prod_graded(G1b, D2b)
lists = {1: [S[w].shape[0] for w in sorted(S)]}
print("m=1:", sum(lists[1]), lists[1], flush=True)
for m in range(2, mmax + 1):
    S = prod_graded(S, V1b)
    lists[m] = [S[w].shape[0] for w in sorted(S)]
    print(f"m={m}:", sum(lists[m]), lists[m], f"[{time.time()-t0:.0f}s]", flush=True)
pickle.dump(lists, open(f'chi5_sheaf_graded_K{K}.pkl', 'wb'))
