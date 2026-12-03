# Replayed version: compile the same evaluation function once per list of sections.
import sympy as sp, itertools, random, numpy as np, time
import quot_degrees as QD
from quot_sections import basis_rows, det_mod, P
t0 = time.time()
ch = QD.chain_plus_generator(5); par = ch['params']
def imgs(d, rows):
    return [[sp.expand(x) for x in [QD.image(ch['U'], ch['W'], ch['V'], ch['xb'], ch['yb'], a, d-a)[i] for i in rows]]
            for a in range(d, -1, -1)]
G1 = [v[0] for v in imgs(3, [1])]; G3 = [v[0] for v in imgs(7, [3])]
v57 = imgs(5, [2, 3]) + imgs(7, [2, 3]); v35 = imgs(3, [1, 2]) + imgs(5, [1, 2])
detm2 = [sp.expand(sp.Matrix([v57[i], v57[j]]).det()) for i, j in itertools.combinations(range(len(v57)), 2)]
detm13 = [sp.expand(sp.Matrix([v35[i], v35[j]]).det()) for i, j in itertools.combinations(range(len(v35)), 2)]
fA = [sp.expand(g * d) for g in G1 for d in detm2]; fB = [sp.expand(d * g) for d in detm13 for g in G3]
K = 1500; rnd = random.Random(7); pts = [[rnd.randrange(P) for _ in par] for _ in range(K)]
def ev(fs):
    f=sp.lambdify(par,fs,'math')
    return np.array([[int(x)%P for x in f(*pt)] for pt in pts],dtype=np.int64).T%P
A, B = basis_rows(ev(fA)), basis_rows(ev(fB))
AB = basis_rows(np.vstack([A, B]))
print("dims: span A =", A.shape[0], ", span B =", B.shape[0], ", span(A+B) =", AB.shape[0], flush=True)
M = QD.plucker_matrix(ch); Mf = sp.lambdify(par, M.tolist(), 'math')
Ms = np.array([[[int(x) % P for x in row] for row in Mf(*pt)] for pt in pts], dtype=np.int64)
rng = np.random.default_rng(3); vals = []
for j in range(150):
    R = rng.integers(0, P, (5, Ms.shape[1])); vals.append(det_mod(np.einsum('ab,kbc->kac', R, Ms) % P))
V1 = basis_rows(np.array(vals)); print("dim V1 =", V1.shape[0], f"[{time.time()-t0:.0f}s]", flush=True)
cur = A
for m in (2, 3):
    prods = []
    for _ in range(min(cur.shape[0] * V1.shape[0], 6 * (cur.shape[0] + 40) + 300)):
        a = rng.integers(0, P, cur.shape[0]); b = rng.integers(0, P, V1.shape[0])
        prods.append(((a @ cur) % P) * ((b @ V1) % P) % P)
    cur = basis_rows(np.array(prods, dtype=np.int64))
    print(f"m={m}: h0 span = {cur.shape[0]} (parity/Cherednik: m=2 -> 254, m=3 -> 1132)", f"[{time.time()-t0 :.0f}s]", flush=True)
