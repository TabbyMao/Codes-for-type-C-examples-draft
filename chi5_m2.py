import sympy as sp, itertools, random, numpy as np, time
import quot_degrees as QD
from quot_sections import basis_rows, det_mod, P
t0 = time.time()
ch = QD.chain_plus_generator(5); par = ch['params']
def imgs(d, rows):
    return [[sp.expand(x) for x in [QD.image(ch['U'], ch['W'], ch['V'], ch['xb'], ch['yb'], a, d-a)[i] for i in rows]] for a in range(d, -1, -1)]
G1 = [v[0] for v in imgs(3, [1])]
vecs = imgs(5, [2, 3]) + imgs(7, [2, 3])
detm2 = [sp.expand(sp.Matrix([vecs[i], vecs[j]]).det()) for i, j in itertools.combinations(range(len(vecs)), 2)]
funcs = [sp.expand(g * d) for g in G1 for d in detm2]
f = sp.lambdify(par, funcs, 'math')
K = 700; rnd = random.Random(5)
pts = [[rnd.randrange(P) for _ in par] for _ in range(K)]
Fv = basis_rows(np.array([[int(x) % P for x in f(*pt)] for pt in pts], dtype=np.int64).T % P)
print("dim of the m=1 section space:", Fv.shape[0], flush=True)
M = QD.plucker_matrix(ch); Mf = sp.lambdify(par, M.tolist(), 'math')
Ms = np.array([[[int(x) % P for x in row] for row in Mf(*pt)] for pt in pts], dtype=np.int64) # K x N x 5
N = Ms.shape[1]; nR = 700; rng = np.random.default_rng(1)
vals = np.zeros((nR, K), dtype=np.int64)
for j in range(nR):
    R = rng.integers(0, P, (5, N))
    RM = np.einsum('ab,kbc->kac', R, Ms) % P
    vals[j] = det_mod(RM)
V1 = basis_rows(vals); print("dim V1 (span of Pluecker sections on the chart):", V1.shape[0], f"[{time.time()- t0:.0f}s]", flush=True)
prods = []
for _ in range(900):
    a = rng.integers(0, P, Fv.shape[0]); b = rng.integers(0, P, V1.shape[0])
    prods.append(((a @ Fv) % P) * ((b @ V1) % P) % P)
S2 = basis_rows(np.array(prods, dtype=np.int64))
print("dim span(F(1) sections x Pluecker) =", S2.shape[0], " target dim eL_{5/2}(chi_5) = 254", f"[{time.time ()-t0:.0f}s]", flush=True)
