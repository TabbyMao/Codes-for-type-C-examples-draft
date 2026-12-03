# Reconstructed from the variants described in prose on report page 113.
import sys, time, numpy as np
from collections import defaultdict
from scipy.optimize import linprog
sys.argv = [sys.argv[0], '400', '1']
exec(open('saturation_seed.py').read().split("for m in range(1, mmax + 1):")[0])
rng = np.random.default_rng(2024)
inv = lambda v: np.array([pow(int(x), P - 2, P) for x in v], dtype=np.int64)
def compress(M, cap):
    if M.shape[0] <= cap: return M
    acc = np.zeros((cap, M.shape[1]))
    for s in range(0, M.shape[0], 2000):
        Rm = rng.integers(0, P, (cap, min(2000, M.shape[0] - s))).astype(np.float64)
        acc = np.mod(acc + np.mod(Rm @ M[s:s + 2000].astype(np.float64), P), P)
    return acc.astype(np.int64)
def tangent_dim(wI, tlimit):
    t1 = time.time(); pI = V1b[wI][0]; ipI = inv(pI)
    gens = {(w[0] - wI[0], w[1] - wI[1]): Bw * ipI % P for w, Bw in V1b.items() if w != wI}
    U = np.array(list(gens), dtype=float)
    # LP: maximize t s.t. <lam,u> >= t for all u, <lam,u> <= 1 for all u
    res = linprog(c=[0, 0, -1], A_ub=np.hstack([-U, np.ones((len(U), 1))]).tolist() + np.hstack([U, np.zeros((len(U), 1))]).tolist(), b_ub=[0] * len(U) + [1] * len(U), bounds=[(None, None), (None, None), (0, None)])
    lam = res.x[:2]; deg = {u: float(np.dot(lam, u)) for u in gens}; lmin = min(deg.values()); lmax = max(deg.values())
    assert lmin > 1e-9
    reach = set(gens); frontier = list(gens)
    while frontier:
        new = []
        for u in frontier:
            for g in gens:
                s = (u[0] + g[0], u[1] + g[1])
                if s not in reach and np.dot(lam, s) <= lmax - lmin + 1e-9 or (s in gens and s not in reach):
                    reach.add(s); new.append(s)
        frontier = new
    reach |= set(gens)
    order = sorted(reach, key=lambda u: np.dot(lam, u))
    Prod, tdim, detail = {}, 0, []
    for u in order:
        if time.time() - t1 > tlimit: return None, f"timeout at lambda-degree {np.dot(lam,u):.3f}/{lmax:.3f}"
        blocks = []
        for v1 in list(Prod):
            v2 = (u[0] - v1[0], u[1] - v1[1])
            if v2 in Prod and np.dot(lam, v1) <= np.dot(lam, v2) + 1e-9:
                A, B = Prod[v1], Prod[v2]
                if len(A) * len(B) <= 80: blk = (A[:, None, :] * B[None, :, :] % P).reshape(-1, K)
                else:
                    ca = rng.integers(0, P, (80, len(A))); cb = rng.integers(0, P, (80, len(B)))
                    blk = ((ca @ A) % P) * ((cb @ B) % P) % P
                blocks.append(blk)
        M2 = rref(compress(np.vstack(blocks), 300))[0] if blocks else np.zeros((0, K), dtype=np.int64)
        if u in gens:
            full = rref(np.vstack([M2, gens[u]]))[0]; newg = len(full) - len(M2)
            if newg: tdim += newg; detail.append((u, newg))
            Prod[u] = full
        elif len(M2): Prod[u] = M2
    return tdim, detail
for wI in [(10, 1), (6, 3)]:
    t = time.time(); td, det = tangent_dim(wI, 120)
    print(f"vertex {wI}: dim T_p X = {td} {'' if td is None else ('(smooth)' if td == 5 else '(SINGULAR)')} generators at {det} [{time.time()-t:.0f}s]", flush=True)
