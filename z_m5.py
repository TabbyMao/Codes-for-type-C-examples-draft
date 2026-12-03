import sys, time, pickle, numpy as np
sys.argv = [sys.argv[0], '380', '0']
exec(open('chi5_graded.py').read().split("S = prod_graded(G1b, D2b)")[0])
from collections import defaultdict
rng = np.random.default_rng(17)
assert P < 2**16
def prod_graded_c(A, B, cap):
    out = defaultdict(list)
    for wa, Ba in A.items():
        for wb, Bb in B.items():
            out[wa + wb].append((Ba[:, None, :] * Bb[None, :, :] % P).reshape(-1, K))
    res = {}
    for w, blocks in sorted(out.items()):
        M = np.vstack(blocks)
        if M.shape[0] > cap: # exact compression: entries < P, row-sums of products < 2^53
            M = M.astype(np.float64)
            res_rows = []
            for s in range(0, M.shape[0], 4000): # keep partial sums < 2^53
                R = rng.integers(0, P, (cap, min(4000, M.shape[0] - s))).astype(np.float64)
                res_rows.append(np.mod(R @ M[s:s + 4000], P))
            M = np.mod(np.sum(res_rows, axis=0), P).astype(np.int64)
        bas = basis_rows(M)
        if bas.shape[0] >= K - 5: print(" WARNING: piece", w, "saturates K", flush=True)
        if bas.shape[0]: res[w] = bas
    return res
Phi = prod_graded_c(G1b, D2b, K); C = dict(V1b)
for m in range(2, 6):
    Phi = prod_graded_c(Phi, V1b, K); C = prod_graded_c(C, V1b, K)
    hC = sum(b.shape[0] for b in C.values()); hF = sum(b.shape[0] for b in Phi.values())
    print(f"m={m}: h_C = {hC}, h_chi5 = {hF}, difference = {hC-hF} max piece C {max(b.shape[0] for b in C.values())} [{time.time()-t0:.0f}s]", flush=True)
    pickle.dump(({w: b.shape[0] for w, b in C.items()}, {w: b.shape[0] for w, b in Phi.items()}), open(f'z_graded_m{m}.pkl', 'wb'))
