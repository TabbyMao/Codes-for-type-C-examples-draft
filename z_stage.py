import sys, time, pickle, numpy as np
stage = sys.argv[1]; Kx = 680
sys.argv = [sys.argv[0], str(Kx), '0']
if stage == 'A':
    exec(open('chi5_graded.py').read().split("S = prod_graded(G1b, D2b)")[0])
else:
    from quot_sections import basis_rows, P
    K = Kx; t0 = time.time()
from collections import defaultdict
rng = np.random.default_rng(int(time.time()) % 100000)
def prod_graded_c(A, B, cap):
    out = defaultdict(list)
    for wa, Ba in A.items():
        for wb, Bb in B.items():
            out[wa + wb].append((Ba[:, None, :] * Bb[None, :, :] % P).reshape(-1, K))
    res = {}
    for w, blocks in sorted(out.items()):
        M = np.vstack(blocks)
        if M.shape[0] > cap:
            acc = np.zeros((cap, K))
            for s in range(0, M.shape[0], 4000):
                R = rng.integers(0, P, (cap, min(4000, M.shape[0] - s))).astype(np.float64)
                acc = np.mod(acc + np.mod(R @ M[s:s + 4000].astype(np.float64), P), P)
            M = acc.astype(np.int64)
        bas = basis_rows(M)
        if bas.shape[0] >= K - 5: print(" WARNING: piece", w, "saturates K", flush=True)
        if bas.shape[0]: res[w] = bas
    return res
if stage == 'A':
    Phi = prod_graded_c(G1b, D2b, K); C = dict(V1b)
    for m in range(2, 6):
        Phi = prod_graded_c(Phi, V1b, K); C = prod_graded_c(C, V1b, K)
        print(f"m={m}: h_C = {sum(b.shape[0] for b in C.values())}, h_chi5 = {sum(b.shape[0] for b in Phi.values())} [{time.time()-t0:.0f}s]", flush=True)
    pickle.dump({'V1': V1b, 'C5': C, 'Phi5': Phi}, open('z_bases_K680.pkl', 'wb'))
else:
    D = pickle.load(open('z_bases_K680.pkl', 'rb'))
    S = prod_graded_c(D['C5' if stage == 'C' else 'Phi5'], D['V1'], K)
    print(f"m=6 ring {stage}: h = {sum(b.shape[0] for b in S.values())}, max piece {max(b.shape[0] for b in S.values())} [{time.time()-t0:.0f}s]", flush=True)
    pickle.dump({w: b.shape[0] for w, b in S.items()}, open(f'z_m6_{stage}.pkl', 'wb'))
