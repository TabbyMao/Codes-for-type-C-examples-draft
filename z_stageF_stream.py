# Reconstructed streaming variant of z_stageC.py: use the degree-five ideal basis.
import time, pickle, numpy as np
from quot_sections import basis_rows, P
t0 = time.time(); K = 680
rng = np.random.default_rng(12345)
D = pickle.load(open('z_bases_K680.pkl', 'rb')); A, B = D['Phi5'], D['V1']
targets = sorted({wa + wb for wa in A for wb in B})
res = {}; cap = K
for w in targets:
    acc = np.zeros((cap, K)); nrows = 0
    for wa, Ba in A.items():
        Bb = B.get(w - wa)
        if Bb is None: continue
        blk = (Ba[:, None, :] * Bb[None, :, :] % P).reshape(-1, K).astype(np.float64)
        for s in range(0, blk.shape[0], 4000):
            R = rng.integers(0, P, (cap, min(4000, blk.shape[0] - s))).astype(np.float64)
            acc = np.mod(acc + np.mod(R @ blk[s:s + 4000], P), P)
        nrows += blk.shape[0]
    r = basis_rows(acc.astype(np.int64)).shape[0]
    if r >= K - 5: print(" WARNING: piece", w, "saturates K", flush=True)
    res[w] = r
print(f"m=6 ring F: h = {sum(res.values())}, max piece {max(res.values())} [{time.time()-t0:.0f}s]", flush= True)
pickle.dump(res, open('z_m6_F.pkl', 'wb'))
