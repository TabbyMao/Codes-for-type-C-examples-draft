import sys, time, numpy as np, itertools, sympy as sp
from collections import defaultdict
sys.argv = [sys.argv[0], '300', '3']
src = open('saturation.py').read().split("def sat_test")[0]
exec(src)
mons = [(a, d - a) for d in (3, 5, 7) for a in range(d, -1, -1)]
I3 = {m: [sp.expand(x) for x in [QD.image(ch['U'], ch['W'], ch['V'], ch['xb'], ch['yb'], *m)[i] for i in (1, 2, 3)]] for m in mons}
carriers = defaultdict(list)
for J in itertools.combinations(mons, 3):
    if sp.expand(sp.Matrix([I3[m] for m in J]).det()) != 0:
        carriers[(sum(m[0] for m in J), sum(m[1] for m in J))].append(J)
for w in [(6, 3), (10, 1), (3, 6), (1, 10), (2, 9), (12, 1)]:
    print(f"label {w}: {len(carriers.get(w, []))} nonzero Pluecker coordinate(s): {carriers.get(w)}", flush= True)
cache = {}
def rr(key, M):
    if key not in cache: cache[key] = rref(M)
    return cache[key]
def sat_test(m, Rnext, Rm, name):
    xs = [w[0] for w in L1]; ys = [w[1] for w in L1]; extra = 0; checked = 0; tot_c = 0; maxload = 0
    for A in range(int(m * min(xs)), int(m * max(xs)) + 1):
        for B in range(int(m * min(ys)), int(m * max(ys)) + 1):
            if not inside(np.array([A, B]), m): continue
            ms = monos_of_weight(A - 15 * m, B)
            if not ms: continue
            Mon = ev_monos(ms); c = len(ms); tot_c += c; blocks = []
            for wv, Bv in V1b.items():
                tgt = (A + wv[0], B + wv[1]); Rt = Rnext.get(tgt)
                if Rt is not None:
                    Rr, piv = rr((name, m, tgt), Rt); maxload = max(maxload, len(Rr) + c)
                for v in Bv:
                    X = Mon * v % P
                    if Rt is not None: X = (X - X[:, piv] @ Rr % P) % P
                    blocks.append(X)
            Res = np.hstack(blocks); rk = len(rref(Res.T.copy())[0])
            dimS = c - rk; dimR = len(Rm.get((A, B), [])); checked += 1
            if dimS != dimR:
                extra += dimS - dimR; print(f" {name} m={m}: weight {(A, B)}: dim S={dimS} vs span={dimR}", flush=True)
    print(f"{name}, degree m={m}: {checked} weights, {tot_c} candidate monomials, max (target rank + candidates) = {maxload} (K={K}), " f"total extra = {extra} [{time.time()-t0:.0f}s]", flush=True)
sat_test(3, R[4], R[3], "R_C"); sat_test(3, F[4], F[3], "Phi*R_C")
