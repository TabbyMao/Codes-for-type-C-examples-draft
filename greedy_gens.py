"""Greedy minimal generators of B' = (R_C[1/P_I])_0 at a vertex I: process ALL labels in lambda-order and add ratios not in span(m^2 + already chosen at that label). Diagnostics printed per label."""
import sys, os, time, pickle, random
HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
import numpy as np
from normal.local_ring2 import PJ, fn, lab, par, rank, P
t0 = time.time()
Iv = tuple(tuple(x) for x in eval(sys.argv[1])); lamAB = eval(sys.argv[2]); NPTS = int(sys.argv[3])
wI = lab(Iv); dg = lambda u: lamAB[0] * u[0] + lamAB[1] * u[1]
rnd = random.Random(1); pts = []
while len(pts) < NPTS:
    p = [rnd.randrange(-10**6, 10**6) for _ in par]
    if fn[Iv](*p) % P: pts.append(p)
inv = [pow(fn[Iv](*p) % P, P - 2, P) for p in pts]
ratio = {J: np.array([fn[J](*p) % P * iv % P for p, iv in zip(pts, inv)], dtype=np.int64) for J in PJ if J != Iv}
wt = lambda J: (lab(J)[0] - wI[0], lab(J)[1] - wI[1])
assert min(dg(wt(J)) for J in ratio) > 0
labels = sorted({wt(J) for J in ratio}, key=dg)
gens = [] # (J, weight, values)
def monos(u, gl): # exponent vectors over generator weights gl with total weight u, >= 0 each
    out = []
    def rec(i, rem, cur):
        if i == len(gl):
            if rem == (0, 0): out.append(tuple(cur))
            return
        k = 0; r = rem
        while dg(r) >= 0:
            rec(i + 1, r, cur + [k]); k += 1; r = (r[0] - gl[i][0], r[1] - gl[i][1])
            if dg(gl[i]) <= 0: break
    rec(0, u, []); return out
def ev(al, vals):
    out = np.ones(NPTS, dtype=np.int64)
    for a, v in zip(al, vals):
        for _ in range(a): out = out * v % P
    return out
for u in labels:
    gl = [g[1] for g in gens]; vals = [g[2] for g in gens]
    ms = [al for al in monos(u, gl) if sum(al) >= 2] if gens else []
    M2 = [ev(al, vals) for al in ms]; base = rank(M2) if M2 else 0
    cands = [J for J in ratio if wt(J) == u]; chosen = []
    for J in cands:
        if rank(M2 + [ratio[c] for c in chosen] + [ratio[J]]) > base + len(chosen): chosen.append(J)
    if chosen:
        print(f" weight {u} (lambda {dg(u)}): {len(ms)} products, rank(m^2)={base}, {len(cands)} ratios, NEW generators: {len(chosen)}", flush=True)
    for J in chosen: gens.append((J, u, ratio[J]))
print(f"{len(gens)} minimal generators: weights {[g[1] for g in gens]} [{time.time()-t0:.0f}s]")
pickle.dump([(J, u) for J, u, _ in gens], open(f'normal/greedy_gens_{wI[0]}_{wI[1]}.pkl', 'wb'))
