"""S-bar transform test: E_m = {f in C[a]_{m Pi} : f * (I_Sbar)_1 subset R_{C,m+1}} (a lower bound for h^0(X~, nu^* L^m)),
compared with R_{C,m} = H^0(X, L^m)."""
import sys, os, time, pickle, numpy as np
HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
sys.argv = [sys.argv[0], '320', '3']
exec(open('saturation.py').read().split("def sat_test")[0]) # R, F, V1b, pts (K=320, mod 32003), rref, inside, monos_of_weight, ev_monos
from normal.local_ring2 import PJ as PJx
from fractions import Fraction as Fr
coef = pickle.load(open('normal/restriction_to_S.pkl', 'rb'))
labJ = lambda J: (sum(m[0] for m in J), sum(m[1] for m in J))
fJ = {J: sp.lambdify(par, f, 'math') for J, f in PJx.items()}
evJ = lambda J: np.array([int(fJ[J](*map(int, p))) % P for p in pts], dtype=np.int64)
md = lambda q: q.numerator % P * pow(q.denominator % P, P - 2, P) % P
bylab = defaultdict(list)
for J in PJx: bylab[labJ(J)].append(J)
G = {}
for w, Js in bylab.items():
    cs = [Fr(coef.get(J, 0) or 0) for J in Js]
    if all(c == 0 for c in cs): rows = [evJ(J) for J in Js]
    else:
        k0 = next(i for i, c in enumerate(cs) if c != 0); v0 = evJ(Js[k0]); rows = []
        for i, J in enumerate(Js):
            if i != k0: rows.append((evJ(J) - md(cs[i] / cs[k0]) * v0) % P)
    if rows:
        Bw = rref(np.array(rows))[0]
        if len(Bw): G[w] = Bw
print(f"(I_Sbar)_1: dim {sum(len(b) for b in G.values())} (V_1 has {sum(len(b) for b in V1b.values())}; codim = number of labels on S)", flush=True)
cache = {}
TGT, SRC = F, F
def transform_test(m):
    xs = [w[0] for w in L1]; ys = [w[1] for w in L1]; dimE = 0; dimR = 0; extra_by_w = {}
    for A in range(int(m * min(xs)), int(m * max(xs)) + 1):
        for B in range(int(m * min(ys)), int(m * max(ys)) + 1):
            if not inside(np.array([A, B]), m): continue
            ms = monos_of_weight(A - 15 * m, B)
            if not ms: continue
            Mon = ev_monos(ms); c = len(ms); blocks = []
            for wg, Bg in G.items():
                tgt = (A + wg[0], B + wg[1]); Rt = TGT[m + 1].get(tgt)
                if Rt is not None:
                    if (m, tgt) not in cache: cache[(m, tgt)] = rref(Rt)
                    Rr, piv = cache[(m, tgt)]
                for g in Bg:
                    X = Mon * g % P
                    if Rt is not None: X = (X - X[:, piv] @ Rr % P) % P
                    blocks.append(X)
            dS = c - len(rref(np.hstack(blocks).T.copy())[0]); dR = len(SRC[m].get((A, B), []))
            dimE += dS; dimR += dR
            if dS != dR: extra_by_w[(A, B)] = dS - dR
    return dimE, dimR, extra_by_w
for m in (1, 2, 3):
    dE, dR, ex = transform_test(m)
    print(f"[Phi-module] m={m}: dim E'_m = {dE}, dim (Phi R_C)_m = {dR}, excess = {dE - dR} weights with excess: {len(ex)} [{time.time()-t0:.0f}s]", flush=True)
