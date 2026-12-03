"""p'_221: near generators by greedy selection (lambda <= 11), plus ALL ratios at the far labels (2,13),(1,14) ,(0,15); emit a Singular elimination problem in (g's, a0,a1,b,c,u) with u = 1/a2 (all g's are polynomials there)."""
import sys, os, time, random, pickle
HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
import numpy as np, sympy as sp
from normal.local_ring2 import PJ, fn, lab, par, rank, P
t0 = time.time(); Iv = ((3, 0), (2, 1), (5, 0)); wI = lab(Iv); dg = lambda u: 2 * u[0] + 7 * u[1]; NPTS = 300
rnd = random.Random(1); pts = []
while len(pts) < NPTS:
    p = [rnd.randrange(-10**6, 10**6) for _ in par]
    if fn[Iv](*p) % P: pts.append(p)
inv = [pow(fn[Iv](*p) % P, P - 2, P) for p in pts]
ratio = {J: np.array([fn[J](*p) % P * iv % P for p, iv in zip(pts, inv)], dtype=np.int64) for J in PJ if J != Iv}
wt = lambda J: (lab(J)[0] - wI[0], lab(J)[1] - wI[1])
def monos(u, gl):
    out = []
    def rec(i, rem, cur):
        if i == len(gl):
            if rem == (0, 0): out.append(tuple(cur))
            return
        k = 0; r = rem
        while dg(r) >= 0:
            rec(i + 1, r, cur + [k]); k += 1; r = (r[0] - gl[i][0], r[1] - gl[i][1])
    rec(0, u, []); return out
def ev(al, vals):
    out = np.ones(NPTS, dtype=np.int64)
    for a, v in zip(al, vals):
        for _ in range(a): out = out * v % P
    return out
gens = []
for u in sorted({wt(J) for J in ratio if dg(wt(J)) <= 11}, key=dg):
    gl = [g[1] for g in gens]; vals = [g[2] for g in gens]
    M2 = [ev(al, vals) for al in monos(u, gl) if sum(al) >= 2] if gens else []; base = rank(M2) if M2 else 0; ch = []
    for J in [J for J in ratio if wt(J) == u]:
        if rank(M2 + [ratio[c] for c in ch] + [ratio[J]]) > base + len(ch): ch.append(J)
    for J in ch: gens.append((J, u, ratio[J]))
far = [J for J in ratio if lab(J) in [(2, 13), (1, 14), (0, 15)]]
print(f"near generators: {len(gens)} at weights {[g[1] for g in gens]}; far ratios added: {len(far)} at labels {[lab(J) for J in far]}")
allg = [(J, u) for J, u, _ in gens] + [(J, wt(J)) for J in far]
a0, a1, a2, be, ga = par; uu = sp.Symbol('u'); lines = []; wts = []
for i, (J, w) in enumerate(allg):
    Pp = sp.Poly(PJ[J], a2); assert Pp.degree() <= 1
    g = sp.expand(-(Pp.coeff_monomial(1) * uu + Pp.coeff_monomial(a2))) # P_J / P_I with P_I = -a2, u = 1/a2
    assert sp.expand(g.subs(uu, 1 / a2) * (-a2) - PJ[J]) == 0
    s = str(g).replace('**', '^').replace('al1', 'a0').replace('al2', 'a1').replace('beta', 'b').replace('gam' , 'c')
    lines.append(f"g{i+1} - ({s})"); wts.append(dg(w))
n = len(allg)
with open('normal/p221_elim.sing', 'w') as fh:
    fh.write("ring R = 0, (" + ",".join(f"g{i+1}" for i in range(n)) + ",a0,a1,b,c,u), (wp(" + ",".join(map( str, wts)) + "),wp(5,1,2,7,3));\n")
    fh.write("ideal E =\n" + ",\n".join(lines) + ";\n")
pickle.dump(allg, open('normal/p221_allgens.pkl', 'wb'))
print(f"{n} generators, lambda-degrees {wts}; written normal/p221_elim.sing [{time.time()-t0:.0f}s]")
