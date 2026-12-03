"""Memory-light version of lattice_fast.py: stores only L (int16) per Bruhat cell, recomputes g, g^{-1}
per twist in chunks, merges zero-pattern histograms; evaluates vertex components and Iwahori alcove types
from the same histograms."""
import itertools, sys, numpy as np
from math import prod
from lattice_fast import (nonsquare, complete_flags, inv_unit_lower, flag_count, count,
                          vertex_components, alcove_types, isotypic_traces)
class Engine2:
    def __init__(self, n, p, chunk=400000):
        self.n, self.p, self.chunk = n, p, chunk
        self.cells = [(Pm, L.astype(np.int16)) for Pm, L in complete_flags(n, p)]
        self.N = sum(L.shape[0] for _, L in self.cells); assert self.N == flag_count(n, p)
        self.pairs = [(i, k) for i in range(n) for k in range(i, n)]
    def patterns(self, c, b):
        p = self.p; c = np.array(c, dtype=np.int64); b = np.array(b, dtype=np.int64)
        hist = {}
        for Pm, L16 in self.cells:
            for s in range(0, L16.shape[0], self.chunk):
                L = L16[s:s + self.chunk].astype(np.int64)
                g = (Pm @ L) % p
                gi = (inv_unit_lower(L, p) @ Pm.T) % p
                M2 = np.einsum('aji,j,ajl->ail', g, b, g) % p
                M1 = np.einsum('aij,j,alj->ail', gi, c, gi) % p
                code = np.zeros(L.shape[0], dtype=np.int64)
                for t, (i, k) in enumerate(self.pairs):
                    code |= (M2[:, i, k] == 0).astype(np.int64) << t
                    code |= (M1[:, i, k] == 0).astype(np.int64) << (len(self.pairs) + t)
                u, cnt = np.unique(code, return_counts=True)
                for x, y in zip(u.tolist(), cnt.tolist()): hist[x] = hist.get(x, 0) + y
        u = np.array(sorted(hist), dtype=np.int64); cnt = np.array([hist[x] for x in u.tolist()], dtype=np.int64)

        return u, cnt
    def mask(self, Z2, Z1):
        m = 0
        for t, pr in enumerate(self.pairs):
            if pr in Z2: m |= 1 << t
            if pr in Z1: m |= 1 << (len(self.pairs) + t)
        return m
def run_all(n, p, c, b, L=8, B=None):
    E = Engine2(n, p); u0 = nonsquare(p); S = list(itertools.product([0, 1], repeat=n))
    hists = []
    for e in S:
        cc = [c[i] * pow(u0, e[i], p) % p for i in range(n)]
        bb = [b[i] * pow(pow(u0, e[i], p), p - 2, p) % p for i in range(n)]
        hists.append(E.patterns(cc, bb))
    vert = []
    for P, r, Z2, Z1, mult in vertex_components(n, L):
        den = prod(flag_count(m, p) for m in mult); cnts = []
        for (u, cnt) in hists:
            x = count(u, cnt, E.mask(Z2, Z1)); assert x % den == 0; cnts.append(x // den)
        if any(cnts): vert.append((r, P, cnts))
    iw = []
    for (Z2, Z1), mult in sorted(alcove_types(n, B if B else n + 1).items(), key=lambda z: (len(z[0][0]) + len
         (z[0][1]), sorted(z[0][0]), sorted(z[0][1]))):
        cnts = [count(u, cnt, E.mask(Z2, Z1)) for (u, cnt) in hists]
        if any(cnts): iw.append((mult, (tuple(sorted(Z2)), tuple(sorted(Z1))), cnts))
    return vert, iw, S
if __name__ == "__main__":
    import pickle
    n, p = int(sys.argv[1]), int(sys.argv[2])
    c = [int(x) for x in sys.argv[3].split(",")]; b = [int(x) for x in sys.argv[4].split(",")]
    tag = sys.argv[5]
    vert, iw, S = run_all(n, p, c, b)
    pickle.dump((n, p, c, b, vert, iw, S), open(f"data_{tag}.pkl", "wb"))
    print(f"n={n} p={p} Q1=diag{c} Q2=diag{b}: {len(vert)} vertex components, {len(iw)} nonempty alcove types,",

          "alcoves:", sum(m for m, _, _ in iw))
