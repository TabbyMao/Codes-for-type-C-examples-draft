# Theorem 6.6: exact validation of T_triv; sweeps for chi_3, chi_4, triv (n=3,4,5). Long (several minutes in total).
import sys, os, itertools, time; HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
from fractions import Fraction as Fr
from collections import defaultdict
from dunkl import divdiff, divdiff_minus
from fdcrit_gen import dom_level, stab, buckets, fd_test
def D(i, poly, c, n):
    out = defaultdict(Fr)
    for b, cf in poly.items():
        if b[i] > 0:
            e = list(b); e[i] -= 1; out[tuple(e)] += cf * (b[i] - (2 * c if b[i] % 2 else 0))
        for j in range(n):
            if j == i: continue
            for e, d in divdiff(b, i, j): out[e] -= cf * c * d
            for e, d in divdiff_minus(b, i, j): out[e] -= cf * c * d
    return {e: v for e, v in out.items() if v}
ok = True
for n in (3, 4):
    for c in (Fr(5, 2), Fr(2, 9)):
        for s in range(1, 4):
            for amu in dom_level(s, n, 'triv'):
                u = {a: Fr(1) for a in set(itertools.permutations(amu))}
                lap = defaultdict(Fr)
                for i in range(n):
                    for e, v in D(i, D(i, u, c, n), c, n).items(): lap[e] += v
                tg = buckets(amu, 'triv')
                for anu in dom_level(s - 1, n, 'triv'):
                    A, K = tg.get(anu, (0, 0)); ok &= (Fr(stab(anu), stab(amu)) * (A + c * K) / 2 == lap.get(anu, 0))
print("triv-type Laplacian exact:", ok, flush=True)
for n, tau, Ms in [(3, 'chi', range(2, 21)), (4, 'chi', range(1, 11)), (3, 'triv', range(1, 16)), (4, 'triv', range(1, 5)), (5, 'triv', range(1, 3))]:
    for M in Ms:
        N, r = fd_test(n, tau, Fr(2 * M + 1, 2))
        print(f"n={n} {tau} M={M}: N={N}: {'f.d.' if r[0] else 'INFINITE'} (r_(N-1)!=0: {r[1]})", flush=True)
