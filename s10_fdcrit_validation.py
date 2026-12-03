# Section 6.3-6.4: exact validation of T and of the orbit-sum shortcut; criterion at M=1,2 and the control c =17/30
import sys, os, itertools, time; HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
from fractions import Fraction as Fr
from collections import defaultdict
from dunkl import divdiff, divdiff_minus
from fdcrit import dom_level, stab, buckets, build_levels, criterion
n = 5
def D(i, poly, c): # generic Dunkl operator on M(chi_5), exact
    out = defaultdict(Fr)
    for b, cf in poly.items():
        if b[i] > 0:
            e = list(b); e[i] -= 1; out[tuple(e)] += cf * (b[i] + (2 * c if b[i] % 2 else 0))
        for j in range(n):
            if j == i: continue
            for e, d in divdiff(b, i, j): out[e] -= cf * c * d
            for e, d in divdiff_minus(b, i, j): out[e] -= cf * c * d
    return {e: v for e, v in out.items() if v}
def T(a, c):
    out = defaultdict(Fr)
    for i in range(n):
        if a[i] >= 3:
            e = list(a); e[i] -= 2; out[tuple(e)] += (a[i] - 1) * (a[i] + 2 * c)
    for i in range(n):
        m = list(a); m[i] -= 1; m = tuple(m)
        for j in range(n):
            if j == i: continue
            for e, d in divdiff(m, i, j): out[e] -= c * a[i] * d
            for e, d in divdiff_minus(m, i, j): out[e] -= c * a[i] * d
    return out
ok = True
for c in (Fr(7, 2), Fr(3, 7)):
    for s in range(1, 4):
        for amu in dom_level(s):
            orb = set(itertools.permutations(amu)); u = {a: Fr(1) for a in orb}
            lap = defaultdict(Fr)
            for i in range(n):
                for e, v in D(i, D(i, u, c), c).items(): lap[e] += v
            lap = {e: v for e, v in lap.items() if v}
            viaT = defaultdict(Fr)
            for a in orb:
                for e, v in T(a, c).items(): viaT[e] += v
            ok &= (lap == {e: v for e, v in viaT.items() if v})
            A, Kb = buckets(amu)
            for anu in dom_level(s - 1):
                ok &= (Fr(stab(anu), stab(amu)) * (A.get(anu, 0) + c * Kb.get(anu, 0)) / 2 == lap.get(anu, 0))
print("T == sum_i D_i^2 on orbit sums, and orbit-sum shortcut exact:", ok)
lev = build_levels(1, 31, 'fd_levels_1_31.pkl')
for label, c, N in [("M=1", Fr(3, 2), 16), ("M=2", Fr(5, 2), 31), ("control c=17/30", Fr(17, 30), 2)]:
    hist, rt = criterion(lev, c, N)
    print(f"{label}: N={N}; nonzero entries of r_s at the last three levels: {[h[1] for h in hist[-3:]]} -> {' f.d.' if not rt else 'NOT f.d.'}")
