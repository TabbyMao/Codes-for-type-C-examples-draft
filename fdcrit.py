"""
dim L_c(chi_5) < inf <=> r_N := (g -> [v0] Delta^N g) vanishes on eM_N, N = 1 - (h_c(chi_5)+5).
Delta = sum D_i^2 on chi_5-relative invariants, via the S_5-equivariant operator
  T(x^a) = sum_i (a_i-1)(a_i+2d) x^{a-2e_i} - kappa sum_{i!=j} a_i [dd_ij + dd^-_ij](x^{a-e_i}).
Orbit-sum basis m~_mu (all exponents odd, dominant a_mu). Coefficient of m~_nu in Delta m~_mu equals
  (|Stab a_nu| / |Stab a_mu|) * sum_{b' in O_nu} [x^{b'}] T(x^{a_mu}),
so with rt_s[mu] := r_s[mu] * |Stab a_mu| the propagation rt_s = rt_{s-1} X_s is integral, X_s = bucket sums.
kappa = d = c = p/q; X = A + c K (A, K integer, c-independent); q X = q A + p K.
"""
import sys, time, pickle
from fractions import Fraction as Fr
from collections import Counter, defaultdict
from math import factorial
from dunkl import divdiff, divdiff_minus
def parts(s, k=5, mx=None):
    if mx is None: mx = s
    if k == 0:
        if s == 0: yield ()
        return
    for a in range(min(s, mx), -1, -1):
        for rest in parts(s - a, k - 1, a): yield (a,) + rest
def dom_level(s): return [tuple(2 * c + 1 for c in p) for p in parts(s)]
def stab(a):
    r = 1
    for v in Counter(a).values(): r *= factorial(v)
    return r
def buckets(a):
    """A- and K-bucket sums of 2T(x^a), keyed by sorted target exponent tuple; X = A + c*K."""
    A = defaultdict(int); Kb = defaultdict(int); n = len(a)
    for i in range(n):
        if a[i] >= 3:
            e = list(a); e[i] -= 2; key = tuple(sorted(e, reverse=True))
            A[key] += 2 * (a[i] - 1) * a[i]; Kb[key] += 4 * (a[i] - 1)
    for i in range(n):
        m = list(a); m[i] -= 1; m = tuple(m)
        for j in range(n):
            if j == i: continue
            for e, cf in divdiff(m, i, j): Kb[tuple(sorted(e, reverse=True))] -= 2 * a[i] * cf
            for e, cf in divdiff_minus(m, i, j): Kb[tuple(sorted(e, reverse=True))] -= 2 * a[i] * cf
    return A, Kb
def build_levels(s_from, s_to, fname):
    out = {}
    t0 = time.time()
    for s in range(s_from, s_to + 1):
        lev = {}
        for a in dom_level(s):
            A, Kb = buckets(a)
            # targets outside the all-odd class must cancel
            bad = [k for k in set(A) | set(Kb) if any(x % 2 == 0 for x in k) and (A.get(k, 0) or Kb.get(k, 0))]
            assert not bad, (a, bad[:3])
            lev[a] = {k: (A.get(k, 0), Kb.get(k,
                0)) for k in set(A) | set(Kb) if all(x % 2 for x in k) and (A.get(k, 0) or Kb.get(k, 0))}
        out[s] = lev
        if s % 10 == 0: print(f" built level {s} ({len(lev)} orbits) [{time.time()-t0:.0f}s]", flush=True)
    pickle.dump(out, open(fname, 'wb'))
    return out
def criterion(levels, c, N):
    """returns list of (s, number of nonzero entries of rt_s, max digits) and the final vector rt_N"""
    c = Fr(c); p, q = c.numerator, c.denominator
    v0 = (1, 1, 1, 1, 1); rt = {v0: stab(v0)}; hist = []
    for s in range(1, N + 1):
        new = defaultdict(int)
        for a, tg in levels[s].items():
            tot = 0
            for nu, (A, Kb) in tg.items():
                if nu in rt: tot += rt[nu] * (q * A + p * Kb)
            if tot: new[a] = tot
        rt = dict(new)
        hist.append((s, len(rt), max((len(str(abs(v))) for v in rt.values()), default=0)))
    return hist, rt
if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == 'build':
        build_levels(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
