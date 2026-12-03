"""General n; tau in {'chi' (=(0,(n)), v0=x1..xn, odd class), 'triv' (v0=1, even class)}; same criterion as fdcrit.py."""
import time
from fractions import Fraction as Fr
from collections import Counter, defaultdict
from math import factorial
from dunkl import divdiff, divdiff_minus
def parts(s, k, mx=None):
    if mx is None: mx = s
    if k == 0:
        if s == 0: yield ()
        return
    for a in range(min(s, mx), -1, -1):
        for rest in parts(s - a, k - 1, a): yield (a,) + rest
def dom_level(s, n, tau): return [tuple(2 * c + (1 if tau == 'chi' else 0) for c in p) for p in parts(s, n)]
def stab(a):
    r = 1
    for v in Counter(a).values(): r *= factorial(v)
    return r
def buckets(a, tau):
    A = defaultdict(int); K = defaultdict(int); n = len(a); par = 1 if tau == 'chi' else 0
    for i in range(n):
        if a[i] >= 2:
            e = list(a); e[i] -= 2; key = tuple(sorted(e, reverse=True))
            if tau == 'chi': A[key] += 2 * (a[i] - 1) * a[i]; K[key] += 4 * (a[i] - 1)
            else: A[key] += 2 * a[i] * (a[i] - 1); K[key] -= 4 * a[i]
    for i in range(n):
        if a[i] == 0: continue
        m = list(a); m[i] -= 1; m = tuple(m)
        for j in range(n):
            if j == i: continue
            for e, cf in divdiff(m, i, j): K[tuple(sorted(e, reverse=True))] -= 2 * a[i] * cf
            for e, cf in divdiff_minus(m, i, j): K[tuple(sorted(e, reverse=True))] -= 2 * a[i] * cf
    keys = set(A) | set(K)
    bad = [k for k in keys if any(x % 2 != par for x in k) and (A.get(k, 0) or K.get(k, 0))]
    assert not bad, (a, bad[:3])
    return {k: (A.get(k, 0), K.get(k, 0)) for k in keys if all(x % 2 == par for x in k) and (A.get(k, 0) or K.get(k, 0))}
_cache = {}
def level(s, n, tau):
    key = (s, n, tau)
    if key not in _cache: _cache[key] = {a: buckets(a, tau) for a in dom_level(s, n, tau)}
    return _cache[key]
def hval(n, tau, c): return Fr(n, 2) - c * n * (n - 2) if tau == 'chi' else Fr(n, 2) - c * n * n
def fd_test(n, tau, c):
    c = Fr(c); p, q = c.numerator, c.denominator
    mu = hval(n, tau, c) + (n if tau == 'chi' else 0)
    if mu.denominator != 1 or mu >= 0: return None, None
    N = int(1 - mu)
    v0 = tuple([1 if tau == 'chi' else 0] * n); rt = {v0: stab(v0)}; prev_nonzero = None
    for s in range(1, N + 1):
        new = defaultdict(int)
        for a, tg in level(s, n, tau).items():
            tot = sum(rt[nu] * (q * A + p * K) for nu, (A, K) in tg.items() if nu in rt)
            if tot: new[a] = tot
        if s == N - 1: prev_nonzero = len(new) > 0
        rt = dict(new)
    return N, (len(rt) == 0, prev_nonzero)
