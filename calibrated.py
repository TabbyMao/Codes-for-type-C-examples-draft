"""
Weight-space (calibrated) reconstruction of trigonometric DAHA modules spanned by 0-dimensional
Hessenberg components.
* Alcoves A = w~(A_0), A_0 = {1/2 > x_1 > ... > x_n > 0}; affine simple roots (functions of x):
  alpha_0 = 1 - 2 x_1, alpha_i = x_i - x_{i+1}, alpha_n = 2 x_n.
* xi in a*_KM acts on H^*(Hess_A) by the scalar lambda_A(xi) + nilpotent, with
  lambda_A(alpha_i) = alpha_i( w~^{-1}(nu rho^vee) ), nu rho^vee = ((2n-1)/4, ..., 3/4, 1/4).
  (Localisation + equivariant Chern classes; lambda_A(delta) = 1 automatically.)
* OY (GC-3): s_i xi - {}^{s_i}xi s_i = -nu <xi, alpha_i^vee>. On a weight vector v_A:
  s_i v_A = (-nu/lambda_A(alpha_i)) v_A + b v_{A'}, A' = neighbour of A across its type-i wall.
  If A' is not among the weights of the module, the second term is absent.
Two alcoves give the same weight iff they are W_nu-conjugate (W_nu = S_n permuting the v_i).
Here we only use modules whose weight spaces are 1-dimensional (0-dim Hessenberg components).
Output is in OY's raw sign convention; the 'normalised' convention is raw tensor sign(W_aff).
"""
import itertools, numpy as np
from fractions import Fraction as Fr
def setup(n):
    N = 2 * (n + 1); sig = [(-1) ** (n - i) for i in range(1, n + 1)]
    b0 = [Fr(n - k, N) for k in range(n)] # barycentre of A_0
    nurho = [Fr(2 * (n - k) - 1, 4) for k in range(n)] # nu rho^vee, nu = 1/2
    return N, sig, b0, nurho
def v_of_x(x, n, sig): # project dictionary x_i = (sig_i v_i + (n-i))/2 + 1/4 (i 1-based)
    return tuple(sig[i] * (2 * x[i] - Fr(1, 2) - (n - i - 1)) for i in range(n))
def x_of_v(v, n, sig):
    return tuple((sig[i] * v[i] + (n - i - 1)) / 2 + Fr(1, 4) for i in range(n))
def apply_aff(w, lam, x): # w: signed perm as (perm, signs): (w x)_{perm[i]} = signs[i] x_i
    p, s = w; out = [None] * len(x)
    for i in range(len(x)): out[p[i]] = s[i] * x[i]
    return tuple(out[j] + lam[j] for j in range(len(x)))
def inv_aff(w, lam, y):
    p, s = w; z = [y[j] - lam[j] for j in range(len(y))]
    return tuple(s[i] * z[p[i]] for i in range(len(y)))
def decompose_bary(b, b0, n):
    """find (w, lam) with w(b0) + lam = b"""
    for perm in itertools.permutations(range(n)):
        for signs in itertools.product([1, -1], repeat=n):
            lam = []
            ok = True
            for i in range(n):
                val = b[perm[i]] - signs[i] * b0[i]
                if val.denominator != 1: ok = False; break
            if not ok: continue
            w = (perm, signs)
            out = [None] * n
            for i in range(n): out[perm[i]] = signs[i] * b0[i]
            lam = tuple(b[j] - out[j] for j in range(n))
            if all(l.denominator == 1 for l in lam): return w, lam
    raise ValueError("not a barycentre")
def alpha(i, x, n):
    if i == 0: return 1 - 2 * x[0]
    if i == n: return 2 * x[n - 1]
    return x[i - 1] - x[i]
def reflect_simple(i, x, n):
    x = list(x)
    if i == 0: x[0] = 1 - x[0]
    elif i == n: x[n - 1] = -x[n - 1]
    else: x[i - 1], x[i] = x[i], x[i - 1]
    return tuple(x)
def dominant_type(x, n, sig, N):
    v = v_of_x(x, n, sig); vs = tuple(sorted(v, reverse=True))
    Z2 = frozenset((i, k) for i in range(n) for k in range(i, n) if vs[i] + vs[k] > 1)
    Z1 = frozenset((i, k) for i in range(n) for k in range(i, n) if vs[i] + vs[k] < -1)
    return vs, (Z2, Z1)
def module(n, alcove_vs, nu=Fr(1, 2)):
    """alcove_vs: list of dominant v-barycentres (Fractions) spanning a module with 1-dim weight spaces.
    returns dict i -> matrix of s_i (raw convention), and the weights"""
    N, sig, b0, nurho = setup(n)
    idx = {vs: k for k, vs in enumerate(alcove_vs)}
    m = len(alcove_vs); S = {}
    for i in range(n + 1):
        M = np.zeros((m, m)); off = {}
        for k, vs in enumerate(alcove_vs):
            b = x_of_v(vs, n, sig)
            w, lam = decompose_bary(b, b0, n)
            c = alpha(i, inv_aff(w, lam, nurho), n) # lambda_A(alpha_i)
            assert c != 0
            a = -nu / c
            nb = apply_aff(w, lam, reflect_simple(i, b0, n)) # barycentre of neighbour
            vs2, _ = dominant_type(nb, n, sig, N)
            if vs2 in idx:
                off[(k, idx[vs2])] = a
            else:
                assert a * a == 1, (vs, i, c)
            M[k, k] = float(a)
        # fill 2x2 blocks: s v_k = a v_k + b v_l, s v_l = -a v_l + b' v_k, with b = 1, b' = 1 - a^2
        for (k, l), a in off.items():
            if k < l:
                M[l, k] = 1.0; M[k, l] = float(1 - a * a)
        S[i] = M
    return S
def check_coxeter(S, n):
    I = np.eye(S[0].shape[0])
    def mij(i, j):
        if abs(i - j) > 1: return 2
        return 4 if {i, j} in ({0, 1}, {n - 1, n}) else 3
    for i in S:
        assert np.allclose(S[i] @ S[i], I), ("s_i^2", i)
        for j in S:
            if i < j: assert np.allclose(np.linalg.matrix_power(S[i] @ S[j], mij(i, j)), I), ("braid", i, j)
def invariants(S, J, sign=+1):
    m = S[0].shape[0]
    if not J: return m
    A = np.vstack([S[j] - sign * np.eye(m) for j in J])
    return m - np.linalg.matrix_rank(A, tol=1e-9)
def zero_dim_alcoves(n, B):
    """dominant alcoves (v-barycentres) grouped by type, for all types (caller selects)"""
    N, sig, b0, nurho = setup(n)
    out = {}
    rng = [t for t in range(-N * B, N * B + 1) if (t - (n + 1)) % 2 == 0]
    for t in itertools.combinations(sorted(rng, reverse=True), n):
        m = [(sig[i] * t[i] + (n + 1) * (2 * (n - i - 1) + 1)) for i in range(n)]
        if any(x % 2 for x in m): continue
        m = [x // 2 for x in m]
        rho = [min(x % N, N - x % N) for x in m]
        if sorted(rho) != list(range(1, n + 1)): continue
        vs = tuple(Fr(ti, N) for ti in t)
        Z2 = frozenset((i, k) for i in range(n) for k in range(i, n) if t[i] + t[k] > N)
        Z1 = frozenset((i, k) for i in range(n) for k in range(i, n) if t[i] + t[k] < -N)
        out.setdefault((Z2, Z1), []).append(vs)
    return out
if __name__ == "__main__":
    for n, types in [(2, [((frozenset({(0, 0)}), frozenset()),), ((frozenset(), frozenset({(1, 1)})),)]),
                     (3, [((frozenset({(0, 0), (0, 1)}), frozenset({(2, 2)})),),
                          ((frozenset({(0, 0)}), frozenset({(1, 2), (2, 2)})),)])]:
        al = zero_dim_alcoves(n, n + 1)
        print(f"===== n={n} =====")
        for (T,) in types:
            vs = al[T]
            S = module(n, vs)
            check_coxeter(S, n)
            Js = {r: [j for j in range(n + 1) if j != r] for r in range(n + 1)}
            raw_triv = {r: invariants(S, Js[r], +1) for r in Js}
            raw_sign = {r: invariants(S, Js[r], -1) for r in Js} # = normalised invariants
            fin = [j for j in range(1, n + 1)]
            print(f" type Z2={sorted(T[0])} Z1={sorted(T[1])}: {len(vs)} alcoves; Coxeter relations OK")
            print(f" raw s_i diagonal entries per alcove:", {i: np.round(np.diag(S[i]), 3).tolist() for i in S })
            print(f" normalised W_J-invariants (vertex types r=0..{n}):", raw_sign)
