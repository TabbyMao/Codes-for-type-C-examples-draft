"""
Endoscopic prediction for the W_J-'invariants' (J = maximal parahoric) of the trigonometric
DAHA modules in the kappa-block. Lusztig-type reduction: an irreducible f.d. module M whose
lattice X_* acts with generalized eigenvalues on the orbit W.kappa is, as a module over the group
W_aff = X_* x| W (a subgroup of the trigonometric DAHA), Ind_{W_kappa x| X_*}^{W_aff}(M_kappa).
For M_kappa one-dimensional: chi (x) kappa.
Affine Weyl group of C_n acting on R^n, fundamental alcove 1/2 > x_1 > ... > x_n > 0:
 s_0 : x_1 -> 1 - x_1 = (eps_1, e_1); s_i = (s_{i,i+1}, 0); s_n = (eps_n, 0).
Vertex v_r = (1/2^r, 0^{n-r}), W_J = <s_j : j != r>.
A signed permutation w is stored as (perm, signs): (w x)_{perm[i]} = signs[i] * x_i.
"""
import itertools, numpy as np
def compose(w1, w2, n): # w1 o w2
    p1, s1 = w1; p2, s2 = w2
    perm = tuple(p1[p2[i]] for i in range(n))
    signs = tuple(s1[p2[i]] * s2[i] for i in range(n))
    return (perm, signs)
def act(w, v, n):
    p, s = w; out = [0] * n
    for i in range(n): out[p[i]] = s[i] * v[i]
    return tuple(out)
def inverse(w, n):
    p, s = w; pinv = [0] * n; sinv = [0] * n
    for i in range(n): pinv[p[i]] = i; sinv[p[i]] = s[i]
    return (tuple(pinv), tuple(sinv))
def all_W(n):
    for perm in itertools.permutations(range(n)):
        for signs in itertools.product([1, -1], repeat=n):
            yield (perm, signs)
def kappa_act(w, kap, n): # (w.kap)_j = kap_{w^{-1} j}: kap is a function on X_* = Z^n
    p, s = w; out = [0] * n
    for i in range(n): out[p[i]] = kap[i]
    return tuple(out)
def induced(n, kap, chi):
    W = list(all_W(n)); idW = (tuple(range(n)), (1,) * n)
    Wk = [w for w in W if kappa_act(w, kap, n) == kap]
    orbit = sorted(set(kappa_act(w, kap, n) for w in W))
    reps = {}
    for w in W:
        k2 = kappa_act(w, kap, n)
        if k2 not in reps: reps[k2] = w
    reps = [reps[k] for k in orbit]
    N = len(reps)
    def mat(w, lam):
        M = np.zeros((N, N))
        for a, g in enumerate(reps):
            wg = compose(w, g, n)
            k2 = kappa_act(wg, kap, n); b = orbit.index(k2); g2 = reps[b]
            h = compose(inverse(g2, n), wg, n)
            assert kappa_act(h, kap, n) == kap
            mu = act(inverse(g2, n), lam, n)
            val = chi(h) * np.prod([kap[i] ** (mu[i] % 2) for i in range(n)])
            M[b, a] = val
        return M
    gens = {}
    eps = lambda i: (tuple(range(n)), tuple(-1 if j == i else 1 for j in range(n)))
    def sw(i):
        p = list(range(n)); p[i], p[i + 1] = p[i + 1], p[i]; return (tuple(p), (1,) * n)
    e1 = tuple(1 if j == 0 else 0 for j in range(n))
    gens[0] = mat(eps(0), e1)
    for i in range(1, n): gens[i] = mat(sw(i - 1), (0,) * n)
    gens[n] = mat(eps(n - 1), (0,) * n)
    return gens, N
def invariants(gens, J, N):
    if not J: return N
    A = np.vstack([gens[j] - np.eye(N) for j in J])
    return N - np.linalg.matrix_rank(A)
def check_relations(gens, n):
    I = np.eye(len(gens[0]))
    for i in gens: assert np.allclose(gens[i] @ gens[i], I)
    def m(i, j):
        if abs(i - j) > 1: return 2
        if {i, j} in ({0, 1}, {n - 1, n}): return 4
        return 3
    for i in gens:
        for j in gens:
            if i < j:
                P = np.linalg.matrix_power(gens[i] @ gens[j], m(i, j))
                assert np.allclose(P, I), (i, j)
if __name__ == "__main__":
    for n, kap in [(2, (-1, -1)), (3, (-1, -1, 1)), (4, (-1, -1, 1, 1)), (4, (-1, -1, -1, -1))]:
        print(f"n={n}, kappa={kap}")
        k = sum(1 for x in kap if x == -1)
        # characters of W_kappa = W(B_k) x W(B_{n-k}) (first k coordinates carry kappa=-1)
        def mk(sA, eA, sB, eB):
            def chi(h):
                p, s = h
                # sign of permutation restricted to each block, and product of sign changes per block
                val = 1
                blockA = [i for i in range(n) if kap[i] == -1]; blockB = [i for i in range(n) if kap[i] == 1]
                for block, sg, eg in ((blockA, sA, eA), (blockB, sB, eB)):
                    perm = [blockA.index(p[i]) if block is blockA else blockB.index(p[i]) for i in block]
                    inv = sum(1 for a in range(len(perm)) for b in range(a + 1, len(perm)) if perm[a] > perm[b])
                    val *= (sg ** inv) * np.prod([eg if s[i] == -1 else 1 for i in block])
                return val
            return chi
        labels = {"triv": (1, 1, 1, 1), "(0,(k))xtriv": (1, -1, 1, 1),
                  "((1^k),0)xtriv": (-1, 1, 1, 1), "(0,(1^k))xtriv": (-1, -1, 1, 1)}
        for name, (sA, eA, sB, eB) in labels.items():
            gens, N = induced(n, kap, mk(sA, eA, sB, eB))
            check_relations(gens, n)
            inv = {r: invariants(gens, [j for j in range(n + 1) if j != r], N) for r in range(n + 1)}
            print(f" chi={name:16s} dim={N} W_J-invariants for vertex type r=0..{n}: {inv}")
