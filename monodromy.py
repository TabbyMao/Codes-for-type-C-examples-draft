"""
Monodromy of the S_gamma-nontrivial local systems in H^0 of 0-dimensional Hessenberg varieties.
Cartan subspace: q1 = sum a_i u_i^2 (form on U^vee), q2 = sum a_i u_i^{*2} (form on U).
g in GL(U) acts on points of P(U) by v -> g v and on points of P(U^vee) by xi -> g^{-T} xi.
N_{G0}(a): diag(t), t_i^4 = 1 (a_i -> t_i^2 a_i), and permutation matrices.
A loop in c^rs = a^rs/W(B_n) based at [a] is represented by (path gamma: a -> b, n with n.b = a);
monodromy = (apply n) o (parallel transport along gamma).
Point sets:
 n=2, X_{q2} = {[v] : a1 v1^2 + a2 v2^2 = 0} (in P(U))
 n=2, X_{q1} = {[v] : q1|_{v^perp} = 0} = {a2 v1^2 + a1 v2^2 = 0} (in P(U), action v -> g v)
 n=3, type I = {[v] in P(U) : sum a_i v_i^2 = sum v_i^2/a_i = 0} (action v -> g v)
 n=3, type II = {[xi] in P(U^v) : sum xi_i^2/a_i = sum a_i xi_i^2 = 0} (action xi -> g^{-T} xi)
"""
import numpy as np, itertools
def normalize(v):
    v = np.asarray(v, dtype=complex)
    k = np.argmax(np.abs(v)); v = v / v[k]
    return v
def fs(v, w):
    v = np.asarray(v, dtype=complex); w = np.asarray(w, dtype=complex)
    c = abs(np.vdot(v, w))**2 / (np.vdot(v, v).real * np.vdot(w, w).real)
    return np.sqrt(max(0.0, 1 - c))
def same_point(v, w, tol=1e-6):
    return fs(v, w) < tol
def points(kind, a):
    a = np.asarray(a, dtype=complex)
    if kind == "q2": # n=2
        r = np.sqrt(-a[0] / a[1]); return [np.array([1, r]), np.array([1, -r])]
    if kind == "q1":
        r = np.sqrt(-a[1] / a[0]); return [np.array([1, r]), np.array([1, -r])]
    if kind in ("I", "II"): # n=3: v_i^2 = c_i, c = a x (1/a)
        c = np.cross(a, 1 / a)
        s = np.sqrt(c)
        return [np.array([e1 * s[0], e2 * s[1], s[2]]) for e1 in (1, -1) for e2 in (1, -1)]
def act(kind, g, v):
    return g @ v if kind in ("q2", "q1", "I") else np.linalg.inv(g).T @ v
def transport(kind, path, nsteps=4000):
    """continue the point set along a path (list of a's); return start set and end set (matched)"""
    P0 = points(kind, path(0.0)); cur = [p.copy() for p in P0]
    for k in range(1, nsteps + 1):
        new = points(kind, path(k / nsteps))
        nxt = []
        for p in cur:
            d = [fs(p, q) for q in new]
            j = int(np.argmin(d)); assert sorted(d)[1] > 5 * d[j], "ambiguous matching"
            nxt.append(new[j])
        cur = nxt
    return P0, cur
def monodromy_perm(kind, path, g):
    P0, P1 = transport(kind, path)
    perm = []
    for p in P1:
        q = act(kind, g, p)
        j = [i for i, p0 in enumerate(P0) if same_point(q, p0)]
        assert len(j) == 1, "lift does not return to fibre"
        perm.append(j[0])
    M = np.zeros((len(P0), len(P0)))
    for i, j in enumerate(perm): M[j, i] = 1
    return M
def S_action(kind, a, eps):
    P0 = points(kind, a); g = np.diag(eps).astype(complex)
    M = np.zeros((len(P0), len(P0)))
    for i, p in enumerate(P0):
        j = [k for k, p0 in enumerate(P0) if same_point(act(kind, g, p), p0)][0]; M[j, i] = 1
    return M
def gens(n, kind, a):
    a = np.array(a, dtype=complex); G = {}
    # tau: a_1 -> e^{i pi s} a_1, lift diag(i,1,..)
    G["tau"] = monodromy_perm(kind, lambda s: a * np.array([np.exp(1j * np.pi * s)] + [1] * (n - 1)),
                              np.diag([1j] + [1] * (n - 1)))
    for k in range(n - 1): # sigma_k: swap a_k, a_{k+1} along a half circle
        def path(s, k=k):
            b = a.copy(); m = (a[k] + a[k + 1]) / 2; h = (a[k] - a[k + 1]) / 2
            b[k] = m + h * np.exp(1j * np.pi * s); b[k + 1] = m - h * np.exp(1j * np.pi * s); return b
        Pm = np.eye(n)[:, list(range(k)) + [k + 1, k] + list(range(k + 2, n))].astype(complex)
        G[f"sigma{k+1}"] = monodromy_perm(kind, path, Pm)
    for i in range(n):
        eps = [-1 if j == i else 1 for j in range(n)]
        G[f"eps{i+1}"] = S_action(kind, a, eps)
    return G
def nontriv_part(M):
    """restriction to the complement of constants (= the S-nontrivial part here)"""
    N = M.shape[0]; B = np.linalg.qr(np.hstack([np.ones((N, 1)), np.eye(N)[:, :N - 1]]))[0][:, 1:]
    return B.T @ M @ B
def words(G, maxlen=4):
    names = list(G.keys())
    for L in range(1, maxlen + 1):
        for w in itertools.product(names, repeat=L):
            M = np.eye(next(iter(G.values())).shape[0])
            for x in w: M = M @ G[x]
            yield w, M
if __name__ == "__main__":
    a2 = [1.0, 2.0]
    for kind in ("q2", "q1"):
        G = gens(2, kind, a2)
        print(f"n=2 {kind}: kappa-part of tau, sigma1:",
              {k: np.round(np.trace(nontriv_part(v)).real, 6) for k, v in G.items()})
    a3 = [1.0, 2.0, 3.5]
    GI, GII = gens(3, "I", a3), gens(3, "II", a3)
    diff = []
    for w, M in words(GI, 3):
        M2 = np.eye(4)
        for x in w: M2 = M2 @ GII[x]
        t1, t2 = np.trace(nontriv_part(M)).real, np.trace(nontriv_part(M2)).real
        if abs(t1 - t2) > 1e-6: diff.append((w, round(t1, 3), round(t2, 3)))
    print("n=3: number of words (length<=3) with different trace on the 3-dim parts:", len(diff))
    print(" first few:", diff[:6])
    for nm in ("tau", "sigma1", "sigma2"):
        print(f" {nm}: tr_I = {np.trace(nontriv_part(GI[nm])).real:+.3f}, tr_II = {np.trace(nontriv_part(GII[nm ])).real:+.3f}")
