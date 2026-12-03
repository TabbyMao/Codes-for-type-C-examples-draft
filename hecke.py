"""
Simple modules of H = H_{q,Q}(B_n): (T_0 - Q)(T_0 + 1) = 0, (T_i - q)(T_i + 1) = 0, braid relations.
Basis T_w (w in W(B_n)), left/right regular representations from the length function.
Over F_l with l > dim H: J(H) = radical of the regular trace form (Dickson).
For z random in Z(H/J): left multiplication on H/J has eigenvalue c_i with multiplicity d_i^2.
Also returns, for each simple, the eigenvalue pattern of T_0 and of T_1 (is T_s = -1 on it? etc.)
"""
import itertools, sys, random, numpy as np
L = 10007
def rref_mod(M, p=L):
    M = np.array(M, dtype=np.int64) % p; rows, cols = M.shape; r = 0; piv = []
    for c in range(cols):
        if r == rows: break
        nz = np.nonzero(M[r:, c])[0]
        if not len(nz): continue
        i = r + nz[0]
        if i != r: M[[r, i]] = M[[i, r]]
        M[r] = (M[r] * pow(int(M[r, c]), p - 2, p)) % p
        col = M[:, c].copy(); col[r] = 0; nzr = np.nonzero(col)[0]
        if len(nzr): M[nzr] = (M[nzr] - np.outer(col[nzr], M[r])) % p
        piv.append(c); r += 1
    return M[:r], piv
def nullspace_mod(M, p=L):
    """basis (rows) of {x : M x = 0}"""
    R, piv = rref_mod(M, p); n = M.shape[1]; free = [c for c in range(n) if c not in piv]
    out = []
    for f in free:
        v = np.zeros(n, dtype=np.int64); v[f] = 1
        for r, c in enumerate(piv): v[c] = (-R[r, f]) % p
        out.append(v)
    return np.array(out, dtype=np.int64).reshape(len(out), n)
def weyl_B(n):
    """elements as tuples (signed images of 1..n); generators s0 = sign change of coordinate 1, s_i = (i,i+1)"""
    e = tuple(range(1, n + 1))
    def s(i, w): # left multiplication: apply generator to the values
        if i == 0: return tuple(-x if abs(x) == 1 else x for x in w)
        return tuple((x // abs(x)) * (i + 1 if abs(x) == i else i if abs(x) == i + 1 else abs(x)) for x in w)
    def sr(i, w): # right multiplication: act on positions
        w = list(w)
        if i == 0: w[0] = -w[0]
        else: w[i - 1], w[i] = w[i], w[i - 1]
        return tuple(w)
    length = {e: 0}; order = [e]; frontier = [e]
    while frontier:
        nf = []
        for w in frontier:
            for i in range(n):
                u = s(i, w)
                if u not in length: length[u] = length[w] + 1; order.append(u); nf.append(u)
        frontier = nf
    return order, length, s, sr
def regular_reps(n, q, Q, p=L):
    order, length, s, sr = weyl_B(n); idx = {w: k for k, w in enumerate(order)}; N = len(order)
    left, right = [], []
    for i in range(n):
        qs = (Q if i == 0 else q) % p
        A = np.zeros((N, N), dtype=np.int64); B = np.zeros((N, N), dtype=np.int64)
        for w, k in idx.items():
            u = s(i, w)
            if length[u] > length[w]: A[idx[u], k] = 1
            else: A[k, k] = (qs - 1) % p; A[idx[u], k] = qs
            u = sr(i, w)
            if length[u] > length[w]: B[idx[u], k] = 1
            else: B[k, k] = (qs - 1) % p; B[idx[u], k] = qs
        left.append(A % p); right.append(B % p)
    return order, length, idx, left, right, s
def check(left, n, q, Q, p=L):
    I = np.eye(left[0].shape[0], dtype=np.int64)
    for i, A in enumerate(left):
        qs = Q if i == 0 else q
        assert np.all(((A - qs * I) @ (A + I)) % p == 0)
    def braid(i, j, m):
        X = I.copy(); Y = I.copy()
        for k in range(m):
            X = (X @ (left[i] if k % 2 == 0 else left[j])) % p
            Y = (Y @ (left[j] if k % 2 == 0 else left[i])) % p
        return np.all(X == Y)
    for i in range(n):
        for j in range(i + 1, n):
            m = 4 if (i == 0 and j == 1) else (3 if j == i + 1 else 2)
            assert braid(i, j, m), (i, j)
def simples(n, q, Q, p=L, seed=1):
    order, length, idx, left, right, s = regular_reps(n, q, Q, p); N = len(order)
    check(left, n, q, Q, p)
    # all left-regular matrices R(w)
    R = [None] * N; R[idx[order[0]]] = np.eye(N, dtype=np.int64)
    for w in order[1:]:
        for i in range(n):
            u = s(i, w)
            if length[u] < length[w]:
                R[idx[w]] = (left[i] @ R[idx[u]]) % p; break
    # Gram matrix of the regular trace form tr(R(u) R(v)) mod p (exact via float64 chunks)
    Rarr = np.array(R, dtype=np.int32)
    Mt = Rarr.transpose(0, 2, 1).reshape(N, -1).astype(np.float64)
    G = np.zeros((N, N), dtype=np.int64)
    for a in range(0, N, 32):
        blk = Rarr[a:a + 32].reshape(-1, N * N).astype(np.float64) @ Mt.T
        G[a:a + 32] = np.mod(np.rint(blk).astype(np.int64), p)
    del Mt, Rarr
    Jb = nullspace_mod(G, p) # basis of J (coefficient vectors)
    dimJ = Jb.shape[0]
    # quotient map: complete J to a basis; projection = coordinates on complement
    Jr, Jpiv = rref_mod(Jb, p) if dimJ else (np.zeros((0, N), dtype=np.int64), [])
    comp = [c for c in range(N) if c not in Jpiv]
    def proj(v): # reduce v modulo J (using RREF of J), return coordinates on comp
        v = v.copy() % p
        for r, c in enumerate(Jpiv):
            if v[c]: v = (v - v[c] * Jr[r]) % p
        return v[comp]
    def proj_mat(X): # columns
        return np.array([proj(X[:, k]) for k in range(X.shape[1])]).T % p
    # center of H/J: x with [x, T_i] in J for all generators
    eqs = [proj_mat((right[i] - left[i]) % p) for i in range(n)]
    Zsp = nullspace_mod(np.vstack(eqs), p) # contains J
    # reduce modulo J
    Zred = np.array([proj(z) for z in Zsp]); Zr, _ = rref_mod(Zred, p); r = Zr.shape[0]
    # lift a random central element
    rnd = random.Random(seed)
    zc = np.zeros(N, dtype=np.int64)
    for z in Zsp: zc = (zc + rnd.randrange(p) * z) % p
    Lz = np.zeros((N, N), dtype=np.int64)
    for k in range(N):
        if zc[k]: Lz = (Lz + zc[k] * R[k]) % p
    LzB = proj_mat(Lz[:, comp]) # action on H/J in the complement basis
    # eigenvalues: brute force over F_p using the small matrix on Z(H/J)
    # action of z on the reduced center
    Zlift = [ (np.zeros(N, dtype=np.int64)) for _ in range(r)]
    for t in range(r):
        v = np.zeros(N, dtype=np.int64); v[comp] = Zr[t]; Zlift[t] = v
    Mz = np.array([proj((Lz @ v) % p) for v in Zlift]).T % p # columns in comp-coordinates
    # express columns in the Zr basis
    sol = []
    A = Zr.T % p
    for col in Mz.T:
        aug = np.hstack([A, col.reshape(-1, 1)]); Rr, piv = rref_mod(aug, p)
        x = np.zeros(r, dtype=np.int64)
        for row, c in enumerate(piv):
            if c < r: x[c] = Rr[row, -1]
        sol.append(x)
    Msmall = np.array(sol).T % p
    eig = []
    for c in range(p):
        D = (Msmall - c * np.eye(r, dtype=np.int64)) % p
        if rref_mod(D, p)[0].shape[0] < r: eig.append(c)
    dims = []
    m = LzB.shape[0]
    for c in eig:
        k = m - rref_mod((LzB - c * np.eye(m, dtype=np.int64)) % p, p)[0].shape[0]
        d = int(round(k ** 0.5)); assert d * d == k, (c, k)
        dims.append(d)
    return dict(dimH=N, dimJ=dimJ, nsimple=r, dims=sorted(dims), check=sum(d * d for d in dims) == N - dimJ)
if __name__ == "__main__":
    for (q, Q) in [(-1, -1), (-1, 1), (1, -1)]:
        for n in range(1, int(sys.argv[1]) + 1):
            out = simples(n, q, Q)
            print(f"q={q:+d} Q={Q:+d} n={n}: dim H={out['dimH']} dim J={out['dimJ']} #simples={out['nsimple']} "
                  f"dims={out['dims']} (sum d^2 = dim H/J: {out['check']})")
