import sympy as sp
# Three restored helpers; their definitions were omitted from the quoted source.
def shift(L):
    return sp.Matrix(L,L,lambda i,j: int(i==j+1))
def polymat(coeffs,L):
    return sp.Matrix(L,L,lambda i,j: coeffs[i-j] if i>=j else 0)
def odd_monomials(n):
    return [(a,d-a) for d in range(1,2*n,2) for a in range(d,-1,-1)]
def image(U, W, V, xb, yb, a, b):
    if a >= 1:
        A, B = a - 1, b # x^{a-1} y^b * x , A+B even
        if A % 2 == 0: i, j, k = A // 2, 0, B // 2
        else: i, j, k = (A - 1) // 2, 1, (B - 1) // 2
        vec = xb
    else:
        i, j, k = 0, 0, (b - 1) // 2
        vec = yb
    return (U ** i) * (W ** j) * (V ** k) * vec

def chain_plus_generator(n):
    """C_(2,1^{n-2}): chain e_0..e_{n-2} (e_k = U^k e_0), plus f = yb; U f = A(t), W f = B(t), V f = C(t)
    with A = sum_{k>=1} alpha_k t^k, B,C determined by tB=A^2, tC=AB up to free top coefficients."""
    L = n - 1 # chain length
    al = sp.symbols(f'al1:{L}') # alpha_1..alpha_{L-1}
    beta, gam = sp.symbols('beta gam')
    t = sp.symbols('t')
    A = sum(al[k - 1] * t ** k for k in range(1, L))
    A2 = sp.expand(A * A)
    B = sum(sp.expand(A2).coeff(t, k + 1) * t ** k for k in range(1, L - 1)) + beta * t ** (L - 1)
    AB = sp.expand(A * B)
    C = sum(AB.coeff(t, k + 1) * t ** k for k in range(1, L - 1)) + gam * t ** (L - 1)
    def coeffs(P): return [sp.expand(P).coeff(t, k) for k in range(L)]
    MA, MB, MC = polymat(coeffs(A), L), polymat(coeffs(B), L), polymat(coeffs(C), L)
    # basis: e_0..e_{L-1} (indices 0..L-1), f (index L)
    U = sp.zeros(n, n); W = sp.zeros(n, n); V = sp.zeros(n, n)
    U[:L, :L] = shift(L); W[:L, :L] = MA; V[:L, :L] = MB
    e0 = sp.zeros(L, 1); e0[0] = 1
    U[:L, L] = MA * e0; W[:L, L] = MB * e0; V[:L, L] = MC * e0
    xb = sp.zeros(n, 1); xb[0] = 1
    yb = sp.zeros(n, 1); yb[L] = 1
    return dict(name=f"C_(2,1^{n-2})", n=n, params=list(al) + [beta, gam], U=U, W=W, V=V, xb=xb, yb=yb)

def plucker_matrix(ch):
    n = ch['n']; rows = []
    for (a, b) in odd_monomials(n):
        v = image(ch['U'], ch['W'], ch['V'], ch['xb'], ch['yb'], a, b)
        rows.append([sp.expand(x) for x in v])
    return sp.Matrix(rows)

    