import numpy as np
P=32003
# Restored rank_mod implementation: finite-field row elimination.
def rank_mod(A):
    A=np.array(A,dtype=np.int64)%P
    r=0
    for c in range(A.shape[1]):
        if r==len(A): break
        nz=np.flatnonzero(A[r:,c])
        if not len(nz): continue
        i=r+nz[0]; A[[r,i]]=A[[i,r]]
        A[r]=A[r]*pow(int(A[r,c]),-1,P)%P
        k=A[:,c].copy();k[r]=0
        ix=np.flatnonzero(k)
        if len(ix):A[ix]=(A[ix]-k[ix,None]*A[r])%P
        r+=1
    return r,A[:r]
def basis_rows(A):
    r, R = rank_mod(A)
    return R

def det_mod(A):
    """batched determinant mod P of K x n x n int arrays by Gaussian elimination"""
    A = A.copy() % P; K, n, _ = A.shape
    det = np.ones(K, dtype=np.int64)
    for c in range(n):
        piv = np.full(K, -1)
        for r in range(c, n):
            mask = (piv < 0) & (A[:, r, c] != 0)
            piv[mask] = r
        zero = piv < 0
        det[zero] = 0
        piv[zero] = c
        idx = np.arange(K)
        swap = piv != c
        if swap.any():
            rows_c = A[idx[swap], c, :].copy(); rows_p = A[idx[swap], piv[swap], :].copy()
            A[idx[swap], c, :] = rows_p; A[idx[swap], piv[swap], :] = rows_c
            det[swap] = (-det[swap]) % P
        pv = A[:, c, c] % P
        det = (det * pv) % P
        inv = np.array([pow(int(x), P - 2, P) if x else 0 for x in pv], dtype=np.int64)
        for r in range(c + 1, n):
            f = (A[:, r, c] * inv) % P
            A[:, r, :] = (A[:, r, :] - f[:, None] * A[:, c, :]) % P
    return det % P



