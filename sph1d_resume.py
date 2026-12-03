"""Resumable version of sph1d.spherical_dims (same recursion), checkpointing (s, monomials, dominant rows) to disk."""
import sys, time, pickle, numpy as np
from fractions import Fraction
from sph1d import monos, modfrac, D0_matrix, rank_mod, base_beta, P
def run(n, c, se, s_from, s_to, ckpt):
    kapm = dm = modfrac(c)
    par = tuple([1]*n) if se == -1 else tuple([0]*n); par1 = tuple([1-par[0]]+list(par[1:]))
    res = {}
    if s_from == 0:
        mon_prev = monos(par, 0); rows_prev = {mon_prev[0]: np.array([base_beta(par, kapm, dm, se)], dtype=np.int64)}
        res[0] = 1 if rows_prev[mon_prev[0]][0] % P else 0; s_from = 1
    else:
        st = pickle.load(open(ckpt, 'rb')); assert st['s'] == s_from - 1
        mon_prev, rows_prev = st['mon'], st['rows']
    idx_prev = {m: i for i, m in enumerate(mon_prev)}
    t0 = time.time()
    for s in range(s_from, s_to + 1):
        mon = monos(par, s); idx = {m: i for i, m in enumerate(mon)}
        mon_mid = monos(par1, s if par[0] == 1 else s-1); idx_mid = {m: i for i, m in enumerate(mon_mid)}
        Dsq = D0_matrix(mon_mid, idx_prev, kapm, dm, se) @ D0_matrix(mon, idx_mid, kapm, dm, se); Dsq.data %= P
        DT = Dsq.T.tocsr(); dom = [m for m in mon if all(m[i] >= m[i+1] for i in range(n-1))]; rows = {}
        for a in dom:
            ap = list(a); ap[0] -= 2; ap = tuple(ap); order = sorted(range(n), key=lambda i: -ap[i])
            perm = np.array([idx_prev[tuple(b[i] for i in order)] for b in mon_prev], dtype=np.int64)
            rows[a] = (DT @ rows_prev[tuple(ap[i] for i in order)][perm]) % P
        orb = {}
        for i, m in enumerate(mon): orb.setdefault(tuple(sorted(m, reverse=True)), []).append(i)
        B = np.array([[int(rows[a][orb[mu]].sum() % P) for mu in dom] for a in dom], dtype=np.int64)
        res[s] = rank_mod(B)
        print(f" s={s}: #mon={len(mon)} rank={res[s]} [{time.time()-t0:.0f}s]", flush=True)
        mon_prev, idx_prev, rows_prev = mon, idx, rows
        pickle.dump({'s': s, 'mon': mon_prev, 'rows': rows_prev}, open(ckpt, 'wb'))
    return res
if __name__ == "__main__":
    M, s_from, s_to = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    res = run(5, Fraction(2*M+1, 2), -1, s_from, s_to, f'ckpt_chi5_M{M}.pkl')
    print(f"M={M} ranks s={s_from}..{s_to}:", [res[s] for s in sorted(res)])
