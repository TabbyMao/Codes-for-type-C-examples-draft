"""Graded Hilbert function of the Pluecker coordinate ring of C_(2,1^3) (spans V1^m), minus the chi_5 spans Phi *V1^{m-1};
compare the difference with the graded character of Sym^{3m}E (x) Sym^{6m}E (Z = P^1 x P^1, L|_Z = O(3,6))."""
import sys, pickle, time, numpy as np
sys.argv = [sys.argv[0], sys.argv[1] if len(sys.argv) > 1 else '240', '0']
exec(open('chi5_graded.py').read().split("S = prod_graded(G1b, D2b)")[0]) # reuse generators, points, helpers
mmax = 4
Phi = prod_graded(G1b, D2b); C = V1b
def char_list(B): return {w: B[w].shape[0] for w in B}
def sym_tensor(a, b): # Euler-weight multiplicities of Sym^a (x) Sym^b, weights a+b-2i-2j (step 2)
    from collections import Counter
    c = Counter()
    for i in range(a + 1):
        for j in range(b + 1): c[(a - 2 * i) + (b - 2 * j)] += 1
    return c
for m in range(1, mmax + 1):
    if m > 1:
        Phi = prod_graded(Phi, V1b); C = prod_graded(C, V1b)
    cC, cF = char_list(C), char_list(Phi)
    ws = sorted(set(cC) | set(cF))
    diff = [cC.get(w, 0) - cF.get(w, 0) for w in ws]
    # center the weights: labels are symmetric about their mean
    mid = (ws[0] + ws[-1]) / 2
    pred = sym_tensor(3 * m, 6 * m)
    predl = [pred.get(int(w - mid), 0) for w in ws]
    print(f"m={m}: h_C = {sum(cC.values())}, h_chi5 = {sum(cF.values())}, difference = {sum(diff)} (P1xP1, O(3 m,6m): {(3*m+1)*(6*m+1)})", flush=True)
    print(f" graded difference {[d for d in diff if d or True]}", flush=True)
    print(f" Sym^{3*m} x Sym^{6*m} {predl} -> {'EQUAL' if diff == predl else 'DIFFERENT'} [{time.time()-t0:.0f}s]", flush=True)
