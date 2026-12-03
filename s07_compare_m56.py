# Section 4.3 / 7.2: graded comparison sheaf vs ray at m=5,6; difference tables (needs pickles from z_m5.py and z_stage.py F)
import sys, os, pickle; HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert (0, HS2); os.chdir(HS2)
from ray import ray_prediction
nchi = pickle.load(open('nchi_chi5.pkl','rb'))
_, out = ray_prediction(5, ((),(5,)), [5,6], nchi=nchi)
sheaf5 = pickle.load(open('z_graded_m5.pkl','rb'))[1]
sheaf6 = pickle.load(open('z_m6_F.pkl','rb'))
for M, sh in [(5, sheaf5), (6, sheaf6)]:
    dim, H, tail_ok, nonneg, top = out[M]; ray = [x for x in H if x]; shl = [sh[w] for w in sorted(sh)]
    print(f"M=m={M}: ray {dim} ({len(ray)} weights), sheaf {sum(shl)} ({len(shl)} weights) -> {'IDENTICAL' if ray == shl else 'DIFFERENT'}")
hC = [1, 56, 429, 1734, 5072, 12174, 25543]; hF = [0, 28, 254, 1132, 3542, 8932, 19460]
def diffs(v):
    rows = [v]
    while len(rows[-1]) > 1: rows.append([b - a for a, b in zip(rows[-1], rows[-1][1:])])
    return rows
print("Delta^5 h_C (m=1..6):", diffs(hC[1:])[5], " Delta^4 (h_C-h_chi5) (m=1..6):", diffs([a-b for a,b in zip( hC,hF)][1:])[4])
