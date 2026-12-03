# Section 5: ray predictions (chi_5 M=0..6; triv n=4 M=1..4; n=5 ((3),(2)), ((3,2),()) M=0..3); saves Delta- expansions
import sys, os, pickle; HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
from ray import ray_prediction
for n, tau, Ms, fname in [(5, ((),(5,)), range(0,7), 'nchi_chi5.pkl'), (4, ((4,),()), range(1,5), None),
                          (5, ((3,),(2,)), range(0,4), None), (5, ((3,2),()), range(0,4), None)]:
    nchi, out = ray_prediction(n, tau, list(Ms))
    if fname: pickle.dump(nchi, open(fname, 'wb'))
    for M in Ms:
        dim, H, tail_ok, nonneg, top = out[M]
        print(f"n={n} tau={tau} M={M}: dim {dim} (finite {tail_ok}, nonneg {nonneg}); graded {[x for x in H if x]}")
