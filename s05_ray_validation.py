# Section 5: ray invariance against independently computed values (n=3,4)
import sys, os; HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
import time
from ray import ray_prediction
known = {(3,((3,),())): {1:34,2:116,3:276,4:540,5:934}, (3,((),(3,))): {1:1,2:4,3:10,4:20,5:35},
         (4,((),(4,))): {1:7,2:42,3:140,4:350,5:735}, (4,((2,2),())): {1:1,2:6}, (4,((4,),())): {1:169,2:864}}
for (n,tau),vals in known.items():
    t=time.time(); nchi,out = ray_prediction(n, tau, sorted(vals))
    res = {M:(out[M][0], vals[M], out[M][2] and out[M][3]) for M in vals}
    ok = all(a==b and c for a,b,c in res.values())
    print(f"n={n} tau={tau}: (predicted, computed, finite&nonneg) {res} -> {'ALL MATCH' if ok else 'MISMATCH'} [{time.time()-t:.0f}s]")
