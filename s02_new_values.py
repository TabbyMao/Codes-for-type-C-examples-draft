# Section 2: new spherical values (chi_5 at M=1,2; triv n=5 M=0; triv n=4 M=1,2). chi_5 M=2 takes ~290 s.
import sys, os; HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
from fractions import Fraction as Fr
import time
from sph1d import spherical_dims
for n, se, M in [(5,-1,1),(5,1,0),(4,1,1),(4,1,2),(5,-1,2)]:
    t = time.time(); c = Fr(2*M+1, 2)
    D, res = spherical_dims(n, c, c, se)
    print(f"n={n} {'triv' if se==1 else 'chi_n'} M={M}: top degree {D}, dim eL={sum(res.values())}, "
          f"graded {[v for k,v in sorted(res.items()) if v]} [{time.time()-t:.1f}s]", flush=True)
