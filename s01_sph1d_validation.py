# Section 2: validation of sph1d against previously known spherical dimensions
import sys, os; HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
from fractions import Fraction as Fr
import time
from sph1d import spherical_dims
tests = [(2,1,0,2),(2,1,1,8),(2,1,2,18),(2,1,3,32),(3,-1,1,1),(3,-1,2,4),(3,-1,3,10),(3,1,0,4),(3,1,1,34),(3,1,2,116),
         (4,-1,1,7),(4,-1,2,42),(4,-1,3,140),(4,1,0,10)]
for n, se, M, expect in tests:
    t = time.time(); c = Fr(2*M+1, 2)
    D, res = spherical_dims(n, c, c, se)
    tot = sum(res.values()); graded = {k: v for k, v in res.items() if v}
    print(f"n={n} {'triv' if se==1 else 'chi_n'} M={M}: dim eL={tot} (expect {expect}) {'OK' if tot==expect else 'MISMATCH'} graded {graded} [{time.time()-t:.1f}s]")
