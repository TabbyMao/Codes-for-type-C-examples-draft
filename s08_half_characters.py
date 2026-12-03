# Section 6.6: lower halves of the graded characters at M=3 (s<=23) and M=4 (s<=31; ~220 s)
import sys, os, pickle, time; HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
from fractions import Fraction as Fr
from sph1d import spherical_dims
from ray import ray_prediction
nchi = pickle.load(open('nchi_chi5.pkl','rb'))
for M, smax, mirror in [(3, 23, (23, 22)), (4, 31, (31, 29))]:
    _, out = ray_prediction(5, ((),(5,)), [M], nchi=nchi); ray = [x for x in out[M][1] if x]
    t = time.time(); D, res = spherical_dims(5, Fr(2*M+1,2), Fr(2*M+1,2), -1, smax=smax)
    direct = [res[5+2*s] for s in range(smax+1)]
    print(f"M={M}: direct {direct}\n identical to ray: {direct == ray[:smax+1]}, mirror ok: {direct[mirror[0]] == direct[mirror[1]]} [{time.time()-t:.0f}s]")
