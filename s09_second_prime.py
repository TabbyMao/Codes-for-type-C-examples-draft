# Section 6.6: the M=3 lower half over a second prime
import sys, os, time; HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
from fractions import Fraction as Fr
import sph1d
sph1d.P = 999983
D, res = sph1d.spherical_dims(5, Fr(7,2), Fr(7,2), -1, smax=23)
print("M=3 lower half over F_999983:", [res[5+2*s] for s in range(24)])
