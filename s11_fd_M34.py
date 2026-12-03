# Theorem 6.6: exact criterion for L_{7/2}(chi_5) (N=46) and L_{9/2}(chi_5) (N=61); builds levels 32..61 (~100 s)
import sys, os, time, pickle; HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
from fractions import Fraction as Fr
from fdcrit import build_levels, criterion
lev = pickle.load(open('fd_levels_1_31.pkl', 'rb')); lev.update(build_levels(32, 61, 'fd_levels_32_61.pkl'))
for M in (3, 4):
    c = Fr(2 * M + 1, 2); h = Fr(5, 2) - 15 * c; N = int(1 - (h + 5))
    hist, rt = criterion(lev, c, N)
    print(f"M={M}: N={N}; nonzero entries at N-2,N-1,N: {[x[1] for x in hist[-3:]]}, max digits {hist[-2][2]} -> {'f.d.' if not rt else 'INFINITE'}")
