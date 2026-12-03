"""Near subring N = C[n1..n8] at p'_221: Jacobian rank (dimension), generic degree onto image, Singular elimination input."""
import sys, os, pickle, random
HS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, HS2); os.chdir(HS2)
import sympy as sp
from normal.local_ring2 import PJ, par
a0, a1, a2, be, ga = par; u = sp.Symbol('u'); Y = [a0, a1, be, ga, u]
allg = pickle.load(open('normal/p221_allgens.pkl', 'rb')); near = allg[:8]
polys = []
for J, w in near:
    Pp = sp.Poly(PJ[J], a2); polys.append(sp.expand(-(Pp.coeff_monomial(1) * u + Pp.coeff_monomial(a2))))
for (J, w), g in zip(near, polys): print(f" {J} weight {w} -> {g}")
Jm = sp.Matrix(polys).jacobian(Y); rnd = random.Random(2)
pt = {v: sp.Rational(rnd.randrange(-9, 10), rnd.randrange(1, 5)) for v in Y}
print("Jacobian rank of the near generators at a random point:", Jm.subs(pt).rank())
dg = lambda w: 2 * w[0] + 7 * w[1]
lines = [f"n{i+1} - ({str(g).replace('**', '^').replace('al1', 'a0').replace('al2', 'a1').replace('beta', 'b') .replace('gam', 'c')})" for i, g in enumerate(polys)]
with open('normal/p221_near.sing', 'w') as fh:
    fh.write("ring R = 0, (a0,a1,b,c,u," + ",".join(f"n{i+1}" for i in range(8)) + "), (wp(5,1,2,7,3),wp(" + ",".join(str(dg(w)) for J, w in near) + "));\n")
    fh.write("ideal E =\n" + ",\n".join(lines) + ";\n")
print("weights:", [dg(w) for J, w in near])
