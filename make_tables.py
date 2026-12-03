"""Generate LaTeX table bodies for the report (written to ../report/tab_*.tex)."""
import pickle, itertools, os
from fractions import Fraction
import sympy as sp
import dunkl as D
from lattice_fast import isotypic_traces
from trinh_test import generic_degree, delta_coefficients, q
def deg_D(al, be, n):
    """generic degree of the unipotent principal-series character of split SO_{2n} for the symbol of {al,be}"""
    m = max(len(al), len(be), 1)
    a = list(al) + [0]*(m-len(al)); b = list(be) + [0]*(m-len(be))
    S = sorted(a[m-1-i]+i for i in range(m)); T = sorted(b[m-1-i]+i for i in range(m)); N = len(S)+len(T)
    num = (q**n - 1)*sp.prod([q**(2*i)-1 for i in range(1, n)])
    for x, y in itertools.combinations(S, 2): num *= (q**y - q**x)
    for x, y in itertools.combinations(T, 2): num *= (q**y - q**x)
    for x in S:
        for y in T: num *= (q**x + q**y)
    c = (N-2)//2 if S != T else N//2
    den = sp.Integer(2)**c * q**sum(sp.binomial(N-2*k, 2) for k in range(1, N//2+1))
    for x in S+T:
        for h in range(1, x+1): den *= (q**(2*h)-1)
    return sp.factor(sp.cancel(num/den))
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tables"))
os.makedirs(OUT, exist_ok=True)
def part(l):
    return r"\varnothing" if len(l) == 0 else "(" + ",".join(str(x) for x in l) + ")"
def bip(lab):
    return "$(" + part(lab[0]) + "," + part(lab[1]) + ")$"
def bipm(lab):
    return "(" + part(lab[0]) + "," + part(lab[1]) + ")"
# ---------------------------------------------------------------- f.d. simples
def fd_rows(n, kap, d):
    rows = []
    tab, sizes, reps = D.irr_characters(n)
    for al, be in D.bipartitions(n):
        st, dims, chars = D.solve(n, al, be, kap, d, want_char=True)
        if st != "fd": continue
        tot = {c: sum(ch[c] for ch in chars) for c in sizes}
        dec = D.decompose(tot, tab, sizes)
        h = D.h_value(n, al, be, kap, d)
        decs = "+".join(f"{bipm(l)}" + (f"^{{{m}}}" if m > 1 else "") for l, m in dec.items())
        rows.append((n, (al, be), h, sum(dims), dims[:-1] if dims[-1] == 0 else dims, decs))
    return rows
with open(f"{OUT}/tab_fd.tex", "w") as f:
    for (kap, d, name) in [(Fraction(1, 2), Fraction(1, 2), "equal"), (Fraction(1, 2), Fraction(0), "endo")]:
        f.write(f"%% ---- {name} parameters ----\n")
        for n in (2, 3, 4):
            for (nn, lab, h, dm, dims, decs) in fd_rows(n, kap, d):
                dims_s = "(" + ", ".join(str(x) for x in dims) + ")"
                f.write(f"{nn} & {bip(lab)} & ${h}$ & ${dm}$ & {dims_s} & {{\\scriptsize ${decs}$}}\\\\\n")
        f.write("\\midrule\n")
print("tab_fd done")
# ---------------------------------------------------------------- vertex components, n=4
pts = {}
for tag in ['n4p11split', 'n4p11sq', 'n4p13ns', 'n4p13sq']:
    n, p, c, b, vert, iw, S = pickle.load(open(f'data_{tag}.pkl', 'rb'))
    pts[tag] = (p, c, vert, iw, S)
def blocks(cnts, S, n=4):
    iso = isotypic_traces(cnts, S, n); g = {'triv': 0, 'j1': set(), 'j2': 0}
    for ch, v in iso.items():
        k = sum(ch)
        if k == 0: g['triv'] = v
        elif k == 2: g['j1'].add(v)
        else: g['j2'] = v
    return g
ident = {
 (-4,-2,0,2): ("8 points", (1,1,1)), (-2,-2,0,0): (r"$\mathbb P^1\sqcup\mathbb P^1$ ($q_2$-isotr.\ planes)", (2,0,2)),
 (-2,-2,0,2): ("8 points", (1,1,1)), (-2,0,0,0): (r"$Q_2\cong\mathbb P^1\times\mathbb P^1$", (3,0,1)),
 (-2,0,0,2): (r"$C=Q_2\cap Q_1^*$", (2,0,2)), (0,0,0,0): ("point", (1,0,0)),
 (-3,-2,0,2): ("8 points", (1,1,1)), (-2,-2,0,1): ("8 points", (1,1,1)),
 (-2,-1,0,0): (r"$\mathbb P^1$-bundle over $Q_2$", (6,0,2)), (-2,-1,0,2): (r"$\cong C$", (2,0,2)),
 (-2,0,0,1): (r"$\cong C$", (2,0,2)), (-1,0,0,0): (r"$\mathbb P^3$", (4,0,0)),
 (-3,-2,0,1): ("8 points", (1,1,1)), (-2,-1,-1,0): (r"$\cong Q_2$", (3,0,1)),
 (-2,-1,0,1): (r"K3 surface $Z_a$", (10,2,2)), (-2,-1,1,2): ("8 points", (1,1,1)),
 (-1,-1,0,0): (r"$\mathrm{Gr}(2,4)$", (6,0,0)), (-1,0,0,1): (r"$\cong Q_1^*$", (3,0,1)),
 (-3,-1,0,1): (r"$\cong C$", (2,0,2)), (-3,-1,1,2): ("8 points", (1,1,1)),
 (-2,-1,-1,1): (r"$\cong C$", (2,0,2)), (-2,-1,1,1): ("8 points", (1,1,1)),
 (-1,-1,-1,0): (r"$\mathbb P^3$ (dual)", (4,0,0)), (-1,-1,0,1): (r"$\mathbb P^1$-bundle over $Q_1^*$", (6,0,2) ),
 (-3,-1,-1,1): (r"$\cong C$", (2,0,2)), (-3,-1,1,1): ("8 points", (1,1,1)),
 (-3,-1,1,3): ("8 points", (1,1,1)), (-1,-1,-1,-1): ("point", (1,0,0)),
 (-1,-1,-1,1): (r"$\{H:q_1(H^\perp)=0\}\cong\mathbb P^1\times\mathbb P^1$", (3,0,1)),
 (-1,-1,1,1): (r"$\mathbb P^1\sqcup\mathbb P^1$ ($q_1$-isotr.)", (2,0,2)),
}
tot = {r: [0, 0, 0] for r in range(5)}
with open(f"{OUT}/tab_vertex.tex", "w") as f:
    pA, cA, vertA, _, SA = pts['n4p11split']; pB, cB, vertB, _, SB = pts['n4p13sq']
    dB = {P: cn for r, P, cn in vertB}
    for r, P, cn in sorted(vertA):
        gA = blocks(cn, SA); gB = blocks(dB[P], SB)
        name, dm = ident[P]
        for i in range(3): tot[r][i] += dm[i]
        j1A = ",".join(str(x) for x in sorted(gA['j1'])); j1B = ",".join(str(x) for x in sorted(gB['j1']))
        f.write(f"{r} & ${P}$ & {name} & ${dm[0]}$ & ${dm[1]}$ & ${dm[2]}$ & ${gA['triv']}$ & ${{\\scriptstyle {j1A}}}$ & ${gA['j2']}$ & ${gB['triv']}$ & ${{\\scriptstyle {j1B}}}$ & ${gB['j2']}$\\\\\n")
    f.write("\\midrule\n")
    f.write("\\multicolumn{12}{l}{totals $(\\triv,\\ j_1,\\ j_2)$ for $r=0,\\dots,4$: " +
            "; ".join(f"$({tot[r][0]},{tot[r][1]},{tot[r][2]})$" for r in range(5)) + "}\\\\\n")
print("vertex totals", tot)
assert [tot[r][0] for r in range(5)] == [10, 16, 24, 16, 10]
assert [tot[r][1] for r in range(5)] == [2, 2, 4, 2, 2]
assert [tot[r][2] for r in range(5)] == [7, 8, 6, 8, 7]
# ---------------------------------------------------------------- Iwahori types, n=4
def zz(Z):
    return ",".join(f"{i+1}{k+1}" for i, k in Z) if Z else "--"
def mw(s):
    return s if s == "--" else "$" + s + "$"
types = [T for m, T, cn in pts['n4p11split'][3]]
iwd = {tag: {T: (m, blocks(cn, pts[tag][4])) for m, T, cn in pts[tag][3]} for tag in pts}
res = pickle.load(open('iw_fit.pkl', 'rb'))
with open(f"{OUT}/tab_iw_traces.tex", "w") as f:
    for i, T in enumerate(types):
        m = iwd['n4p11split'][T][0]
        cells = []
        for tag in ['n4p11split', 'n4p11sq', 'n4p13ns', 'n4p13sq']:
            g = iwd[tag][T][1]
            j1 = max(abs(x) for x in g['j1'])
            pm = ("\\pm" + str(j1)) if j1 else "0"
            cells.append("$" + str(g['triv']) + "$ & $" + str(g['j2']) + "$ & $" + pm + "$")
        f.write(f"{i+1} & {m} & {mw(zz(T[0]))} & {mw(zz(T[1]))} & " + " & ".join(cells) + "\\\\\n")
def coeffs(s):
    if s == "0": return "--"
    d = {}
    for t in s.split(" + "):
        cc, e = t.split("p^"); d[int(e)] = int(cc)
    mx = max(d)
    return "(" + ",".join(str(d.get(k, 0)) for k in range(mx + 1)) + ")"
def h1poly(s):
    if s == "0": return "--"
    d = {}
    for t in s.split(" + "):
        cc, e = t.split("p^"); d[int(e)] = int(cc)
    terms = []
    for e in sorted(d):
        cf = d[e]
        mon = "" if e == 0 else ("p" if e == 1 else "p^" + str(e))
        if e == 0: terms.append(str(cf))
        else: terms.append(("" if cf == 1 else str(cf)) + mon)
    return "$" + "+".join(terms) + "$"
geom = {1: r"$\mathrm{Fl}_4$", 16: "K3 $Z_a$", 22: r"$8\times\mathbb P^1$", 25: r"$8\times\mathbb P^1$",
        26: "8 points", 27: "8 points", 28: "8 points", 29: "8 points",
        21: r"$\cong C$", 23: r"$\cong C$", 20: r"$C\sqcup C$", 24: r"$C\sqcup C$",
        15: r"$(C\sqcup C)\times\mathbb P^1$", 19: r"$(C\sqcup C)\times\mathbb P^1$",
        14: r"$\mathbb P^1$-bdl.\ over $C$", 17: r"$\mathbb P^1$-bdl.\ over $C$"}
with open(f"{OUT}/tab_iw_fit.tex", "w") as f:
    for i, T in enumerate(types):
        m, out, j1s = res[T]
        row = [str(i + 1), str(m)]
        for o in out:
            if len(o) == 5:
                kind, Ts, Ss, dim, ok = o
                assert ok
                row += [mw(coeffs(Ts)), h1poly(Ss), f"${dim}$"]
            else:
                row += [r"$(1,3,1)$+5 non-Tate", "--", "$10$"]
        v = max(abs(x) for x in j1s[3]); dd = 0
        while v: dd += v % 13; v //= 13
        row += [f"${dd}$", geom.get(i + 1, "")]
        f.write(" & ".join(row) + "\\\\\n")
print("Iwahori tables done")
# ---------------------------------------------------------------- Trinh-Xue identity tables
def fmt(dg):
    num, den = sp.fraction(sp.factor(dg))
    s = sp.latex(num)
    return s if den == 1 else r"\tfrac{1}{%s}\,%s" % (sp.latex(den), s)
def trinh_table(n, data, fname):
    tab, sizes, reps = D.irr_characters(n)
    lhs = {}
    for (lab, coef) in data:
        cf, dims = delta_coefficients(n, lab[0], lab[1], Fraction(1, 2), Fraction(1, 2))
        for chi, (v, t) in cf.items(): lhs[chi] = lhs.get(chi, 0) + coef * v
    with open(f"{OUT}/{fname}", "w") as f:
        for lab in tab:
            dg = generic_degree(lab[0], lab[1], n); dm1 = int(dg.subs(q, -1)); obs = lhs.get(lab, 0)
            assert dm1 == obs
            f.write(f"{bip(lab)} & ${fmt(dg)}$ & ${dm1}$ & ${obs}$\\\\\n")
trinh_table(3, [(((3,), ()), 1), (((), (3,)), -2)], "tab_trinh3.tex")
trinh_table(4, [(((4,), ()), 1), (((), (4,)), -2), (((2, 2), ()), 5)], "tab_trinh4.tex")
print("Trinh tables done")
n = 4
tab, sizes, reps = D.irr_characters(n)
pairs = {}
for (al, be) in tab: pairs.setdefault(tuple(sorted([al, be])), []).append((al, be))
lhs = {}
for lab, coef in [(((4,), ()), 1), (((), (4,)), 1), (((3,), (1,)), -2), (((1,), (3,)), -2)]:
    cf, dims = delta_coefficients(n, lab[0], lab[1], Fraction(1, 2), Fraction(0))
    for chi, (v, t) in cf.items(): lhs[chi] = lhs.get(chi, 0) + coef * v
with open(f"{OUT}/tab_trinh_endo.tex", "w") as f:
    for key, labs in sorted(pairs.items()):
        dg = deg_D(key[0], key[1], n)
        pred = int(dg.subs(q, -1)) * (1 if key[0] != key[1] else 2)
        obs = [lhs.get(l, 0) for l in labs]
        assert all(o == pred for o in obs)
        f.write("$\\{" + part(key[0]) + "," + part(key[1]) + "\\}$ & $" + fmt(dg) + f"$ & ${pred}$ & ${', '. join(str(o) for o in obs)}$\\\\\n")
print("endoscopic table done")
