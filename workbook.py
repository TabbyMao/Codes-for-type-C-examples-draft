"""Run the finite, reproducible checkpoints associated with the type-C workbook."""
import argparse
from fractions import Fraction
from itertools import product
from pathlib import Path
import subprocess
import sys

import sympy as sp

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "II"), str(ROOT / "III")]

import dunkl
from lattice_fast import isotypic_traces, run
from lattice_fast2 import run_all
import quot_degrees
import sph1d


def rank_two():
    print("C2. Flags, Frobenius and the simple with trivial lowest type", flush=True)
    s = sp.sqrt(-2)
    assert sp.simplify(s**2 + 2) == 0
    print("q2-isotropic lines over C: [(sqrt(-2),1)], [(-sqrt(-2),1)]")
    print("q1-isotropic covector lines over C: [(I,1)], [(-I,1)]")
    rows, signs = run(2, 7, [1, 1], [1, 2], "vertex", L=6)
    for vertex, jumps, counts in rows:
        traces = isotypic_traces(counts, signs, 2)
        print("r =", vertex, "jumps =", jumps, "counts =", counts, "traces =", traces)
        if jumps in [(-2, 0), (-1, 1)]:
            assert counts == [0, 2, 2, 0]
            assert traces[(1, 1)] == -1
    status, ranks, _ = dunkl.solve(2, (2,), (), Fraction(1, 2), Fraction(1, 2))
    print("rank of the Dunkl recursion by polynomial degree:", status, ranks)
    assert list(ranks) == [1, 2, 1, 0]
    x, y = sp.symbols("x y")
    basis = sp.groebner([x*y, x*x-y*y], x, y, order="lex")
    print("Groebner basis of the hand-calculated degree-two radical ideal:", list(basis))
    assert all(basis.reduce(m)[1] == 0 for m in [x**3, x*x*y, x*y*y, y**3])


def rank_three():
    print("C3. A finite four-point flag locus")
    a = sp.sqrt(-2)
    pts = [(sign_x, sign_y*a, 1) for sign_x, sign_y in product((1, -1), repeat=2)]
    for x, y, z in pts:
        assert sp.simplify(x*x + y*y + z*z) == sp.simplify(x*x + 2*y*y + 3*z*z) == 0
    print("coordinates of the four lines over C:", pts)
    records, signs = run(3, 7, [1, 1, 1], [1, 2, 3], "vertex", L=8)
    record = next(rec for rec in records if rec[1] == (-2, 0, 2))
    traces = isotypic_traces(record[2], signs, 3)
    print("twists in lexicographic bit order:", record[2])
    print("trace by even character:", traces)
    assert traces == {(0, 0, 0): 1, (0, 1, 1): -1, (1, 0, 1): 1, (1, 1, 0): -1}
    records, _ = run(3, 7, [1, 1, 1], [1, 2, 3], "iwahori")
    print("affine flag case: distinct types, total alcoves:", len(records), sum(r[0] for r in records))
    assert len(records) == 8 and sum(r[0] for r in records) == 12
    for alpha, beta, expected in [((3,), (), 26), ((), (3,), 1)]:
        status, ranks, _ = dunkl.solve(3, alpha, beta, Fraction(1, 2), Fraction(1, 2))
        print("lowest type", (alpha, beta), status, ranks, "sum", sum(ranks))
        assert sum(ranks) == expected


def rank_four():
    print("C4. Same diagonal pencil, independent small finite-field enumeration", flush=True)
    vert, iw, _ = run_all(4, 5, [1]*4, [1, 2, 3, 4], L=8, B=5)
    stats = len(vert), len(iw), sum(row[0] for row in iw)
    print("p=5: vertex records, nonempty Iwahori types, total alcoves:", stats, flush=True)
    assert stats == (30, 29, 72)
    print("Report's four Cartan runs: summing the supplied fitted decomposition under its cohomology assumptions:", flush=True)
    subprocess.run([sys.executable, "sum_iw.py"], cwd=ROOT / "II", check=True)


def rank_five():
    print("C5. Spherical space and a point on the Quot chart", flush=True)
    D, ranks = sph1d.spherical_dims(5, Fraction(3, 2), Fraction(3, 2), -1)
    positive = {k: r for k, r in ranks.items() if r}
    print("full top-degree constraint:", D, "spherical rank mod", sph1d.P, "=", sum(positive.values()))
    print(positive)
    assert D == 40 and sum(positive.values()) == 28
    chart = quot_degrees.chain_plus_generator(5)
    coords = dict(zip(chart["params"], [1, 2, 3, 4, 5]))
    u, v, w = (chart[k].subs(coords) for k in ("U", "V", "W"))
    assert w*w == u*v and u*v == v*u and u*w == w*u and v*w == w*v
    rows = quot_degrees.odd_monomials(5)
    P = quot_degrees.plucker_matrix(chart).subs(coords)
    def chart_minor(labels):
        return P.extract([rows.index(label) for label in labels], [1, 2, 3]).det()
    p23 = chart_minor([(3, 0), (2, 1), (1, 2)])
    p221 = chart_minor([(3, 0), (2, 1), (5, 0)])
    num = chart_minor([(3, 0), (5, 0), (7, 0)])
    print("exact rational chart at (1,2,3,4,5): P23, P221, numerator =", p23, p221, num)
    print("ratios =", num/p23, num/p221)
    assert (p23, p221, num) == (-4, -3, 1)


def main():
    examples = {"c2": rank_two, "c3": rank_three, "c4": rank_four, "c5": rank_five}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=[*examples, "all"])
    args = parser.parse_args()
    for example, compute in examples.items():
        if args.example in (example, "all"):
            compute()


if __name__ == "__main__":
    main()
