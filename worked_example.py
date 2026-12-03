"""Short reproducible path through the worked example. Run from any directory."""
from fractions import Fraction
from pathlib import Path
import sys

import sympy as sp

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "II"), str(ROOT / "III")]

import dunkl
import lattice_fixed
import quot_degrees as quot
import sph1d


def rank_two():
    print("Part II  |  Sp4, slope 1/2, coefficients (1,2), p=7")
    for r in range(3):
        records, signs = lattice_fixed.run(2, r, 7, [1, 2], 6)
        for jumps, counts in sorted(records.items()):
            print(f"r={r}, jumps={jumps}: twists={counts}, traces={lattice_fixed.isotypic(counts, signs, 2)}")
        if r == 0:
            assert records[(-2, 0)] == [0, 2, 2, 0]
        if r == 2:
            assert records[(-1, 1)] == [0, 2, 2, 0]
    assert (sp.sqrt(-2)**2 + 2).expand() == 0
    half = Fraction(1, 2)
    status, degrees, _ = dunkl.solve(2, (2,), (), half, half)
    print("Dunkl quotient:", status, degrees)
    print("Divided differences on x1^3 x2:", dunkl.divdiff((3,1),0,1), dunkl.divdiff_minus((3,1),0,1))
    assert list(degrees) == [1, 2, 1, 0]


def rank_five():
    print("\nPart III  |  B5, chi5, M=1, c=3/2")
    shift = Fraction(3, 2)
    top, ranks = sph1d.spherical_dims(5, shift, shift, -1)
    levels = [(k, v) for k, v in ranks.items() if v]
    print("Bound for full module:", top, "| Spherical ranks (polynomial degree, rank):", levels)
    assert sum(v for _, v in levels) == 28
    print("\nQuot chart  |  (alpha1, alpha2, alpha3, beta, gamma) = (1,2,3,4,5)")
    chart = quot.chain_plus_generator(5)
    coords = dict(zip(chart["params"], [1, 2, 3, 4, 5]))
    assert (chart["W"]**2 - chart["U"] * chart["V"]).applyfunc(sp.expand) == sp.zeros(5)
    labels = quot.odd_monomials(5)
    matrix = quot.plucker_matrix(chart).subs(coords)
    for mon in [(3, 0), (2, 1), (1, 2), (0, 3), (5, 0), (7, 0)]:
        print(f"x^{mon[0]} y^{mon[1]} -> {list(matrix.row(labels.index(mon)))}")

    def minor(monomials):
        return matrix.extract([labels.index(mon) for mon in monomials], [1, 2, 3]).det()

    d23 = minor([(3, 0), (2, 1), (1, 2)])
    d221 = minor([(3, 0), (2, 1), (5, 0)])
    numerator = minor([(3, 0), (5, 0), (7, 0)])
    print("Chart denominators P23 and P221:", d23, d221)
    print("One-cubic minor, its ratios on the two charts:", numerator, numerator/d23, numerator/d221)
    assert (d23, d221, numerator) == (-4, -3, 1)


if __name__ == "__main__":
    rank_two()
    rank_five()
