"""Exact spherical characters for the half-integral B5 ray, lowest type chi_5.

Run: python verify_chi5.py
Optional direct comparison: python verify_chi5.py ORIGINAL_REPORT.pdf
A pdftotext -layout text file is also accepted. Requires Python 3.9+ and SymPy.
All matrix and polynomial operations use integers or exact rational numbers.

The algebraic transport uses Losev, arXiv:1406.7502, Proposition 4.2, and
Gordon--Losev, arXiv:1109.2315, section 6.4.7. No modular ranks or geometric
section counts are used.
"""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from math import factorial, prod
from pathlib import Path
import re
import subprocess

import sympy as sp

RANK = 5
GROUP_ORDER = 2**RANK * factorial(RANK)
T = sp.Symbol("t")
# Computed independently from the six printed lists in Part III, Appendix A.1.
PRINTED_LISTS_SHA256 = "3142a7236b24910e5777fe8944575525c037482ae17e09d52ffda712abcfd902"


def compositions(total, slots):
    """Ordered tuples of nonnegative integers with the given sum."""
    if slots == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total - first, slots - 1):
            yield (first,) + rest


def partitions(total, maximum=None):
    """Integer partitions in weakly decreasing order, including the empty one."""
    if total == 0:
        yield ()
        return
    bound = total if maximum is None else min(maximum, total)
    for first in range(1, bound + 1):
        for rest in partitions(total - first, first):
            yield (first,) + rest


@lru_cache(None)
def dunkl_at_half(exponents, coordinate):
    """D_i(x^b tensor chi_5) at kappa=d=1/2, polynomial coefficients."""
    i = coordinate
    b = exponents
    terms = Counter()
    if b[i]:
        target = list(b)
        target[i] -= 1
        terms[tuple(target)] += b[i] + (b[i] % 2)

    # Paired difference quotients for x_i=x_j and x_i=-x_j yield
    # (1 + (-1)^(e_j-b_j))/2, an indicator. The swap acts trivially on chi_5.
    for j in range(RANK):
        if i == j or b[i] == b[j]:
            continue
        lower, upper = sorted((b[i], b[j]))
        sign = 1 if b[i] > b[j] else -1
        for target_i in range(lower, upper):
            target_j = lower + upper - 1 - target_i
            if (target_j - b[j]) % 2:
                continue
            target = list(b)
            target[i], target[j] = target_i, target_j
            terms[tuple(target)] -= sign
    return tuple((monomial, coefficient) for monomial, coefficient in terms.items()
                 if coefficient)


def gram_entry(left, right):
    if any((a - b) % 2 for a, b in zip(left, right)):
        return 0
    # Simultaneous coordinate permutations preserve the contravariant form.
    return gram_sorted(tuple(sorted(zip(left, right), reverse=True)))


@lru_cache(None)
def gram_sorted(sorted_pairs):
    left, right = zip(*sorted_pairs)
    if left[0] == 0:
        return 1
    row = (left[0] - 1,) + left[1:]
    return sum(coefficient * gram_entry(row, column)
               for column, coefficient in dunkl_at_half(right, 0))


@lru_cache(None)
def quotient_block(degree, odd_count):
    """Basis and coordinate matrix for the quotient by the Gram radical.

    The canonical parity pattern has ones in its first odd_count positions.
    All other patterns of the same weight are simultaneous coordinate permutations.
    """
    parities = (1,) * odd_count + (0,) * (RANK - odd_count)
    level = (degree - odd_count) // 2
    monomials = [tuple(2 * e + p for e, p in zip(exponents, parities))
                 for exponents in compositions(level, RANK)]
    gram = sp.Matrix([[gram_entry(a, b) for b in monomials] for a in monomials])
    assert gram == gram.T
    pivots = gram.rref()[1]
    basis = tuple(monomials[i] for i in pivots)
    index = {monomial: i for i, monomial in enumerate(monomials)}
    if not basis:
        return index, basis, sp.zeros(0, len(monomials))
    square = gram.extract(pivots, pivots)
    coordinates = square.inv() * gram.extract(pivots, range(len(monomials)))
    assert coordinates.extract(range(len(pivots)), pivots) == sp.eye(len(pivots))
    return index, basis, coordinates


def representative(positive, negative):
    """One signed permutation and its class size for each bipartition."""
    permutation = []
    signs = []
    for lengths, sign in ((positive, 1), (negative, -1)):
        for length in lengths:
            first = len(permutation)
            permutation.extend(range(first + 1, first + length))
            permutation.append(first)
            signs.extend([1] * (length - 1) + [sign])
    centralizer = 1
    for lengths in (positive, negative):
        for length, count in Counter(lengths).items():
            centralizer *= (2 * length)**count * factorial(count)
    return tuple(permutation), tuple(signs), GROUP_ORDER // centralizer


def graded_base_character(classes):
    """Trace each class on every Gram quotient. Stop at the certified zero layer."""
    degrees = []
    for degree in range(12):
        trace = Counter()
        for mask in range(2**RANK):
            odd = tuple(i for i in range(RANK) if (mask >> i) & 1)
            even = tuple(i for i in range(RANK) if not ((mask >> i) & 1))
            if len(odd) > degree or (degree - len(odd)) % 2:
                continue
            index, basis, coordinates = quotient_block(degree, len(odd))
            if not basis:
                continue
            order = odd + even
            for label, (permutation, signs, size) in classes.items():
                if any(permutation[i] not in odd for i in odd):
                    continue   # This class representative permutes the two blocks.
                destination = [order.index(permutation[i]) for i in order]
                # The sign from x^a is the product over odd positions; multiplying
                # by the group character chi_5 leaves the product over even ones.
                sign = prod(signs[i] for i in even)
                for j, monomial in enumerate(basis):
                    image = [0] * RANK
                    for i, exponent in enumerate(monomial):
                        image[destination[i]] = exponent
                    trace[label] += sign * coordinates[j, index[tuple(image)]]
        assert all(sp.denom(value) == 1 for value in trace.values())
        degrees.append(trace)
    return degrees


def verify_base(classes, degrees):
    identity = ((1,) * RANK, ())
    dimensions = [int(row[identity]) for row in degrees]
    assert dimensions == [1, 5, 15, 20, 20, 20, 20, 20, 15, 5, 1, 0]
    # Higher degrees vanish as this graded quotient is generated in degree zero.
    assert not any(degrees[-1].values())
    assert all(degrees[10 - k] == degrees[k] for k in range(11))
    for label, (permutation, signs, _) in classes.items():
        assert degrees[0][label] == prod(signs)
        reflection_trace = sum(signs[i] for i in range(RANK) if permutation[i] == i)
        assert degrees[1][label] == prod(signs) * reflection_trace
    # Every inner product of two genuine characters is an integer >= 0.
    for left in degrees:
        for right in degrees:
            inner = sum(size * left[label] * right[label]
                        for label, (_, _, size) in classes.items())
            assert inner >= 0 and inner % GROUP_ORDER == 0
    weighted = [0] * (RANK + 1)
    for label, (_, _, size) in classes.items():
        positive, negative = label
        weighted[len(positive)] += size * sum(row[label] for row in degrees)
    assert weighted == [-330, -962, -380, 820, 710, 142]
    return dimensions, weighted


def determinant(positive, negative, dilation):
    pos = prod(1 - T**(dilation * k) for k in positive)
    neg = prod(1 + T**(dilation * k) for k in negative)
    return sp.Poly(pos * neg, T, domain="QQ")


def spherical_layers(classes, degrees, m):
    dilation = 2 * m + 1
    sum_of_traces = sp.Poly(0, T, domain="QQ")
    for label, (_, _, size) in classes.items():
        positive, negative = label
        base_scaled = sum(row[label] * T**(k * dilation) for k, row in enumerate(degrees))
        numerator = determinant(positive, negative, dilation) * sp.Poly(base_scaled, T)
        # The graded simple is finite, so the rational expression divides exactly.
        transported = numerator.exquo(determinant(positive, negative, 1))
        sum_of_traces += size * transported
    averaged = sum_of_traces.mul_ground(sp.Rational(1, GROUP_ORDER))
    assert all(sp.denom(v) == 1 and v >= 0 for v in averaged.all_coeffs())
    assert all(k[0] >= 5 and k[0] % 2 == 1 for k, v in averaged.terms() if v)
    if averaged.is_zero:
        return []
    return [int(averaged.nth(i)) for i in range(5, int(averaged.degree()) + 1, 2)]


def printed_lists(path):
    if path.suffix.lower() == ".pdf":
        contents = subprocess.check_output(["pdftotext", "-layout", str(path), "-"],
                                           encoding="utf-8")
    else:
        contents = path.read_text(encoding="utf-8")
    appendix = contents.rsplit("Appendix A. Data", 1)[1].split("A.2 Trivial", 1)[0]
    pattern = r"^\s*([0-6])\s+\d+\s+[^\[]*?\[([^\]]*)\]"
    rows = {int(m): [int(x) for x in re.findall(r"\d+", row)]
            for m, row in re.findall(pattern, appendix, re.MULTILINE)}
    return [rows[m] for m in range(7)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?", help="original PDF or -layout text")
    args = parser.parse_args()
    classes = {(pos, neg): representative(pos, neg) for s in range(RANK + 1)
               for pos in partitions(s) for neg in partitions(RANK - s)}
    assert len(classes) == 36 and sum(c[2] for c in classes.values()) == GROUP_ORDER
    degrees = graded_base_character(classes)
    dimensions, weighted = verify_base(classes, degrees)
    print("Base dimensions, degrees 0 through 11:", dimensions)
    print("Class-size weighted traces, fixed dimensions 0 through 5:", weighted)
    rows = [spherical_layers(classes, degrees, m) for m in range(7)]
    assert [len(row) for row in rows] == [0, 16, 31, 46, 61, 76, 91]
    for m, row in enumerate(rows):
        total = sum(coef * (2 * m + 1)**a for a, coef in enumerate(weighted))
        assert total == GROUP_ORDER * sum(row)
        print(f"m={m}: {len(row)} levels, dimension {sum(row)}")
    payload = json.dumps(rows[1:], separators=(",", ":")).encode("ascii")
    assert sha256(payload).hexdigest() == PRINTED_LISTS_SHA256
    if args.report:
        assert rows == printed_lists(args.report)
    print("All 321 graded dimensions agree with the source appendix.")


if __name__ == "__main__":
    main()
