"""Exact polynomial spans on the rank-five chart, Part III, sections 1.3, 4, 7.

python rank5_exact.py --max-degree 3
Uses the five chart variables a_0,a_1,a_2,beta,gamma, in that order.
Sparse integral row reduction represents spans over Q. No sampled points.
"""
import argparse
import itertools
import math

ZERO = (0, 0, 0, 0, 0)


def monomial(power=0, variable=None, coefficient=1):
    if not coefficient:
        return {}
    exponents = list(ZERO)
    exponents[0] = power
    if variable is not None:
        exponents[variable] += 1
    return {tuple(exponents): coefficient}


def add_scaled(target, source, factor):
    for mon, coefficient in source.items():
        updated = target.get(mon, 0) + factor * coefficient
        if updated:
            target[mon] = updated
        else:
            target.pop(mon, None)


def multiply(left, right):
    result = {}
    for a, x in left.items():
        for b, y in right.items():
            key = tuple(i + j for i, j in zip(a, b))
            result[key] = result.get(key, 0) + x * y
    return {k: v for k, v in result.items() if v}


def determinant(rows):
    result = {}
    for perm in itertools.permutations(range(3)):
        inversions = sum(perm[i] > perm[j] for i, j in itertools.combinations(range(3), 2))
        term = multiply(multiply(rows[0][perm[0]], rows[1][perm[1]]), rows[2][perm[2]])
        add_scaled(result, term, (-1) ** inversions)
    return result


def primitive(poly):
    if not poly:
        return {}
    divisor = math.gcd(*poly.values())
    if poly[max(poly)] < 0:
        divisor = -divisor
    return {key: value // divisor for key, value in poly.items()}


def insert(pivots, polynomial):
    """Cancel the largest remaining monomial by reversible rational row operations."""
    row = primitive(polynomial)
    while row:
        pivot = max(row)
        if pivot not in pivots:
            pivots[pivot] = row
            return
        old = pivots[pivot]
        scale, factor = old[pivot], row[pivot]
        row = {key: scale * val for key, val in row.items()}
        add_scaled(row, old, -factor)
        row = primitive(row)


def degree_one():
    cubics = [(monomial(i), monomial(i - 1, 1, i), monomial(variable=i+1) if i else {})
              for i in range(4)]
    quintics = [({}, monomial(j), monomial(j - 1, 1, j)) for j in range(6)]
    septics = [({}, {}, monomial(k)) for k in range(8)]
    rows = cubics + quintics + septics
    ambient, ideal = {}, {}
    for indices in itertools.combinations(range(len(rows)), 3):
        minor = determinant([rows[i] for i in indices])
        insert(ambient, minor)
        if sum(i < len(cubics) for i in indices) == 1:
            insert(ideal, minor)
    return list(ambient.values()), list(ideal.values())


def product_span(left_basis, right_basis):
    pivots = {}
    for left in left_basis:
        for right in right_basis:
            insert(pivots, multiply(left, right))
    return list(pivots.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-degree", type=int, default=3)
    options = parser.parse_args()
    if options.max_degree < 1:
        parser.error("--max-degree must be at least 1")
    ambient, ideal = degree_one()
    generators = ambient
    print("degree   ring   ideal   quotient")
    for m in range(1, options.max_degree + 1):
        if m > 1:
            ambient = product_span(ambient, generators)
            ideal = product_span(ideal, generators)
        print(f"{m:6d}{len(ambient):7d}{len(ideal):8d}{len(ambient)-len(ideal):11d}",
              flush=True)


if __name__ == "__main__":
    main()
