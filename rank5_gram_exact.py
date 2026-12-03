"""Exact orbit-sum Gram ranks for the report's rank-five sign-change character.

Place next to rank5_exact.py and the III/ directory. Uses the report's integer
divided differences, no modular ranks. --shift M means kappa=d=M+1/2.
The default computes the independent lower half of a finite-dimensional string.
"""
import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "III"))
from dunkl import divdiff, divdiff_minus
from sph1d import monos
from rank5_exact import insert


def doubled_columns(monomials, target, twice_c):
    """Columns of 2 D_0. Keep exact signed integers in the odd-character twist."""
    columns = []
    for exponent in monomials:
        coefficients = defaultdict(int)
        if exponent[0]:
            lowered = (exponent[0] - 1,) + exponent[1:]
            coefficients[lowered] += 2 * exponent[0] + 2 * twice_c * (exponent[0] % 2)
        for j in range(1, len(exponent)):
            for divided_difference in (divdiff, divdiff_minus):
                for key, value in divided_difference(exponent, 0, j):
                    coefficients[key] -= twice_c * value
        columns.append([(target[key], v) for key, v in coefficients.items() if v])
    return columns


def apply_row(row, columns):
    return [sum(row[i] * v for i, v in col) for col in columns]


def lower_gram(shift, highest):
    n = 5
    twice_c = 2 * shift + 1
    odd = (1,) * n
    mid_parity = (0,) + odd[1:]
    norm = math.prod(1 + twice_c - twice_c*r for r in range(n))
    prev = [odd]
    rows = {odd: [norm]}
    ranks = [int(norm != 0)]
    print("level   polynomial_degree   exact_rank")
    print(f"{0:5d}{n:20d}{ranks[-1]:13d}", flush=True)
    for level in range(1, highest + 1):
        source = monos(odd, level)
        middle = monos(mid_parity, level)
        previous_index = {v: i for i, v in enumerate(prev)}
        high_cols = doubled_columns(source, {v: i for i, v in enumerate(middle)}, twice_c)
        low_cols = doubled_columns(middle, previous_index, twice_c)
        orbits = defaultdict(list)
        for i, exponent in enumerate(source):
            orbits[tuple(sorted(exponent, reverse=True))].append(i)
        new_rows, pivots = {}, {}
        for dominant in orbits:
            lowered = (dominant[0] - 2,) + dominant[1:]
            order = sorted(range(n), key=lambda i: -lowered[i])
            sorted_lowered = tuple(lowered[i] for i in order)
            old_row = rows[sorted_lowered]
            row = [old_row[previous_index[tuple(v[i] for i in order)]] for v in prev]
            result = apply_row(apply_row(row, low_cols), high_cols)
            new_rows[dominant] = result
            # Sum columns in each orbit. Summing also over the row orbit
            # multiplies its row by a positive orbit size and preserves rank.
            coefficients = [sum(result[i] for i in indices) for indices in orbits.values()]
            insert(pivots, {j: c for j, c in enumerate(coefficients) if c})
        prev, rows = source, new_rows
        ranks.append(len(pivots))
        print(f"{level:5d}{n+2*level:20d}{len(pivots):13d}", flush=True)
    return ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shift", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--max-level", type=int)
    options = parser.parse_args()
    # Lowest spherical Euler weight is -15*M for n=5.
    final_level = 15 * options.shift
    middle = final_level // 2
    maximum = middle if options.max_level is None else options.max_level
    if maximum < 0:
        parser.error("--max-level must be nonnegative")
    ranks = lower_gram(options.shift, maximum)
    if maximum >= middle:
        lower = ranks[:middle+1]
        total = 2*sum(lower) - (lower[-1] if final_level % 2 == 0 else 0)
        print("total by finite-dimensional sl2 symmetry:", total)


if __name__ == "__main__":
    main()
