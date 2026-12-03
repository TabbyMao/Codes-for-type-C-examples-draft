# Type C worked examples

Open a terminal in the extracted directory containing `II`, `III` and `workbook.py`. The examples were checked using Python 3.12.14 and the pinned versions of NumPy, SciPy and SymPy in `requirements.txt`. On a machine with Python 3.12 and Bash, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python workbook.py all
```

The file `verified-workbook-output.txt` contains the complete expected output. Use `python workbook.py c2`, `c3`, `c4` or `c5` for a single rank, replacing the final argument. The rank-four fit reads the four supplied count files via their saved fit. To refit from all four inputs, run `(cd II && python analyse_iw.py && python sum_iw.py)`.

| Example | What the driver computes | Checkpoint |
| --- | --- | --- |
| C2 | The complex isotropic lines, twisted flag counts over the field of seven elements, the rank of the Dunkl recursion and a symbolic Gröbner basis | Two flag points in each of the two exceptional vertex rows, character trace −1, graded ranks 1, 2, 1 |
| C3 | A four-point flag locus, its eight twists, alcove multiplicities, two simple modules at equal half parameters | Traces 1, −1, 1, −1 in the displayed order; 12 alcoves; simple dimensions 26 and 1 |
| C4 | A fresh enumeration with A=I and B=diag(1,2,3,4) over the field of five elements, followed by the report's separate fitted Iwahori sums | 30 vertex records, 29 Iwahori types, 72 alcoves; the separate fitted total 296+6·48+192=776 uses the report's cohomological assumptions |
| C5 | Restricted Gram ranks at c=3/2 modulo 1000003; exact evaluation of the commuting matrices, two chart denominators and a numerator at (1,2,3,4,5) | 28 dimensions across 16 nonzero spherical degrees; ratios −1/4 and −1/3 |

## Run native computations

Each line starts from the extracted directory. The workbook explains how the input arguments enter the equations.

```bash
(cd II && python lattice_fast.py 3 7 vertex 1,1,1 1,2,3 8)
(cd II && python lattice_fast.py 3 7 iwahori 1,1,1 1,2,3)
(cd II && python lattice_fast2.py 4 5 1,1,1,1 1,2,3,4 workbook4)
(cd II && python dunkl.py 4 1/2 1/2)
(cd II && python dunkl.py 4 1/2 0)
(cd II && python hecke.py 4)
(cd II && python calibrated.py)
(cd II && python monodromy.py)
(cd II && python predict.py)
(cd II && python trinh_test.py 4)
(cd II && python trinh_endo.py)
(cd III && python sph1d.py 5 -1 1)
(cd III && python ray.py 5 '' 5 0,1,2)
(cd III && python snippets/s10_fdcrit_validation.py)
(cd III && python verify_chi5.py)
(cd III && python chart_demo.py)
(cd III && python sat_oneweight_demo.py)
(cd III && python snippets/s07_compare_m56.py)
(cd III && python normal/worked_sample.py)
(cd III/normal && python check_samples.py)
```

* The flag scripts in this list take both diagonal forms. The search bound in vertex mode is the last integer of the first line. The `workbook4` tag names the output cache for the fresh rank-four enumeration. Check that all products of corresponding diagonal entries are distinct and nonzero in the counting field. Twisted point counts and their character projections give Frobenius traces.
* `dunkl.py` takes rank, pair-reflection parameter and sign-change parameter. `hecke.py` takes maximum rank and examines three fixed sign specializations. Different default primes occur in different algorithms. The Hecke trace radical uses 10007; the Dunkl script uses 1000003.
* For `sph1d.py`, pass rank, sign on one coordinate reflection, shift M in that order. In this family the Cherednik parameters both equal M+1/2. A ray calculation transports base standard-module coefficients under a stated hypothesis. `verify_chi5.py` checks the resulting arithmetic for six shifts. To compare its 321 positive-shift multiplicities directly with the report's Appendix A.1, pass the quoted path to the report PDF; Poppler's `pdftotext` must be installed for that option.
* The final five commands check rank-five chart determinants, one sampled saturation calculation, the stored weight tables for m=5,6, and a rational point on the normalization chart. The two cited chart tests use exact rational polynomial coefficients and arithmetic; interpolation and saturation tests in other scripts use finite fields. The workbook identifies the arithmetic of each example.
* The historical `REPLAY.md` identifies the prerequisites, input order, script reconstruction and computational resource demands of the larger runs. The `logs/` directory holds earlier replay logs, including Singular output. To repeat these Gröbner-basis and normalization computations, install Singular with its standard libraries (the supplied earlier replay used version 4.4.1). Run its chart-specific drivers from `III/normal`, for instance `Singular -q p23_step1.sing`. Inspect `REPLAY.md` sections 6–7 for prerequisites and the remaining drivers. For these new examples the rational sample and Python arithmetic were rechecked; the Singular computations are documented by those earlier logs.
* `II/`, `III/`, `tables/`, `logs/`, `worked_example.py`, the pinned requirements and `REPLAY.md` are from the supplied replay. Some helper routines in that replay reconstruct omitted source fragments. The new workbook adds `workbook.py`, this guide and its expected driver output.

## Independent rational computations in rank five

```bash
python rank5_exact.py --max-degree 6
python rank5_gram_exact.py --shift 1
python rank5_gram_exact.py --shift 2
python rank5_gram_exact.py --shift 3
```

The first script needs only the Python standard library. It constructs the five-variable determinant polynomials on the report's dense chart, then takes exact ranks of all degree-m products using sparse integral elimination over the rationals. The Gram commands use the environment described at the top and the bundled `III/dunkl.py` and `III/sph1d.py`. They use integer arithmetic for the lower-half orbit-sum Gram ranks and the report's exact finite-dimensionality test with sl2 symmetry to identify the full totals.

The generated coordinate algebra has dimensions 56, 429, 1734, 5072, 12174, 25543 in degrees 1 through 6. The ideal generated by the one-cubic determinants has dimensions 28, 254, 1132, 3542, 8932, 19460. Identifying global sheaf sections requires the extra geometric hypotheses and tests discussed in the workbook. The Gram computations at shifts 1, 2 and 3 give exact spherical totals 28, 254 and 1132 independently of ray transport. Check the complete expected values in `verified-exact/`. Use `--max-degree 3` for a shorter first run. Both exact scripts and these verification logs supplement the earlier replay.
