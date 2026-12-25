# nlrefute

[![CI](https://github.com/iterate-daily/nlrefute/actions/workflows/ci.yml/badge.svg)](https://github.com/iterate-daily/nlrefute/actions/workflows/ci.yml)

Tries to prove that a set of nonlinear constraints over the real numbers has no
solution, and returns a certificate that can be checked separately.

SMT solvers often time out on nonlinear real arithmetic, in particular on
queries with high-degree polynomials or functions such as `sin` and `atan2`.
Symbolic execution of floating-point programs produces many of these, and
each infeasible path that is not recognised as `unsat` costs time. nlrefute
applies numeric optimisation to such queries and then checks the outcome
rigorously.

## Methods

**Linear programming.** Linear constraints are refuted by a Farkas combination:
non-negative multipliers under which the constraints add up to a contradiction.

**Handelman / KVH hierarchy.** For polynomial constraints `g_j(x) >= 0`, an LP
looks for multipliers `lambda_a >= 0` with

```
lambda_0 + sum_a lambda_a * prod_j g_j(x)^a_j  ==  0,    lambda_0 > 0
```

as an identity between polynomials, for products up to degree D. The left side is
positive on the feasible set, so that set must be empty.

**alpha-BB branch and bound.** On a box `[lb, ub]`, each constraint `f(x) <= 0` is
replaced by the convex underestimator

```
f(x) + sum_i alpha_i (lb_i - x_i)(ub_i - x_i),
alpha_i >= max(0, -1/2 (h_ii.lo - sum_{j != i} max|h_ij| d_j/d_i)),   d = ub - lb
```

where `h` encloses the Hessian on the box. If its lower bound is positive the box
is empty; otherwise the box is split.

Convex quadratic systems have a shortcut, and a local search looks for solutions.
Details are in [docs/algorithms.md](docs/algorithms.md).

## Install

Python 3.10 or later; depends on NumPy, SciPy and SymPy.

```sh
pip install git+https://github.com/iterate-daily/nlrefute
```

PyTorch is optional and only needed for the `torch` backend:

```sh
pip install "nlrefute[torch] @ git+https://github.com/iterate-daily/nlrefute"
```

## Example

Can the truncated Taylor series of `sqrt(1 + x)` reach 1.5 on `[0, 1]`?

```console
$ cat examples/square_root.txt
# Truncated Taylor series of sqrt(1 + x) on [0, 1]: can it reach 1.5?
0 <= x
x <= 1
1 + 0.5*x - 0.125*x^2 + 0.0625*x^3 - 0.0390625*x^4 >= 1.5

$ nlrefute examples/square_root.txt --certificate
unsat
confidence: certified
method: handelman
certificate: 0 == sum of the following terms, each >= 0 on the feasible set:
  1
  36/13 * (1 - x)
  128/13 * (-5*x**4/128 + x**3/16 - x**2/8 + x/2 - 1/2)
  15/13 * (1 - x)**2
  2/13 * (x) * (1 - x)**2
  5/13 * (x)**2 * (1 - x)**2
time: 0.032 s
```

From Python:

```python
import sympy as sp
from nlrefute import refute

x, y = sp.symbols("x y", real=True)
r = refute([x**3 + y * sp.sin(x) + 2 <= 0, x**3 <= y], bounds={x: (-1, 1), y: (-1, 1)})
r.status, r.confidence, r.method  # ('unsat', 'certified', 'alphabb')
r.certificate.verify()  # True

r = refute("x^2 + y^2 <= 4, x*y >= 1.9")
r.status, r.witness  # 'sat' and a rational point
```

Text input is a list of constraints separated by commas, semicolons or newlines.
A bare expression `e` means `e <= 0`. `and`, `or`, `not` and the usual functions
are understood, and so are the `FLOAT_a` names of the original tool. Files in a
subset of SMT-LIB 2 are detected automatically. See `nlrefute --help` for options.

## Backends

alpha-BB bounds many boxes at once. The same code runs on NumPy arrays (default)
and on PyTorch tensors:

```python
refute(constraints, backend="torch", device="cuda")  # device defaults to "cpu"
```

```sh
nlrefute query.smt2 --backend torch --device cuda --batch-size 8192
```

* **CUDA has not been tested.** `device="cuda"` uses the same code path as the
  torch CPU backend, which is tested in CI. The author had no GPU, so it has never
  been run or benchmarked on GPU hardware.
* Only float64 is used. A device without it, such as Apple's `mps`, is refused, and
  so is one whose basic arithmetic differs from NumPy's in a short self-test.
* The backend is used for the search only. The final re-check always runs on NumPy
  and mpmath on the CPU, so `certified` does not depend on torch or a GPU.
* The other methods (linear, convex, Handelman) do not use the backend.

[docs/algorithms.md](docs/algorithms.md#backends) explains how rounding is handled.

### Batch benchmark

Boxes bounded per second by the search kernel, on random boxes of two synthetic
problems:

| Problem | Boxes | Per-box loop | Batched NumPy | Batched torch (CPU) |
| --- | --- | --- | --- | --- |
| polynomial (3 variables) | 1 | 290 | 300 | 85 |
| polynomial (3 variables) | 16 | 330 | 4,500 | 1,300 |
| polynomial (3 variables) | 256 | 370 | 44,000 | 17,000 |
| polynomial (3 variables) | 4,096 | 390 | 100,000 | 80,000 |
| polynomial (3 variables) | 16,384 | 390 | 100,000 | 81,000 |
| transcendental (4 variables) | 1 | 900 | 920 | 250 |
| transcendental (4 variables) | 16 | 550 | 4,400 | 1,300 |
| transcendental (4 variables) | 256 | 490 | 46,000 | 17,000 |
| transcendental (4 variables) | 4,096 | 500 | 120,000 | 81,000 |
| transcendental (4 variables) | 16,384 | 490 | 120,000 | 82,000 |

Seconds for the whole search (without the final re-check) on three of the 2018
queries, 512 boxes at a time:

| Query | Boxes | Per-box loop | Batched NumPy | Batched torch (CPU) |
| --- | --- | --- | --- | --- |
| 756 | 23 | 0.14 | 0.06 | 0.24 |
| 124 | 871 | 24.88 | 0.54 | 1.58 |
| 344 | 777 | 22.18 | 0.52 | 1.51 |

Apple M4 Pro CPU, one thread, NumPy 2.5.5, torch 2.16.0, best of 5 (kernel) or 2
(search; 4 for query 124) runs. Other programs were running on the machine, so
small differences mean little. The per-box loop is the same NumPy code called with one box at a time;
it shows the cost of not batching array code, not the speed of a compiled solver.
On this CPU torch was slower than NumPy in every batched case. No GPU was measured.

The numbers come from [benchmarks/backends.py](benchmarks/backends.py).

## Soundness

**Constraints are interpreted over the real numbers, not in IEEE-754 semantics.**
An `unsat` answer says nothing about rounding, overflow or NaN in a program.

`confidence` separates two kinds of answer:

| Answer | `certified` means | `numeric` means |
| --- | --- | --- |
| `unsat`, linear / Handelman | multipliers are rational, and the identity and signs were checked exactly | not used: without an exact certificate the answer is `unknown` |
| `unsat`, convex quadratic | the minimum of the combined quadratic was computed exactly | not used |
| `unsat`, alpha-BB | alpha comes from interval Hessians, and every leaf was re-proved with outward rounding | the tree was found, but the rigorous re-check failed or ran out of time |
| `sat` | the witness satisfies all constraints in exact or interval arithmetic | zero lies within the rounding error of some constraint |

Certified alpha-BB results rely on IEEE-754 rounding of the basic operations and
on mpmath being accurate to double precision when it computes at 80 bits. All
results rely on SymPy for exact arithmetic and simplification. There is no
formally verified checker.

## Limitations

* `unknown` is a normal answer. The methods are incomplete, and both scale badly
  with the number of variables.
* alpha-BB needs bounds on all variables, given or implied.
* Problems that are infeasible by a very small margin, or only touch the
  boundary, are usually out of reach for alpha-BB.
* Sums of squares are not implemented.
* Integer, rounding and array operations are not supported.

## Benchmark

50 SMT-LIB queries on which a solver had timed out in 2018. They look like
Flyspeck inequalities: 6 to 9 bounded variables, polynomials of high degree,
roots and `arctan2`. The queries are not included in this repository.

| Limit per query | Engine | unsat certified | unsat numeric | sat certified | undecided |
| --- | --- | --- | --- | --- | --- |
| 30 s | nlrefute | 21 | 15 | 7 | 7 |
| 30 s | z3 5.5.0 | 0 | 0 | 0 | 50 |
| 120 s | nlrefute | 39 | 3 | 7 | 1 |
| 120 s | z3 5.5.0 | 0 | 0 | 0 | 50 |

Apple M4 Pro, NumPy backend, 7 queries at a time, one thread each. With the 120 s
limit the median time of a certified answer was 22 s. Numeric answers are those
whose rigorous re-check did not finish within the limit. Queries that finish close
to the limit can change column from run to run, depending on the load of the machine.

How to read this:

* z3 rejects the original files, because they use `^` under `QF_NRA` and the
  non-standard functions `arctan2` and `arccos`. It was given the files without
  the `set-logic` line and with both functions uninterpreted, a weaker problem.
  48 of the 50 queries contain `arctan2`, which z3 does not support, so this is
  not a like-for-like comparison. Solvers built for such functions, such as dReal,
  were not measured.
* `arctan2(a, b)` is read as `atan2(y=a, x=b)`, as in 2018. With the arguments
  swapped, as in Flyspeck, the seven `sat` answers disappear: at 120 s nlrefute
  gives 39 certified and 3 numeric `unsat`, and 8 undecided.

Per-query results are in [benchmarks/results](benchmarks/results), produced by
[benchmarks/run_queries.py](benchmarks/run_queries.py).

## Background

This began as graduate research in 2017-2018 on helping an SMT solver conclude
`unsat` for constraints from floating-point symbolic execution with KLEE. It was
originally a MATLAB prototype, which is kept under [matlab/](matlab/). The Python
version fixes several soundness problems of the prototype;
[docs/porting-notes.md](docs/porting-notes.md) lists all differences.

## References

* C. S. Adjiman, S. Dallwig, C. A. Floudas, A. Neumaier. A global optimization
  method, αBB, for general twice-differentiable constrained NLPs - I. Theoretical
  advances. *Computers & Chemical Engineering* 22(9):1137-1158, 1998.
* C. S. Adjiman, I. P. Androulakis, C. A. Floudas. A global optimization method,
  αBB, for general twice-differentiable constrained NLPs - II. Implementation and
  computational results. *Computers & Chemical Engineering* 22(9):1159-1179, 1998.
* D. Handelman. Representing polynomials by positive linear functions on compact
  convex polyhedra. *Pacific Journal of Mathematics* 132(1):35-62, 1988.
* J.-L. Krivine. Anneaux préordonnés. *Journal d'Analyse Mathématique*
  12:307-326, 1964.
* F.-H. Vasilescu. Spectral measures and moment problems. In *Spectral Analysis
  and its Applications*, Theta, 2003.

## Licence

[MIT](LICENSE)
