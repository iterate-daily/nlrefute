# Porting notes

Differences between `matlab/` and the Python package. The MATLAB behaviour is
described from reading the code; it was not executed for this port.

## Soundness problems in the original that were fixed

| MATLAB | Problem | Python |
| --- | --- | --- |
| `aBB.m` keeps a box only if its lower bound is within 0.001 of the upper bound | Boxes with a much lower bound, the ones that may hold a solution, are dropped, so "unsat" can be wrong | A box is dropped only when proved empty |
| `aBB.m`, `classification.m` treat a failed `fmincon` run as "infeasible" and a local optimum as a lower bound | Neither is implied | Rigorous tangent-plane bound |
| `aBB.m` reports "sat" when the objective is `<= 0`, ignoring the exit flag | The point may violate other constraints | Each witness is substituted into all constraints |
| `get_a.m` maximises Hessian row sums with a local solver and omits the absolute value on off-diagonal entries | alpha can be too small, so the relaxation may not be convex | Interval Hessian with scaled Gershgorin bound |
| `isConvex.m`, `isPolynomial.m` replace all variables by the first one | `x1*x2` is taken for `x1^2` (convex); `x1^2 - x2^2` for `0` | Exact semidefiniteness test, true total degree |
| `KVH.m` accepts any non-negative combination | This shows `f >= 0`, not `f > 0`; for `x^4 <= 0` on `[0, 1]` it means "unsat" although `x = 0` is a solution | A positive constant or a strict product is required |
| `KVH.m` trusts the LP exit flag | Wrong within LP tolerances: at degree 4 the floating-point LP is feasible for the lookup example in `mainForTest.m`, whose solution is `x = -360` | Exact rational certificate, else `unknown` |
| `classification.m` drops non-convex constraints in the mixed case | Harmless for "unsat", wrong for "sat" | All constraints are kept |
| `classification.m` removes trailing constant constraints | A false constant such as `1 <= 0` is lost | Constants are evaluated |
| `classification.m` initialises lower bounds to `-realmax` but looks for `realmin` | Missing lower bounds are never noticed | Unbounded variables are tracked as infinite |

## Other behavioural differences

* Any number of constraints is treated alike. MATLAB singles out the last one as
  the target `f` and proves `f > 0` on the rest.
* Strict and non-strict constraints are distinguished.
* Products in the hierarchy may include nonlinear constraints; `KVH.m` allows only
  linear ones. It is tried for every polynomial problem, not only for degree
  above 3, and at rising degrees instead of the input degree only.
* `KVH.m` scales all constraints by one constant from extra LPs. Here variables
  are mapped to `[-1, 1]` and each constraint is scaled on its own.
* alpha is chosen per variable, with the factor 1/2 that the convexity condition
  allows. MATLAB uses one alpha for all variables without that factor.
* Boxes are explored breadth first with no fixed limit of 10 iterations. The
  split variable is the one with the largest `|dc/dx_i| * width`, not the widest.
* A box may also be closed by its interval value or by a weighted combination of
  constraints.
* For unbounded variables MATLAB invents a range of half width 2 around a point
  and flags the result (`isReturnRange`). Here such a range is used only to look
  for solutions; the answer is never "unsat" because of it.
* Convex problems other than quadratic ones have no separate branch.
* Variables may have any name. MATLAB identifies them by the digit in `x1..x9`.
* `or` may occur anywhere, not only in the last constraint.
* Boxes are bounded in batches, on NumPy or PyTorch, not one at a time.
* Results are returned or printed, not appended to a fixed file.

## Not ported

* `sos.m`: a SOSTOOLS demo that was never connected. An SDP dependency would also
  need its own exact rounding step. The demo polynomial is used in the tests.
* `specialDealwith.m`, `mainForSpecial.m`: an unfinished experiment with `fix`,
  integer casts and a sine table. These functions are not supported.

## Notes on the 2018 data

* The converter that produced the MATLAB inputs reads `arctan2(a, b)` as
  `atan2(y=a, x=b)`. The queries look like Flyspeck inequalities, and Flyspeck
  puts x first: the [identity](https://arxiv.org/abs/2402.08032)
  `arccos(y) + arctan2(sqrt(1-y^2), y) = pi/2` only holds in that order. The
  default here follows the 2018 converter; `atan2_order="xy"` (CLI
  `--atan2-order xy`) selects the other reading.
* The 2018 log lists query 110 as "sat" at
  `(6.3504, 4, 6.3504, 6.3504, 4, 6.0689)`. The second constraint, which must be
  `<= 0`, is about `+0.07` there, so the point is not a solution.
