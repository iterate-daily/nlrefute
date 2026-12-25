# Algorithms

A problem is a conjunction of constraints `c_j(x) <= 0` or `c_j(x) < 0` over
`x in R^n`. Disjunctions are expanded; the problem is unsat when every branch is.
For each branch the dispatcher runs these steps and stops at the first answer:

1. LP on the linear constraints
2. aggregated minimum, if all constraints are linear or convex quadratic
3. search for a feasible point
4. Handelman hierarchy, if all constraints are polynomial
5. alpha-BB branch and bound

Decimals in text input are read as exact rationals. A SymPy `Float` or Python
float stands for the binary number it stores.

## Product certificates (linear and Handelman/KVH)

Let `g_j = -c_j`, so `g_j >= 0` on the feasible set. For a degree bound `D`,
take all products `g^a = prod_j g_j^(a_j)` of total degree at most `D` and solve

```
find   lambda_a >= 0
with   sum_a lambda_a g^a = 0          identically, coefficient by coefficient
       sum_{a in S} lambda_a = 1
```

`S` holds the empty product `1` and the products of strict constraints only. On
the feasible set each product is `>= 0` and those in `S` are `> 0`, so the sum
would be positive and zero at once: the feasible set is empty.

* For linear constraints and `D = 1` this is Farkas' lemma (Motzkin's
  transposition theorem with strict constraints), which is complete.
* For a polynomial `f` and a compact polytope `{g >= 0}` with non-empty interior,
  Handelman's theorem says that `f > 0` on the polytope implies
  `f = sum lambda_a g^a` for some degree. Moving `f` to the other side gives the
  form above. The degree needed is not known in advance, so the hierarchy is
  climbed until `--max-degree` (default: highest input degree plus 2, at least 4).
* Nonlinear constraints take part in the products too, as in Krivine's and
  Vasilescu's more general statements.

**Exact reconstruction.** HiGHS returns a vertex in floating point. Its support
is kept, the multipliers are recomputed by solving the linear system on that
support over the rationals, and the result is accepted only if all multipliers
are non-negative. `ProductCertificate.verify()` then expands the identity with
SymPy over `QQ`, independently of the code that found it. If reconstruction
fails, the LP outcome is not used as evidence.

## Convex quadratic systems

A numerical minimiser of `max_j c_j` yields multipliers `mu >= 0`. They are
rounded to rationals, and the minimum over `R^n` of the convex quadratic
`sum_j mu_j c_j` is computed exactly by completing squares. A positive minimum
proves unsatisfiability without any bounds on the variables.

## alpha-BB

On a box `[lb, ub]` each constraint is replaced by the underestimator

```
U_j(x) = c_j(x) + sum_i alpha_ji (lb_i - x_i)(ub_i - x_i)
```

The added term is `<= 0` in the box and adds `2 alpha_ji` to the i-th diagonal
entry of the Hessian. `U_j` is convex if (scaled Gershgorin, `d = ub - lb`)

```
alpha_ji >= max(0, -1/2 (h_ii.lo - sum_{k != i} max|h_ik| d_k / d_i))
```

where `[h_ik.lo, h_ik.hi]` encloses the second derivative on the box.

**Enclosures.** Value, gradient and Hessian are propagated together through the
expression graph in interval arithmetic (`jets.py`). Endpoints are rounded
outward. No optimiser is involved in bounding alpha.

**Lower bound.** Minimising `U_j` numerically would give a value close to the
minimum, not a bound. Instead a tangent plane at any point `p` of the box is used:
since `U_j` is convex, `U_j(x) >= U_j(p) + grad U_j(p) (x - p)`, and the minimum of
the right side over the box has a closed form. `p` is an approximate minimiser, so
little is lost. For several constraints, a non-negative combination of their
tangent planes is bounded the same way; its weights are found heuristically and
need no trust.

A box is closed when one of these holds, evaluated in interval arithmetic:

* a constraint value is positive on the whole box, or the constraint is undefined
  on all of it
* the tangent bound of one constraint is positive
* the tangent bound of the weighted combination is positive

Otherwise it is bisected and the children are examined, level by level.

**Certificate.** The tree is stored as the split decisions plus the tangent
points and weights of the leaves. `BoxCertificate.verify()` derives the root box
from the constraints again, replays the splits, and re-proves every leaf. It
shares the interval code with the search, but takes elementary functions from
mpmath at 80 bits (rounded outward) where the search uses NumPy or torch.

### Backends

The interval code, the jets and the box tests are written once, against the array
functions listed in `backend.py`, and run on NumPy arrays or float64 torch tensors.
Boxes and certificates are kept in NumPy arrays; each batch is copied to the
device, bounded, and the outcome copied back.

No rounding mode is ever changed. A result of `+ - * /` is rounded to nearest,
so the neighbouring float in the outward direction is a bound. This needs
correctly rounded float64 operations that keep subnormal numbers:

| | NumPy | torch, CPU | torch, CUDA |
| --- | --- | --- | --- |
| `+ - * /` | IEEE-754 | IEEE-754 | IEEE-754 according to NVIDIA's documentation; not tested by the author |
| `sqrt` | bound proved by squaring | same | same |
| next float | `nextafter` | integer step on the bit pattern | same as on the CPU |
| elementary functions, search | NumPy, widened by 8 ulps | torch, widened by 8 ulps | same as on the CPU |
| elementary functions, rigorous check | mpmath | mpmath (values copied to the CPU) | same as on the CPU |

Details that matter for torch:

* The square root of torch is not correctly rounded on x86, where it comes from
  Intel MKL. The library value is therefore only a proposal: it is widened by a few
  ulps and accepted as a bound if its square, rounded outward, confirms it.
  Otherwise a trivial bound is used.
* Reciprocals are computed as array / array. For a division by a plain number torch
  may multiply by the rounded reciprocal, which is not correctly rounded.
* Operations run one by one. `torch.compile` is not used, because fusing a product
  and a sum into one rounding would break the exact error term used in additions.
* `get_backend` compares these operations bit by bit with NumPy on a few thousand
  numbers and refuses the device if they differ. This is a safeguard, not a proof.

The 8 ulp margin is an assumption about the maths library, not a guarantee. The
search therefore proves nothing by itself, on any backend. `refute` reports
`certified` only after `BoxCertificate.verify()` has re-proved every leaf on NumPy
and mpmath; otherwise the answer is `numeric`. `verify(backend="torch")` performs
the rigorous check on torch instead. On the CPU its bounds are tested to be
bitwise equal to those of NumPy, except for the last bits of square roots. `refute` does not use it.

### Root box

**Bounds.** The root box comes from single-variable linear constraints and from
isolating terms `a x_i^k` in the others. Without a finite box only the
whole-region interval test applies, and the usual answer is `unknown`.

## Feasible points

Samples and local minimisation (SLSQP) of the largest constraint value propose
points, which are also snapped to nearby simple rationals and bounds. A point is
accepted after substitution in exact arithmetic (polynomials) or interval
arithmetic (everything else).

## Partial functions

* A point where a root or logarithm is undefined does not satisfy the constraint.
* Division by an interval containing zero yields the whole line, so a pole never
  closes a box. SMT-LIB makes `x/0` an arbitrary value, which this respects.
* SymPy simplifies while expressions are built (`x/x` becomes `1`, `sqrt(x)^2`
  becomes `x`), so points at which only the unsimplified form is undefined are
  treated as defined.
