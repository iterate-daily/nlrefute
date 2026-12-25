# Original MATLAB prototype (2018)

Reference implementation of the algorithms in this repository, kept unmodified
except that a home directory in two paths was replaced by `/path/to`.
It needs the Symbolic Math Toolbox and the Optimization Toolbox; `sos.m` also
needs SOSTOOLS. It is not maintained and has known soundness problems, listed in
[docs/porting-notes.md](../docs/porting-notes.md). Use the Python package instead.

| File | Role |
| --- | --- |
| `main.m`, `classification.m` | parse a constraint list, classify it, dispatch |
| `KVH.m` | Krivine-Vasilescu-Handelman LP |
| `aBB.m`, `convexRelaxation.m`, `get_a.m`, `splitRectangle.m`, `getInitialPoint.m` | alpha-BB branch and bound |
| `isConvex.m`, `isPolynomial.m`, `myCon1.m`, `myFun1.m`, `myFun2.m` | helpers |
| `sos.m` | SOSTOOLS demo, never wired in |
| `mainFor*.m`, `mainKVH.m`, `scriptForKVH.m`, `specialDealwith.m`, `TestScript.m` | experiments |
| `59` | a Flyspeck-style inequality used as input |

The paths in `main.m` and `mainForFile.m` need to be adapted before use.
