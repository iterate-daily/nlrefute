# Changelog

## Unreleased

### Added

- `backend` and `device` options (`--backend`, `--device`): the alpha-BB search can
  run on PyTorch tensors, with PyTorch as the optional extra `torch`. CUDA uses the
  same code path but has not been run on GPU hardware.
- `batch_size` option (`--batch-size`) for the number of boxes bounded at a time.
- `BoxCertificate.verify` accepts a backend; the default is NumPy.
- Benchmark of the per-box loop against batched NumPy and torch.

### Fixed

- Soundness: a product of two tiny numbers that underflows to zero was enclosed by
  an interval that did not contain it (`1e-200 * 1e-200` gave `2.2e-308`).
- Soundness: the rigorous lower bound of `exp(t)` was too large for `t` between
  709.7 and 709.79, just below overflow.

### Changed

- Square root bounds are proved by squaring them, because the square root of torch
  is not correctly rounded on x86 (Intel MKL).
- The benchmark on the 2018 queries was measured again after these fixes. No answer
  changed between `sat` and `unsat`; a few queries near the time limit changed
  between certified, numeric and undecided.

## 0.1.0

- Python port of the 2018 MATLAB prototype: linear, convex quadratic,
  Handelman/KVH and alpha-BB refutation with checkable certificates.
