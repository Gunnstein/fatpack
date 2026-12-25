# Changelog

Earlier releases are described on the
[GitHub releases page](https://github.com/gunnstein/fatpack/releases).

## 0.8.4

### Changed results

- `find_reduced_compressive_stress` now reduces the whole stress range of
  fully compressive cycles (`Smax <= 0`) and returns `alpha*S`. Previously the
  formula for cycles crossing zero was used, which gave too small, and
  sometimes negative, stress ranges. **Damage calculated from data with fully
  compressive cycles will increase when `alpha < 1`**; recalculate results
  that depend on such cycles. Fully tensile cycles and cycles crossing zero
  are not affected
  ([#38](https://github.com/gunnstein/fatpack/pull/38), by @mh-masum6875).
- `find_reduced_compressive_stress` no longer truncates the result to integers
  when the stress ranges are given as an integer array.

### Other changes

- `find_reduced_compressive_stress` accepts scalars.
- Endurance curves no longer emit a divide-by-zero warning for stress ranges
  of zero. The endurance is infinite and the damage zero, as before.
- The documentation of `find_reduced_compressive_stress` states the formula
  for each type of cycle, and that `alpha` is the fraction of the compressive
  part that is kept.
