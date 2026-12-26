<a href="https://github.com/gunnstein/fatpack/"><img src="https://raw.githubusercontent.com/gunnstein/fatpack/master/docs/logo/fatpack_logo.svg" width="320" alt="fatpack"></a>

# fatpack

[![PyPI](https://img.shields.io/pypi/v/fatpack.svg)](https://pypi.org/project/fatpack/)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/fatpack.svg)](https://anaconda.org/conda-forge/fatpack)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.7246500.svg)](https://doi.org/10.5281/zenodo.7246500)

Python package for fatigue analysis of data series. The package
requires Python 3.11 or later and `numpy`.

## Features

- Rainflow cycle counting: reversals, cycles, residue handling, ranges
  and means (`find_rainflow_ranges`, `find_rainflow_cycles`, ...).
- Cycles in time order for crack growth with load interaction
  (`find_rainflow_ranges` with `sort_by`, `find_peak_valley_cycles`).
- Rainflow matrices and range counts (`find_rainflow_matrix`,
  `find_range_count`).
- Racetrack filtering of small cycles (`find_reversals_racetrack_filtered`).
- Linear, bilinear and trilinear endurance (S-N) curves, with Miner's
  damage summation (`LinearEnduranceCurve`, `BiLinearEnduranceCurve`,
  `TriLinearEnduranceCurve`).
- Mean stress correction (Walker, Smith-Watson-Topper, Morrow, Goodman)
  and reduction of compressive stress ranges.

To derive endurance (S-N) curves from fatigue test data, see the companion
package [fatfit](https://github.com/gunnstein/fatfit), which returns fitted
curves as fatpack endurance curve objects.

## Installation

Install from the Python Package Index,

```
pip install fatpack
```

from conda-forge,

```
conda install --channel=conda-forge fatpack
```

or the latest development version from GitHub:

```
pip install git+https://github.com/gunnstein/fatpack.git
```

## Usage

The package provides functionality for rainflow cycle counting, defining
endurance curves, mean and compressive stress range correction
and racetrack filtering. The code example below shows how fatigue damage
can be calculated:

```python
import numpy as np
import fatpack


# Assume that `y` is the data series, we generate one here
y = np.random.normal(0., 30., size=10000)

# Extract the stress ranges by rainflow counting
S = fatpack.find_rainflow_ranges(y)

# Determine the fatigue damage, using a trilinear fatigue curve
# with detail category Sc, Miner's linear damage summation rule.
Sc = 90.0
curve = fatpack.TriLinearEnduranceCurve(Sc)
fatigue_damage = curve.find_miner_sum(S)
```

An example is included ([example.py](https://github.com/gunnstein/fatpack/blob/master/example.py)) which extracts rainflow cycles,
generates the rainflow matrix and compares the stress range spectrum
with an endurance curve, see the figure below. The example is a good place to start to get
into the use of the package. It needs `matplotlib` for the plots.

[![Rainflow example](https://raw.githubusercontent.com/gunnstein/fatpack/master/example.png)](https://github.com/gunnstein/fatpack/)

Additional examples are found in the [examples folder](https://github.com/gunnstein/fatpack/tree/master/examples): Jupyter notebooks on rainflow matrices, DNV RP-C203 endurance curves and racetrack filtering.

### Which counting method to use

| Function | Pairing | Order of the cycles | Use for |
| --- | --- | --- | --- |
| `find_rainflow_ranges` | Rainflow | As they close, the largest come last | Miner's damage sum and crack growth without load interaction, where the order does not matter |
| `find_rainflow_ranges` with `sort_by="peak"` or `"valley"` | Rainflow, the same cycles | By the index of the peak or valley | Retardation models (e.g. Wheeler, Willenborg, Huang-Moan), which need the cycles in the order they occur |
| `find_peak_valley_cycles` | Each peak with the neighbouring valley in time | By time | Models which need each peak with the valley that follows (or precedes) it |

Peak-valley counting is not a rainflow count. A small cycle within a large
range splits the large range in two, so large ranges are underestimated unless
small cycles are filtered out first with the argument `h`. The ranges and means
of the peak-valley cycles are given by `find_peak_valley_ranges`.

By default, `find_rainflow_ranges` takes the data series as repeating. If it is
not, use `residue="half"` to count the ranges in the residue as half cycles, as
in ASTM E1049. The count of each range is then also returned and must be
included in the damage sum:

```python
S, counts = fatpack.find_rainflow_ranges(y, residue="half")
fatigue_damage = curve.find_miner_sum(np.column_stack((S, counts)))
```

`find_peak_valley_cycles` never takes the data series as repeating.

The example below has an underload before an overload:

```python
import numpy as np
import fatpack

y = np.array([10., 100., -50., 200., 10., 100., 10.])

S, Sm, rainflow_ix = fatpack.find_rainflow_ranges(
    y, k=2**16, return_means=True, sort_by="peak", return_index=True)
Smax, Smin = Sm + S/2., Sm - S/2.
peak_valley, peak_valley_ix = fatpack.find_peak_valley_cycles(
    y, k=2**16, return_index=True)
```

| Peak at index | Rainflow, sorted by peak | Peak-valley |
| --- | --- | --- |
| 1 | (10, 100) @ (6, 1) | (100, -50) @ (1, 2) |
| 3 | (200, -50) @ (3, 2) | (200, 10) @ (3, 4) |
| 5 | (10, 100) @ (4, 5) | (100, 10) @ (5, 6) |

The cycles are given as (start, destination) @ (indices in `y`). Rainflow
counting pairs the overload 200 with the earlier underload -50, while
peak-valley counting pairs it with the valley that follows. The first rainflow
cycle starts at the end of the series and closes in the next repetition, so its
start index is larger than its destination index.

## Support

Please [open an issue](https://github.com/gunnstein/fatpack/issues/new)
for support.

## Contributing

Please contribute using [GitHub flow](https://docs.github.com/en/get-started/using-github/github-flow).
Create a branch, add commits, and
[open a pull request](https://github.com/gunnstein/fatpack/compare/).

Run the tests from the repository root with

```
python -m unittest discover
```

## Citation

If you use fatpack in your work, please cite it as:

```bibtex
@software{froseth_fatpack,
  author    = {Fr{\o}seth, Gunnstein T.},
  title     = {fatpack: Fatigue analysis in Python},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.7246500},
  url       = {https://doi.org/10.5281/zenodo.7246500}
}
```

This DOI covers all versions. To cite the exact version you used, take its
DOI from the [Zenodo page](https://doi.org/10.5281/zenodo.7246500).

fatpack also benefits from the work of its
[contributors](https://github.com/gunnstein/fatpack/graphs/contributors).

## License

fatpack is released under the [ISC license](LICENSE).
