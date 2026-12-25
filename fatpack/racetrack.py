# -*- coding: utf-8 -*-
"""
Implementation of the racetrack amplitude filter. The implementation is
based on the following resources:

    `H. O. Fuchs et al. Shortcuts in cumulative damage analysis.
    SAE Automobile engineering meeting paper 730565. (1973)`

    `H. Wu et. al. Validation of the multiaxial racetrack amplitude filter.
    International Journal of Fatigue, 87 (2016) 167–179`

"""
import numpy as np
from .rainflow import find_reversals

__all__ = ["racetrack_filter", "find_reversals_racetrack_filtered"]

# Number of points `racetrack_filter` converts to python floats at a time.
_CHUNK_SIZE = 2**16


def racetrack_filter(reversals, h):
    """Racetrack filter for accelerated fatigue testing.

    The racetrack amplitude filter removes low amplitude cycles from
    the reversals without altering the sequence of the remaining
    cycles. The racetrack filter therefore allows to accelerate
    variable amplitude fatigue testing by removing low amplitude
    cycles which does not significantly affect the overall fatigue
    damage and at the same time preserves sequence effects inherent in
    the original sequence.

    Arguments
    ---------
    reversals : 1darray
        An 1D-array of reversals.
    h : float
        Racetrack width, cycles with range lower than width are
        filtered out.

    Returns
    -------
    signal : 1darray
        Signal after applying racetrack filter.
    indices : 1darray
        Indices of racetrack filtered signal.

    """

    y = reversals
    n = y.size
    keep = np.zeros(n, dtype=bool)
    if n > 0:
        # The first and last points are always kept.
        keep[0] = keep[-1] = True
        r = float(h) / 2.
        yc = float(y[0])  # Center of the racetrack
    # Looping over python floats is much faster than looping over the array,
    # convert one chunk at a time to limit the memory use.
    for start in range(1, n-1, _CHUNK_SIZE):
        stop = min(start + _CHUNK_SIZE, n-1)
        ix = []
        for i, yi in enumerate(y[start:stop].tolist(), start):
            dy = yi - yc
            if dy > r:
                yc = yi - r
                ix.append(i)
            elif dy < -r:
                yc = yi + r
                ix.append(i)
        keep[ix] = True
    ix = np.flatnonzero(keep)
    return y[ix], ix


def find_reversals_racetrack_filtered(y, h, k=2**12):
    """Return racetrack filtered reversals and indices in `y`.

    The data points in the dataseries `y` are classified into `k`
    constant sized intervals and then peak-valley filtered to yield
    the successive extremas of the dataseries `y`. The reversals are
    then filtered with the racetrack amplitude filter and then
    peak-valley filtered again to find the racetrack filtered
    reversals.

    Arguments
    ---------
    y : 1darray[float]
        Dataseries containing the signal to find the reversals for.
    h : float
        Racetrack width, cycles with range lower than width are
        filtered out.
    k : int
        The number of intervals to divide the min-max range of the
        dataseries into.

    Returns
    -------
    reversals : 1darray
        Reversals of the initial data series `y` after racetrack
        filtering.
    indices : 1darray
        The indices of the initial data series `y` which corresponds
        to the reversals.

    Example
    -------
    >>> import fatpack
    >>> import numpy as np
    >>> np.random.seed(10)

    Generate a dataseries for the example

    >>> y = np.random.normal(size=100000) * 10.

    Extract reversals with all rainflow ranges lower than 15 removed

    >>> rev_rtf, ix_rtf = fatpack.find_reversals_racetrack_filtered(y, h=15.)

    Below a figure is created which shows reversals of the dataseris with and without the racetrack
    filter

    >>> import matplotlib.pyplot as plt
    >>> rev, ix = fatpack.find_reversals(y)
    >>> l1 = plt.plot(ix, rev, label='reversals')
    >>> l2 = plt.plot(ix_rtf, rev_rtf, label='racetrack filtered reversals')
    >>> xlim = plt.xlim(0, 100)
    >>> leg = plt.legend(loc='best')
    >>> xlab = plt.xlabel("Indices")
    >>> ylab = plt.ylabel("Signal")
    >>> plt.show(block=True)

    """

    y = np.asarray(y, dtype=float)
    _, ix = find_reversals(y, k=k)
    z, ixz = racetrack_filter(y[ix], h)
    ix = ix[ixz]
    # Classify with the range of `y`, the filter may have removed the global
    # extremes of `y` and the load classes would otherwise not match.
    rev, ixr = find_reversals(z, k=k, ymin=y.min(), ymax=y.max())
    return rev, ix[ixr]


if __name__ == "__main__":
    import doctest
    doctest.testmod()
