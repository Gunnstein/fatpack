# -*- coding: utf-8 -*-
"""
Implementation of peak-valley counting, where each peak is paired with the
neighbouring valley in time. This is not a rainflow count, see
`find_peak_valley_cycles`.

"""
import numpy as np
from .rainflow import find_reversals
from .racetrack import find_reversals_racetrack_filtered

__all__ = ["find_peak_valley_cycles", "find_peak_valley_ranges"]


def find_peak_valley_cycles(y, k=2**12, h=0.0, start="peak",
                            return_index=False):
    """Return cycles of successive peaks and valleys in time order.

    Each peak in the dataseries `y` is paired with the valley that follows
    it, or each valley with the peak that follows it.

    This is not a rainflow count. A small cycle within a large range splits
    the large range in two, so large ranges are underestimated if small
    cycles are not filtered out. Use `h` to filter out small cycles before
    the peaks and valleys are paired. Removing small cycles from the result
    does not restore the large ranges.

    Set `h` for noisy signals. The load classes only hide cycles smaller than
    a class, so with the large default `k` even small noise splits the large
    ranges.

    Arguments
    ---------
    y : 1darray
        Dataseries to extract cycles from.
    k : int
        The number of intervals to divide the min-max range of the dataseries
        into.
    h : float
        Racetrack width, cycles with range lower than width are filtered out
        with `find_reversals_racetrack_filtered` before pairing. No filter is
        applied if `h` is zero.
    start : str
        The starting point of the cycles,
        - "peak" pairs each peak with the valley that follows it.
        - "valley" pairs each valley with the peak that follows it.
    return_index : bool
        Return the indices in `y` of each cycle.

    Returns
    -------
    cycles : 2darray
        A (Nx2)-array where the first / second column contains the
        starting / destination point of a cycle.
    indices : 2darray, optional
        A (Nx2)-array of integers with the indices in `y` of the
        starting / destination point of each cycle.

    Raises
    ------
    ValueError
        If `h` is negative, `start` is not a valid option, or if no cycles are
        found in the sequence.

    Notes
    -----
    Each peak and valley is used at most once. The dataseries is not taken as
    repeating, so an unpaired point at the start or end of `y` is left out.

    The racetrack filter always keeps the first and last point of `y`. The
    first and last range may therefore be lower than `h`, and a peak or valley
    within `h`/2 of the first point may be filtered out.

    `find_reversals` places the points in load classes. The values are
    therefore approximate, and the index may be that of a neighbouring point
    in the same load class as the peak or valley. Use a large `k`, e.g. 2**16,
    to find them accurately.

    See Also
    --------
    find_peak_valley_ranges: Ranges and means of the same cycles.
    find_rainflow_ranges: Ranges and means by rainflow counting.
    find_reversals_racetrack_filtered: The filter applied if `h` > 0.

    Example
    -------
    >>> import fatpack
    >>> import numpy as np

    Generate a dataseries with an underload (-50) before an overload (200)

    >>> y = np.array([10., 100., -50., 200., 10., 100., 10.])

    The cycles and their indices in the dataseries are then obtained by

    >>> cycles, indices = fatpack.find_peak_valley_cycles(
    ...     y, k=2**16, return_index=True)
    >>> print(np.round(cycles))
    [[100. -50.]
     [200.  10.]
     [100.  10.]]
    >>> print(indices)
    [[1 2]
     [3 4]
     [5 6]]

    Note that the overload is paired with the valley that follows it, while
    rainflow counting pairs it with the underload.

    A small ripple splits a large range in two

    >>> y = np.array([0., 100., 60., 70., 0., 100., 0.])
    >>> print(np.round(fatpack.find_peak_valley_cycles(y, k=2**16)))
    [[100.  60.]
     [ 70.   0.]
     [100.   0.]]

    unless it is filtered out

    >>> print(np.round(fatpack.find_peak_valley_cycles(y, k=2**16, h=20.)))
    [[100.   0.]
     [100.   0.]]

    """

    if not h >= 0.:
        raise ValueError(f"h must be zero or positive, got {h!r}")
    if start not in ("peak", "valley"):
        raise ValueError(f"start must be 'peak' or 'valley', got {start!r}")
    if h > 0.:
        reversals, reversals_ix = find_reversals_racetrack_filtered(y, h, k=k)
    else:
        reversals, reversals_ix = find_reversals(y, k=k)

    # Reversals alternate between peaks and valleys, skip the first one if it
    # is not a starting point.
    if reversals.size >= 2:
        starts_at_peak = reversals[0] > reversals[1]
        first = 0 if starts_at_peak == (start == "peak") else 1
    else:
        first = 0
    n = (reversals.size - first) // 2
    if n == 0:
        raise ValueError("Could not find any cycles in sequence")
    pairs = first + np.arange(2*n).reshape(n, 2)
    if return_index:
        return reversals[pairs], reversals_ix[pairs]
    else:
        return reversals[pairs]


def find_peak_valley_ranges(y, k=2**12, h=0.0, start="peak",
                            return_means=False):
    """Return the ranges of successive peaks and valleys in time order.

    Returns the ranges of the cycles found by `find_peak_valley_cycles`.

    This is not a rainflow count, and large ranges are underestimated if small
    cycles are not filtered out with `h`, see `find_peak_valley_cycles`.

    Arguments
    ---------
    y : 1darray
        Dataseries to extract ranges from.
    k : int
        The number of intervals to divide the min-max range of the dataseries
        into.
    h : float
        Racetrack width, cycles with range lower than width are filtered out
        before pairing. No filter is applied if `h` is zero.
    start : str
        The starting point of the cycles,
        - "peak" pairs each peak with the valley that follows it.
        - "valley" pairs each valley with the peak that follows it.
    return_means : bool
        Return mean for each range.

    Returns
    -------
    ranges : 1darray
        The ranges of the cycles in the dataseries.
    means : 1darray, optional
        The mean values for each range.

    Raises
    ------
    ValueError
        If `h` is negative, `start` is not a valid option, or if no cycles are
        found in the sequence.

    See Also
    --------
    find_peak_valley_cycles: The cycles and their indices in `y`.
    find_rainflow_ranges: Ranges and means by rainflow counting.

    Example
    -------
    >>> import fatpack
    >>> import numpy as np

    Generate a dataseries with an underload (-50) before an overload (200)

    >>> y = np.array([10., 100., -50., 200., 10., 100., 10.])

    The ranges S and the corresponding mean values Sm are then obtained by

    >>> S, Sm = fatpack.find_peak_valley_ranges(y, k=2**16, return_means=True)
    >>> print(np.round(S))
    [150. 190.  90.]
    >>> print(np.round(Sm))
    [ 25. 105.  55.]

    """

    cycles = find_peak_valley_cycles(y, k=k, h=h, start=start)
    ranges = np.abs(cycles[:, 1] - cycles[:, 0])
    if return_means:
        means = 0.5 * (cycles[:, 0] + cycles[:, 1])
        return ranges, means
    else:
        return ranges


if __name__ == "__main__":
    import doctest
    doctest.testmod()
