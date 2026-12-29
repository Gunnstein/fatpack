# -*- coding: utf-8 -*-
"""
Implementation of 4-point rainflow counting algorithm in numpy. The
implementation and terminology is based on the following resources:

    `C. Amzallag et. al. Standardization of the rainflow counting method for
    fatigue analysis. International Journal of Fatigue, 16 (1994) 287-293`

    `ISO 12110-2, Metallic materials - Fatigue testing - Variable amplitude
     fatigue testing.`

    `G. Marsh et. al. Review and application of Rainflow residue processing
    techniques for accurate fatigue damage estimation. International Journal
    of Fatigue, 82 (2016) 757-765`

    `C.H. McInnes and P.A. Meehan. Equivalence of four-point and three-point
    rainflow cycle counting algorithms. International Journal of Fatigue, 30
    (2008) 547-559`

    `ASTM E1049-85, Standard practices for cycle counting in fatigue analysis.`

Note that there are two functions for finding the reversals.

    * `find_reversals_strict` passes the example provided in ISO12110-2 by
    ensuring that data points which fall on a load class boundary are rounded
    upwards if the reversal is a peak and downwards if it is a valley.

    * `find_reversals` classifies the data points by rounding the datapoints
    which lies on the boundary to the lower load class. This function is more
    efficient than the strict version, and yields practically identical results
    if the number of load classes is set sufficiently high.

The rainflow cycles are found in the order they close. `find_rainflow_ranges`
can also return the cycles in the order their peaks or valleys occur in the
dataseries. This follows the description of "Modified ASTM Rainflow" for
repeating histories in the NASGRO 9.1 release notes.

The residue can be closed by repeating it (Marsh et al. section 2.2, McInnes
and Meehan), or its ranges can be counted as half cycles (Marsh et al. section
2.1), which gives the same count as the rainflow counting in ASTM E1049.
"""
import numpy as np
from math import fabs

__all__ = ["find_reversals", "find_rainflow_cycles", "find_rainflow_matrix",
           "find_rainflow_ranges", "find_range_count", "concatenate_reversals"]


def get_load_classes(y, k=64):
    ymax, ymin = y.max(), y.min()
    return np.linspace(ymin, ymax, k+1)


def get_load_class_boundaries(y, k=64, ymin=None, ymax=None):
    if ymin is None:
        ymin = y.min()
    if ymax is None:
        ymax = y.max()
    dy = (ymax-ymin) / (2.0*k)
    y0 = ymin - dy
    y1 = ymax + dy
    return np.linspace(y0, y1, k+2)


def find_reversals_strict(y, k=64, ymin=None, ymax=None):
    """Return reversals (peaks and valleys) and indices of reversals in `y`.

    The data points in the dataseries `y` are classified into `k` constant
    sized intervals and then peak-valley filtered to yield the successive
    extremas of the dataseries `y`.

    The function is strict in the sense that data points which fall on a load
    class boundary are rounded upwards if the reversal is a peak and downwards
    to the closest load class if it is a valley.

    Arguments
    ---------
    y : 1darray
        Dataseries containing the signal to find the reversals for.
    k : int
        The number of intervals to divide the min-max range of the dataseries
        into.
        The default is lower than in `find_reversals`, since the strict
        version loops over every interval. Pass the same `k` to both functions
        to compare them.
    ymin : float
        min value of data series
    ymin : float
        max value of data series

    Returns
    -------
    reversals : 1darray
        The reversals of the initial data series `y`.
    indices : 1darray
        The indices of the initial data series `y` which corresponds to the
        reversals.

    See Also
    --------
    find_reversals: Faster version of this function

    """

    # Copy to float, so the original sequence is not changed and the load
    # class midpoints are not truncated for integer data.
    y = np.array(y, dtype=float)
    sgn = np.sign
    Y = get_load_class_boundaries(y, k, ymin, ymax)
    dY = Y[1] - Y[0]

    # Classifying points into levels
    for yl, yu in zip(Y[:-1], Y[1:]):
        y[(yl < y) & (y < yu)] = (yl+yu)/2.

    # Classifying points on the level boundary
    for n, yi in enumerate(y):
        if not np.any(yi == Y):
            continue
        if n > 0:
            dy = y[n]-y[n-1]
        else:
            dy = y[n+1] - y[n]
        if dy < 0.:
            y[n] = yi - dY / 2.
        else:
            y[n] = yi + dY / 2.

    # Remove successive datapoints in each class
    ix = [0]
    for n, yi in enumerate(y):
        if n == 0:
            continue
        if yi != y[ix[-1]]:
            ix.append(n)

    if len(ix) == 1:
        # The dataseries never changes load class, i.e no reversals.
        return np.array([]), np.array([], dtype=int)

    # Peak-valley filtering
    revix = [0]
    for n in range(len(ix)-1):
        if n == 0:
            continue
        dy1, dy2 = y[ix[n]]-y[ix[n-1]], y[ix[n+1]]-y[ix[n]]
        if (sgn(dy1) != sgn(dy2)):
            revix.append(ix[n])

    # Peak-valley filtering of last point
    if len(revix) < 2:
        # No interior turning point was found, i.e the dataseries is
        # monotonic (in the classified sense) up to this point, so the
        # final point is the other reversal.
        revix.append(ix[-1])
    else:
        dy1, dy2 = y[revix[-1]]-y[revix[-2]], y[ix[-1]] - y[revix[-1]]
        if sgn(dy1) == sgn(dy2):
            revix[-1] = ix[-1]
        else:
            revix.append(ix[-1])

    return y[revix], np.array(revix)


# Number of points `_find_load_classes` classifies at a time.
_BLOCK_SIZE = 2**16


def _find_load_classes(y, Y):
    """Return the load class of each point in `y`.

    Equal to `np.digitize(y, Y) - 1`, but faster since the boundaries `Y` are
    evenly spaced. Points outside the boundaries are placed in class -1 or
    `Y.size - 1`. Load classes too narrow to tell apart are merged.
    """
    n = Y.size - 1
    width = (Y[-1] - Y[0]) / n
    resolution = np.finfo(np.float64).eps * max(abs(Y[0]), abs(Y[-1]))
    if not width > 16. * resolution:
        # The classes are too narrow compared to the rounding error, or `y` is
        # constant, so the class cannot be calculated from the width.
        classes = np.digitize(y, np.maximum.accumulate(Y)) - 1
        midpoints = Y[0] + (Y[1]-Y[0])/2. + classes * (Y[1]-Y[0])
        _, first, inverse = np.unique(
            midpoints, return_index=True, return_inverse=True)
        return classes[first][inverse]

    upper = np.append(Y[1:], np.inf)
    # Entry -1 is the upper boundary of the points below `Y[0]`.
    upper = np.append(upper, Y[0])
    classes = np.empty(y.size, dtype=np.int32)
    for start in range(0, y.size, _BLOCK_SIZE):
        yb = y[start:start+_BLOCK_SIZE]
        position = (yb - Y[0]) / width
        c = np.clip(position, 0, n, out=position).astype(np.int32)
        # Rounding may place points close to a boundary one class off.
        c -= yb < Y[c]
        c += yb >= upper[c]
        classes[start:start+_BLOCK_SIZE] = c
    return classes


def find_reversals(y, k=5000, ymin=None, ymax=None):
    """Return reversals (peaks and valleys) and indices of reversals in `y`.

    The data points in the dataseries `y` are classified into `k` constant
    sized intervals and then peak-valley filtered to yield the successive
    extremas of the dataseries `y`.

    Arguments
    ---------
    y : 1darray[float]
        Dataseries containing the signal to find the reversals for.
    k : int
        The number of intervals to divide the min-max range of the dataseries
        into.
    ymin : float
        min value of data series, found from `y` if not given.
    ymax : float
        max value of data series, found from `y` if not given.

    Returns
    -------
    reversals : 1darray
        The reversals of the initial data series `y`.
    indices : 1darray
        The indices of the initial data series `y` which corresponds to the
        reversals.

    Example
    -------
    >>> import fatpack
    >>> import numpy as np
    >>> np.random.seed(10)

    Generate a dataseries for the example

    >>> y = np.random.normal(size=100000) * 10.

    The reversals (peaks and valleys) and corresponding indices are then obtained by

    >>> reversals, indices = fatpack.find_reversals(y)

    """

    y = np.asarray(y, dtype=float)
    Y = get_load_class_boundaries(y, k, ymin=ymin, ymax=ymax)
    dY = Y[1] - Y[0]
    classes = _find_load_classes(y, Y)

    # Find successive datapoints in each class
    ix = np.flatnonzero(classes[1:] != classes[:-1])
    if ix.size == 0:
        # The dataseries never changes load class, i.e no reversals.
        return np.array([]), np.array([], dtype=int)
    ix = np.append(ix, ix[-1]+1)

    # The turning points are where the direction changes, the first and last
    # points are always reversals.
    c = classes[ix]
    rising = c[1:] > c[:-1]
    turns = np.flatnonzero(rising[1:] != rising[:-1]) + 1
    revix = np.concatenate((ix[:1], ix[turns], ix[-1:]))
    return Y[0] + dY/2. + classes[revix] * dY, revix


def _find_join(reversals1, reversals2):
    """Return the slices of two reversal series to keep when joining them.

    See `concatenate_reversals` for the arguments and the error raised.
    """
    R1, R2 = reversals1, reversals2
    dRstart, dRend, dRjoin = R2[1] - R2[0], R1[-1] - R1[-2], R2[0] - R1[-1]
    t1, t2 = dRend*dRstart, dRend*dRjoin
    if (t1 > 0) and (t2 < 0):
        return slice(None), slice(None)
    elif (t1 > 0) and (t2 >= 0):
        return slice(None, -1), slice(1, None)
    elif (t1 < 0) and (t2 >= 0):
        # Join continues in the direction of the end of R1: R1[-1] is not
        # a reversal.
        return slice(None, -1), slice(None)
    elif (t1 < 0) and (t2 < 0):
        # Join turns: R2[0] is not a reversal.
        return slice(None), slice(1, None)
    else:
        raise ValueError(
            "Input must be reversals, end/start value of reversals1/reversals2 repeated.")


def concatenate_reversals(reversals1, reversals2):
    """Concatenate two reversal series.

    The two reversal series are concatenated in the order given in args, i.e
    'reversal1' is  placed before 'reversal2'. The concatenation preserves
    the peak-valley condition at the border by deleting none, one or two
    points.

    Arguments
    ---------
    reversals1, reversals2 : 1darray
    The sequence reversal1 is put first, i.e before reversal2

    Returns
    -------
    1darray
        Sequence of reversals of the concatenated sequences.

    Raises
    ------
    ValueError
        If the end/beginning of inputs 'reversals1'/'reversals2' are not
        reversals.

    Example
    -------
    >>> import fatpack
    >>> import numpy as np
    >>> np.random.seed(10)

    Generate two dataseries for the example

    >>> y1 = np.random.normal(size=50000) * 10.
    >>> y2 = np.random.normal(size=50000) * 10.

    Find the reversals in the dataseries

    >>> rev_1, ix1 = fatpack.find_reversals(y1)
    >>> rev_2, ix2 = fatpack.find_reversals(y2)

    The reversals may then be concatenated (joined) into a new
    sequence of reversals by

    >>> rev = fatpack.concatenate_reversals(rev_1, rev_2)

    """

    keep1, keep2 = _find_join(reversals1, reversals2)
    return np.concatenate((reversals1[keep1], reversals2[keep2]))


def find_rainflow_cycles(reversals, return_index=False):
    """Return the rainflow cycles and residue from a sequence of reversals.

    Arguments
    ---------
    reversals : 1darray
        An 1D-array of reversals.
    return_index : bool
        Return the positions in `reversals` of the cycles and the residue.

    Returns
    -------
    rainflow_cycles : 2darray
        A (Nx2)-array where the first / second column contains the
        starting / destination point of a rainflow cycle.
    residue : 1darray
        The residue of the reversal series after one pass of the rainflow
        algorithm.
    cycle_indices : 2darray, optional
        A (Nx2)-array of integers with the positions in `reversals` of the
        starting / destination point of each rainflow cycle.
    residue_indices : 1darray, optional
        The positions in `reversals` of the residue.

    Example
    -------
    >>> import fatpack
    >>> import numpy as np
    >>> np.random.seed(10)

    Generate a dataseries for the example

    >>> y = np.random.normal(size=100000) * 10.

    First we must find the reversals in the dataseries

    >>> rev_1, ix1 = fatpack.find_reversals(y)

    then the (closed) rainflow cycles and residual reversals are extracted

    >>> cyc_1, res = fatpack.find_rainflow_cycles(rev_1)

    The residual after the first pass of the rainflow algorithm contains open
    rainflow cycles. If the dataseries y represents a repeating process, these cycles
    are closed on the next repetition and should be included in the cycle count by
    concatenating the reversals in the residual with itself and rainflow cycle counting
    is applied once more. The process of extracting the rainflow cycles from the residue
    is shown below

    >>> rev_res = fatpack.concatenate_reversals(res, res)
    >>> cyc_res, _ = fatpack.find_rainflow_cycles(rev_res)

    Finally, all rainflow cycles in the original sequence is joined together in a single
    array

    >>> rainflow_cycles = np.concatenate((cyc_1, cyc_res))

    The positions of the cycles and the residue in the reversals are returned by

    >>> cyc_1, res, cix, rix = fatpack.find_rainflow_cycles(
    ...     rev_1, return_index=True)

    which gives the indices of the cycles in the dataseries by

    >>> cycle_indices_in_y = ix1[cix]

    """

    # Only the positions of the cycles are collected, in a flat list with start
    # and destination point in turn, which is faster than a list of pairs.
    reversals = np.asarray(reversals)
    residue = []
    result_ix = []
    residue_ix = []
    len_residue = 0
    for n, reversal in enumerate(reversals):
        residue.append(reversal)
        residue_ix.append(n)
        len_residue += 1
        while len_residue >= 4:
            S0, S1, S2, S3 = residue[-4], residue[-3], residue[-2], residue[-1]
            dS1, dS2, dS3 = fabs(S1-S0), fabs(S2-S1), fabs(S3-S2)
            if (dS2 <= dS1) and (dS2 <= dS3):
                result_ix += residue_ix[-3:-1]
                del residue[-3:-1]
                del residue_ix[-3:-1]
                len_residue -= 2
            else:
                break
    cycles_ix = np.array(result_ix, dtype=int).reshape(-1, 2)
    residue_ix = np.array(residue_ix, dtype=int)
    cycles = reversals[cycles_ix] if len(cycles_ix) > 0 else np.array([])
    if return_index:
        return cycles, np.array(residue), cycles_ix, residue_ix
    else:
        return cycles, np.array(residue)


def _find_rainflow_cycles_repeating(reversals):
    """Return the cycles of a repeating reversal series (incl. residue).

    The cycles of the first pass of the rainflow algorithm are followed by the
    cycles found by concatenating the residue with itself and applying the
    algorithm a second time.

    Returns the cycles and their positions in `reversals`, both (Nx2)-arrays.
    Raises ValueError if no cycles are found.
    """
    cycles, residue, cycles_ix, residue_ix = find_rainflow_cycles(
        reversals, return_index=True)
    if len(residue) >= 2:
        # `concatenate_reversals` requires at least two points in each
        # sequence; a shorter residue (0 or 1 points) cannot contain any
        # cycle once closed on itself.
        keep1, keep2 = _find_join(residue, residue)
        # Positions in `reversals` of the points in the concatenated residue,
        # points in the second copy map back to their original position.
        end_ix, start_ix = residue_ix[keep1], residue_ix[keep2]
        if (len(end_ix) < len(start_ix)) and (residue[0] == residue[-1]):
            # The end and start point are the same reversal of the repeating
            # series. It first occurs at the end of the first copy.
            start_ix = np.append(residue_ix[-1], start_ix[1:])
        joined_ix = np.concatenate((end_ix, start_ix))
        cycles_open, _, cycles_open_ix, _ = find_rainflow_cycles(
            concatenate_reversals(residue, residue), return_index=True)
        if len(cycles_open) and len(cycles):
            cycles = np.concatenate((cycles, cycles_open))
        elif len(cycles_open):
            cycles = cycles_open
        cycles_ix = np.concatenate((cycles_ix, joined_ix[cycles_open_ix]))
    if len(cycles) == 0:
        raise ValueError("Could not find any cycles in sequence")
    return cycles, cycles_ix


def _find_rainflow_cycles_half(reversals):
    """Return the full and half cycles of a reversal series (incl. residue).

    The full cycles of the first pass of the rainflow algorithm are followed by
    the half cycles between successive points in the residue.

    Returns the cycles and their positions in `reversals`, both (Nx2)-arrays,
    and the count (1.0 or 0.5) of each cycle.
    Raises ValueError if no cycles are found.
    """
    _, _, full_ix, residue_ix = find_rainflow_cycles(
        reversals, return_index=True)
    half_ix = np.column_stack((residue_ix[:-1], residue_ix[1:]))
    cycles_ix = np.concatenate((full_ix, half_ix))
    if len(cycles_ix) == 0:
        raise ValueError("Could not find any cycles in sequence")
    counts = np.repeat([1., 0.5], [len(full_ix), len(half_ix)])
    return reversals[cycles_ix], cycles_ix, counts


def find_rainflow_matrix(data_array, rowbins, colbins, counts=None, 
                         return_bins=False):
    """Return the rainflow matrix for the data in data_array

    The data in the first and second column of data_array are binned into
    the row and column of the rainflow matrix, respectively.

    Arguments
    ---------
    data_array : 2darray
        (N x 2) array where the first column determines the row index and the
        second column the column index according to `rowbins` and `colbins`,
        respectively.

    rowbins, colbins : 1darray or int
        The edges of the bins for classifying the data_array into the rainflow
        matrix.
        - If bins is a sequence, the values are treated as the left edges (and
          the rightmost edge) of the bins. These arrays must increase 
          monotonically and data values outside the range of the bins are 
          ignored.
        - If bins is an int, a sequence is created diving the range min-max
          into `bin` number of equally sized bins.
    
    counts : 1darray, optional
        Array of size (N) with counts of occurances of each data pair in data 
        array. If `None`, one occurance of each data pair is assumed.

    return_bins : bool, optional
        If true, row and column bins are also returned together with the 
        rainflow matrix

    Returns
    -------
    rfcmat : 2darray
        Rainflow matrix corresponding to the row and colbins.

    or if return_bins is True:

    rowbins, colbins, rfcmat : 1darray, 1darray, 2darray
        Rainflow matrix and the corresponding row and column bins.

    Raises
    ------
    ValueError
        If rowbins or colbins are not monotonic.

    Example
    -------
    >>> import fatpack
    >>> import numpy as np
    >>> np.random.seed(10)

    Generate a dataseries for the example

    >>> y = np.random.normal(size=100000) * 10.

    Let us create a mean-stress vs stress-range rainflow matrix,
    start by extracting the stress-range and means from the dataseries.

    >>> S, Sm = fatpack.find_rainflow_ranges(y, return_means=True, k=256)

    Next create the bins to divide the stress ranges and means into

    >>> bins_S = np.arange(0., 76., 1)
    >>> bins_Sm = np.arange(-25., 26., 1.)

    and establish the data array. Note that other datavectors vectors, e.g.
    Smin and Smax, may also be used to create other data arrays and
    resulting rainflow matrices.

    >>> data_array = np.array([Sm, S]).T

    Finally, establish the rainflow matrix from the data array and the
    specified row and column bins.

    >>> rfcmat = fatpack.find_rainflow_matrix(data_array, bins_Sm, bins_S)

    A figure of the rainflow matrix is useful, first find the coordinates of
    each element in the rainflow matrix

    >>> X, Y = np.meshgrid(bins_Sm, bins_S, indexing='ij')

    and plot the rainflow matrix with matplotlib

    >>> import matplotlib.pyplot as plt
    >>> C = plt.pcolormesh(X, Y, rfcmat)
    >>> cbar = plt.colorbar(C)
    >>> title = plt.title("Rainflow matrix")
    >>> xlab = plt.xlabel("Mean stress range (MPa)")
    >>> ylab = plt.ylabel("Stress range (MPa)")
    >>> plt.show(block=True)

    """
    Srow = data_array[:, 0]
    Scol = data_array[:, 1]

    if isinstance(rowbins, int):
        rowbins = np.linspace(Srow.min(), Srow.max(), rowbins + 1)
    if isinstance(colbins, int):
        colbins = np.linspace(Scol.min(), Scol.max(), colbins + 1)
    mat, _, _ = np.histogram2d(Srow, Scol, [rowbins, colbins], 
                               weights=counts)

    if return_bins:
        return rowbins, colbins, mat
    else:
        return mat


def find_rainflow_ranges(y, k=5000, return_means=False, sort_by="closing",
                         residue="repeat", return_index=False):
    """Returns the ranges of the complete series (incl. residue)

    Returns the ranges by first determining the reversals of the dataseries
    `y` classified into `k` loaded classes, then the cycles and residue
    of the complete series are found by concatenating the residue after the
    first pass of the rainflow algorithm and applying the algorithm a second
    time. Alternatively, the ranges in the residue are counted as half cycles.

    Arguments
    ---------
    y : 1darray
        Dataseries to extract rainflow ranges from.
    k : int
        The number of intervals to divide the min-max range of the dataseries
        into.
    return_means : bool
        Return mean for each rainflow range.
    sort_by : str
        The order of the ranges,
        - "closing" keeps the order in which the cycles close.
        - "peak" sorts by the index of the peak of each cycle.
        - "valley" sorts by the index of the valley of each cycle.
    residue : str
        The treatment of the residue,
        - "repeat" closes the residue by concatenating it with itself, i.e.
          `y` is taken as repeating and all cycles are full cycles.
        - "half" counts each range between successive points in the residue as
          a half cycle, i.e. `y` is not taken as repeating. The counts are
          then also returned.
    return_index : bool
        Return the indices in `y` of each cycle.

    Returns
    -------
    ranges : 1darray
        The ranges identified by the rainflow algorithm in the dataseries.
    means : 1darray, optional
        The mean values for each range.
    counts : 1darray, only if `residue` is "half"
        The count of each range, 1.0 for full cycles and 0.5 for half cycles.
    indices : 2darray, optional
        A (Nx2)-array of integers with the indices in `y` of the
        starting / destination point of each cycle.

    Raises
    ------
    ValueError
        If `sort_by` or `residue` is not a valid option, or if no rainflow
        cycles are found in the sequence.

    Notes
    -----
    By default, the dataseries `y` is taken as repeating, since the residue is
    closed by concatenating it with itself.

    With `residue="half"` the counts are the same as in the rainflow counting
    of ASTM E1049. A peak or valley in the residue belongs to two half cycles,
    the one that ends there comes first if they are sorted by that point.

    The starting point of a cycle may be a valley or a peak, so the valley of
    a cycle may come before its peak.

    A cycle may start near the end of `y` and close in the next repetition.
    The starting index of such a cycle is larger than its destination index.

    If `y` starts and ends at the same peak or valley, that reversal is
    counted once and given the index at the end of `y`.

    `find_reversals` places the points in load classes. The values are
    therefore approximate, and the index may be that of a neighbouring point
    in the same load class as the peak or valley. Use a large `k`, e.g. 2**16,
    to find them accurately.

    See Also
    --------
    find_peak_valley_ranges: Pairs each peak with the neighbouring valley.

    Example
    -------
    >>> import fatpack
    >>> import numpy as np
    >>> np.random.seed(10)

    Generate a dataseries for the example

    >>> y = np.random.normal(size=100000) * 10.

    Rainflow ranges S and the corresponding mean values Sm found in the dataseries
    are then obtained by

    >>> S, Sm = fatpack.find_rainflow_ranges(y, return_means=True)

    Retardation models for fatigue crack growth need the ranges in time order,
    which are obtained by

    >>> S, Sm = fatpack.find_rainflow_ranges(
    ...     y, return_means=True, sort_by="peak")

    The peak and valley of each cycle are then

    >>> Smax, Smin = Sm + S/2., Sm - S/2.

    The indices show where each cycle occurs. The dataseries below has an
    underload (-50) before an overload (200)

    >>> y = np.array([10., 100., -50., 200., 10., 100., 10.])
    >>> S, indices = fatpack.find_rainflow_ranges(
    ...     y, k=2**16, sort_by="peak", return_index=True)
    >>> print(np.round(S))
    [ 90. 250.  90.]
    >>> print(indices)
    [[6 1]
     [3 2]
     [4 5]]

    Note that the overload is paired with the valley before it, and that the
    first cycle starts at the end of the dataseries and closes in the next
    repetition.

    If the dataseries is not repeating, the ranges in the residue may instead
    be counted as half cycles

    >>> S, counts = fatpack.find_rainflow_ranges(y, k=2**16, residue="half")
    >>> print(np.round(S))
    [ 90.  90. 150. 250. 190.]
    >>> print(counts)
    [1.  0.5 0.5 0.5 0.5]

    The counts must be included in the damage sum

    >>> curve = fatpack.LinearEnduranceCurve(90.)
    >>> D = curve.find_miner_sum(np.column_stack((S, counts)))

    """

    if sort_by not in ("peak", "valley", "closing"):
        raise ValueError(
            f"sort_by must be 'peak', 'valley' or 'closing', got {sort_by!r}")
    if residue not in ("repeat", "half"):
        raise ValueError(
            f"residue must be 'repeat' or 'half', got {residue!r}")
    reversals, reversals_ix = find_reversals(y, k)
    if residue == "half":
        cycles, cycles_ix, counts = _find_rainflow_cycles_half(reversals)
    else:
        cycles, cycles_ix = _find_rainflow_cycles_repeating(reversals)
    indices = reversals_ix[cycles_ix]
    if sort_by != "closing":
        starts_at_peak = cycles[:, 0] > cycles[:, 1]
        use_start = starts_at_peak == (sort_by == "peak")
        # Stable, since two half cycles may share a peak or valley
        order = np.argsort(np.where(use_start, indices[:, 0], indices[:, 1]),
                           kind="stable")
        cycles, indices = cycles[order], indices[order]
        if residue == "half":
            counts = counts[order]
    ranges = np.abs(cycles[:, 1] - cycles[:, 0])
    result = (ranges,)
    if return_means:
        means = 0.5 * (cycles[:, 0] + cycles[:, 1])
        result += (means,)
    if residue == "half":
        result += (counts,)
    if return_index:
        result += (indices,)
    return result if len(result) > 1 else ranges


def find_rainflow_ranges_strict(y, k=64, return_means=False):
    """Returns the ranges of the complete series (incl. residue)

    Returns the ranges by first determining the reversals of the dataseries
    `y` classified into `k` load classes, then the cycles and residue
    of the complete series are found by concatenating the residue after the
    first pass of the rainflow algorithm and applying the algorithm a second
    time.

    Note that `find_rainflow_ranges_strict` uses
    `find_reversals_strict`, which classify reversals that lie on the
    load class boundary to the upper or lower load classes depending
    on wether the reversal is a peak or valley. It is recommended to
    use `find_rainflow_ranges` because it is faster than
    `find_rainflow_ranges_strict` and finds virtually identical
    results if `k` is sufficiently large.

    Arguments
    ---------
    y : 1darray
        Dataseries to extract rainflow ranges from.
    k : int
        The number of intervals to divide the min-max range of the dataseries
        into.
        The default is lower than in `find_rainflow_ranges`, since the strict
        version loops over every interval. Pass the same `k` to both functions
        to compare them.
    return_means : bool
        Return mean for each rainflow range.

    Returns
    -------
    ranges : 1darray
        The ranges identified by the rainflow algorithm in the dataseries.
    means : 1darray, optional
        The mean values for each range.

    Raises
    ------
    ValueError
        If no rainflow cycles are found in the sequence.

    See Also
    --------
    find_rainflow_ranges: Faster version of this function.

    """

    reversals, _ = find_reversals_strict(y, k)
    cycles, _ = _find_rainflow_cycles_repeating(reversals)
    ranges = np.abs(cycles[:, 1] - cycles[:, 0])
    if return_means:
        means = 0.5 * (cycles[:, 0] + cycles[:, 1])
        return ranges, means
    else:
        return ranges


def find_range_count(ranges, bins=10, weights=None):
    """Return count and the values ranges (midpoint of bin).

    Arguments
    ---------
    ranges : 1darray
        Array with the values to be counted
    bins : 1darray, int, optional
        If bins is a sequence, the values are treated as the left edges (and
        the rightmost edge) of the bins.
        If bins is an int, a sequence is created diving the range `min`--`max`
        of y into `bin` number of equally sized bins.
    weights : 1darray, optional
        Array with same size as y, can be used to account for half cycles, i.e
        applying a weight of 0.5 to a value in yields a counting value of 0.5

    Returns
    -------
    N, S : 1darray
        The count and the characteristic value for the ranges.

    Example
    -------
    >>> import fatpack
    >>> import numpy as np
    >>> np.random.seed(10)

    Generate a dataseries for the example

    >>> y = np.random.normal(size=100000) * 10.

    Extract ranges and establish the bins.

    >>> ranges = fatpack.find_rainflow_ranges(y, k=256)
    >>> bins = np.arange(0, 76., 1)

    Find range count and midpoint (average) of corresponding bin

    >>> N, S = fatpack.find_range_count(ranges, bins)

    A figure of the range count is useful, below a bar plot of the
    range count is shown with matplotlib

    >>> import matplotlib.pyplot as plt
    >>> fig1 = plt.figure()
    >>> bars = plt.bar(S, N)
    >>> title = plt.title("Range count")
    >>> xlab = plt.xlabel("Stress range (MPa)")
    >>> ylab = plt.ylabel("Count (1)")

    Note that the cumulative count can also be easily obtained from
    these results

    >>> fig2 = plt.figure()
    >>> Ncum = N.sum() - np.cumsum(N)
    >>> cumulative_plot = plt.loglog(Ncum, S)
    >>> title = plt.title("Cumulative plot")
    >>> xlab = plt.xlabel("Cumulative count")
    >>> ylab = plt.ylabel("Stress range (MPa)")
    >>> plt.show(block=True)

    """

    N, bns = np.histogram(ranges, bins=bins, weights=weights)
    S = bns[:-1] + np.diff(bns) / 2.
    return N, S


if __name__ == "__main__":
    import doctest
    doctest.testmod()
