# -*- coding: utf-8 -*-
import inspect
import numpy as np
import unittest
import unittest.mock
import warnings
from .rainflow import (get_load_classes, get_load_class_boundaries,
                       find_reversals_strict, find_rainflow_ranges_strict,
                       )
from . import *

TESTDATA = dict(
            dataseries  = np.array([
                                4.2,  7.3,  2.0,  9.8,  9.6, 10.3,  5.2,  8.5,
                                3.0,  4.4,  2.2,  2.4,  2.2, 12.0,  5.5, 11.1,
                                1.0,  4.3,  3.5,  9.5,  6.0, 12.0,  3.9,  8.3,
                                1.2,  8.6, 3.9,  6.2
                                ]),
            reversals   = np.array([
                                4.,  7.,  2., 10.,  5.,  9.,  3.,  4.,
                                2., 12.,  5., 11.,  1.,  4.,  3., 10.,
                                6., 12.,  4.,  8.,  1.,  9.,  4.,  6.
                                ]),
            cycles      = np.array([
                                [ 5.,  9.], [ 3.,  4.], [10.,  2.], [ 5., 11.],
                                [ 4.,  3.], [10.,  6.], [ 4.,  8.], [ 1., 12.],
                                ]),
            residue     = np.array([4., 7., 2., 12., 1., 9., 4., 6.]),
            concatenated_residue = np.array(
                                [4., 7., 2., 12., 1., 9., 4., 6.,
                                 4., 7., 2., 12., 1., 9., 4., 6.]),
            cycles_residue = np.array([
                                [ 4.,  6.], [ 4.,  7.], [ 9.,  2.], [ 1., 12],
                                ]),
            cycles_total = np.array([
                                [ 5.,  9.], [ 3.,  4.], [10.,  2.], [ 5., 11.],
                                [ 4.,  3.], [10.,  6.], [ 4.,  8.], [ 1., 12.],
                                [ 4.,  6.], [ 4.,  7.], [ 9.,  2.], [ 1., 12.],
                                ]),
            ranges_total_strict = np.array([4.,  1.,  8.,  6.,  1.,  4.,
                                     4., 11.,  2.,  3.,  7., 11.]),
            ranges_total = np.array([ 0.171875,  3.4375,  1.375,  0.171875,
                                      8.078125,  5.671875, 0.6875,  3.4375,
                                      4.296875,  1.890625,  3.4375,  6.53125,
                                      10.828125, 11.0]),
            ranges_total_means = np.array([9.679688, 6.84375, 3.75, 2.289062,
                                           6.242188, 8.304688, 3.921875, 7.703125,
                                           6.070312, 5.210938, 5.640625, 5.296875,
                                           6.585938, 6.50]),
            ranges_count = np.array([2, 1, 1, 3, 0, 1, 1, 1, 0, 0, 2, 0]),
            classes = np.array([1., 2., 3., 4., 5., 6.,
                                7., 8., 9., 10., 11., 12.]),
            class_boundaries = np.array([
                                0.5,  1.5,  2.5,  3.5, 4.5, 5.5, 6.5, 7.5, 8.5,
                                9.5, 10.5, 11.5, 12.5]),
            class_boundaries_minmax = np.array([-5.5, -3.5, -1.5,  0.5,  2.5,  4.5,  6.5,  8.5, 10.5, 12.5,
                                                  14.5, 16.5, 18.5]),
            starting_destination_rainflow_matrix = np.array(
                            [[ 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1.],
                             [ 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
                             [ 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
                             [ 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0.],
                             [ 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 1., 0.],
                             [ 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
                             [ 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
                             [ 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
                             [ 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
                             [ 0., 1., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0.],
                             [ 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
                             [ 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.]]
                                                            )
   )


class BaseArrayTestCase:
    def test_array_equal(self):
        np.testing.assert_array_equal(self.result, self.result_true)

    # def test_allclose(self):
    #     np.testing.assert_allclose(self.result, self.result_true)


class TestFindReversalsStrict(BaseArrayTestCase, unittest.TestCase):
    def setUp(self):
        self.result_true = TESTDATA['reversals']
        y = TESTDATA['dataseries']
        self.result, __ = find_reversals_strict(y, k=11)


class TestFindReversalsStrictIntegerInput(unittest.TestCase):
    """Integer data used to be classified into an integer copy, so the load
    class midpoints were truncated."""

    def test_integer_input_matches_float64(self):
        y = np.array([0, 50, 10, 80, 20, 60, -10, 30])
        yf = y.astype(float)
        for k in (11, 16, 64):
            with self.subTest(k=k):
                reversals, indices = find_reversals_strict(y, k=k)
                reversals_f, indices_f = find_reversals_strict(yf, k=k)
                np.testing.assert_array_equal(reversals, reversals_f)
                np.testing.assert_array_equal(indices, indices_f)
                np.testing.assert_array_equal(
                    find_rainflow_ranges_strict(y, k=k),
                    find_rainflow_ranges_strict(yf, k=k))


class TestConcatenateResidue(BaseArrayTestCase, unittest.TestCase):
    def setUp(self):
        self.result_true = TESTDATA['concatenated_residue']
        residue = TESTDATA['residue']
        self.result = concatenate_reversals(residue, residue)

    def test_non_reversals(self):
        residue = np.array([0., 1., -1., 2., 2.])
        with self.assertRaises(ValueError):
            concatenate_reversals(residue, residue)

    def test_end_down_join_down_start_up(self):
        # R1[-1] is mid-ramp and must be dropped, keeping the minimum -1.
        result = concatenate_reversals(np.array([0., 5., 1.]),
                                       np.array([-1., 4., 0.]))
        np.testing.assert_array_equal(result, [0., 5., -1., 4., 0.])

    def test_end_down_join_up_start_up(self):
        # R2[0] is mid-ramp and must be dropped, keeping the minimum 1.
        result = concatenate_reversals(np.array([0., 5., 1.]),
                                       np.array([2., 4., 0.]))
        np.testing.assert_array_equal(result, [0., 5., 1., 4., 0.])

    def test_end_up_join_up_start_down(self):
        result = concatenate_reversals(np.array([0., -5., -1.]),
                                       np.array([1., -4., 0.]))
        np.testing.assert_array_equal(result, [0., -5., 1., -4., 0.])

    def test_end_up_join_down_start_down(self):
        result = concatenate_reversals(np.array([0., -5., -1.]),
                                       np.array([-2., -4., 0.]))
        np.testing.assert_array_equal(result, [0., -5., -1., -4., 0.])

    def test_matches_turning_points_of_concatenation(self):
        def turning_points(v):
            d = np.diff(v)
            return v[np.r_[True, d[1:] * d[:-1] < 0, True]]

        rng = np.random.default_rng(33)
        for _ in range(500):
            r1 = turning_points(rng.normal(size=rng.integers(4, 30)))
            r2 = turning_points(rng.normal(size=rng.integers(4, 30)))
            np.testing.assert_array_equal(
                concatenate_reversals(r1, r2),
                turning_points(np.concatenate([r1, r2])))


class TestFindRainflowRangesClosesResidue(unittest.TestCase):
    def test_largest_range_is_global_range(self):
        # A random block whose residue junction joins the global extremes;
        # the largest rainflow range must be the global range.
        y = np.random.default_rng(45).normal(-1.0, 2.5, size=100)
        ranges = find_rainflow_ranges(y, k=1024)
        self.assertAlmostEqual(ranges.max(), y.max() - y.min())


class TestFindRainflowCycles(unittest.TestCase):
    def setUp(self):
        self.cycles_true = TESTDATA['cycles']
        self.residue_true = TESTDATA['residue']
        self.reversals = TESTDATA['reversals']
        self.cycles, self.residue = find_rainflow_cycles(
                                                            self.reversals)
        self.result = self.cycles
        self.result_true = self.cycles_true

    def test_cycles_allclose(self):
        np.testing.assert_allclose(self.cycles, self.cycles_true)

    def test_cycles_array_equal(self):
        np.testing.assert_array_equal(self.cycles, self.cycles_true)

    def test_residue_allclose(self):
        np.testing.assert_allclose(self.residue, self.residue_true)

    def test_residue_array_equal(self):
        np.testing.assert_array_equal(self.residue, self.residue_true)


class TestGetLoadClasses(BaseArrayTestCase, unittest.TestCase):
    def setUp(self):
        self.result_true = TESTDATA['classes']
        y = TESTDATA['dataseries']
        self.result = get_load_classes(y, k=11)


class TestGetLoadClassBoundaries(BaseArrayTestCase, unittest.TestCase):
    def setUp(self):
        self.result_true = TESTDATA['class_boundaries']
        y = TESTDATA['dataseries']
        self.result = get_load_class_boundaries(y, k=11)


class TestGetLoadClassBoundariesMinMax(BaseArrayTestCase, unittest.TestCase):
    def setUp(self):
        self.result_true = TESTDATA['class_boundaries_minmax']
        y = TESTDATA['dataseries']
        yRange = np.max(y) - np.min(y)
        self.result = get_load_class_boundaries(y, k=11, ymin=np.min(y) - yRange/2, ymax=np.max(y) + yRange/2)


class TestFindRainflowMatrix(BaseArrayTestCase, unittest.TestCase):
    def setUp(self):
        self.result_true = TESTDATA['starting_destination_rainflow_matrix']
        cycles = TESTDATA['cycles']
        bins = TESTDATA['class_boundaries']
        self.result = find_rainflow_matrix(cycles, bins, bins)


class TestFindRainflowMatrixIntBins(unittest.TestCase):
    def setUp(self):
        cycles = TESTDATA['cycles']
        self.rowbins, self.colbins, self.result = find_rainflow_matrix(
            cycles, 5, 7, return_bins=True)

    def test_bin_edge_counts_match_requested_bin_counts(self):
        # `rowbins`/`colbins` given as an int are the number of bins, which
        # needs one more edge than bins (5 bins -> 6 edges).
        self.assertEqual(self.rowbins.size, 6)
        self.assertEqual(self.colbins.size, 8)

    def test_matrix_shape_matches_requested_bin_counts(self):
        self.assertEqual(self.result.shape, (5, 7))


class TestFindRainflowRanges(BaseArrayTestCase, unittest.TestCase):
    def setUp(self):
        self.result_true = TESTDATA['ranges_total']
        self.result = find_rainflow_ranges(TESTDATA['dataseries'], k=64)


class TestFindRainflowRangesMeans(unittest.TestCase):
    def setUp(self):
        self.result_true = TESTDATA['ranges_total_means']
        _, self.result = find_rainflow_ranges(
            TESTDATA['dataseries'], k=64, return_means=True)

    def test_almost_equal(self):
        np.testing.assert_allclose(self.result, self.result_true, rtol=1e-6)


class TestFindRainflowRangesStrict(BaseArrayTestCase, unittest.TestCase):
    def setUp(self):
        self.result_true = TESTDATA['ranges_total_strict']
        self.result = find_rainflow_ranges_strict(
                                                TESTDATA['dataseries'], k=11)


class TestFindRangeCount(unittest.TestCase):
    def setUp(self):
        self.N_true = TESTDATA['ranges_count']
        self.S_true = TESTDATA['classes']
        self.N, self.S = find_range_count(
                            TESTDATA['ranges_total_strict'],
                            bins=TESTDATA['class_boundaries'])

    def test_count_allclose(self):
        np.testing.assert_allclose(self.N, self.N_true)

    def test_class_allclose(self):
        np.testing.assert_allclose(self.S, self.S_true)

    def test_count_array_equal(self):
        np.testing.assert_allclose(self.N, self.N_true)

    def test_class_array_equal(self):
        np.testing.assert_allclose(self.S, self.S_true)


class TestFindReversals(unittest.TestCase):
    def setUp(self):
        y = np.cos(2*np.pi*3.*np.arange(0, 1.01, .01)) * 25.
        self.reversal_est, self.index_est = find_reversals(y, k=64)
        self.reversal_true = np.array(
            [25., -25.,  25., -25.,  25., -25.,  25.])
        self.index_true = np.array(
            [0,  17,  34,  50,  67,  84, 100])

    def test_index(self):
        np.testing.assert_allclose(self.index_est, self.index_true)

    def test_reversal(self):
        np.testing.assert_allclose(self.reversal_est, self.reversal_true)


class TestDefaultNumberOfLoadClasses(unittest.TestCase):
    def test_functions_share_default(self):
        for func in (find_reversals, find_rainflow_ranges,
                     find_reversals_racetrack_filtered,
                     find_peak_valley_cycles, find_peak_valley_ranges):
            with self.subTest(func=func.__name__):
                k = inspect.signature(func).parameters["k"].default
                self.assertEqual(k, 5000)


class TestFindReversalsReference(unittest.TestCase):
    @staticmethod
    def reference(y, k=64, ymin=None, ymax=None):
        """Direct implementation, classifies with `np.digitize`."""
        Y = get_load_class_boundaries(y, k, ymin=ymin, ymax=ymax)
        dY = Y[1] - Y[0]
        z = Y[0] + dY/2. + (np.digitize(y, Y) - 1) * dY
        ix = np.flatnonzero(np.diff(z))
        if ix.size == 0:
            return np.array([]), np.array([], dtype=int)
        ix = np.append(ix, ix[-1]+1)
        s = np.sign(np.diff(z[ix]))
        ix = ix[np.r_[True, s[1:] != s[:-1], True]]
        return z[ix], ix

    def assert_equals_reference(self, y, **kwargs):
        rev, ix = find_reversals(y, **kwargs)
        rev_true, ix_true = self.reference(y, **kwargs)
        np.testing.assert_array_equal(ix, ix_true)
        np.testing.assert_array_equal(rev, rev_true)

    def test_matches_digitize(self):
        rng = np.random.default_rng(10)
        y = rng.normal(size=2000) * 10.
        series = {
            "random": y,
            "on boundaries": np.round(y, 1),
            "integers": rng.integers(-9, 9, 2000),
            "walk": np.cumsum(y),
            "offset": y + 1e9,
            "longer than block": rng.normal(size=2**16 + 1),
        }
        for name, yi in series.items():
            for k in (1, 10, 64, 1000, 2**16):
                with self.subTest(series=name, k=k):
                    self.assert_equals_reference(yi, k=k)

    def test_points_outside_limits(self):
        y = np.random.default_rng(10).normal(size=500) * 10.
        self.assert_equals_reference(y, k=64, ymin=-5., ymax=5.)
        self.assert_equals_reference(y, k=64, ymin=-500., ymax=500.)

    def test_other_dtypes_match_float64(self):
        y = np.random.default_rng(10).normal(size=500) * 8000.
        for dtype in ("int16", "float32"):
            yi = np.clip(y, -32000, 32000).astype(dtype)
            for k in (64, 2**16):
                with self.subTest(dtype=dtype, k=k):
                    yf = yi.astype(float)
                    np.testing.assert_array_equal(
                        find_reversals(yi, k=k), find_reversals(yf, k=k))
                    np.testing.assert_array_equal(
                        find_reversals_racetrack_filtered(yi, 5000., k=k),
                        find_reversals_racetrack_filtered(yf, 5000., k=k))

    def test_variation_close_to_rounding_error(self):
        rng = np.random.default_rng(10)
        for size in (1, 2, 5, 40):
            y = 1e16 + 2. * rng.integers(0, size + 1, 200)
            for k in (1, 10, 64):
                with self.subTest(size=size, k=k):
                    rev, _ = find_reversals(y, k=k)
                    d = np.diff(rev)
                    self.assertTrue(np.all(d != 0.))
                    self.assertTrue(np.all((d[1:] > 0.) != (d[:-1] > 0.)))


class TestFindReversalsNoVariation(unittest.TestCase):
    """Regression tests for GH issue #14: `find_reversals` (and the
    strict variant) used to raise IndexError on a dataseries with no
    turning points, instead of returning an empty result.
    """
    def test_constant_series_has_no_reversals(self):
        y = np.array([5., 5., 5., 5., 5.])
        reversals, indices = find_reversals(y)
        self.assertEqual(reversals.size, 0)
        self.assertEqual(indices.size, 0)

    def test_constant_series_has_no_reversals_strict(self):
        y = np.array([5., 5., 5., 5., 5.])
        reversals, indices = find_reversals_strict(y)
        self.assertEqual(reversals.size, 0)
        self.assertEqual(indices.size, 0)

    def test_monotonic_series_has_start_and_end_as_reversals(self):
        y = np.array([1., 2., 3., 4., 5.])
        reversals, indices = find_reversals(y)
        np.testing.assert_allclose(reversals, [1., 5.])
        np.testing.assert_allclose(indices, [0, 4])

    def test_monotonic_series_has_start_and_end_as_reversals_strict(self):
        y = np.array([1., 2., 3., 4., 5.])
        reversals, indices = find_reversals_strict(y)
        np.testing.assert_allclose(reversals, [1., 5.])
        np.testing.assert_allclose(indices, [0, 4])


class TestFindRainflowRangesNoCycles(unittest.TestCase):
    """Regression tests for GH issue #14: `find_rainflow_ranges` used to
    raise IndexError (from deep inside `find_reversals` or
    `concatenate_reversals`) instead of the documented ValueError when
    a dataseries has no rainflow cycles.
    """
    def test_constant_series_raises_value_error(self):
        y = np.array([5., 5., 5., 5., 5.])
        with self.assertRaises(ValueError):
            find_rainflow_ranges(y)

    def test_constant_series_raises_value_error_strict(self):
        y = np.array([5., 5., 5., 5., 5.])
        with self.assertRaises(ValueError):
            find_rainflow_ranges_strict(y)

    def test_monotonic_series_returns_single_half_cycle_range(self):
        y = np.array([1., 2., 3., 4., 5.])
        ranges = find_rainflow_ranges(y)
        np.testing.assert_allclose(ranges, [4.])


class TestFindRainflowCyclesReturnIndex(unittest.TestCase):
    def assert_indices_give_cycles_and_residue(self, reversals):
        cycles_true, residue_true = find_rainflow_cycles(reversals)
        cycles, residue, cix, rix = find_rainflow_cycles(
            reversals, return_index=True)
        np.testing.assert_array_equal(cycles, cycles_true)
        np.testing.assert_array_equal(residue, residue_true)
        np.testing.assert_array_equal(reversals[cix], cycles)
        np.testing.assert_array_equal(reversals[rix], residue)
        # Every reversal is used exactly once
        np.testing.assert_array_equal(
            np.sort(np.append(cix.ravel(), rix)), np.arange(reversals.size))

    def test_testdata(self):
        self.assert_indices_give_cycles_and_residue(TESTDATA['reversals'])

    def test_random(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            reversals, _ = find_reversals(rng.normal(size=200))
            self.assert_indices_give_cycles_and_residue(reversals)

    def test_no_cycles(self):
        cycles, residue, cix, rix = find_rainflow_cycles(
            np.array([0., 1.]), return_index=True)
        self.assertEqual(cycles.size, 0)
        self.assertEqual(cix.shape, (0, 2))
        self.assertEqual(cix.dtype, int)
        np.testing.assert_array_equal(residue, [0., 1.])
        np.testing.assert_array_equal(rix, [0, 1])


class TestFindRainflowRangesSortBy(unittest.TestCase):
    def setUp(self):
        self.y = np.array([10., 100., -50., 200., 10., 100., 10.])
        self.k = 2**16

    def check(self, ranges_true, means_true, indices_true, **kwargs):
        ranges, means, indices = find_rainflow_ranges(
            self.y, k=self.k, return_means=True, return_index=True, **kwargs)
        atol = np.ptp(self.y)/self.k
        np.testing.assert_allclose(ranges, ranges_true, atol=atol)
        np.testing.assert_allclose(means, means_true, atol=atol)
        np.testing.assert_array_equal(indices, indices_true)

    def test_closing_is_default(self):
        expected = [90, 90, 250], [55, 55, 75], [[4, 5], [6, 1], [3, 2]]
        self.check(*expected)
        self.check(*expected, sort_by="closing")

    def test_peak(self):
        self.check([90, 250, 90], [55, 75, 55], [[6, 1], [3, 2], [4, 5]],
                   sort_by="peak")

    def test_valley(self):
        self.check([250, 90, 90], [75, 55, 55], [[3, 2], [4, 5], [6, 1]],
                   sort_by="valley")

    def test_return_options(self):
        y = np.random.default_rng(4).normal(size=500)
        ranges, means, indices = find_rainflow_ranges(
            y, return_means=True, sort_by="peak", return_index=True)
        only_ranges = find_rainflow_ranges(y, sort_by="peak")
        self.assertIsInstance(only_ranges, np.ndarray)
        np.testing.assert_array_equal(only_ranges, ranges)
        for kwargs, second in ((dict(return_means=True), means),
                               (dict(return_index=True), indices)):
            result = find_rainflow_ranges(y, sort_by="peak", **kwargs)
            self.assertEqual(len(result), 2)
            np.testing.assert_array_equal(result[0], ranges)
            np.testing.assert_array_equal(result[1], second)

    def test_invalid_sort_by(self):
        with self.assertRaises(ValueError):
            find_rainflow_ranges(self.y, sort_by="range")


class CyclesTestCaseMixin:
    """Compare cycles and indices with expected results.

    The values are approximate because the reversals are placed in load
    classes, the indices are exact.
    """
    k = 2**16

    def check(self, func, y, cycles_true, indices_true, **kwargs):
        y = np.array(y, dtype=float)
        cycles, indices = func(y, k=self.k, return_index=True, **kwargs)
        np.testing.assert_allclose(cycles, cycles_true, atol=np.ptp(y)/self.k)
        np.testing.assert_array_equal(indices, indices_true)
        self.assertTrue(np.issubdtype(indices.dtype, np.integer))
        np.testing.assert_array_equal(func(y, k=self.k, **kwargs), cycles)


def find_rainflow_cycles_from_ranges(y, k=64, return_index=False, **kwargs):
    """Start and destination points from the output of `find_rainflow_ranges`"""
    ranges, means, indices = find_rainflow_ranges(
        y, k=k, return_means=True, return_index=True, **kwargs)
    sign = np.sign(y[indices[:, 1]] - y[indices[:, 0]])
    cycles = np.column_stack((means - sign*ranges/2, means + sign*ranges/2))
    return (cycles, indices) if return_index else cycles


class TestFindRainflowRangesTimeOrder(CyclesTestCaseMixin, unittest.TestCase):
    def check_sorted(self, y, cycles, indices):
        """`cycles` and `indices` are given in closing order"""
        cycles, indices = np.array(cycles), np.array(indices)
        rows = np.arange(len(cycles))
        for sort_by, column in (("closing", None),
                                ("peak", cycles.argmax(axis=1)),
                                ("valley", cycles.argmin(axis=1))):
            order = (rows if column is None
                     else np.argsort(indices[rows, column]))
            self.check(find_rainflow_cycles_from_ranges, y, cycles[order],
                       indices[order], sort_by=sort_by)

    def test_simple(self):
        y = [0, 50, 10, 100, 30, 80, 0]
        func = find_rainflow_cycles_from_ranges
        self.check(func, y, [[50, 10], [30, 80], [100, 0]],
                   [[1, 2], [4, 5], [3, 6]], sort_by="closing")
        self.check(func, y, [[50, 10], [100, 0], [30, 80]],
                   [[1, 2], [3, 6], [4, 5]], sort_by="peak")
        self.check(func, y, [[50, 10], [30, 80], [100, 0]],
                   [[1, 2], [4, 5], [3, 6]], sort_by="valley")

    def test_underload_before_overload(self):
        y = [10, 100, -50, 200, 10, 100, 10]
        func = find_rainflow_cycles_from_ranges
        self.check(func, y, [[10, 100], [10, 100], [200, -50]],
                   [[4, 5], [6, 1], [3, 2]], sort_by="closing")
        self.check(func, y, [[10, 100], [200, -50], [10, 100]],
                   [[6, 1], [3, 2], [4, 5]], sort_by="peak")
        self.check(func, y, [[200, -50], [10, 100], [10, 100]],
                   [[3, 2], [4, 5], [6, 1]], sort_by="valley")

    def test_small_ripple(self):
        y = [0, 100, 60, 70, 0, 100, 0]
        func = find_rainflow_cycles_from_ranges
        self.check(func, y, [[60, 70], [100, 0], [100, 0]],
                   [[2, 3], [1, 4], [5, 6]], sort_by="closing")
        self.check(func, y, [[100, 0], [60, 70], [100, 0]],
                   [[1, 4], [2, 3], [5, 6]], sort_by="peak")

    def test_starts_and_ends_at_peak(self):
        self.check_sorted([100, 0, 50, 20, 100],
                          [[50, 20], [0, 100]], [[2, 3], [1, 4]])

    def test_starts_at_valley_ends_at_peak(self):
        # Both end points are kept at the join
        self.check_sorted([0, 60, 20, 100],
                          [[60, 20], [100, 0]], [[1, 2], [3, 0]])

    def test_starts_at_peak_ends_at_valley(self):
        self.check_sorted([100, 20, 60, 0],
                          [[20, 60], [0, 100]], [[1, 2], [3, 0]])

    def test_end_point_dropped_at_join(self):
        # Falls to 30 at the end and on to 0 at the start of the repetition
        self.check_sorted([0, 100, 50, 80, 30],
                          [[50, 80], [100, 0]], [[2, 3], [1, 0]])

    def test_start_point_dropped_at_join(self):
        # Falls to 0 at the end, 30 at the start is on the way up again
        self.check_sorted([30, 100, 50, 80, 0],
                          [[50, 80], [0, 100]], [[2, 3], [4, 1]])

    def test_both_points_dropped_at_join(self):
        # Rises monotonically from -50 through the join to 100
        self.check_sorted([10, 100, 20, 60, -50, 0],
                          [[20, 60], [-50, 100]], [[2, 3], [4, 1]])

    def test_monotonic_series(self):
        self.check_sorted([1, 2, 3, 4, 5], [[5, 1]], [[4, 0]])

    def test_random(self):
        rng = np.random.default_rng(2)
        signals = [rng.normal(size=n) for n in rng.integers(5, 300, size=50)]
        # Few levels give repeated extremes and equal end points
        signals += [rng.integers(0, 5, size=n).astype(float)
                    for n in rng.integers(10, 60, size=200)]
        for y in signals:
            self.check_properties(y)

    def check_properties(self, y):
        k = 1024
        ranges, means = find_rainflow_ranges(y, k=k, return_means=True)
        rows = {}
        for sort_by in ("closing", "peak", "valley"):
            cycles, indices = find_rainflow_cycles_from_ranges(
                y, k=k, sort_by=sort_by, return_index=True)
            # The indices point to the cycles, and are used at most once
            np.testing.assert_allclose(y[indices], cycles,
                                       atol=0.51*np.ptp(y)/k)
            self.assertEqual(np.unique(indices).size, indices.size)
            peak_or_valley = {"peak": cycles.argmax(axis=1),
                              "valley": cycles.argmin(axis=1)}
            if sort_by == "closing":
                np.testing.assert_allclose(
                    np.abs(cycles[:, 1] - cycles[:, 0]), ranges)
                np.testing.assert_allclose(cycles.mean(axis=1), means,
                                           atol=1e-12)
            else:
                ix = indices[np.arange(len(indices)), peak_or_valley[sort_by]]
                self.assertTrue(np.all(np.diff(ix) > 0))
            rows[sort_by] = sorted(map(tuple, np.hstack((cycles, indices))))
        self.assertEqual(rows["peak"], rows["closing"])
        self.assertEqual(rows["valley"], rows["closing"])


def find_astm_rainflow_counts(reversals):
    """Reference: the three-point rainflow counting of ASTM E1049 (5.4.4).

    Returns the count of each (valley, peak)-pair.
    """
    counts = {}

    def add(points, count):
        key = tuple(sorted(points))
        counts[key] = counts.get(key, 0.) + count

    stack = []
    for reversal in reversals:
        stack.append(reversal)
        while len(stack) >= 3:
            X, Y = abs(stack[-1]-stack[-2]), abs(stack[-2]-stack[-3])
            if X < Y:
                break
            if len(stack) == 3:
                # Y contains the starting point
                add(stack[:2], 0.5)
                del stack[0]
            else:
                add(stack[-3:-1], 1.)
                del stack[-3:-1]
    for points in zip(stack[:-1], stack[1:]):
        add(points, 0.5)
    return counts


class TestFindRainflowRangesHalfCycles(unittest.TestCase):
    def test_astm_example(self):
        y = np.array([-2., 1., -3., 5., -1., 3., -4., 4., -2.])
        ranges, counts = find_rainflow_ranges(y, k=2**16, residue="half")
        expected = {3: 0.5, 4: 1.5, 6: 0.5, 8: 1.0, 9: 0.5}
        result = {S: counts[np.round(ranges) == S].sum() for S in expected}
        self.assertEqual(result, expected)
        self.assertEqual(counts.sum(), sum(expected.values()))

    def test_same_counts_as_astm(self):
        rng = np.random.default_rng(5)
        signals = [rng.normal(size=n) for n in rng.integers(3, 200, size=100)]
        # Few levels give many equal ranges
        signals += [rng.integers(0, 5, size=n).astype(float)
                    for n in rng.integers(10, 60, size=200)]
        for y in signals:
            reversals, reversals_ix = find_reversals(y)
            position = {ix: n for n, ix in enumerate(reversals_ix)}
            for sort_by in ("closing", "peak", "valley"):
                ranges, means, counts, indices = find_rainflow_ranges(
                    y, return_means=True, sort_by=sort_by, residue="half",
                    return_index=True)
                cycles = reversals[[[position[i] for i in ix]
                                    for ix in indices]]
                np.testing.assert_array_equal(
                    ranges, np.abs(cycles[:, 1] - cycles[:, 0]))
                np.testing.assert_array_equal(means, cycles.sum(axis=1)/2)
                result = {}
                for points, count in zip(cycles, counts):
                    key = tuple(sorted(points))
                    result[key] = result.get(key, 0.) + count
                self.assertEqual(result, find_astm_rainflow_counts(reversals))
                # y is not repeating, all cycles run forward in time
                self.assertTrue(np.all(indices[:, 0] < indices[:, 1]))

    def test_sort_by(self):
        y = np.array([10., 100., -50., 200., 10., 100., 10.])
        for sort_by, indices_true, counts_true in (
                ("closing", [[4, 5], [0, 1], [1, 2], [2, 3], [3, 6]],
                 [1., 0.5, 0.5, 0.5, 0.5]),
                ("peak", [[0, 1], [1, 2], [2, 3], [3, 6], [4, 5]],
                 [0.5, 0.5, 0.5, 0.5, 1.]),
                ("valley", [[0, 1], [1, 2], [2, 3], [4, 5], [3, 6]],
                 [0.5, 0.5, 0.5, 1., 0.5])):
            _, counts, indices = find_rainflow_ranges(
                y, k=2**16, sort_by=sort_by, residue="half", return_index=True)
            np.testing.assert_array_equal(indices, indices_true)
            np.testing.assert_array_equal(counts, counts_true)

    def test_repeat_is_default(self):
        y = np.random.default_rng(6).normal(size=500)
        ranges = find_rainflow_ranges(y)
        self.assertIsInstance(ranges, np.ndarray)
        np.testing.assert_array_equal(
            find_rainflow_ranges(y, residue="repeat"), ranges)

    def test_miner_sum(self):
        # A single range from valley to peak is half a cycle
        y = np.array([0., 100.])
        curve = LinearEnduranceCurve(90.)
        S = np.column_stack(find_rainflow_ranges(y, residue="half"))
        self.assertAlmostEqual(curve.find_miner_sum(S),
                               0.5*curve.find_miner_sum(np.array([100.])))

    def test_errors(self):
        with self.assertRaises(ValueError):
            find_rainflow_ranges(np.array([0., 1., 0.]), residue="full")
        with self.assertRaisesRegex(ValueError, "Could not find any cycles"):
            find_rainflow_ranges(np.array([5., 5., 5.]), residue="half")


class TestFindPeakValleyCycles(CyclesTestCaseMixin, unittest.TestCase):
    def test_simple(self):
        y = [0, 50, 10, 100, 30, 80, 0]
        func = find_peak_valley_cycles
        self.check(func, y, [[50, 10], [100, 30], [80, 0]],
                   [[1, 2], [3, 4], [5, 6]], start="peak")
        self.check(func, y, [[0, 50], [10, 100], [30, 80]],
                   [[0, 1], [2, 3], [4, 5]], start="valley")

    def test_underload_before_overload(self):
        self.check(find_peak_valley_cycles, [10, 100, -50, 200, 10, 100, 10],
                   [[100, -50], [200, 10], [100, 10]],
                   [[1, 2], [3, 4], [5, 6]])

    def test_small_ripple(self):
        y = [0, 100, 60, 70, 0, 100, 0]
        func = find_peak_valley_cycles
        self.check(func, y, [[100, 60], [70, 0], [100, 0]],
                   [[1, 2], [3, 4], [5, 6]], h=0)
        self.check(func, y, [[100, 0], [100, 0]], [[1, 4], [5, 6]], h=20)

    def test_unpaired_points_are_left_out(self):
        y = [100, 0, 50, 20, 80]
        func = find_peak_valley_cycles
        self.check(func, y, [[100, 0], [50, 20]], [[0, 1], [2, 3]],
                   start="peak")
        self.check(func, y, [[0, 50], [20, 80]], [[1, 2], [3, 4]],
                   start="valley")

    def test_random(self):
        rng = np.random.default_rng(3)
        for _ in range(50):
            y = rng.normal(size=200)
            for h in (0., 1.5):
                for start, sign in (("peak", -1), ("valley", 1)):
                    cycles, indices = find_peak_valley_cycles(
                        y, k=1024, h=h, start=start, return_index=True)
                    self.assertTrue(
                        np.all(sign*(cycles[:, 1] - cycles[:, 0]) > 0))
                    self.assertTrue(np.all(np.diff(indices.ravel()) > 0))
                    np.testing.assert_allclose(y[indices], cycles,
                                               atol=0.51*np.ptp(y)/1024)

    def test_invalid_arguments(self):
        y = np.array([0., 1., 0.])
        for kwargs in (dict(h=-1.), dict(h=np.nan), dict(start="closing")):
            with self.assertRaises(ValueError):
                find_peak_valley_cycles(y, **kwargs)

    def test_no_cycles(self):
        with self.assertRaises(ValueError):
            find_peak_valley_cycles(np.array([5., 5., 5.]))
        with self.assertRaises(ValueError):
            find_peak_valley_cycles(np.array([5., 5., 5.]), h=1.)
        # A single valley-peak pair has no valley after the peak
        with self.assertRaises(ValueError):
            find_peak_valley_cycles(np.array([0., 1.]), start="peak")
        # Everything is filtered out
        with self.assertRaises(ValueError):
            find_peak_valley_cycles(np.array([0., 1., 0.]), h=10.)


class TestFindPeakValleyRanges(unittest.TestCase):
    def check(self, y, ranges_true, means_true, **kwargs):
        y, k = np.array(y, dtype=float), 2**16
        ranges, means = find_peak_valley_ranges(
            y, k=k, return_means=True, **kwargs)
        atol = np.ptp(y)/k
        np.testing.assert_allclose(ranges, ranges_true, atol=atol)
        np.testing.assert_allclose(means, means_true, atol=atol)
        np.testing.assert_array_equal(
            find_peak_valley_ranges(y, k=k, **kwargs), ranges)

    def test_start(self):
        y = [0, 50, 10, 100, 30, 80, 0]
        self.check(y, [40, 70, 80], [30, 65, 40])
        self.check(y, [50, 90, 50], [25, 55, 55], start="valley")

    def test_small_ripple(self):
        y = [0, 100, 60, 70, 0, 100, 0]
        self.check(y, [40, 70, 100], [80, 35, 50])
        self.check(y, [100, 100], [50, 50], h=20)

    def test_errors(self):
        for y, kwargs in (([5., 5., 5.], {}), ([0., 1., 0.], dict(h=-1.)),
                          ([0., 1., 0.], dict(start="closing"))):
            with self.assertRaises(ValueError):
                find_peak_valley_ranges(np.array(y), **kwargs)


class TestLinearEnduranceCurve(unittest.TestCase):
    def setUp(self):
        self.m_true = 3.0
        self.Nc_true = 5.0e6
        self.Sc_true = 90
        self.C_true = self.Nc_true*self.Sc_true**self.m_true

        self.crv = LinearEnduranceCurve(self.Sc_true)
        self.crv.m = self.m_true
        self.crv.Nc = self.Nc_true

        self.stress_true = np.array([93., 122., 14., 230., 94., 12., 1.])
        self.endurance_true = (self.Sc_true / self.stress_true)**self.m_true * self.Nc_true


    def test_m(self):
        self.assertEqual(self.m_true, self.crv.m)

    def test_Nc(self):
        self.assertEqual(self.Nc_true, self.crv.Nc)

    def test_Sc(self):
        self.assertEqual(self.Sc_true, self.crv.Sc)

    def test_C(self):
        self.assertEqual(self.C_true, self.crv.C)

    def test_get_endurance(self):
        np.testing.assert_allclose(
            self.endurance_true, self.crv.get_endurance(self.stress_true))

    def test_get_stress(self):
        np.testing.assert_allclose(
            self.stress_true, self.crv.get_stress(self.endurance_true))

    def test_find_miner_sum(self):
        miner_sum = self.crv.find_miner_sum(self.stress_true)
        miner_sum_true = np.sum(1. / self.endurance_true)
        self.assertEqual(miner_sum_true, miner_sum)


class TestBiLinearEnduranceCurve(TestLinearEnduranceCurve):
    def setUp(self):
        self.m1_true = 4.0
        self.Nc_true = 5.0e6
        self.Sc_true = 29.0
        self.C1_true = self.Nc_true*self.Sc_true**self.m1_true

        self.m2_true = 6.0
        self.Nd_true = 1.0e7
        self.Sd_true = (self.Nc_true/self.Nd_true)**(1/self.m1_true)*self.Sc_true
        self.C2_true = self.Nd_true*self.Sd_true**self.m2_true

        self.crv = BiLinearEnduranceCurve(self.Sc_true)
        self.crv.m1 = self.m1_true
        self.crv.Nc = self.Nc_true
        self.crv.m2 = self.m2_true
        self.crv.Nd = self.Nd_true

        self.stress_true = np.array([93., 122., 14., 230., 94., 12., 1.])
        self.endurance_true = (self.Sc_true / self.stress_true)**self.m1_true * self.Nc_true
        S2s = self.stress_true[self.stress_true < self.Sd_true]
        self.endurance_true[self.stress_true < self.Sd_true] = (
            (self.Sd_true / S2s)**self.m2_true * self.Nd_true)

    def test_m(self):
        self.assertEqual(self.m1_true, self.crv.m1)
        self.assertEqual(self.m2_true, self.crv.m2)

    def test_Nd(self):
        self.assertEqual(self.Nd_true, self.crv.Nd)

    def test_Sd(self):
        self.assertEqual(self.Sd_true, self.crv.Sd)

    def test_C(self):
        self.assertEqual(self.C1_true, self.crv.C1)
        self.assertEqual(self.C2_true, self.crv.C2)


class TestTriLinearEnduranceCurve(TestBiLinearEnduranceCurve):
    def setUp(self):
        super().setUp()
        self.crv = TriLinearEnduranceCurve(self.Sc_true)
        self.crv.m1 = self.m1_true
        self.crv.Nc = self.Nc_true
        self.crv.m2 = self.m2_true
        self.crv.Nd = self.Nd_true

        self.Nl_true = 2.0e8
        self.crv.Nl = self.Nl_true
        self.Sl_true = (self.Nd_true / self.Nl_true) ** (1/self.m2_true) * self.Sd_true

        self.stress_true[self.stress_true < self.Sl_true] = self.Sl_true
        self.endurance_true = (self.Sc_true / self.stress_true)**self.m1_true * self.Nc_true
        S2s = self.stress_true[self.stress_true < self.Sd_true]
        self.endurance_true[self.stress_true < self.Sd_true] = (
            (self.Sd_true / S2s)**self.m2_true * self.Nd_true)
        self.endurance_true[self.stress_true < self.Sl_true] = np.inf

    def test_Sl(self):
        self.assertEqual(self.Sl_true, self.crv.Sl)

    def test_Nl(self):
        self.assertEqual(self.Nl_true, self.crv.Nl)


class TestLinearEnduranceCurveKwargs(TestLinearEnduranceCurve):
    def setUp(self):
        super().setUp()
        self.crv = LinearEnduranceCurve(
            self.Sc_true, m=self.m_true, Nc=self.Nc_true)


class TestBiLinearEnduranceCurveKwargs(TestBiLinearEnduranceCurve):
    def setUp(self):
        super().setUp()
        self.crv = BiLinearEnduranceCurve(
            self.Sc_true, m1=self.m1_true, m2=self.m2_true,
            Nc=self.Nc_true, Nd=self.Nd_true)


class TestTriLinearEnduranceCurveKwargs(TestTriLinearEnduranceCurve):
    def setUp(self):
        super().setUp()
        self.crv = TriLinearEnduranceCurve(
            self.Sc_true, m1=self.m1_true, m2=self.m2_true,
            Nc=self.Nc_true, Nd=self.Nd_true, Nl=self.Nl_true)


class TestEnduranceCurveZeroStressRange(unittest.TestCase):
    def test_zero_range_gives_no_damage_and_no_warning(self):
        for cls in (LinearEnduranceCurve, BiLinearEnduranceCurve,
                    TriLinearEnduranceCurve):
            with self.subTest(cls=cls.__name__):
                crv = cls(90.)
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    self.assertEqual(np.inf, crv.get_endurance(0.))
                    self.assertEqual(np.inf, crv.get_endurance(0))
                    self.assertEqual(
                        crv.find_miner_sum(np.array([100.])),
                        crv.find_miner_sum(np.array([0., 100.])))


class TestEnduranceCurveIntegerInput(unittest.TestCase):
    def test_integer_gives_same_result_as_float(self):
        for cls in (LinearEnduranceCurve, BiLinearEnduranceCurve,
                    TriLinearEnduranceCurve):
            crv = cls(90.)
            for N in (10**6, 3 * 10**6, 10**7, 2 * 10**8):
                with self.subTest(cls=cls.__name__, N=N):
                    self.assertEqual(crv.get_stress(float(N)),
                                     crv.get_stress(N))
            for S in (10, 60, 90, 200):
                with self.subTest(cls=cls.__name__, S=S):
                    self.assertEqual(crv.get_endurance(float(S)),
                                     crv.get_endurance(S))


class TestEnduranceCurveParameters(unittest.TestCase):
    def test_abstract_curve_cannot_be_instantiated(self):
        from .endurance import AbstractEnduranceCurve
        with self.assertRaises(TypeError):
            AbstractEnduranceCurve(90.)

    def test_defaults_are_class_attributes(self):
        crv = TriLinearEnduranceCurve(90.)
        for name in ("m1", "m2", "Nc", "Nd", "Nl"):
            self.assertEqual(getattr(TriLinearEnduranceCurve, name),
                             getattr(crv, name))
            self.assertNotIn(name, vars(crv))

    def test_kwarg_is_stored_on_instance_only(self):
        crv = LinearEnduranceCurve(90., m=3.)
        self.assertEqual(3., crv.m)
        self.assertEqual(5., LinearEnduranceCurve.m)
        self.assertEqual(5., LinearEnduranceCurve(90.).m)

    def test_class_attribute_change_applies_without_kwarg(self):
        crv_before = LinearEnduranceCurve(90.)
        with unittest.mock.patch.object(LinearEnduranceCurve, "m", 3.):
            crv_after = LinearEnduranceCurve(90.)
            self.assertEqual(3., crv_before.m)
            self.assertEqual(3., crv_after.m)
            self.assertEqual(4., LinearEnduranceCurve(90., m=4.).m)

    def test_instance_attribute_change_after_creation(self):
        crv = BiLinearEnduranceCurve(90., m1=4.)
        crv.m1 = 3.5
        self.assertEqual(3.5, crv.m1)
        self.assertEqual(3.5, crv.curve1.m)

    def test_subcurves_use_parent_parameters(self):
        crv = TriLinearEnduranceCurve(
            90., m1=4., m2=6., Nc=1.0e6, Nd=1.0e7, Nl=2.0e8)
        self.assertEqual((crv.Sc, 4., 1.0e6),
                         (crv.curve1.Sc, crv.curve1.m, crv.curve1.Nc))
        self.assertEqual((crv.Sd, 6., 1.0e7),
                         (crv.curve2.Sc, crv.curve2.m, crv.curve2.Nc))

    def test_parameters_are_keyword_only(self):
        with self.assertRaises(TypeError):
            LinearEnduranceCurve(90., 3.)

    def test_unknown_parameter_raises(self):
        with self.assertRaises(TypeError):
            LinearEnduranceCurve(90., m1=3.)
        with self.assertRaises(TypeError):
            BiLinearEnduranceCurve(90., Nl=1.0e8)


class TestRaceTrackFilter(BaseArrayTestCase, unittest.TestCase):
    def setUp(self):
        # These are the classified (binned) reversal values, consistent
        # with what `find_reversals` returns elsewhere in this file (see
        # `TestFindReversals`/`TestFindReversalsStrict`). Before the fix
        # for GH issue #28, `find_reversals_racetrack_filtered` incorrectly
        # returned the raw dataseries values at the reversal indices
        # instead, which is what this fixture used to encode.
        self.result_true = np.array(
            [4.265625,  7.359375,  2.03125, 10.28125,  5.125, 8.5625,
             2.203125, 12., 5.46875, 11.140625, 1., 9.421875,
             5.984375, 12., 3.921875, 8.21875, 1.171875, 8.5625,
             3.921875, 6.15625])
        y = TESTDATA['dataseries']
        self.result, _ = find_reversals_racetrack_filtered(y, 2, k=64)


class TestRaceTrackFilterReturnsClassifiedValues(unittest.TestCase):
    """Regression test for GH issue #28: `find_reversals_racetrack_filtered`
    returned the raw dataseries values at the reversal indices instead of
    the classified reversal values.

    The returned values should equal the classified values of `y` at the
    same indices, also when the filter removes the global extremes of `y`.
    """
    k = 64

    @staticmethod
    def get_dataseries(seed):
        np.random.seed(seed)
        return np.random.normal(size=200) * 10.

    def get_filtered_series(self, y, h):
        _, ix = find_reversals(y, k=self.k)
        z, _ = racetrack_filter(y[ix], h)
        return z

    def assert_values_are_classified_values_of_y(self, y, h):
        rev, ix = find_reversals_racetrack_filtered(y, h=h, k=self.k)
        rev_y, ix_y = find_reversals(y, k=self.k)
        binned = dict(zip(ix_y, rev_y))
        self.assertGreater(len(rev), 2)
        np.testing.assert_allclose(rev, [binned[i] for i in ix])

    def test_global_extremes_kept(self):
        y, h = self.get_dataseries(10), 5.
        z = self.get_filtered_series(y, h)
        self.assertEqual((y.min(), y.max()), (z.min(), z.max()))
        self.assert_values_are_classified_values_of_y(y, h)

    def test_global_maximum_removed_by_filter(self):
        y, h = self.get_dataseries(194), 30.
        self.assertLess(self.get_filtered_series(y, h).max(), y.max())
        self.assert_values_are_classified_values_of_y(y, h)

    def test_global_minimum_removed_by_filter(self):
        y, h = self.get_dataseries(481), 30.
        self.assertGreater(self.get_filtered_series(y, h).min(), y.min())
        self.assert_values_are_classified_values_of_y(y, h)


class TestRaceTrackFilterReference(unittest.TestCase):
    """Compare `racetrack_filter` with a direct implementation."""

    @staticmethod
    def reference_indices(y, h):
        center, ix = y[0], [0]
        for i in range(1, y.size-1):
            dy = y[i] - center
            if abs(dy) > h / 2.:
                center = y[i] - np.sign(dy) * h / 2.
                ix.append(i)
        if y.size > 1:
            ix.append(y.size-1)
        return np.array(ix, dtype=int)

    def assert_equals_reference(self, y, h):
        signal, ix = racetrack_filter(y, h)
        ix_true = self.reference_indices(y, h)
        np.testing.assert_array_equal(ix, ix_true)
        np.testing.assert_array_equal(signal, y[ix_true])
        self.assertEqual(signal.dtype, y.dtype)

    def test_random_series(self):
        rng = np.random.default_rng(10)
        for h in (0., 1., 15., 50.):
            with self.subTest(h=h):
                self.assert_equals_reference(rng.normal(size=500) * 10., h)

    def test_steps_equal_to_half_width(self):
        # Integer steps often fall exactly on the limit h/2.
        rng = np.random.default_rng(10)
        for h in (2, 4, 6):
            with self.subTest(h=h):
                self.assert_equals_reference(rng.integers(-5, 6, 500), h)

    def test_series_longer_than_chunk(self):
        rng = np.random.default_rng(10)
        n = 2**16
        for size in (n, n+1, n+2, n+3, 2*n+10):
            with self.subTest(size=size):
                self.assert_equals_reference(rng.normal(size=size) * 10., 15.)

    def test_short_series(self):
        for y in ([1.], [1., 1.], [1., 2.]):
            with self.subTest(y=y):
                self.assert_equals_reference(np.array(y), 5.)

    def test_empty_series(self):
        signal, ix = racetrack_filter(np.array([]), 5.)
        self.assertEqual((signal.size, ix.size), (0, 0))


class StressCorrectorTestCaseMixin:
    @property
    def S(self):
        return np.array([10., 30., 24., 90.])

    @property
    def Sm(self):
        return np.array([20., 40., 32., 0.])

    def test_find_transformed_stress_func(self):
        for St_est, St_true in zip(self.St_est_func, self.St_trues):
            np.testing.assert_allclose(St_est, St_true)


class TestWalkerMeanStressCorrector(unittest.TestCase,
                                    StressCorrectorTestCaseMixin):
    def setUp(self):
        gammas = [.1, .3, .5, .7, .9, 1.0]

        self.St_est_func = [
            find_walker_equivalent_stress(self.S, self.Sm, gamma)
            for gamma in gammas
        ]
        self.St_trues = np.array([
            [42.566996, 96.597423, 77.277939, 90.0],
            [30.851693, 74.492278, 59.593822, 90.0],
            [22.360680, 57.445626, 45.956501, 90.0],
            [16.206566, 44.299894, 35.439915, 90.0],
            [11.746189, 34.162402, 27.329922, 90.0],
            [10., 30., 24., 90.],
        ])


class TestSWTMeanStressCorrector(TestWalkerMeanStressCorrector):
    def setUp(self):
        self.St_est_func = [
            find_swt_equivalent_stress(self.S, self.Sm)
        ]
        self.St_trues = np.array([
            [22.360680, 57.445626, 45.956501, 90.0],
        ])


class TestMorrowMeanStressCorrector(TestWalkerMeanStressCorrector):
    def setUp(self):
        self.s = [510, 720]
        self.St_est_func = [
            find_morrow_equivalent_stress(self.S, self.Sm, sf)
            for sf in self.s
        ]
        self.St_trues = np.array([
            [10.408163, 32.553191, 25.606695, 90.0],
            [10.285714, 31.764706, 25.116279, 90.0],
        ])


class TestGoodmanMeanStressCorrector(TestMorrowMeanStressCorrector):
    def setUp(self):
        super().setUp()
        self.St_est_func = [
            find_goodman_equivalent_stress(self.S, self.Sm, su)
            for su in self.s
        ]

class TestReducedCompressiveStressCorrector(TestWalkerMeanStressCorrector):
    def setUp(self):
        alphas = [0., .1, .3, .5, .7, .9, 1.0]
        self.St_est_func = [
            find_reduced_compressive_stress(self.S, self.Sm, alpha)
            for alpha in alphas
        ]
        self.St_trues = np.array([
            [10., 30., 24., 45.],
            [10., 30., 24., 49.5],
            [10., 30., 24., 58.5],
            [10., 30., 24., 67.5],
            [10., 30., 24., 76.5],
            [10., 30., 24., 85.5],
            [10., 30., 24., 90.0],
            ])


class TestReducedCompressiveStressFullyCompressive(unittest.TestCase):
    def setUp(self):
        # Cycles from -110 to -10, from -100 to 0 and from -50 to 50
        self.S = np.array([100., 100., 100.])
        self.Sm = np.array([-60., -50., 0.])

    def test_fully_compressive_range_is_reduced_by_alpha(self):
        for alpha in [0., .3, .6, 1.0]:
            St = find_reduced_compressive_stress(self.S, self.Sm, alpha)
            St_true = np.array([alpha*100., alpha*100., 50. + alpha*50.])
            np.testing.assert_allclose(St, St_true, atol=1e-12)

    def test_transformed_range_is_never_negative(self):
        St = find_reduced_compressive_stress(self.S, self.Sm, 0.)
        self.assertTrue(np.all(St >= 0.))


class TestReducedCompressiveStressInputTypes(unittest.TestCase):
    # Fully tensile, crossing zero (two cycles) and fully compressive
    S = [50, 50, 25, 25]
    Sm = [30, 12, 0, -50]
    St_true = [50., 44.8, 20., 15.]

    def test_integer_input_is_not_truncated(self):
        S, Sm = np.array(self.S), np.array(self.Sm)
        St = find_reduced_compressive_stress(S, Sm, 0.6)
        np.testing.assert_allclose(St, self.St_true)

    def test_scalar_input(self):
        for S, Sm, St_true in zip(self.S, self.Sm, self.St_true):
            St = find_reduced_compressive_stress(S, Sm, 0.6)
            self.assertIsInstance(St, float)
            self.assertAlmostEqual(St_true, St)

    def test_input_is_not_modified(self):
        S, Sm = np.array([100.]), np.array([-60.])
        find_reduced_compressive_stress(S, Sm, 0.6)
        np.testing.assert_array_equal(S, [100.])
        np.testing.assert_array_equal(Sm, [-60.])


if __name__ == "__main__":
    unittest.main()
