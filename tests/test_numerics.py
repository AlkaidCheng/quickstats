"""Unit tests for quickstats.maths.numerics."""
import numpy as np

from quickstats.maths.numerics import reorder_arrays


class TestReorderArrays:

    def test_descending_by_the_first_array(self):
        keys = np.array([1.0, 3.0, 2.0])
        labels = np.array(['a', 'c', 'b'])
        reorder_arrays(keys, labels)
        np.testing.assert_array_equal(keys, [3.0, 2.0, 1.0])
        np.testing.assert_array_equal(labels, ['c', 'b', 'a'])
        names = np.array([b'b', b'c', b'a'])
        reorder_arrays(names)
        np.testing.assert_array_equal(names, [b'c', b'b', b'a'])
        values = np.array([1.0, np.nan, 3.0])
        reorder_arrays(values)
        np.testing.assert_array_equal(values, [3.0, 1.0, np.nan])

    def test_descending_by_integer_boolean_and_date_keys(self):
        counts = np.array([0, 2, 1], dtype=np.uint8)
        reorder_arrays(counts)
        np.testing.assert_array_equal(counts, [2, 1, 0])
        offsets = np.array([5, -128, 3], dtype=np.int8)
        reorder_arrays(offsets)
        np.testing.assert_array_equal(offsets, [5, 3, -128])
        flags = np.array([False, True, False])
        reorder_arrays(flags)
        np.testing.assert_array_equal(flags, [True, False, False])
        dates = np.array(['2026-01-01', '2026-03-01', '2026-02-01'], dtype='datetime64[D]')
        reorder_arrays(dates)
        np.testing.assert_array_equal(dates, np.array(['2026-03-01', '2026-02-01', '2026-01-01'], dtype='datetime64[D]'))
