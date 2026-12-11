"""Unit tests for quickstats.maths.numerics."""
import numpy as np
import pytest

from quickstats.maths.numerics import get_rmin_rmax, is_integer, reorder_arrays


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


class TestIsInteger:

    def test_nan_and_the_infinities_are_not_integers(self):
        for value in (np.nan, np.inf, -np.inf, np.float32('nan')):
            assert not is_integer(value)
        assert is_integer(np.float32(7.0)) and not is_integer(7.5)

    def test_numpy_scalars_give_a_python_bool(self):
        assert is_integer(np.float32(7.0)) is True
        assert is_integer(np.int64(5)) is True


class TestGetRminRmax:

    def test_a_pair_becomes_a_tuple(self):
        assert get_rmin_rmax([0, 1]) == (0, 1)
        assert get_rmin_rmax(np.array([2.0, 2.0])) == (2.0, 2.0)

    @pytest.mark.parametrize("bad_range, message", [
        ((1, 0), "minimum 1 is larger than its maximum 0"),
        ((0, 1, 2), "must be a pair"),
        ((1,), "must be a pair"),
        (5, "must be a pair"),
    ])
    def test_a_range_that_is_not_an_ordered_pair_raises(self, bad_range, message):
        with pytest.raises(ValueError, match=message):
            get_rmin_rmax(bad_range)

    def test_infinite_ends_are_accepted_only_on_request(self):
        with pytest.raises(ValueError, match="not finite"):
            get_rmin_rmax((-np.inf, 1))
        assert get_rmin_rmax((-np.inf, 1), require_finite=False) == (-np.inf, 1)
