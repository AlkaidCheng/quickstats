"""Unit tests for quickstats.maths.masking.get_mask: the three forms of a
mask condition and their refusals."""
import numpy as np
import pytest

from quickstats.maths.masking import get_mask, get_runs, select_entries

X = np.array([1.0, 2.0, 3.0, 4.0])
Y = np.array([10.0, 20.0, 30.0, 40.0])


class TestMaskForms:

    def test_a_range_masks_the_open_interval(self):
        np.testing.assert_array_equal(get_mask(X, (1.5, 3.5)), [False, True, True, False])
        np.testing.assert_array_equal(get_mask(X, [2, 3]), [False, False, False, False])

    def test_a_four_bound_range_needs_y(self):
        np.testing.assert_array_equal(get_mask(X, (0, 5, 15, 35), Y), [False, True, True, False])
        with pytest.raises(ValueError, match='needs y'):
            get_mask(X, (0, 5, 15, 35))

    def test_a_predicate_takes_x_or_x_and_y(self):
        np.testing.assert_array_equal(get_mask(X, lambda x: x > 3), [False, False, False, True])
        np.testing.assert_array_equal(get_mask(X, lambda x, y: y < 15, Y), [True, False, False, False])

    def test_the_flags_themselves(self):
        np.testing.assert_array_equal(get_mask(X, [True, False, False, True]), [True, False, False, True])
        np.testing.assert_array_equal(get_mask(X, np.zeros(4, dtype=bool)), [False] * 4)


class TestRefusals:

    def test_y_must_match_x(self):
        with pytest.raises(ValueError, match='shape of x'):
            get_mask(X, (1, 2), Y[:2])

    def test_a_range_has_two_or_four_bounds(self):
        with pytest.raises(ValueError, match='two or four bounds|\\(xmin, xmax\\)'):
            get_mask(X, (1, 2, 3))

    def test_the_mask_must_fit_the_points(self):
        with pytest.raises(ValueError, match='shape of x'):
            get_mask(X, [True, False])
        with pytest.raises(ValueError, match='boolean'):
            get_mask(X, lambda x: x * 2)

    def test_an_unsupported_condition(self):
        with pytest.raises(TypeError, match='invalid mask condition'):
            get_mask(X, 'inside')


class TestRuns:

    def test_the_contiguous_runs_of_true(self):
        assert get_runs([False, True, True, False, True]) == [slice(1, 3), slice(4, 5)]
        assert get_runs([True, True]) == [slice(0, 2)]
        assert get_runs([False, False]) == [] and get_runs([]) == []


class TestSelectEntries:

    def test_a_slice_is_copied_and_an_index_is_new(self):
        values = np.arange(4.0)
        sliced = select_entries(values, slice(1, 3))
        sliced[0] = 100.0
        assert values[1] == 1.0 and sliced.tolist() == [100.0, 2.0]
        assert select_entries(values, [0, 3]).tolist() == [0.0, 3.0]
        assert select_entries(values, values > 2).tolist() == [3.0]

    def test_a_tuple_or_an_empty_list_picks_by_index(self):
        values = np.arange(4.0)
        assert select_entries(values, (0, 3)).tolist() == [0.0, 3.0]
        assert select_entries(values, []).tolist() == []
