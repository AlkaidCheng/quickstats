"""Unit tests for quickstats.maths.errors: the (low, high) form every error
input takes and the selection of a pair."""
import numpy as np
import pytest

from quickstats.maths.errors import bounds_to_errors, regularize_errors, select_errors


class TestRegularizeErrors:
    """Numbers need the size, arrays set it, and every refusal says what is
    wrong."""

    def test_numbers_need_the_size_and_arrays_set_it(self):
        low, high = regularize_errors(0.5, size=3)
        assert low == pytest.approx([0.5] * 3) and high == pytest.approx([0.5] * 3)
        low, high = regularize_errors((1, 2), size=2)
        assert low == pytest.approx([1, 1]) and high == pytest.approx([2, 2])
        low, high = regularize_errors([1, 2, 3])
        assert low == pytest.approx([1, 2, 3]) and high is not low
        assert regularize_errors([1, 2, 3], size=3)[1] == pytest.approx([1, 2, 3])

    def test_the_name_is_optional(self):
        with pytest.raises(ValueError, match='^errors must be non-negative'):
            regularize_errors([-1])
        with pytest.raises(ValueError, match='^yerr must be non-negative'):
            regularize_errors([-1], name='yerr')

    @pytest.mark.parametrize('errors, size, message', [
        pytest.param(0.5, None, 'need the size option', id='number-without-size'),
        pytest.param(([1, 2], [1, 2, 3]), None, 'differ in length, 2 and 3', id='pair-lengths'),
        pytest.param([1, 2, 3], 2, r'one entry per value \(2\), got 3', id='size-mismatch'),
        pytest.param((1, [1, 2]), 2, 'both be numbers or both be arrays', id='mixed-pair'),
        pytest.param(np.ones((3, 2)), None, 'numbers or one-dimensional arrays', id='2d'),
        pytest.param(([1], [1], [1]), None, r'\(low, high\) pair, got 3 entries', id='triple'),
        pytest.param([np.inf, 1], None, 'finite', id='infinite'),
    ])
    def test_the_refusals_say_what_is_wrong(self, errors, size, message):
        with pytest.raises(ValueError, match=message):
            regularize_errors(errors, size=size)

    def test_non_finite_errors_pass_only_when_allowed(self):
        with pytest.raises(ValueError, match='finite'):
            regularize_errors([np.nan, 1.0])
        low, high = regularize_errors([np.nan, np.inf], finite=False)
        assert np.isnan(low[0]) and np.isinf(high[1])
        with pytest.raises(ValueError, match='non-negative'):
            regularize_errors([-1.0, np.nan], finite=False)


class TestSelectErrors:

    def test_select_errors_picks_a_pair(self):
        errors = (np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
        low, high = select_errors(errors, [0, 2])
        assert low == pytest.approx([1, 3]) and high == pytest.approx([4, 6])
        assert select_errors(None, [0]) is None
        picked = select_errors(errors, slice(0, 2))[0]
        picked[0] = 100.0
        assert errors[0][0] == 1.0


class TestBoundsToErrors:

    def test_positions_become_offsets(self):
        low, high = bounds_to_errors([1.0, 2.0], [0.5, 1.0], [1.5, 3.0])
        assert low == pytest.approx([0.5, 1.0]) and high == pytest.approx([0.5, 1.0])
        assert bounds_to_errors([1.0], None, None) is None

    def test_half_a_pair_is_refused(self):
        with pytest.raises(ValueError, match='^the y bounds must be given as a pair'):
            bounds_to_errors([1.0], [0.5], None, 'y')
        with pytest.raises(ValueError, match='^the values bounds'):
            bounds_to_errors([1.0], None, [1.5])
