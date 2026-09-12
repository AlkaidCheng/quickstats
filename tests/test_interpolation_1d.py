"""Unit tests for quickstats.maths.interpolation.interpolate_1d and its
named strategies."""
import numpy as np
import pytest

from quickstats.maths.interpolation import InterpolationMethod, interpolate_1d

X = [0.0, 1.0, 2.0]
Y = [0.0, 10.0, 40.0]


class TestStrategies:
    """Values between the points follow the strategy; outside the points
    every named strategy holds the nearest end point."""

    def test_linear_is_the_default(self):
        assert interpolate_1d(0.5, X, Y) == pytest.approx([5])
        assert interpolate_1d([0.5, 1.5, 3, -1], X, Y) == pytest.approx([5, 25, 40, 0])

    @pytest.mark.parametrize('method, expected', [
        pytest.param('nearest', [0, 10, 40, 0, 40], id='nearest'),
        pytest.param('previous', [0, 10, 10, 0, 40], id='previous'),
        pytest.param('next', [10, 40, 40, 0, 40], id='next'),
    ])
    def test_the_step_strategies(self, method, expected):
        assert interpolate_1d([0.4, 1.4, 1.6, -1, 5], X, Y, method) == pytest.approx(expected)
        assert interpolate_1d([0.4, 1.4, 1.6, -1, 5], X, Y, InterpolationMethod.parse(method)) \
            == pytest.approx(expected)

    def test_nearest_takes_the_earlier_point_on_a_tie(self):
        assert interpolate_1d(0.5, X, Y, 'nearest') == pytest.approx([0])

    def test_cubic_passes_through_the_points_and_holds_the_ends(self):
        x = np.linspace(0, 3, 7)
        y = x ** 3
        assert interpolate_1d(x, x, y, 'cubic') == pytest.approx(y)
        assert interpolate_1d(1.25, x, y, InterpolationMethod.CUBIC) == pytest.approx([1.25 ** 3], rel=1e-2)
        assert interpolate_1d([-1, 10], x, y, 'cubic') == pytest.approx([0, 27])

    def test_a_callable_strategy(self):
        constant = interpolate_1d([0.5, 1.5], X, Y, lambda x_new, x, y: np.full(x_new.shape, y.max()))
        assert constant == pytest.approx([40, 40])


class TestRefusals:

    def test_an_unknown_method(self):
        with pytest.raises(ValueError, match='InterpolationMethod'):
            interpolate_1d(0.5, X, Y, 'quintic')

    def test_the_points_must_match_and_number_two(self):
        with pytest.raises(ValueError, match='shape of x'):
            interpolate_1d(0.5, X, Y[:2])
        with pytest.raises(ValueError, match='at least two'):
            interpolate_1d(0.5, [1], [1])
