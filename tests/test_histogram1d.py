"""Unit tests for quickstats.concepts.Histogram1D: the arithmetic error
propagation."""
import numpy as np
import pytest

from quickstats.concepts import Histogram1D


def _hist(content, errors=None):
    content = np.asarray(content, dtype=float)
    return Histogram1D(bin_content=content, bin_edges=np.arange(content.size + 1, dtype=float),
                       bin_errors=errors, error_mode='sumw2')


class TestDivisionErrors:
    """sigma(a / b)^2 = (a / b)^2 * ((sigma_a / a)^2 + (sigma_b / b)^2)."""

    @pytest.mark.parametrize('a, sa, b, sb', [
        (4.0, 0.2, 2.0, 0.0),
        (4.0, 0.0, 2.0, 0.2),
        (1.0, 0.1, 4.0, 0.3),
        (30.0, 5.0, 100.0, 10.0),
    ])
    def test_the_propagated_error(self, a, sa, b, sb):
        ratio = _hist([a], [sa] if sa else None) / _hist([b], [sb] if sb else None)
        expected = (a / b) * np.hypot(sa / a, sb / b)
        assert ratio.bin_content == pytest.approx([a / b])
        assert ratio.bin_errors[0] == pytest.approx([expected])
        assert ratio.bin_errors[1] == pytest.approx([expected])

    def test_asymmetric_errors_propagate_side_by_side(self):
        ratio = _hist([4.0], [[0.2], [0.4]]) / _hist([2.0], [[0.1], [0.3]])
        assert ratio.bin_errors[0] == pytest.approx([2.0 * np.hypot(0.2 / 4, 0.1 / 2)])
        assert ratio.bin_errors[1] == pytest.approx([2.0 * np.hypot(0.4 / 4, 0.3 / 2)])

    def test_a_reversed_division_uses_the_same_formula(self):
        # 8 / hist: sigma = 8 * sigma_b / b^2
        ratio = 8.0 / _hist([2.0], [0.2])
        assert ratio.bin_content == pytest.approx([4.0])
        assert ratio.bin_errors[0] == pytest.approx([8.0 * 0.2 / 4.0])

    def test_no_errors_on_either_side_gives_none(self):
        assert (_hist([4.0]) / _hist([2.0])).bin_errors is None
