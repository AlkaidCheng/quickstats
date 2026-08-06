"""Tests for TwoPanel1DPlot's panel-scoped drawing."""
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import pytest

from quickstats.plots import TwoPanel1DPlot


@pytest.fixture
def frame():
    return pd.DataFrame({'x': [1.0, 2.0, 3.0],
                         'up': [1.0, 2.0, 3.0],
                         'dn': [0.5, 1.0, 1.5]})


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


def _legend_texts(ax):
    legend = ax.get_legend()
    if legend is None:
        return []
    return [text.get_text() for text in legend.get_texts()]


class TestPanelScopedDraw:
    """Each panel registers its targets under its own domain, so a target can
    appear in both panels and each panel legends its own entries."""

    def test_shared_target_in_both_panels(self, frame):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame})
        ax_upper, ax_lower = plot.draw(
            'x', 'up', 'dn',
            targets_upper=['A', 'B'], targets_lower=['A'])
        assert _legend_texts(ax_upper) == ['A', 'B']
        assert _legend_texts(ax_lower) == ['A']

    def test_targets_default_to_all(self, frame):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert _legend_texts(ax_upper) == ['A', 'B']
        assert _legend_texts(ax_lower) == ['A', 'B']

    def test_single_dataframe_input(self, frame):
        ax_upper, ax_lower = TwoPanel1DPlot(frame).draw('x', 'up', 'dn')
        assert ax_upper.lines and ax_lower.lines

    def test_legend_order_accepts_bare_names(self, frame):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame})
        ax_upper, _ = plot.draw(
            'x', 'up', 'dn', legend_order_upper=['B', 'A'])
        assert _legend_texts(ax_upper) == ['B', 'A']

    def test_bare_target_styles_cascade_to_both_panels(self, frame):
        plot = TwoPanel1DPlot({'A': frame}, styles={'A.plot': {'linestyle': ':'}})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert {line.get_linestyle() for line in ax_upper.lines + ax_lower.lines} == {':'}
