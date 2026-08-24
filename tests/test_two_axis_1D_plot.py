"""Tests for TwoAxis1DPlot's column model and combined legend."""
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import pytest

from quickstats.plots import TwoAxis1DPlot


@pytest.fixture
def frame():
    return pd.DataFrame({'x': [1.0, 2.0, 3.0],
                         'rate': [9.0, 4.0, 1.0],
                         'eff': [0.9, 0.7, 0.4],
                         'purity': [0.5, 0.8, 0.95],
                         'rate_err': [0.3, 0.2, 0.1]})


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


class TestColumnModel:
    """Each axis draws its own columns of the one table; every drawn
    column is a legend entry under its name."""

    def test_one_column_per_axis(self, frame):
        ax1, ax2 = TwoAxis1DPlot(frame).draw('x', 'rate', 'eff')
        assert len(ax1.lines) == 1 and len(ax2.lines) == 1

    def test_lists_draw_one_line_per_column(self, frame):
        ax1, ax2 = TwoAxis1DPlot(frame).draw('x', ['rate'],
                                             ['eff', 'purity'])
        assert len(ax1.lines) == 1 and len(ax2.lines) == 2

    def test_columns_take_distinct_cycle_colors(self, frame):
        ax1, ax2 = TwoAxis1DPlot(frame).draw('x', 'rate', 'eff')
        assert ax1.lines[0].get_color() != ax2.lines[0].get_color()

    def test_column_scoped_overrides_land(self, frame):
        plot = TwoAxis1DPlot(frame,
                             color_map={'rate': 'crimson'},
                             label_map={'eff': 'Efficiency'},
                             styles={'eff.plot': {'linestyle': '--'}})
        ax1, ax2 = plot.draw('x', 'rate', 'eff')
        assert ax1.lines[0].get_color() == 'crimson'
        assert ax2.lines[0].get_linestyle() == '--'
        assert _legend_texts(ax2) == ['rate', 'Efficiency']

    def test_error_columns_decorate_the_data(self, frame):
        plot = TwoAxis1DPlot(frame)
        ax1, _ = plot.draw('x', 'rate', 'eff',
                           yerrloattribs_first='rate_err',
                           yerrhiattribs_first='rate_err')
        assert ax1.collections or len(ax1.containers)

    def test_a_mapping_of_frames_is_rejected(self, frame):
        # a dict input is read as one dataset built from its columns
        # (DataFormat.SINGLE), so a dict of DataFrames is unreadable
        with pytest.raises(TypeError, match='cannot read a mapping of frames'):
            TwoAxis1DPlot({'a': frame, 'b': frame})


class TestCombinedLegend:
    """The combined legend lives on the secondary (topmost) axes so no
    secondary-axis artist paints over it."""

    def test_legend_drawn_on_secondary_axes(self, frame):
        ax1, ax2 = TwoAxis1DPlot(frame).draw('x', 'rate', 'eff')
        assert ax1.get_legend() is None
        assert _legend_texts(ax2) == ['rate', 'eff']

    def test_legend_order_preserved(self, frame):
        _, ax2 = TwoAxis1DPlot(frame).draw('x', 'rate', 'eff',
                                           legend_order=['eff', 'rate'])
        assert _legend_texts(ax2) == ['eff', 'rate']


class TestColumnAssignment:
    """A column belongs to exactly one axis, once, and must be a column
    of the data; a bad assignment raises before anything is drawn."""

    def test_a_column_on_both_axes_raises(self, frame):
        with pytest.raises(ValueError, match='both axes'):
            TwoAxis1DPlot(frame).draw('x', 'rate', 'rate')

    def test_a_duplicated_column_raises(self, frame):
        with pytest.raises(ValueError,
                           match='duplicated column.*yattribs_first'):
            TwoAxis1DPlot(frame).draw('x', ['rate', 'rate'], 'eff')

    def test_an_unknown_column_raises(self, frame):
        with pytest.raises(ValueError, match="unknown column.*nope"):
            TwoAxis1DPlot(frame).draw('x', 'rate', 'nope')

    def test_a_mismatched_error_list_raises(self, frame):
        with pytest.raises(ValueError,
                           match='yerrloattribs_first.*one entry per'):
            TwoAxis1DPlot(frame).draw('x', 'rate', 'eff',
                                      yerrloattribs_first=['a', 'b'])
