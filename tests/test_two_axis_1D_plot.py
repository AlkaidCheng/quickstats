"""Tests for TwoAxis1DPlot's column model, per-axis options and combined legend."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots import TwoAxis1DPlot
from quickstats.plots.stat_plot_config import AverageLineH
from tests.helpers import legend_texts


@pytest.fixture
def frame():
    return pd.DataFrame({'x': [1.0, 2.0, 3.0],
                         'rate': [9.0, 4.0, 1.0],
                         'eff': [0.9, 0.7, 0.4],
                         'purity': [0.5, 0.8, 0.95],
                         'rate_err': [0.3, 0.2, 0.1]})


class TestColumnModel:
    """Each axis draws its own columns of the one table; every drawn
    column is a legend entry under its name."""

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
        assert legend_texts(ax2) == ['rate', 'Efficiency']

    def test_a_mapping_of_frames_is_rejected(self, frame):
        # a dict input is read as one dataset built from its columns
        # (DataFormat.SINGLE), so a dict of DataFrames is unreadable
        with pytest.raises(TypeError, match='cannot read a mapping of frames'):
            TwoAxis1DPlot({'a': frame, 'b': frame})


class TestErrorColumns:
    """The error columns of one axis band that axis alone, under the label
    of the column they belong to."""

    @pytest.mark.parametrize('kwargs, banded, bare, label, edges', [
        pytest.param({'yerrloattribs_first': 'rate_lo',
                      'yerrhiattribs_first': 'rate_hi'},
                     0, 1, 'rate', (8.5, 9.5), id='first-axis'),
        pytest.param({'yerrloattribs_second': 'eff_lo',
                      'yerrhiattribs_second': 'eff_hi'},
                     1, 0, 'eff', (0.85, 0.95), id='second-axis'),
    ])
    def test_the_error_columns_band_their_own_axis(
            self, frame, kwargs, banded, bare, label, edges):
        frame = frame.assign(rate_lo=frame['rate'] - 0.5,
                             rate_hi=frame['rate'] + 0.5,
                             eff_lo=frame['eff'] - 0.05,
                             eff_hi=frame['eff'] + 0.05)
        axes = TwoAxis1DPlot(frame).draw('x', 'rate', 'eff', **kwargs)
        assert not axes[bare].collections
        band, = axes[banded].collections
        assert band.get_label() == label
        vertices = band.get_paths()[0].vertices
        at_first = np.round(vertices[vertices[:, 0] == 1.0][:, 1], 3)
        assert (at_first.min(), at_first.max()) == edges
        assert legend_texts(axes[1]) == ['rate', 'eff']

    def test_offset_errors_band_around_the_line(self, frame):
        """offset_error reads the error columns as distances from the
        drawn values instead of absolute band edges."""
        axes = TwoAxis1DPlot(frame).draw(
            'x', 'rate', 'eff',
            yerrloattribs_first='rate_err', yerrhiattribs_first='rate_err',
            offset_error=True)
        band, = axes[0].collections
        vertices = band.get_paths()[0].vertices
        at_first = np.round(vertices[vertices[:, 0] == 1.0][:, 1], 3)
        assert (at_first.min(), at_first.max()) == (8.7, 9.3)


class TestStatConfigurations:
    """Statistical annotations are configured by column name and draw on
    the axis their column belongs to."""

    def test_columns_register_their_own_stat_handles(self, frame):
        plot = TwoAxis1DPlot(frame)
        plot.configure_stats([AverageLineH()], datasets=['rate', 'eff'])
        ax1, ax2 = plot.draw('x', 'rate', 'eff')
        assert len(ax1.lines) == 2 and len(ax2.lines) == 2
        assert ('rate.stat_handle_0' in plot.legend_data.domains
                and 'eff.stat_handle_0' in plot.legend_data.domains)

    def test_the_annotations_measure_their_own_column(self, frame):
        plot = TwoAxis1DPlot(frame)
        plot.configure_stats([AverageLineH()], datasets=['rate', 'eff'])
        ax1, ax2 = plot.draw('x', 'rate', 'eff')
        assert ax1.lines[1].get_ydata()[0] == \
            pytest.approx(frame['rate'].values.mean())
        assert ax2.lines[1].get_ydata()[0] == \
            pytest.approx(frame['eff'].values.mean())


class TestPerAxisOptions:
    """Labels, limits and scales are set per axis."""

    def test_each_axis_takes_its_own_label_limits_and_scale(self, frame):
        ax1, ax2 = TwoAxis1DPlot(frame).draw(
            'x', 'rate', 'eff',
            ylabel_first='Rate', ylabel_second='Efficiency',
            ymin_first=0.0, ymax_first=10.0,
            ymin_second=0.1, ymax_second=1.0,
            logy_second=True)
        assert (ax1.get_ylabel(), ax2.get_ylabel()) == ('Rate', 'Efficiency')
        assert ax1.get_ylim() == (0.0, 10.0)
        assert ax2.get_ylim() == (0.1, 1.0)
        assert (ax1.get_yscale(), ax2.get_yscale()) == ('linear', 'log')

    def test_the_shared_x_label_is_drawn_once(self, frame):
        """The x axis belongs to the primary axes, so only it carries the
        shared label; a second copy would render off-canvas."""
        ax1, ax2 = TwoAxis1DPlot(frame).draw('x', 'rate', 'eff',
                                             xlabel='threshold')
        assert (ax1.get_xlabel(), ax2.get_xlabel()) == ('threshold', '')


class TestAxisTickSides:
    """The two y-axes keep their ticks apart through the ``primary_axis``
    and ``secondary_axis`` entries of STYLES_MAP."""

    @staticmethod
    def _sides(ax):
        tick = ax.yaxis.get_major_ticks()[0]
        return (tick.tick1line.get_visible(), tick.label1.get_visible(),
                tick.tick2line.get_visible(), tick.label2.get_visible())

    def test_the_axes_take_opposite_sides_by_default(self, frame):
        ax1, ax2 = TwoAxis1DPlot(frame).draw('x', 'rate', 'eff')
        assert self._sides(ax1) == (True, True, False, False)
        assert self._sides(ax2) == (False, False, True, True)

    def test_a_styles_map_entry_moves_the_secondary_ticks(self, frame):
        plot = TwoAxis1DPlot(frame, styles_map={
            'secondary_axis': {'axis': {'y_axis_styles': {
                'left': True, 'labelleft': True,
                'right': False, 'labelright': False}}}})
        _, ax2 = plot.draw('x', 'rate', 'eff')
        assert self._sides(ax2) == (True, True, False, False)


class TestCombinedLegend:
    """The combined legend lives on the secondary (topmost) axes so no
    secondary-axis artist paints over it."""

    def test_legend_drawn_on_secondary_axes(self, frame):
        ax1, ax2 = TwoAxis1DPlot(frame).draw('x', 'rate', 'eff')
        assert ax1.get_legend() is None
        assert legend_texts(ax2) == ['rate', 'eff']

    def test_legend_order_preserved(self, frame):
        _, ax2 = TwoAxis1DPlot(frame).draw('x', 'rate', 'eff',
                                           legend_order=['eff', 'rate'])
        assert legend_texts(ax2) == ['eff', 'rate']


class TestColumnAssignment:
    """A column belongs to exactly one axis, once, and must be a column
    of the data; a bad assignment raises before anything is drawn."""

    @pytest.mark.parametrize('kwargs, match', [
        pytest.param({'yattribs_first': 'rate', 'yattribs_second': 'rate'},
                     'both axes', id='one-column-on-both-axes'),
        pytest.param({'yattribs_first': ['rate', 'rate'],
                      'yattribs_second': 'eff'},
                     r'duplicated column.*yattribs_first', id='duplicated-column'),
        pytest.param({'yattribs_first': 'rate', 'yattribs_second': 'nope'},
                     'unknown column.*nope', id='unknown-column'),
        pytest.param({'yattribs_first': 'rate', 'yattribs_second': 'eff',
                      'yerrloattribs_first': ['a', 'b']},
                     r'yerrloattribs_first.*one entry per',
                     id='mismatched-error-list'),
    ])
    def test_a_bad_assignment_raises(self, frame, kwargs, match):
        with pytest.raises(ValueError, match=match):
            TwoAxis1DPlot(frame).draw('x', **kwargs)
