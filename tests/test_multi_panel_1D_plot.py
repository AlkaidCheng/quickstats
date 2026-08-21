"""Tests for MultiPanel1DPlot's column model: panels from yattribs,
datasets overlaid per panel, legends, and per-panel argument validation."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots import MultiPanel1DPlot


@pytest.fixture
def scan():
    x = np.linspace(-2, 2, 21)
    return pd.DataFrame({'mu': x, 'qmu': x ** 2, 'alt': np.abs(x)})


@pytest.fixture
def frame():
    return pd.DataFrame({'x': [1.0, 2.0, 3.0],
                         'y': [1.0, 4.0, 9.0],
                         'z': [2.0, 3.0, 4.0]})


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


class TestPanelModel:
    """The panels follow the yattribs columns — one per column — and the
    drawn datasets overlay in every panel."""

    def test_a_single_frame_draws_one_panel_per_column(self, scan):
        plot = MultiPanel1DPlot(scan)
        axes = plot.draw('mu', ['qmu', 'alt'])
        assert len(axes) == 2
        assert axes[0].lines and axes[1].lines

    def test_a_single_string_yattrib_draws_one_panel(self, scan):
        plot = MultiPanel1DPlot(scan)
        axes = plot.draw('mu', 'qmu')
        assert len(axes) == 1 and axes[0].lines

    def test_every_dataset_overlays_in_every_panel(self, scan):
        plot = MultiPanel1DPlot({'a': scan, 'b': scan})
        axes = plot.draw('mu', ['qmu', 'alt'])
        assert len(axes) == 2
        assert len(axes[0].lines) == 2 and len(axes[1].lines) == 2

    def test_a_datasets_selection_restricts_the_overlay(self, scan):
        plot = MultiPanel1DPlot({'a': scan, 'b': scan})
        axes = plot.draw('mu', ['qmu', 'alt'], datasets=['b'])
        assert len(axes[0].lines) == 1 and len(axes[1].lines) == 1

    def test_an_unknown_dataset_raises(self, scan):
        plot = MultiPanel1DPlot({'a': scan, 'b': scan})
        with pytest.raises(ValueError, match="'nope'"):
            plot.draw('mu', 'qmu', datasets=['nope'])

    def test_a_selection_on_an_unnamed_dataset_raises(self, scan):
        plot = MultiPanel1DPlot(scan)
        with pytest.raises(ValueError):
            plot.draw('mu', 'qmu', datasets=['a'])

    def test_a_repeated_column_draws_its_own_panel(self, frame):
        # the same quantity may fill several panels (e.g. with different
        # dataset subsets per panel); columns do not key the legends
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', ['y', 'y'], datasets=[['a', 'b'], ['b']])
        assert len(axes[0].lines) == 2 and len(axes[1].lines) == 1


def _legend_texts(ax):
    legend = ax.get_legend()
    if legend is None:
        return []
    return [text.get_text() for text in legend.get_texts()]


class TestPanelLegends:
    """Each panel legends its own labeled entries by default; an explicit
    legend_order restricts and orders the entries on every panel."""

    def test_default_draw_legends_every_panel(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', ['y', 'z'])
        assert _legend_texts(axes[0]) == ['a', 'b']
        assert _legend_texts(axes[1]) == ['a', 'b']

    def test_label_map_labels_panel_entries(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame},
                                label_map={'a': 'Dataset A', 'b': 'Dataset B'})
        axes = plot.draw('x', ['y', 'z'], datasets=['a'])
        assert _legend_texts(axes[0]) == ['Dataset A']
        assert _legend_texts(axes[1]) == ['Dataset A']

    def test_a_panel_scoped_color_reaches_one_panel_only(self, frame):
        plot = MultiPanel1DPlot({'a': frame},
                                color_map={'axis_0.a': 'purple'})
        axes = plot.draw('x', ['y', 'z'])
        assert axes[0].lines[0].get_color() == 'purple'
        assert axes[1].lines[0].get_color() != 'purple'

    def test_explicit_legend_order(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', ['y', 'z'], legend_order=['b', 'a'])
        assert _legend_texts(axes[0]) == ['b', 'a']
        assert _legend_texts(axes[1]) == ['b', 'a']


class TestPerPanelValidation:
    """Every per-panel argument is either a scalar (broadcast) or a list of
    one entry per panel; a wrong-length list raises instead of truncating."""

    def test_scalar_arguments_broadcast(self, frame):
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        axes = plot.draw('x', ['y', 'z'], logys=True)
        assert [ax.get_yscale() for ax in axes] == ['log', 'log']

    def test_per_panel_logys_apply(self, frame):
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        axes = plot.draw('x', ['y', 'z'], logys=[True, False])
        assert [ax.get_yscale() for ax in axes] == ['log', 'linear']

    @pytest.mark.parametrize('length', [1, 3])
    def test_wrong_length_logys_raise(self, frame, length):
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        with pytest.raises(ValueError,
                           match='`logys` must be a boolean.*`yattribs`'):
            plot.draw('x', ['y', 'z'], logys=[True] * length)

    def test_numeric_arguments_report_their_type(self, frame):
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        with pytest.raises(ValueError, match='`ymins` must be a number'):
            plot.draw('x', ['y', 'z'], ymins=[0.0])

    def test_string_arguments_report_their_type(self, frame):
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        with pytest.raises(ValueError, match='`ylabels` must be a string'):
            plot.draw('x', ['y', 'z'], ylabels=['only one'])

    def test_matched_lengths_draw(self, frame):
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        axes = plot.draw('x', ['y', 'z'],
                         ylabels=['top', 'bottom'], ymins=[0.0, 0.0],
                         ymaxs=[10.0, 10.0])
        assert [ax.get_ylabel() for ax in axes] == ['top', 'bottom']


class TestTwoPanelParity:
    """The polish aligning MultiPanel with the retired two-panel class:
    bottom-only xlabel, the 0.3 default y padding, and the per-panel
    datasets form."""

    def test_xlabel_lands_on_the_last_panel_only(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', ['y', 'z'], xlabel='mass')
        assert [ax.get_xlabel() for ax in axes] == ['', 'mass']

    def test_y_padding_defaults_to_a_fraction(self, frame):
        plot = MultiPanel1DPlot({'a': frame})
        padded = plot.draw('x', 'y')[0].get_ylim()
        plot = MultiPanel1DPlot({'a': frame})
        tight = plot.draw('x', 'y', ypads=0.0)[0].get_ylim()
        assert padded[1] > tight[1]

    def test_a_per_panel_selection_draws_its_own_subsets(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', ['y', 'z'], datasets=[['a', 'b'], ['b']])
        assert len(axes[0].lines) == 2 and len(axes[1].lines) == 1

    def test_a_bare_name_entry_means_a_one_dataset_panel(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', ['y', 'z'], datasets=['a', ['a', 'b']])
        assert len(axes[0].lines) == 1 and len(axes[1].lines) == 2

    def test_a_flat_selection_still_overlays_every_panel(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', ['y', 'z'], datasets=['b'])
        assert len(axes[0].lines) == 1 and len(axes[1].lines) == 1

    def test_a_wrong_length_per_panel_selection_raises(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        with pytest.raises(ValueError, match='one entry per `yattribs`'):
            plot.draw('x', ['y', 'z'], datasets=[['a'], ['b'], ['a']])

    def test_an_unknown_name_in_a_per_panel_entry_raises(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        with pytest.raises(ValueError, match="'nope'"):
            plot.draw('x', ['y', 'z'], datasets=[['a'], ['nope']])
