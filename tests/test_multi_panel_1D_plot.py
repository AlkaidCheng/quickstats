"""Tests for MultiPanel1DPlot's panel handling: panel-entry normalization,
legends, and per-panel argument validation."""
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
                         'y': [1.0, 4.0, 9.0]})


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


class TestPanelDatasetNormalization:
    """A bare panel_datasets entry means a one-dataset panel; None, the name
    of single-frame data's un-named dataset, normalizes like a string."""

    def test_a_bare_none_entry_draws_the_single_frame(self, scan):
        plot = MultiPanel1DPlot(scan)
        axes = plot.draw('mu', 'qmu', panel_datasets=[None])
        assert axes[0].lines

    def test_a_bare_none_entry_matches_the_nested_form(self, scan):
        flat = MultiPanel1DPlot(scan)
        flat_axes = flat.draw('mu', ['qmu', 'alt'], panel_datasets=[None, None])
        flat_ys = [tuple(ax.lines[0].get_ydata()) for ax in flat_axes]
        nested = MultiPanel1DPlot(scan)
        nested_axes = nested.draw('mu', ['qmu', 'alt'],
                                  panel_datasets=[[None], [None]])
        assert [tuple(ax.lines[0].get_ydata()) for ax in nested_axes] == flat_ys

    def test_bare_string_entries_still_draw(self, scan):
        plot = MultiPanel1DPlot({'a': scan, 'b': scan})
        axes = plot.draw('mu', 'qmu', panel_datasets=['a', ['a', 'b']])
        assert len(axes) == 2
        assert len(axes[0].lines) == 1
        assert len(axes[1].lines) == 2


def _legend_texts(ax):
    legend = ax.get_legend()
    if legend is None:
        return []
    return [text.get_text() for text in legend.get_texts()]


class TestPanelLegends:
    """Each panel legends its own labelled entries by default; an explicit
    legend_order restricts and orders the entries on every panel."""

    def test_default_draw_legends_every_panel(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', 'y', panel_datasets=[['a'], ['b']])
        assert _legend_texts(axes[0]) == ['a']
        assert _legend_texts(axes[1]) == ['b']

    def test_default_draw_multi_dataset_panel(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', 'y', panel_datasets=[['a', 'b'], ['b']])
        assert _legend_texts(axes[0]) == ['a', 'b']
        assert _legend_texts(axes[1]) == ['b']

    def test_label_map_labels_panel_entries(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame},
                                label_map={'a': 'Dataset A', 'b': 'Dataset B'})
        axes = plot.draw('x', 'y', panel_datasets=[['a'], ['b']])
        assert _legend_texts(axes[0]) == ['Dataset A']
        assert _legend_texts(axes[1]) == ['Dataset B']

    def test_a_panel_scoped_color_reaches_one_panel_only(self, frame):
        plot = MultiPanel1DPlot({'a': frame},
                                color_map={'axis_0.a': 'purple'})
        axes = plot.draw('x', 'y', panel_datasets=[['a'], ['a']])
        assert axes[0].lines[0].get_color() == 'purple'
        assert axes[1].lines[0].get_color() != 'purple'

    def test_explicit_legend_order(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', 'y', panel_datasets=[['a', 'b'], ['b']],
                         legend_order=['b', 'a'])
        assert _legend_texts(axes[0]) == ['b', 'a']
        assert _legend_texts(axes[1]) == ['b']


class TestPerPanelValidation:
    """Every per-panel argument is either a scalar (broadcast) or a list of
    one entry per panel; a wrong-length list raises instead of truncating."""

    def test_scalar_arguments_broadcast(self, frame):
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        axes = plot.draw('x', 'y', panel_datasets=['A', 'B'], logys=True)
        assert [ax.get_yscale() for ax in axes] == ['log', 'log']

    def test_per_panel_logys_apply(self, frame):
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        axes = plot.draw('x', 'y', panel_datasets=['A', 'B'],
                         logys=[True, False])
        assert [ax.get_yscale() for ax in axes] == ['log', 'linear']

    @pytest.mark.parametrize('length', [1, 3])
    def test_wrong_length_logys_raise(self, frame, length):
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        with pytest.raises(ValueError,
                           match='`logys` must be a boolean.*`panel_datasets`'):
            plot.draw('x', 'y', panel_datasets=['A', 'B'],
                      logys=[True] * length)

    def test_numeric_arguments_report_their_type(self, frame):
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        with pytest.raises(ValueError, match='`ymins` must be a number'):
            plot.draw('x', 'y', panel_datasets=['A', 'B'], ymins=[0.0])

    def test_string_arguments_report_their_type(self, frame):
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        with pytest.raises(ValueError, match='`ylabels` must be a string'):
            plot.draw('x', 'y', panel_datasets=['A', 'B'],
                      ylabels=['only one'])

    def test_matched_lengths_draw(self, frame):
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        axes = plot.draw('x', 'y', panel_datasets=['A', 'B'],
                         ylabels=['top', 'bottom'], ymins=[0.0, 0.0],
                         ymaxs=[10.0, 10.0])
        assert [ax.get_ylabel() for ax in axes] == ['top', 'bottom']
