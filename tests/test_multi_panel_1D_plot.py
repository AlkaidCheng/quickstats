"""Tests for MultiPanel1DPlot's panel-target normalization and legends."""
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


class TestPanelTargetNormalization:
    """A bare panel_targets entry means a one-target panel; the None target
    key of a single-DataFrame data normalizes like a string."""

    def test_a_bare_none_entry_draws_the_single_frame(self, scan):
        plot = MultiPanel1DPlot(scan)
        axes = plot.draw('mu', 'qmu', panel_targets=[None])
        assert axes[0].lines

    def test_a_bare_none_entry_matches_the_nested_form(self, scan):
        flat = MultiPanel1DPlot(scan)
        flat_axes = flat.draw('mu', ['qmu', 'alt'], panel_targets=[None, None])
        flat_ys = [tuple(ax.lines[0].get_ydata()) for ax in flat_axes]
        nested = MultiPanel1DPlot(scan)
        nested_axes = nested.draw('mu', ['qmu', 'alt'],
                                  panel_targets=[[None], [None]])
        assert [tuple(ax.lines[0].get_ydata()) for ax in nested_axes] == flat_ys

    def test_bare_string_entries_still_draw(self, scan):
        plot = MultiPanel1DPlot({'a': scan, 'b': scan})
        axes = plot.draw('mu', 'qmu', panel_targets=['a', ['a', 'b']])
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
        axes = plot.draw('x', 'y', panel_targets=[['a'], ['b']])
        assert _legend_texts(axes[0]) == ['a']
        assert _legend_texts(axes[1]) == ['b']

    def test_default_draw_multi_target_panel(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', 'y', panel_targets=[['a', 'b'], ['b']])
        assert _legend_texts(axes[0]) == ['a', 'b']
        assert _legend_texts(axes[1]) == ['b']

    def test_label_map_labels_panel_entries(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame},
                                label_map={'a': 'Dataset A', 'b': 'Dataset B'})
        axes = plot.draw('x', 'y', panel_targets=[['a'], ['b']])
        assert _legend_texts(axes[0]) == ['Dataset A']
        assert _legend_texts(axes[1]) == ['Dataset B']

    def test_explicit_legend_order(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', 'y', panel_targets=[['a', 'b'], ['b']],
                         legend_order=['b', 'a'])
        assert _legend_texts(axes[0]) == ['b', 'a']
        assert _legend_texts(axes[1]) == ['b']
