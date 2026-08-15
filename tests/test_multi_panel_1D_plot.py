"""Tests for MultiPanel1DPlot's panel-target normalization."""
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
