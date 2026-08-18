"""Tests for HistogramPlot's input forms."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

from quickstats.concepts import Histogram1D, StackedHistogram
from quickstats.plots import HistogramPlot


EDGES = np.linspace(0.0, 10.0, 11)


def _hist(content):
    return Histogram1D(bin_content=np.asarray(content, dtype=float), bin_edges=EDGES)


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


class TestInputForms:
    """The three documented input forms all draw with defaults."""

    def test_single_unnamed_histogram_draws(self):
        ax = HistogramPlot(_hist(np.full(10, 5.0))).draw()
        assert len(ax.patches) > 0

    def test_named_histograms_draw(self):
        ax = HistogramPlot({'a': _hist(np.full(10, 5.0)),
                            'b': _hist(np.full(10, 3.0))}).draw()
        assert len(ax.patches) > 0

    def test_stacked_histogram_draws_with_per_component_colors(self):
        stack = StackedHistogram({'s1': _hist(np.full(10, 3.0)),
                                  's2': _hist(np.full(10, 2.0))})
        ax = HistogramPlot({'stk': stack}).draw()
        facecolors = {patch.get_facecolor() for patch in ax.patches}
        assert len(facecolors) >= 2

    def test_a_user_stacked_key_does_not_collide(self):
        stack = StackedHistogram({'s1': _hist(np.full(10, 3.0)),
                                  's2': _hist(np.full(10, 2.0))})
        plot = HistogramPlot({'stk': stack},
                             styles={'hist': {'stacked': False}})
        ax = plot.draw()
        assert len(ax.patches) > 0


class TestErrorLabelResolution:
    """The error and masked legend labels resolve through get_target_label,
    so templates fill, wildcards match, and an isolated entry replaces the
    target's own label."""

    @staticmethod
    def _errhist():
        return Histogram1D(bin_content=np.full(10, 20.0), bin_edges=EDGES,
                           bin_errors=np.full(10, 2.0))

    @staticmethod
    def _legend_texts(plot):
        ax = plot.draw(show_error=True)
        legend = ax.get_legend()
        return [t.get_text() for t in legend.get_texts()] if legend else []

    def test_an_error_label_template_fills(self):
        plot = HistogramPlot(
            {'a': self._errhist()},
            label_map={'a.error': 'Stat %(x_label)s', 'x_label': 'unc'},
            config={'isolate_error_legend': True})
        assert 'Stat unc' in self._legend_texts(plot)

    def test_a_wildcard_error_entry_matches(self):
        plot = HistogramPlot(
            {'a': self._errhist()}, label_map={'*.error': 'MC stat'},
            config={'isolate_error_legend': True})
        assert 'MC stat' in self._legend_texts(plot)

    def test_an_isolated_entry_replaces_the_target_label(self):
        plot = HistogramPlot(
            {'a': self._errhist()},
            label_map={'a': 'Data', 'a.error': 'Stat only'},
            config={'isolate_error_legend': True})
        texts = self._legend_texts(plot)
        assert 'Data' in texts and 'Stat only' in texts
