"""Tests for HistogramPlot's input forms."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

from matplotlib.colors import to_hex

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

class TestInheritColor:
    """An error component takes an explicit color of its own (styles entry or
    map, per component) over the inherited one; inheritance reads the realized
    color of the drawn artist and is gated by the per-target inherit_color
    config."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        import matplotlib.pyplot as plt
        plt.close('all')

    @staticmethod
    def _hist():
        edges = np.linspace(0, 10, 21)
        return Histogram1D(bin_content=np.full(20, 50.0), bin_edges=edges,
                           error_mode='poisson')

    @staticmethod
    def _visible_patch_colors(ax):
        return {to_hex(patch.get_facecolor()) for patch in ax.patches
                if patch.get_facecolor()[3] > 0}

    def test_inheritance_reads_the_realized_color(self):
        # the marker edge is the visible identity of an errorbar plot; the
        # error inherits it rather than the resolved 'color'
        plot = HistogramPlot(
            {'A': self._hist()},
            config={'plot_format': 'errorbar', 'error_format': 'shade'},
            styles={'A.errorbar': {'markeredgecolor': 'red', 'color': 'blue'}})
        ax = plot.draw()
        assert to_hex('red') in self._visible_patch_colors(ax)

    def test_an_explicit_error_color_beats_inheritance(self):
        plot = HistogramPlot({'A': self._hist()},
                             styles={'A.fill_between': {'facecolor': 'purple'}},
                             config={'error_format': 'fill'})
        ax = plot.draw()
        fills = {to_hex(coll.get_facecolor()[0]) for coll in ax.collections}
        assert to_hex('purple') in fills

    def test_inherit_color_off_leaves_the_base_default(self):
        plot = HistogramPlot({'A': self._hist()},
                             config={'inherit_color': False})
        ax = plot.draw()
        assert self._visible_patch_colors(ax) == {to_hex('gray')}

    def test_inherit_color_scopes_per_target(self):
        plot = HistogramPlot({'A': self._hist(), 'B': self._hist()},
                             config_map={'B': {'inherit_color': False}})
        ax = plot.draw()
        colors = self._visible_patch_colors(ax)
        # B's shade stays gray while A's inherits its plot color
        assert to_hex('gray') in colors and len(colors) == 2


class TestComparisonPanelStyles:

    def test_comparison_scoped_styles_reach_the_panel_ylabel(self):
        import matplotlib.pyplot as plt
        edges = np.linspace(0, 10, 21)
        h = Histogram1D(bin_content=np.full(20, 50.0), bin_edges=edges,
                        error_mode='poisson')
        plot = HistogramPlot({'A': h, 'B': h},
                             styles={'comparison.ylabel': {'fontsize': 23}})
        _, ax_ratio = plot.draw(
            comparison_options={'components': [
                {'reference': 'A', 'target': 'B'}]})
        assert ax_ratio.yaxis.label.get_size() == 23
        plt.close('all')

class TestComparisonInheritColor:
    """A comparison component inherits the color of its target's
    drawn artist and its error follows the component; an explicit component
    color wins, and the per-domain inherit_color config gates it."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        import matplotlib.pyplot as plt
        plt.close('all')

    @staticmethod
    def _hist():
        edges = np.linspace(0, 10, 21)
        return Histogram1D(bin_content=np.full(20, 50.0), bin_edges=edges,
                           error_mode='poisson')

    @staticmethod
    def _visible_patch_colors(ax):
        return {to_hex(patch.get_facecolor()) for patch in ax.patches
                if patch.get_facecolor()[3] > 0}

    def _draw(self, component, **plot_kwargs):
        plot = HistogramPlot({'A': self._hist(), 'B': self._hist()},
                             **plot_kwargs)
        return plot.draw(comparison_options={'components': [component]})

    def test_the_comparison_error_matches_its_target(self):
        _, ax_ratio = self._draw(
            {'reference': 'A', 'target': 'B', 'error_format': 'shade'},
            styles={'B.hist': {'color': 'red'}})
        assert to_hex('red') in self._visible_patch_colors(ax_ratio)

    def test_an_explicit_component_color_wins(self):
        _, ax_ratio = self._draw(
            {'reference': 'A', 'target': 'B', 'error_format': 'shade',
             'error_styles': {'color': 'purple'}})
        assert to_hex('purple') in self._visible_patch_colors(ax_ratio)

    def test_inherit_color_off_leaves_the_base_default(self):
        _, ax_ratio = self._draw(
            {'reference': 'A', 'target': 'B', 'error_format': 'shade'},
            config={'inherit_color': False})
        assert self._visible_patch_colors(ax_ratio) == {to_hex('gray')}

    def test_the_gate_scopes_to_the_comparison_domain(self):
        _, ax_ratio = self._draw(
            {'reference': 'A', 'target': 'B', 'error_format': 'shade'},
            styles={'B.hist': {'color': 'red'}},
            config_map={'comparison_A_B': {'inherit_color': False}})
        colors = self._visible_patch_colors(ax_ratio)
        assert to_hex('red') not in colors
        assert to_hex('gray') in colors

