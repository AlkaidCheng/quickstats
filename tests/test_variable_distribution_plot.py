"""Tests for VariableDistributionPlot's resolution and comparison fixes."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots import VariableDistributionPlot


def _frame(loc=0.0, n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({'x': rng.normal(loc, 1.0, n),
                         'w': rng.uniform(0.5, 1.5, n)})


@pytest.fixture
def data():
    return {'A': _frame(0.0, seed=0), 'B': _frame(0.5, seed=1)}


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


class TestConstructorSurface:

    def test_config_map_and_figure_index_accepted(self, data):
        plot = VariableDistributionPlot(
            data, config_map={'comparison': {'plot_format': 'errorbar'}},
            figure_index=None)
        assert plot.draw('x') is not None


class TestResolution:

    def test_styles_map_reaches_the_histogram(self, data):
        plot = VariableDistributionPlot(
            data, styles_map={'A': {'hist': {'linestyle': ':'}}})
        ax = plot.draw('x')
        # matplotlib normalizes ':' to a dotted dash tuple
        dotted = matplotlib.lines._get_dash_pattern(':')
        linestyles = {patch.get_linestyle() for patch in ax.patches}
        assert any(ls in (':', 'dotted', dotted) for ls in linestyles)

    def test_color_map_colors_the_histogram(self, data):
        plot = VariableDistributionPlot(data, color_map={'A': 'red'})
        ax = plot.draw('x')
        facecolors = {tuple(np.round(p.get_facecolor()[:3], 4)) for p in ax.patches}
        assert tuple(np.round(matplotlib.colors.to_rgb('red'), 4)) in facecolors


class TestComparison:

    def test_per_component_mode_is_honored(self, data):
        plot = VariableDistributionPlot(data)
        result = plot.draw('x', comparison_options={'components': [
            {'reference': 'A', 'target': 'B', 'mode': 'difference'}]})
        assert isinstance(result, tuple) and len(result) == 2

    def test_missing_target_raises_clearly(self, data):
        with pytest.raises(ValueError, match='"target"'):
            VariableDistributionPlot(data).draw(
                'x', comparison_options={'components': [{'reference': 'A'}]})

    def test_missing_reference_raises_clearly(self, data):
        with pytest.raises(ValueError, match='"reference"'):
            VariableDistributionPlot(data).draw(
                'x', comparison_options={'components': [{'target': 'B'}]})


class TestDatasetSelection:
    """An explicit selection is validated against the dataset names and the
    sample-group keys before any drawing starts."""

    def test_an_unknown_selection_raises_up_front(self, data):
        import matplotlib.pyplot as plt
        plot = VariableDistributionPlot(
            data, plot_options={'sig': {'samples': ['A']}})
        before = plt.get_fignums()
        with pytest.raises(
                ValueError,
                match=r"unknown dataset or sample group name\(s\): 'nope'; "
                      r"known: \['A', 'B', 'sig'\]"):
            plot.draw('x', datasets=['nope'])
        # the selection fails before a frame is drawn: no figure is created
        assert plt.get_fignums() == before

    def test_a_sample_group_selection_draws(self, data):
        plot = VariableDistributionPlot(
            data, plot_options={'sig': {'samples': ['A', 'B']}})
        ax = plot.draw('x', datasets=['sig'])
        assert ax.patches
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ['sig']


class TestStacked:

    def test_stacked_draws(self, data):
        ax = VariableDistributionPlot(data).draw('x', stacked=True)
        assert ax.patches

    def test_the_combined_stacked_error_is_named_by_its_stack(self, data):
        # the band covers the whole stack, so it is its own object: named by
        # config['stacked_object_id'] and addressable under that name
        plot = VariableDistributionPlot(
            data, config={'combine_stacked_error': True},
            label_map={'stacked_0.error': 'Total uncertainty'})
        ax = plot.draw('x', stacked=True, show_error=True)
        texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert 'Total uncertainty' in texts

    def test_class_state_not_mutated(self, data):
        import copy
        before = copy.deepcopy(VariableDistributionPlot.STYLES)
        plot = VariableDistributionPlot(data, styles={'hist': {'linewidth': 3}})
        plot.draw('x')
        plot.draw('x', stacked=True)
        assert VariableDistributionPlot.STYLES == before



def _handle_colors(plot):
    """The colors of the legend handles, in draw order."""
    import matplotlib.colors as mcolors
    legend = plot.axes[0].get_legend()
    return [mcolors.to_hex(handle.get_edgecolor()
                           if hasattr(handle, 'get_edgecolor')
                           else handle.get_color())
            for handle in legend.legend_handles]


class TestColorCycleConsumption:
    """The cycle advances only for a target that takes a color from it."""

    def test_a_mapped_target_does_not_consume_a_cycle_color(self, data):
        options = {name: {'samples': [name]} for name in ('A', 'B')}
        mapped = VariableDistributionPlot(data, plot_options=options,
                                          color_map={'A': 'red'})
        plain = VariableDistributionPlot(data, plot_options=options)
        mapped.draw(column_name='x')
        plain.draw(column_name='x')
        # 'B' takes the first cycle color either way: mapping 'A' must not
        # shift what the next unmapped target draws
        assert _handle_colors(mapped)[1] == _handle_colors(plain)[0]

    def test_a_styled_target_does_not_consume_a_cycle_color(self, data):
        styled = VariableDistributionPlot(
            data,
            plot_options={'A': {'samples': ['A'], 'styles': {'color': 'red'}},
                          'B': {'samples': ['B']}})
        plain = VariableDistributionPlot(
            data, plot_options={name: {'samples': [name]} for name in ('A', 'B')})
        styled.draw(column_name='x')
        plain.draw(column_name='x')
        assert _handle_colors(styled)[1] == _handle_colors(plain)[0]

class TestCombinedStackedErrorColor:
    """A combined stacked error band without an explicit color inherits the
    realized color of the drawn stack."""

    def test_the_combined_band_inherits_the_stack_color(self):
        rng = np.random.default_rng(3)
        data = {'s1': pd.DataFrame({'v': rng.normal(5, 2, 300)}),
                's2': pd.DataFrame({'v': rng.normal(4, 2, 300)})}
        plot = VariableDistributionPlot(
            data,
            plot_options={'s1': {'stack_index': 0}, 's2': {'stack_index': 0}},
            config={'combine_stacked_error': True})
        ax = plot.draw('v', stacked=True)
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_hex
        shade = {to_hex(patch.get_facecolor()) for patch in ax.patches
                 if patch.get_facecolor()[3] > 0}
        # the band takes a stack color, not the base gray default
        assert to_hex('gray') not in shade
        plt.close('all')

