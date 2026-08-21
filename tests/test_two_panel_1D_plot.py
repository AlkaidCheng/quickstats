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
    """Each panel registers its datasets under its own domain, so a dataset
    can appear in both panels and each panel legends its own entries."""

    def test_shared_dataset_in_both_panels(self, frame):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame})
        ax_upper, ax_lower = plot.draw(
            'x', 'up', 'dn',
            datasets_upper=['A', 'B'], datasets_lower=['A'])
        assert _legend_texts(ax_upper) == ['A', 'B']
        assert _legend_texts(ax_lower) == ['A']

    def test_datasets_default_to_all(self, frame):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert _legend_texts(ax_upper) == ['A', 'B']
        assert _legend_texts(ax_lower) == ['A', 'B']

    def test_single_dataframe_input(self, frame):
        ax_upper, ax_lower = TwoPanel1DPlot(frame).draw('x', 'up', 'dn')
        assert ax_upper.lines and ax_lower.lines

    def test_legend_order_accepts_bare_names(self, frame):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame})
        ax_upper, ax_lower = plot.draw(
            'x', 'up', 'dn', legend_order=['B', 'A'])
        assert _legend_texts(ax_upper) == ['B', 'A']
        assert _legend_texts(ax_lower) == ['B', 'A']

    def test_a_panel_scoped_color_reaches_one_panel_only(self, frame):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame},
                              color_map={'upper.A': 'red'})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert ax_upper.lines[0].get_color() == 'red'
        assert ax_lower.lines[0].get_color() != 'red'

    def test_a_panel_scoped_style_reaches_one_panel_only(self, frame):
        plot = TwoPanel1DPlot({'A': frame},
                              styles={'upper.A.plot': {'linestyle': '--'}})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert ax_upper.lines[0].get_linestyle() == '--'
        assert ax_lower.lines[0].get_linestyle() == '-'

    def test_a_panel_scoped_label_reaches_one_panel_only(self, frame):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame},
                              label_map={'upper.A': 'Upper A'})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert _legend_texts(ax_upper) == ['Upper A', 'B']
        assert _legend_texts(ax_lower) == ['A', 'B']

    def test_bare_dataset_styles_cascade_to_both_panels(self, frame):
        plot = TwoPanel1DPlot({'A': frame}, styles={'A.plot': {'linestyle': ':'}})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert {line.get_linestyle() for line in ax_upper.lines + ax_lower.lines} == {':'}


class TestConstructorSurface:
    """The ctor exposes the standard MultiDataPlot surface and refuses the
    panel role words as dataset names."""

    def test_color_map_colors_dataset(self, frame):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame}, color_map={'A': '#123456'})
        ax_upper, _ = plot.draw('x', 'up', 'dn')
        assert '#123456' in [line.get_color() for line in ax_upper.lines]

    def test_config_map_switches_error_format_per_dataset(self, frame):
        frame = frame.assign(lo=frame['up'] - 0.1, hi=frame['up'] + 0.1)
        plot = TwoPanel1DPlot({'A': frame, 'B': frame},
                              config_map={'A': {'error_format': 'errorbar'}})
        ax_upper, _ = plot.draw(
            'x', 'up', 'dn',
            yerrloattrib_upper='lo', yerrhiattrib_upper='hi')
        # B keeps the default fill band; A renders an errorbar container instead
        from matplotlib.collections import PolyCollection
        assert len(ax_upper.containers) == 1
        assert len([c for c in ax_upper.collections
                    if isinstance(c, PolyCollection)]) == 1

    def test_verbosity_accepted(self, frame):
        plot = TwoPanel1DPlot({'A': frame}, verbosity='WARNING')
        plot.draw('x', 'up', 'dn')

    def test_color_cycle_lower_removed(self, frame):
        with pytest.raises(TypeError):
            TwoPanel1DPlot({'A': frame}, color_cycle_lower='autumn')

    def test_panel_names_are_reserved(self, frame):
        for name in ('upper', 'lower'):
            with pytest.raises(ValueError, match='reserved'):
                TwoPanel1DPlot({name: frame})


class TestPanelColorCycle:
    """The lower panel's color cycle is the 'lower.axis' entry of
    color_cycle_map: the axis is the object the colormap is mapped to."""

    def test_lower_cycle_recolors_lower_panel_only(self, frame):
        import matplotlib.colors as mcolors
        plot = TwoPanel1DPlot({'A': frame, 'B': frame},
                              color_cycle_map={'lower.axis': 'autumn'})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        upper = {mcolors.to_hex(line.get_color()) for line in ax_upper.lines}
        lower = {mcolors.to_hex(line.get_color()) for line in ax_lower.lines}
        assert upper.isdisjoint(lower)


class TestPanelLegendStyles:
    """Each panel's legend resolves from the domain-qualified
    '<panel>.legend' entry, falling back to the base 'legend' entry."""

    def test_base_legend_styles_reach_both_panels(self, frame):
        plot = TwoPanel1DPlot({'A': frame}, styles={'legend': {'fontsize': 19}})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        for ax in (ax_upper, ax_lower):
            assert [t.get_fontsize() for t in ax.get_legend().get_texts()] == [19]

    def test_domain_qualified_entry_targets_one_panel(self, frame):
        plot = TwoPanel1DPlot({'A': frame},
                              styles={'lower.legend': {'loc': 'lower left'}})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert ax_lower.get_legend()._loc == 3
        assert ax_upper.get_legend()._loc != 3

    def test_domain_entry_beats_base_entry(self, frame):
        plot = TwoPanel1DPlot(
            {'A': frame},
            styles={'legend': {'fontsize': 19}, 'upper.legend': {'fontsize': 8}})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert [t.get_fontsize() for t in ax_upper.get_legend().get_texts()] == [8]
        assert [t.get_fontsize() for t in ax_lower.get_legend().get_texts()] == [19]

    def test_styles_map_spelling(self, frame):
        plot = TwoPanel1DPlot({'A': frame},
                              styles_map={'lower': {'legend': {'loc': 'center'}}})
        _, ax_lower = plot.draw('x', 'up', 'dn')
        assert ax_lower.get_legend()._loc == 10


class TestStateHygiene:
    """Repeated draws leave class-level and caller dicts untouched."""

    def test_no_mutation_across_draws(self, frame):
        import copy
        styles_before = copy.deepcopy(TwoPanel1DPlot.STYLES)
        config_before = copy.deepcopy(TwoPanel1DPlot.CONFIG)
        user_styles = {'lower.legend': {'loc': 'lower left'}}
        plot = TwoPanel1DPlot({'A': frame}, styles=user_styles)
        plot.draw('x', 'up', 'dn')
        plot.draw('x', 'up', 'dn')
        assert TwoPanel1DPlot.STYLES == styles_before
        assert TwoPanel1DPlot.CONFIG == config_before
        assert user_styles == {'lower.legend': {'loc': 'lower left'}}

class TestPanelCycles:
    """color_cycle supplies both panels with independent cycling;
    a color_cycle_map entry keyed '<panel>.axis' overrides one panel,
    falling back to the shared cycle."""

    def test_class_default_cycle_is_simple_contrast(self, frame):
        ax_upper, _ = TwoPanel1DPlot({'A': frame}).draw('x', 'up', 'dn')
        assert ax_upper.lines[0].get_color().lower() == '#ed553b'

    def test_shared_cycle_starts_fresh_in_each_panel(self, frame):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        upper_colors = [line.get_color() for line in ax_upper.lines]
        lower_colors = [line.get_color() for line in ax_lower.lines]
        assert upper_colors == lower_colors
        assert len(set(upper_colors)) == 2

    def test_panel_cycle_map_overrides_one_panel(self, frame):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame},
                              color_cycle_map={'lower.axis': 'viridis'})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        upper_colors = [line.get_color() for line in ax_upper.lines]
        lower_colors = [line.get_color() for line in ax_lower.lines]
        assert upper_colors != lower_colors

    def test_upper_panel_hides_the_shared_x_tick_labels(self, frame):
        ax_upper, ax_lower = TwoPanel1DPlot({'A': frame}).draw('x', 'up', 'dn')
        ax_upper.figure.canvas.draw()
        assert not any(t.get_visible() and t.get_text()
                       for t in ax_upper.get_xticklabels())

