"""Tests for TwoPanel1DPlot's panel-scoped drawing."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots import TwoPanel1DPlot
from tests.helpers import legend_texts


@pytest.fixture
def frame():
    return pd.DataFrame({'x': [1.0, 2.0, 3.0],
                         'up': [1.0, 2.0, 3.0],
                         'dn': [0.5, 1.0, 1.5]})


def _first_color(ax):
    return ax.lines[0].get_color()


def _first_linestyle(ax):
    return ax.lines[0].get_linestyle()


def _legend_fontsizes(ax):
    return [text.get_fontsize() for text in ax.get_legend().get_texts()]


def _legend_box(ax):
    """The rendered legend box of `ax`, in axes coordinates."""
    figure = ax.figure
    figure.canvas.draw()
    return ax.get_legend().get_window_extent(
        figure.canvas.get_renderer()).transformed(ax.transAxes.inverted())


def _legend_in_the_lower_left(ax):
    box = _legend_box(ax)
    return box.x1 < 0.5 and box.y1 < 0.5


def _legend_over_the_middle(ax):
    box = _legend_box(ax)
    return box.x0 < 0.5 < box.x1 and box.y0 < 0.5 < box.y1


class TestPanelScopedDraw:
    """Each panel registers its datasets under its own domain, so a dataset
    can appear in both panels and each panel legends its own entries."""

    def test_shared_dataset_in_both_panels(self, frame):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame})
        ax_upper, ax_lower = plot.draw(
            'x', 'up', 'dn',
            datasets_upper=['A', 'B'], datasets_lower=['A'])
        assert legend_texts(ax_upper) == ['A', 'B']
        assert legend_texts(ax_lower) == ['A']

    def test_datasets_default_to_all(self, frame):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert legend_texts(ax_upper) == ['A', 'B']
        assert legend_texts(ax_lower) == ['A', 'B']

    def test_legend_order_accepts_bare_names(self, frame):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame})
        ax_upper, ax_lower = plot.draw(
            'x', 'up', 'dn', legend_order=['B', 'A'])
        assert legend_texts(ax_upper) == ['B', 'A']
        assert legend_texts(ax_lower) == ['B', 'A']

    @pytest.mark.parametrize('options, read, upper, lower', [
        pytest.param({'color_map': {'upper.A': 'red'}},
                     _first_color, 'red', '#ED553B', id='color'),
        pytest.param({'styles': {'upper.A.plot': {'linestyle': '--'}}},
                     _first_linestyle, '--', '-', id='style'),
        pytest.param({'label_map': {'upper.A': 'Upper A'}},
                     legend_texts, ['Upper A', 'B'], ['A', 'B'], id='label'),
        pytest.param({'styles': {'A.plot': {'linestyle': ':'}}},
                     _first_linestyle, ':', ':', id='bare-key-cascades'),
    ])
    def test_a_panel_scoped_entry_reaches_its_panel_alone(
            self, frame, options, read, upper, lower):
        plot = TwoPanel1DPlot({'A': frame, 'B': frame}, **options)
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert read(ax_upper) == upper
        assert read(ax_lower) == lower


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

    def test_color_cycle_lower_removed(self, frame):
        with pytest.raises(TypeError):
            TwoPanel1DPlot({'A': frame}, color_cycle_lower='autumn')

    def test_panel_names_are_reserved(self, frame):
        for name in ('upper', 'lower'):
            with pytest.raises(ValueError, match='reserved'):
                TwoPanel1DPlot({name: frame})


class TestPanelLegendStyles:
    """Each panel's legend resolves from the domain-qualified
    '<panel>.legend' entry, falling back to the base 'legend' entry."""

    @pytest.mark.parametrize('options, upper, lower', [
        pytest.param({'styles': {'legend': {'fontsize': 19}}},
                     [19.0], [19.0], id='base-entry'),
        pytest.param({'styles': {'legend': {'fontsize': 19},
                                 'upper.legend': {'fontsize': 8}}},
                     [8.0], [19.0], id='domain-beats-base'),
    ])
    def test_a_panel_legend_takes_its_own_entry(
            self, frame, options, upper, lower):
        plot = TwoPanel1DPlot({'A': frame}, **options)
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert _legend_fontsizes(ax_upper) == upper
        assert _legend_fontsizes(ax_lower) == lower

    @pytest.mark.parametrize('options, moved', [
        pytest.param({'styles': {'lower.legend': {'loc': 'lower left'}}},
                     _legend_in_the_lower_left, id='domain-qualified-entry'),
        pytest.param({'styles_map': {'lower': {'legend': {'loc': 'center'}}}},
                     _legend_over_the_middle, id='styles_map-spelling'),
    ])
    def test_a_panel_scoped_location_moves_that_panel_alone(
            self, frame, options, moved):
        plot = TwoPanel1DPlot({'A': frame}, **options)
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert moved(ax_lower)
        assert not moved(ax_upper)


class TestPanelLayout:
    """The panel geometry comes from the 'gridspec' styles entry, which the
    draw arguments override."""

    @staticmethod
    def _height_ratio(upper, lower):
        return upper.get_position().height / lower.get_position().height

    def test_the_panels_are_equally_tall_by_default(self, frame):
        plot = TwoPanel1DPlot(frame)
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert plot.styles['gridspec']['height_ratios'] == (1, 1)
        assert self._height_ratio(ax_upper, ax_lower) == pytest.approx(1.0)
        assert ax_upper.lines and ax_lower.lines

    def test_the_gridspec_styles_entry_sets_the_heights(self, frame):
        plot = TwoPanel1DPlot(
            frame, styles={'gridspec': {'height_ratios': [2.0, 1.0]}})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        assert self._height_ratio(ax_upper, ax_lower) == pytest.approx(2.0)

    def test_the_draw_argument_overrides_the_styles_entry(self, frame):
        plot = TwoPanel1DPlot(
            frame, styles={'gridspec': {'height_ratios': [2.0, 1.0]}})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn',
                                       height_ratios=[3.0, 1.0])
        assert self._height_ratio(ax_upper, ax_lower) == pytest.approx(3.0)

    def test_hspace_widens_the_gap_between_the_panels(self, frame):
        default = TwoPanel1DPlot(frame).draw('x', 'up', 'dn')
        widened = TwoPanel1DPlot(frame).draw('x', 'up', 'dn', hspace=0.5)
        gap = [axes[0].get_position().y0 - axes[1].get_position().y1
               for axes in (default, widened)]
        assert gap[1] > gap[0]


class TestPerPanelOptions:
    """The per-panel axis options land on the panel they name."""

    def test_each_panel_takes_its_own_label_limits_and_scale(self, frame):
        ax_upper, ax_lower = TwoPanel1DPlot(frame).draw(
            'x', 'up', 'dn',
            ylabel_upper='Upper', ylabel_lower='Lower',
            ymin_upper=0.0, ymax_upper=5.0,
            ymin_lower=0.1, ymax_lower=2.0, logy_lower=True)
        assert (ax_upper.get_ylabel(), ax_lower.get_ylabel()) == ('Upper', 'Lower')
        assert ax_upper.get_ylim() == (0.0, 5.0)
        assert ax_lower.get_ylim() == (0.1, 2.0)
        assert (ax_upper.get_yscale(), ax_lower.get_yscale()) == ('linear', 'log')


class TestPanelErrors:
    """The lower panel's error columns band the lower panel alone."""

    @pytest.mark.parametrize('offset_error, columns', [
        pytest.param(False, {'dlo': [0.4, 0.9, 1.4], 'dhi': [0.7, 1.2, 1.7]}, id='absolute'),
        pytest.param(True, {'dlo': [0.1] * 3, 'dhi': [0.2] * 3}, id='offset'),
    ])
    def test_the_lower_error_columns_band_the_lower_panel(
            self, frame, offset_error, columns):
        edges = (0.4, 0.7)
        frame = frame.assign(**columns)
        plot = TwoPanel1DPlot({'A': frame})
        ax_upper, ax_lower = plot.draw(
            'x', 'up', 'dn', yerrloattrib_lower='dlo',
            yerrhiattrib_lower='dhi', offset_error=offset_error)
        assert not ax_upper.collections
        band, = ax_lower.collections
        vertices = band.get_paths()[0].vertices
        at_first = np.round(vertices[vertices[:, 0] == 1.0][:, 1], 3)
        assert (at_first.min(), at_first.max()) == edges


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

    def test_lower_cycle_recolors_lower_panel_only(self, frame):
        import matplotlib.colors as mcolors
        plot = TwoPanel1DPlot({'A': frame, 'B': frame},
                              color_cycle_map={'lower.axis': 'autumn'})
        ax_upper, ax_lower = plot.draw('x', 'up', 'dn')
        upper = {mcolors.to_hex(line.get_color()) for line in ax_upper.lines}
        lower = {mcolors.to_hex(line.get_color()) for line in ax_lower.lines}
        assert upper.isdisjoint(lower)

    def test_upper_panel_hides_the_shared_x_tick_labels(self, frame):
        ax_upper, ax_lower = TwoPanel1DPlot({'A': frame}).draw('x', 'up', 'dn')
        ax_upper.figure.canvas.draw()
        assert not any(t.get_visible() and t.get_text()
                       for t in ax_upper.get_xticklabels())
