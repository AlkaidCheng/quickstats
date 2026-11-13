import copy
import pathlib
import pickle
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import is_color_like, to_hex, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from quickstats import ScopeMap, ScopeMapView
from quickstats.plots import (
    AbstractPlot,
    General1DPlot,
    LegendEntry,
    PlotConfigMap,
    PlottingError,
)
from quickstats.plots.artists import AnalysisLabel, Ellipse, HLine, Point, Text, VLine
from quickstats.plots.core import (
    DataFormat, as_array, as_dataframe, as_instance_of,
)
from quickstats.plots.template import draw_text, get_axis_limits, normalize_text_styles

class TestPlot(AbstractPlot):
    """Test implementation of AbstractPlot."""
    __test__ = False
    COLOR_MAP = {'test': 'red'}
    COLOR_CYCLE = 'viridis'
    LABEL_MAP = {'test': 'Test Label'}

    def get_default_legend_order(self) -> list[str]:
        return ['test']

class TestAbstractPlot:
    """Test suite for AbstractPlot."""

    @pytest.fixture
    def plot(self):
        """Create a test plot instance."""
        return TestPlot()

    @pytest.fixture
    def ax(self):
        """Create a test axes."""
        fig, ax = plt.subplots()
        yield ax
        plt.close(fig)

    def test_color_cycle(self, plot):
        """Test the color cycle."""
        # Test default cycle
        colors = plot.get_colors()
        assert len(colors) > 0
        assert all(is_color_like(c) for c in colors)

        # Test custom cycle
        plot.set_color_cycle(['red', 'blue'])
        colors = plot.get_colors()
        assert colors == ['red', 'blue']

    def test_reset_color_cycle(self, plot):
        """reset_color_cycle restarts the cycle from the beginning."""
        first = [next(plot.color_cycle) for _ in range(3)]
        # regression: this used to assign the read-only `color_cycle` property
        # and raise AttributeError (crashing BumpHunt1DPlot.draw at its tail)
        plot.reset_color_cycle()
        assert [next(plot.color_cycle) for _ in range(3)] == first

    def test_continuous_colormap_color_cycle(self):
        """A continuous colormap (no `colors` attribute) works as a color cycle."""
        # 'coolwarm' is a LinearSegmentedColormap, taking the sampled-cycle
        # branch; regression: this used to raise on init and on reset_color_cycle
        p = TestPlot(color_cycle='coolwarm')
        assert is_color_like(next(p.color_cycle))
        p.reset_color_cycle()
        assert is_color_like(next(p.color_cycle))

    def test_color_iterator_accepts_every_colormap_source(self):
        import numpy as np

        from quickstats.plots.colors import get_color_iterator

        listed = get_color_iterator(['red', 'blue'])
        assert [next(listed) for _ in range(3)] == ['red', 'blue', 'red']

        for source in ('coolwarm', plt.get_cmap('coolwarm')):
            sampled = get_color_iterator(source, size=3)
            colors = [next(sampled) for _ in range(4)]
            assert all(is_color_like(color) for color in colors)
            assert np.allclose(colors[0], colors[3])

    def test_color_cycle_map_caller_values_override_class_defaults(self):
        class ScopedCyclePlot(TestPlot):
            COLOR_CYCLE_MAP = {
                'estimate': 'viridis',
                'interval': 'cividis',
            }

        plot = ScopedCyclePlot(color_cycle_map={'estimate': 'magma'})

        assert plot.cmap_map['estimate'].name == 'magma'
        assert plot.cmap_map['interval'].name == 'cividis'

    def test_legend_handling(self, plot, ax):
        """Test legend handling."""
        # Create test handle
        line = Line2D([0], [0], label='test')

        # Update legend handles
        plot.update_legend_handles({'test': line})

        # Check legend data
        entry = plot.legend_data.get('test')
        assert isinstance(entry, LegendEntry)
        assert entry.handle == line
        assert entry.label == 'test'
        assert entry.has_valid_label()

        # Test decoration
        rect = Rectangle((0, 0), 1, 1)
        plot.add_legend_decoration(rect, ['test'])

        entry = plot.legend_data.get('test')
        assert isinstance(entry.handle, tuple)
        assert len(entry.handle) == 2
        assert entry.handle[1] == rect

    @pytest.mark.parametrize('first, second, name, fields', [
        pytest.param(
            lambda plot: plot.add_point(1.0, 2.0, label='test_point'),
            lambda plot: plot.add_point(3.0, 4.0, name='test_point'),
            'test_point', {'x': 1.0, 'y': 2.0, 'label': 'test_point'},
            id='point'),
        pytest.param(
            lambda plot: plot.add_annotation('test', (0.5, 0.5), name='test_annotation'),
            lambda plot: plot.add_annotation('test2', (0.1, 0.1), name='test_annotation'),
            'test_annotation', {'text': 'test', 'xy': (0.5, 0.5)},
            id='annotation'),
    ])
    def test_an_artist_is_added_and_its_name_is_claimed(
        self, plot, first, second, name, fields
    ):
        """An added artist is stored under its name, which a second add cannot reuse."""
        first(plot)
        assert len(plot._artists) == 1
        artist = plot._artists[name]
        for field, value in fields.items():
            assert getattr(artist, field) == value
        with pytest.raises(PlottingError):
            second(plot)

    def test_text_artists_register_no_legend_entry(self, plot):
        """Text artists have no matplotlib legend representation: drawing them
        registers no legend entry and leaves the legend content unchanged."""
        plot.add_point(1.0, 2.0, label='pt')
        plot.add_annotation('note', (0.5, 0.5), label='my_note')
        plot.add_text('txt', 0.1, 0.9, label='my_text')
        ax = plot.draw_frame()
        plot.finalize()
        assert plot.legend_data.get('my_note') is None
        assert plot.legend_data.get('my_text') is None
        assert 'pt' in plot.legend_data.domains
        # both text artists are still drawn
        assert len(ax.texts) == 2

    def test_cleanup(self, plot):
        """Test reset and figure cleanup."""
        plot.draw_frame()
        plot.add_point(1.0, 2.0)
        plot.add_annotation('test', (0.5, 0.5))

        plot.reset()
        assert len(plot._artists) == 0
        assert plot.legend_order == plot.get_default_legend_order()

        AbstractPlot.close_all_figures()

    def test_axis_components(self, plot, ax):
        """Test axis component drawing."""
        plot.draw_axis_components(
            ax,
            xlabel='X',
            ylabel='Y',
            title='Test',
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1]
        )

        assert ax.get_xlabel() == 'X'
        assert ax.get_ylabel() == 'Y'
        assert ax.get_title() == 'Test'

    def test_axis_range(self, plot, ax):
        """Test axis range manipulation."""
        ax.set_ylim(0, 1)
        plot.set_axis_range(
            ax,
            xmin=0,
            xmax=1,
            ymin=0,
            ypad=0.1
        )

        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        assert xlim == (0, 1)
        assert ylim[0] == 0  # Explicit limit wins
        assert ylim[1] > 1  # Check padding

    def test_reset_metadata_restarts_the_color_index(self, plot):
        """reset_metadata and reset_color_index both restart the color index."""
        plot.get_next_color()
        plot.get_next_color()
        assert plot.color_index == 2
        plot.reset_metadata()
        assert plot.color_index == 0
        plot.get_next_color()
        plot.reset_color_index()
        assert plot.color_index == 0

    def test_stretch_axis_only_widens_the_limits(self, plot, ax):
        """stretch_axis extends a limit outward and never narrows one."""
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        plot.stretch_axis(ax, xlim=(-1, 0.5), ylim=(0.5, 2))
        assert ax.get_xlim() == (-1, 1)
        assert ax.get_ylim() == (0, 2)
        plot.stretch_axis(ax, xlim=(0, 0.5))
        assert ax.get_xlim() == (-1, 1)
        plot.stretch_axis(ax)
        assert ax.get_xlim() == (-1, 1)
        assert ax.get_ylim() == (0, 2)

    @pytest.mark.parametrize('padding, xlim', [
        pytest.param({'xpad': 0.1}, (0, 10 / 9), id='symmetric'),
        pytest.param({'xpad': (0.1, 0.2)}, (-1 / 7, 9 / 7), id='asymmetric'),
        pytest.param({'xpadlo': 0.5}, (-1, 1), id='low-only'),
    ])
    def test_set_axis_range_pads_the_current_limits(self, plot, ax, padding, xlim):
        """A pad is a fraction of the padded span, applied to the current limits."""
        ax.set_xlim(0, 1)
        plot.set_axis_range(ax, **padding)
        assert ax.get_xlim() == pytest.approx(xlim)

    @pytest.mark.parametrize('padding, ylim', [
        pytest.param({'ypad': 0.3}, (1, 10 ** (3 + 3 * 0.3 / 0.7)), id='high-only'),
        pytest.param({'ypad': (0.1, 0.1)}, (10 ** (-3 * 0.125), 10 ** (3 + 3 * 0.125)), id='symmetric'),
        pytest.param({'ypadlo': 0.5}, (10 ** -3, 1000), id='low-only'),
    ])
    def test_a_log_pad_is_the_same_share_of_the_padded_span(self, plot, ax, padding, ylim):
        """On a log scale the pad is the same share of the padded span, counted
        in decades: ypad=0.3 leaves 30% of the final axis above the data on
        either scale."""
        ax.set_yscale('log')
        ax.set_ylim(1, 1000)
        plot.set_axis_range(ax, **padding)
        assert ax.get_ylim() == pytest.approx(ylim)

    def test_set_axis_range_keeps_a_large_pad_ordered(self, plot, ax):
        """A pad just below the bound widens the axis on both sides."""
        ax.set_xlim(0, 2)
        plot.set_axis_range(ax, xpad=(0.45, 0.45))
        low, high = ax.get_xlim()
        assert low < high
        assert (low, high) == pytest.approx((-9, 11))

    @pytest.mark.parametrize('padding, name', [
        pytest.param({'xpad': (0.5, 0.5)}, 'xpadlo', id='x-sum-one'),
        pytest.param({'xpad': (0.6, 0.6)}, 'xpadlo', id='x-sum-above-one'),
        pytest.param({'ypad': (0.7, 0.4)}, 'ypadlo', id='y-sum-above-one'),
        pytest.param({'xpadlo': -0.1}, 'xpadlo', id='x-negative'),
        pytest.param({'ypad': -0.1}, 'ypadhi', id='y-negative'),
        pytest.param({'ypad': (0.5, 0.5), 'log': True}, 'ypadlo', id='log-sum-one'),
    ])
    def test_set_axis_range_refuses_an_unusable_pad(self, plot, ax, padding, name):
        """A pad that leaves no padded span, or a negative one, is refused with
        a message naming the padding argument, on either scale."""
        padding = dict(padding)
        if padding.pop('log', False):
            ax.set_yscale('log')
        ax.set_xlim(0, 2)
        ax.set_ylim(1, 2)
        with pytest.raises(PlottingError, match=name):
            plot.set_axis_range(ax, **padding)
        assert ax.get_xlim() == (0, 2)
        assert ax.get_ylim() == (1, 2)

    def test_get_axis_limits_refuses_an_unusable_pad(self, ax):
        """The limit calculation itself raises ValueError for such a pad."""
        ax.set_xlim(0, 2)
        with pytest.raises(ValueError, match='xpadlo'):
            get_axis_limits(ax, xpad=(0.5, 0.5))
        with pytest.raises(ValueError, match='xpadlo'):
            get_axis_limits(ax, xpadlo=-0.1)

    def test_get_axis_index_can_refuse_a_foreign_axes(self, plot):
        """get_axis_index returns None for a foreign axes unless asked to raise."""
        ax = plot.draw_frame()
        assert plot.get_axis_index(ax, raise_error=True) == 0
        foreign_figure, foreign = plt.subplots()
        try:
            assert plot.get_axis_index(foreign) is None
            with pytest.raises(ValueError, match='not an axis in the current figure'):
                plot.get_axis_index(foreign, raise_error=True)
        finally:
            plt.close(foreign_figure)

    def test_fill_between_and_ellipse_artists_draw_and_register(self, plot):
        """add_fill_between and add_ellipse register named artists that draw and
        contribute legend entries."""
        plot.add_fill_between([0, 1], [0, 0], [1, 1], label='band', alpha=0.3)
        plot.add_ellipse((0.5, 0.5), 0.2, 0.1, angle=30, label='ell', facecolor='red')
        assert plot.has_artist('band') and plot.has_artist('ell')
        assert not plot.has_artist('nope')
        ax = plot.draw_frame()
        plot.finalize()
        (band,) = ax.collections
        assert band.get_alpha() == 0.3
        (ellipse,) = ax.patches
        assert ellipse.angle == 30
        assert tuple(ellipse.get_facecolor()) == to_rgba('red')
        assert plot.legend_data.domains == ['band', 'ell']
        assert plot.get_labeled_legend_domains() == ['band', 'ell']
        assert list(plot.handles) == ['band', 'ell']
        assert plot.labels == {'band': 'band', 'ell': 'ell'}


class TestResolveAxisRange:
    """A range the class computes widens to show a registered artist beyond
    it, plus the axes margin; a bound the caller passes is kept."""

    @staticmethod
    def draw(*adds, logy=False):
        plot = TestPlot()
        for add in adds:
            add(plot)
        ax = plot.draw_frame(logy=logy)
        ax.plot([0, 1], [1, 2])
        plot.finalize()
        return plot, ax

    def test_an_artist_beyond_the_range_widens_that_side(self):
        plot, ax = self.draw(lambda p: p.add_point(3, 1.5))
        margin = ax.margins()[0]
        xlim, ylim = plot.resolve_axis_range(
            ax, default_xlim=(0, 1), default_ylim=(1, 2))
        assert xlim == pytest.approx((0, 3 + margin * 3))
        assert ylim == (1, 2)

    def test_a_caller_bound_is_kept(self):
        """The free side's margin is a share of the range up to the caller's
        bound, not up to an artist beyond it."""
        plot, ax = self.draw(lambda p: p.add_hline(5), lambda p: p.add_hline(-1))
        margin = ax.margins()[1]
        _, ylim = plot.resolve_axis_range(
            ax, ylim=(None, 4), default_ylim=(1, 2))
        assert ylim == pytest.approx((-1 - margin * 5, 4))

    def test_without_a_default_the_current_range_is_used(self):
        plot, ax = self.draw()
        _, ylim = plot.resolve_axis_range(ax, ylim=(None, 3))
        assert ylim == (ax.get_ylim()[0], 3)

    def test_text_and_axes_coordinates_add_nothing(self):
        plot, ax = self.draw(lambda p: p.add_text('far', 10, 10),
                             lambda p: p.add_hline(1.5))
        assert plot.resolve_axis_range(
            ax, default_xlim=(0, 1), default_ylim=(1, 2)) == ((0, 1), (1, 2))

    def test_a_log_axis_widens_in_decades(self):
        plot, ax = self.draw(lambda p: p.add_hline(1000), logy=True)
        margin = ax.margins()[1]
        _, ylim = plot.resolve_axis_range(ax, default_ylim=(1, 10))
        assert ylim == pytest.approx((1, 10 ** (3 + margin * 3)))


class TestAxisLabelLineBreak:
    """The axis-label line-break config wraps at word boundaries, keeping
    authored line breaks, LaTeX math labels and short labels unchanged."""

    LONG_LABEL = (
        'Expected upper limit on the signal strength '
        'per 1-SD increment of the nuisance parameter'
    )

    @pytest.fixture
    def plot(self):
        return AbstractPlot()

    @pytest.fixture
    def ax(self):
        fig, ax = plt.subplots()
        yield ax
        plt.close(fig)

    def test_short_label_unchanged(self, plot, ax):
        plot.draw_axis_components(ax, xlabel='Mass [GeV]', ylabel='Mass [GeV]')
        assert ax.get_xlabel() == 'Mass [GeV]'
        assert ax.get_ylabel() == 'Mass [GeV]'

    def test_long_label_wraps_at_word_boundaries(self, plot, ax):
        plot.draw_axis_components(
            ax, xlabel=self.LONG_LABEL, ylabel=self.LONG_LABEL
        )
        for label, limit in (
            (ax.get_xlabel(), plot.config['xlabellinebreak']),
            (ax.get_ylabel(), plot.config['ylabellinebreak']),
        ):
            lines = label.split('\n')
            assert len(lines) > 1
            assert all(len(line) <= limit for line in lines)
            # rejoining across the breaks restores the original words intact
            assert label.replace('\n', ' ').split(' ') == self.LONG_LABEL.split(' ')

    def test_authored_newline_preserved(self, plot, ax):
        label = 'per 1-SD increment\n' + self.LONG_LABEL
        plot.draw_axis_components(ax, xlabel=label)
        lines = ax.get_xlabel().split('\n')
        limit = plot.config['xlabellinebreak']
        # the authored first line stays its own line; the long second
        # authored line wraps independently at word boundaries
        assert lines[0] == 'per 1-SD increment'
        assert all(len(line) <= limit for line in lines[1:])
        assert ' '.join(lines[1:]).split(' ') == self.LONG_LABEL.split(' ')

    def test_short_authored_lines_unchanged(self, plot, ax):
        label = 'Expected upper limit\nper 1-SD increment'
        plot.draw_axis_components(ax, xlabel=label)
        assert ax.get_xlabel() == label

    def test_latex_label_untouched(self, plot, ax):
        label = (
            r'$m_{\gamma\gamma}$ invariant mass distribution '
            'of the diphoton system in the signal region'
        )
        plot.draw_axis_components(ax, xlabel=label, ylabel=label)
        assert ax.get_xlabel() == label
        assert ax.get_ylabel() == label


class TestLabelTextInStyles:
    """The text given to a draw wins over a text key in the styles entry."""

    @pytest.mark.parametrize('entry, key, text_of', [
        pytest.param('title', 'label', Axes.get_title, id='title-label'),
        pytest.param('xlabel', 'xlabel', Axes.get_xlabel, id='xlabel-xlabel'),
        pytest.param('xlabel', 'label', Axes.get_xlabel, id='xlabel-label'),
        pytest.param('ylabel', 'ylabel', Axes.get_ylabel, id='ylabel-ylabel'),
        pytest.param('ylabel', 'label', Axes.get_ylabel, id='ylabel-label'),
    ])
    def test_axis_labels_and_title(self, entry, key, text_of):
        plot = TestPlot(styles={entry: {key: 'from styles'}})
        ax = plot.draw_frame()
        plot.draw_axis_labels(ax, **{entry: 'from the draw'})
        assert text_of(ax) == 'from the draw'
        assert plot.styles[entry][key] == 'from styles'

    @pytest.mark.parametrize('axis', ['x', 'y'])
    def test_tick_labels(self, axis):
        plot = TestPlot(styles={f'{axis}ticklabel': {'labels': ['from styles']}})
        ax = plot.draw_frame()
        plot.draw_axis_components(ax, **{f'{axis}ticks': [0.5],
                                         f'{axis}ticklabels': ['from the draw']})
        labels = getattr(ax, f'get_{axis}ticklabels')()
        assert [label.get_text() for label in labels] == ['from the draw']


class ResolverPlot(AbstractPlot):
    """AbstractPlot with a template-rich LABEL_MAP for resolver tests."""
    LABEL_MAP = {
        'teststat': r'\~{q}_{\mu}',
        'source': 'toys',
        'null': r'$f(%(teststat)s|\mu)$ %(source)s',
        'quantile.observed': r'$%(teststat)s^{obs}$',
        'secondary.teststat': r'\hat{q}',
        'a': '%(b)s',            # cyclic reference a -> b -> a
        'b': '%(a)s',
        'numeric': 5,            # non-string label-map value
    }

    def get_default_legend_order(self) -> list[str]:
        return []


class TestLabelTemplateResolution:
    """`%(name)s` label-template resolution: placeholders resolve while every
    brace (LaTeX grouping and `str.format` fields) is left untouched."""

    @pytest.fixture
    def plot(self):
        return ResolverPlot()

    def test_static_placeholder(self, plot):
        assert plot.get_target_label('null') == r'$f(\~{q}_{\mu}|\mu)$ toys'

    def test_latex_braces_untouched(self, plot):
        # %(teststat)s resolves; the ^{obs} superscript stays a literal brace
        assert plot.get_target_label('quantile.observed') == r'$\~{q}_{\mu}^{obs}$'

    @pytest.mark.parametrize('label', [
        r'$\frac{a}{b}$',
        r'$\sqrt{x^{2}}$',       # nested braces: raised in the old str.Formatter path
        r'$q_{\mu}^{obs}$',
        r'{level:.0%} CL',       # downstream str.format field, not a label ref
        pytest.param('Just a plain label', id='plain'),
    ])
    def test_non_placeholder_passthrough(self, plot, label):
        # even a colliding label_map key must never touch a brace
        plot.label_map['x'] = 'X'
        assert plot._fill_label_templates(label) == label

    def test_domain_fallback(self, plot):
        # secondary.teststat overrides teststat inside the resolved template
        assert plot.get_target_label('null', 'secondary') == r'$f(\hat{q}|\mu)$ toys'

    def test_dynamic_values_and_conversions(self, plot):
        out = plot._fill_label_templates(
            r'Best fit (%(x).2f, %(y).2f), %(n)d evts',
            values={'x': 1.234, 'y': 4.567, 'n': 812},
        )
        assert out == 'Best fit (1.23, 4.57), 812 evts'

    def test_dynamic_value_precedes_label_map(self, plot):
        out = plot._fill_label_templates('%(source)s', values={'source': 'DATA'})
        assert out == 'DATA'

    def test_literal_percent(self, plot):
        assert plot._fill_label_templates(r'%(v).0f%% CL', values={'v': 68}) == '68% CL'

    def test_recursive_and_mixed(self, plot):
        out = plot._fill_label_templates(
            r'$%(teststat)s = %(x).3f$', values={'x': 1.23456},
        )
        assert out == r'$\~{q}_{\mu} = 1.235$'

    def test_unresolved_warns_and_empties(self, plot, monkeypatch):
        seen = []
        monkeypatch.setattr(plot.stdout, 'warning', seen.append)
        out = plot._fill_label_templates('a=%(missing)s b=%(source)s')
        assert out == 'a= b=toys'
        assert len(seen) == 1 and 'missing' in seen[0]

    def test_cycle_guard_terminates(self, plot, monkeypatch):
        monkeypatch.setattr(plot.stdout, 'warning', lambda _m: None)
        assert plot._fill_label_templates('%(a)s') == ''

    def test_self_reference_stops_at_first_re_entry(self, monkeypatch):
        # regression: the guard was not seeded with the entry being resolved,
        # so the template expanded once more ('selfself') before it fired
        plot = ResolverPlot(label_map={'a': 'self%(a)s'})
        seen = []
        monkeypatch.setattr(plot.stdout, 'warning', seen.append)
        assert plot.get_target_label('a') == 'self'
        assert seen == [
            'Cyclic label placeholder "%(a)"; substituting an empty string.',
        ]

    def test_mutual_reference_stops_at_first_re_entry(self, monkeypatch):
        # the warning names the entry that is re-entered, i.e. the one asked for
        plot = ResolverPlot(label_map={'a': 'x%(b)s', 'b': 'y%(a)s'})
        seen = []
        monkeypatch.setattr(plot.stdout, 'warning', seen.append)
        assert plot.get_target_label('a') == 'xy'
        assert plot.get_target_label('b') == 'yx'
        assert seen == [
            'Cyclic label placeholder "%(a)"; substituting an empty string.',
            'Cyclic label placeholder "%(b)"; substituting an empty string.',
        ]

    def test_non_string_value_coerced(self, plot):
        assert plot._fill_label_templates('n=%(numeric)s') == 'n=5'

    def test_missing_key_returns_none(self, plot):
        assert plot.get_target_label('does_not_exist') is None

    def test_empty_label_raises(self):
        # an empty label_map value is a user error: reject it rather than
        # silently hide (the standard way to hide is a '_'-prefixed label)
        plot = ResolverPlot(label_map={'blank': ''})
        with pytest.raises(PlottingError):
            plot.get_target_label('blank')

    def test_all_unresolved_template_raises(self):
        # a label that is entirely an unresolved placeholder collapses to ''; reject it
        plot = ResolverPlot(label_map={'lonely': '%(nonexistent)s'})
        with pytest.raises(PlottingError):
            plot.get_target_label('lonely')

    def test_underscore_label_not_rejected(self):
        # a '_'-prefixed label hides the entry (matplotlib convention); not empty
        plot = ResolverPlot(label_map={'hide': '_secret'})
        assert plot.get_target_label('hide') == '_secret'


class CascadePlot(AbstractPlot):
    """AbstractPlot with depth-3 map entries for domain-cascade tests."""
    LABEL_MAP = {
        'stat': 'L-bare',
        'observed.stat': 'L-mid',
        'chanA.observed.stat': 'L-full',
        'quantile.obs': 'L-qobs',
    }
    COLOR_MAP = {
        'stat': '#333333',
        'observed.stat': '#222222',
        'chanA.observed.stat': '#111111',
    }
    STYLES = {
        'plot': {'lw': 1},
        'stat.plot': {'marker': 'o'},
        'observed.stat.plot': {'ms': 5},
        'chanA.observed.stat.plot': {'alpha': 0.5},
    }

    def get_default_legend_order(self) -> list[str]:
        return []


class TestDomainSuffixCascade:
    """Domain lookups cascade through every dotted suffix of the target
    ('a.b' tries 'a.b.<name>', 'b.<name>', '<name>'); the name never splits."""

    @pytest.fixture
    def plot(self):
        return CascadePlot()

    def test_label_cascade(self, plot):
        assert plot.get_target_label('stat', 'chanA.observed') == 'L-full'
        assert plot.get_target_label('stat', 'chanB.observed') == 'L-mid'
        assert plot.get_target_label('stat', 'chanB.other') == 'L-bare'
        assert plot.get_target_label('stat') == 'L-bare'

    def test_label_no_fallback_uses_full_key_only(self, plot):
        assert plot._lookup_label('stat', 'chanB.observed', False) is None
        assert plot._lookup_label('stat', 'chanA.observed', False) == 'L-full'

    def test_color_cascade(self, plot):
        assert plot.get_target_color('stat', 'chanA.observed') == '#111111'
        assert plot.get_target_color('stat', 'chanB.observed') == '#222222'
        assert plot.get_target_color('stat', 'chanB.other') == '#333333'
        assert plot.get_target_color('stat', 'chanB.other', False) is None

    def test_styles_layers_every_suffix(self, plot):
        styles = plot.get_target_styles('plot', 'chanA.observed.stat')
        # base < leaf < middle < full
        assert styles['lw'] == 1
        assert styles['marker'] == 'o'
        assert styles['ms'] == 5
        assert styles['alpha'] == 0.5

    def test_styles_middle_layer_without_full(self, plot):
        styles = plot.get_target_styles('plot', 'chanB.observed.stat')
        assert styles['ms'] == 5
        assert 'alpha' not in styles

    def test_styles_precedence_specific_wins(self):
        plot = CascadePlot(styles={
            'stat.plot': {'zorder': 1},
            'observed.stat.plot': {'zorder': 2},
            'chanA.observed.stat.plot': {'zorder': 3},
        })
        assert plot.get_target_styles('plot', 'chanA.observed.stat')['zorder'] == 3
        assert plot.get_target_styles('plot', 'chanB.observed.stat')['zorder'] == 2
        assert plot.get_target_styles('plot', 'chanB.other.stat')['zorder'] == 1

    def test_a_dotted_name_resolves_as_a_domain(self, plot):
        # every '.' is a separator, so a dotted name is a domain and cascades
        plot.label_map['obs'] = 'L-obs-bare'
        assert plot.get_target_label('quantile.obs', 'other') == 'L-qobs'
        assert plot.get_target_label('quantile.missing', 'other') is None
        # the exact key absent, the tail resolves
        assert plot.get_target_label('nope.obs', 'other') == 'L-obs-bare'
        assert plot.get_target_color('nope.stat', 'other') == '#333333'

    def test_both_resolver_paths_agree_on_a_dotted_name(self, plot):
        # get_target_styles rpartitions its target and calls the same
        # resolver, so the two paths must reach the same entry
        plot.label_map['obs'] = 'L-obs-bare'
        direct = plot.get_target_label('nope.obs', 'other')
        via_styles = plot.get_target_styles('plot', 'other.nope.obs')['label']
        assert direct == via_styles == 'L-obs-bare'

    def test_an_unrelated_deeper_scope_does_not_shadow_a_fallback(self, plot):
        # A stored key is a complete scope, so its structural prefix is not an
        # entry and cannot shadow the broader 'mid' fallback.
        plot.label_map['deep.mid.leaf'] = 'L-deep'
        plot.label_map['mid'] = 'L-mid-bare'
        assert plot.get_target_label('mid', 'deep') == 'L-mid-bare'

    def test_stored_none_suppresses(self, plot):
        # an explicit None VALUE is a suppression: it terminates the cascade
        # (unlike a dataless node, which falls through)
        plot.label_map['observed.stat'] = None
        plot.color_map['observed.stat'] = None
        assert plot.get_target_label('stat', 'chanB.observed') is None
        assert plot.get_target_color('stat', 'chanB.observed') is None

    def test_styles_map_is_a_domain_in_the_cascade(self):
        # styles_map is not a separate always-last tier: its entries are
        # domains in the one store, so they cascade by suffix like any other,
        # and a styles entry beats a styles_map entry at the same key
        plot = CascadePlot(
            styles={'chanA.observed.stat.plot': {'zorder': 3}},
            styles_map={
                'observed.stat': {'plot': {'mskey': 1}},
                'chanA.observed.stat': {'plot': {'zorder': 99}},
            },
        )
        styles = plot.get_target_styles('plot', 'chanA.observed.stat')
        assert styles['mskey'] == 1           # the 'observed.stat' suffix cascades in
        assert styles['zorder'] == 3          # styles beats styles_map at the same key
        assert plot.get_target_styles('plot', 'observed.stat')['mskey'] == 1


class WildcardPlot(AbstractPlot):
    """AbstractPlot whose defaults are declared at the group level, for
    wildcard-scope tests."""
    LABEL_MAP = {
        'primary.*': 'L-primary-any',
        '1sigma': 'L-1sigma',
    }
    COLOR_MAP = {
        'secondary.*': '#ABCDEF',
    }
    STYLES = {
        'fill': {'lw': 1},
        'primary.*.fill': {'hatch': 'group'},
        'primary.*sigma.fill': {'alpha': 0.25},
        'primary.1sigma.fill': {'ms': 9},
    }
    CONFIG_MAP = {
        'primary.*': {'draw_it': False},
    }
    CONFIG = {'draw_it': True}

    def get_default_legend_order(self) -> list[str]:
        return []


class TestErrorBandArtist:
    """add_errorband builds a Graph1D from the curve and its band, reading the
    band as absolute positions or as offsets, and its own styles_map, so an
    absent style must be an absent entry rather than a None one."""

    @pytest.fixture
    def plot(self):
        return TestPlot()

    def test_it_adds_with_one_style(self, plot):
        plot.add_errorband([1., 2.], [1., 2.], [0., 0.], [2., 3.],
                           label='band', plot_styles={'lw': 2})
        artist = plot._artists['band']
        assert artist.styles_map == {'plot': {'lw': 2}}

    def test_it_adds_with_both_styles(self, plot):
        plot.add_errorband([1., 2.], [1., 2.], [0., 0.], [2., 3.],
                           label='band', plot_styles={'lw': 2},
                           fill_styles={'alpha': 0.3})
        assert plot._artists['band'].styles_map == {
            'plot': {'lw': 2}, 'fill_between': {'alpha': 0.3}}

    def test_absolute_band_edges_are_the_default(self, plot):
        plot.add_errorband([1., 2.], [1., 2.], [0., 0.], [2., 3.], label='band')
        graph = plot._artists['band'].graph
        assert graph.yerr[0] == pytest.approx([1., 2.]) and graph.yerr[1] == pytest.approx([1., 1.])
        assert graph.y_bounds[0] == pytest.approx([0., 0.]) and graph.y_bounds[1] == pytest.approx([2., 3.])

    def test_offset_error_reads_distances_from_the_line(self, plot):
        plot.add_errorband([1., 2.], [1., 2.], [0.5, 0.5], [0.5, 0.5],
                           offset_error=True, label='band')
        graph = plot._artists['band'].graph
        assert graph.yerr[0] == pytest.approx([0.5, 0.5]) and graph.yerr[1] == pytest.approx([0.5, 0.5])
        assert len(plot._artists) == 1

    def test_a_band_away_from_the_line_is_refused(self, plot):
        with pytest.raises(ValueError, match='non-negative'):
            plot.add_errorband([1., 2.], [1., 2.], [0., 0.], [1., 1.], label='band')


class TestArtistNumericFields:
    """Artist numeric fields accept any real number — int and numpy integer /
    floating scalars — not only Python float."""

    @pytest.fixture
    def plot(self):
        return TestPlot()

    def test_vline_with_int_values_constructs_and_draws(self, plot):
        from quickstats.plots.artists import VLine
        plot.add_artist(VLine(x=1, ymin=0, ymax=1), name='vline')
        ax = plot.draw_frame()
        plot.finalize()
        assert len(ax.lines) == 1

    @pytest.mark.parametrize('build, field, expected', [
        pytest.param(lambda: VLine(x=np.int64(1), ymin=np.int64(0), ymax=np.float32(1)),
                     'x', 1, id='vline-numpy'),
        pytest.param(lambda: Ellipse(xy=(np.int64(0), np.float32(1)), width=np.int64(2),
                                     height=2, angle=0),
                     'width', 2, id='ellipse-numpy'),
        pytest.param(lambda: AnalysisLabel(collab='ATLAS', fontsize=np.int64(25),
                                           loc=(np.float64(0.05), np.int64(1))),
                     'fontsize', 25, id='analysis_label-numpy'),
        pytest.param(lambda: HLine(y=0, xmin=0, xmax=1), 'y', 0, id='hline-int'),
        pytest.param(lambda: Point(x=0, y=1), 'x', 0, id='point-int'),
        pytest.param(lambda: Text(text='t', x=0, y=1, dy=0), 'dy', 0, id='text-int'),
        pytest.param(lambda: VLine(x=1.0, ymin=True, ymax=1.0), 'ymin', True, id='vline-bool'),
    ])
    def test_real_number_fields_are_accepted(self, build, field, expected):
        """Any real number (int, bool, numpy scalar) is accepted and stored as given."""
        assert getattr(build(), field) == expected

    def test_a_numpy_scalar_assigns_after_construction(self):
        # the fields are validated on set as well as on init
        import numpy as np
        from quickstats.plots.artists import VLine
        line = VLine(x=1.0, ymin=0.0, ymax=1.0)
        line.ymin = np.int64(0)
        assert line.ymin == 0

    def test_non_numeric_values_still_raise(self):
        from quickstats.core.type_validation import ValidationError
        from quickstats.plots.artists import VLine
        with pytest.raises(ValidationError):
            VLine(x='1', ymin=0.0, ymax=1.0)
        with pytest.raises(ValidationError):
            VLine(x=1.0, ymin=None, ymax=1.0)


class ArtistNamePlot(AbstractPlot):
    """AbstractPlot with bare map entries a split artist name could steal."""
    LABEL_MAP = {'point': 'STOLEN LABEL'}
    COLOR_MAP = {'point': 'magenta'}
    STYLES = {'plot': {'lw': 1}, 'point.plot': {'linestyle': ':'}}

    def get_default_legend_order(self) -> list[str]:
        return []


class TestArtistNameAtoms:
    """An artist's registry name is its domain, so it must be an atom. An
    explicit name is rejected when it is not one; a name taken from a display
    label is sanitised, because the caller never chose it."""

    @pytest.fixture
    def plot(self):
        return ArtistNamePlot()

    # --- explicit names ---

    def test_an_explicit_name_is_registered(self, plot):
        plot.add_point(1.0, 2.0, name='sm')
        assert plot._name_roles['sm'] == ('artist', False)

    @pytest.mark.parametrize('name', ['my.point', 'my*point'])
    def test_an_explicit_name_carrying_a_reserved_character_is_rejected(
        self, plot, name
    ):
        with pytest.raises(ValueError, match='dotted key grammar'):
            plot.add_point(1.0, 2.0, name=name)

    # --- label-derived names ---

    def test_a_label_is_sanitised_into_the_registered_name(self, plot):
        """A label-derived name is sanitised, registered, and the label kept intact."""
        plot.add_point(1.0, 2.0, label='SM pred.')
        assert list(plot._artists) == ['SM pred_']
        assert plot._name_roles['SM pred_'] == ('artist', False)
        assert plot._artists['SM pred_'].label == 'SM pred.'

    def test_sanitising_prevents_stealing_a_bare_entry(self, plot):
        # 'my.point' would split into domain 'my' + key 'point' and inherit
        # every entry keyed on 'point'; 'my_point' cannot split
        plot.add_point(1.0, 2.0, label='my.point')
        styles = plot.get_target_styles('plot', list(plot._artists)[0])
        assert 'linestyle' not in styles
        assert 'color' not in styles
        assert styles.get('label') != 'STOLEN LABEL'
        stolen = plot.get_target_styles('plot', 'my.point')
        assert stolen['linestyle'] == ':'
        assert stolen['label'] == 'STOLEN LABEL'

    def test_label_free_artists_stay_anonymous_and_distinct(self, plot):
        # an anonymous artist draws without a domain, so it addresses nothing
        plot.add_point(1.0, 2.0)
        plot.add_point(3.0, 4.0)
        names = list(plot._artists)
        assert all(name.startswith('_') for name in names)
        assert len(set(names)) == 2
        assert plot._name_roles == {}

    # --- the helper ---

    @pytest.mark.parametrize('label,atom', [
        ('SM pred.', 'SM pred_'),
        ('Obs. limit', 'Obs_ limit'),
        ('run*', 'run_'),
        ('a.b*c', 'a_b_c'),
        ('clean', 'clean'),
    ])
    def test_the_helper_replaces_every_reserved_character(self, label, atom):
        assert AbstractPlot._atom_from_label(label) == atom

    @pytest.mark.parametrize('label', [None, ''])
    def test_the_helper_passes_an_absent_label_through(self, label):
        # so add_artist's anonymous name still owns the unlabeled case
        assert AbstractPlot._atom_from_label(label) is None

    # --- collisions ---

    def test_two_labels_sanitising_alike_collide_loudly(self, plot):
        plot.add_point(1.0, 2.0, label='a.b')
        with pytest.raises(PlottingError, match='already registered'):
            plot.add_point(3.0, 4.0, label='a_b')

    def test_a_sanitised_name_clashing_with_another_role_is_caught(self, plot):
        plot._register_name('SM_pred', 'target')
        with pytest.raises(ValueError, match='both as a target'):
            plot.add_point(1.0, 2.0, label='SM.pred')


class ReservingPlot(AbstractPlot):
    """AbstractPlot with reserved role words, for atom-registry tests."""
    RESERVED_NAMES = frozenset({'value', r'slot_\d+'})

    def get_default_legend_order(self) -> list[str]:
        return []


class TestRegistrationIsAllOrNothing:
    """A refused name must not be left in the ledger: a ghost there refuses
    that name to another role for the life of the plot."""

    @pytest.fixture
    def plot(self):
        return ReservingPlot()

    def test_a_name_refused_for_its_characters_is_still_free(self, plot):
        # nothing about a refused name is recorded, so it stays available to a
        # role that never parses it
        with pytest.raises(ValueError, match="contains '\\.'"):
            plot._register_name('125.09', 'target')
        plot._register_name('125.09', 'row', atomic=False)
        assert plot._name_roles['125.09'].role == 'row'


class TestAtomicIsAProperty:
    """One method registers every name; `atomic` says whether the name becomes
    a component of a dotted domain, and so has to survive being split and
    matched."""

    @pytest.fixture
    def plot(self):
        return TestPlot()

    @pytest.mark.parametrize('name', ['a.b', 'run*', '125.09'])
    def test_a_non_atomic_name_need_not(self, plot, name):
        plot._register_name(name, 'row', atomic=False)
        assert plot._name_roles[name].role == 'row'

    def test_a_reserved_word_matches_the_whole_name_only(self):
        # 'value' reserves itself, not every name containing it
        reserving = ReservingPlot()
        reserving._register_name('values', 'target')
        reserving._register_name('my_value', 'series')
        assert 'slot_x' not in reserving.RESERVED_NAMES
        reserving._register_name('slot_x', 'row')


class TestAtomRegistry:
    """The naming-atom ledger: one role per name, dot-free, non-reserved."""

    @pytest.fixture
    def plot(self):
        return ReservingPlot()

    def test_register_and_reregister(self, plot):
        plot._register_name('obs', 'dataset')
        plot._register_name('obs', 'dataset')   # same role: no-op
        assert plot._name_roles == {'obs': ('dataset', False)}


class TestAtomLifecycle:
    """An atom is persistent by default and lives until the thing it names is
    removed; one a draw binds is transient and goes with reset_metadata."""

    @pytest.fixture
    def plot(self):
        return TestPlot()

    # --- persistent atoms go when the thing they name goes ---

    def test_removing_an_artist_drops_its_atom(self, plot):
        plot.add_point(1.0, 2.0, name='sm')
        assert plot._name_roles['sm'].role == 'artist'
        plot.remove_artist('sm')
        assert 'sm' not in plot._name_roles

    def test_resetting_the_artists_drops_their_atoms(self, plot):
        plot.add_point(1.0, 2.0, name='sm')
        plot.add_point(3.0, 4.0, name='bsm')
        plot.reset_artists()
        assert plot._name_roles == {}

    def test_a_removed_name_is_free_for_another_role(self, plot):
        # the atom outliving its artist refused the name for the plot's life
        plot.add_point(1.0, 2.0, name='sm')
        plot.reset_artists()
        plot._register_name('sm', 'target')
        assert plot._name_roles['sm'].role == 'target'

    def test_resetting_the_artists_leaves_another_role_alone(self, plot):
        plot._register_name('ds', 'target')
        plot.add_point(1.0, 2.0, name='sm')
        plot.reset_artists()
        assert list(plot._name_roles) == ['ds']

    # --- transient atoms go with the next draw ---

    def test_a_transient_atom_is_dropped_by_reset_metadata(self, plot):
        plot._register_name('bound', 'series', transient=True)
        assert plot._name_roles['bound'].transient
        plot.reset_metadata()
        assert 'bound' not in plot._name_roles

    def test_a_persistent_atom_survives_reset_metadata(self, plot):
        plot._register_name('declared', 'series')
        plot.reset_metadata()
        assert plot._name_roles['declared'] == ('series', False)

    def test_a_redraw_may_rebind_the_same_transient_name(self, plot):
        # the point of the lifetime: a name derived from the data each draw
        plot._register_name('rowA', 'row', transient=True)
        plot.reset_metadata()
        plot._register_name('rowA', 'row', transient=True)
        assert plot._name_roles['rowA'] == ('row', True)

    def test_registering_persistently_over_a_transient_atom_promotes_it(self, plot):
        plot._register_name('x', 'row', transient=True)
        plot._register_name('x', 'row')
        plot.reset_metadata()
        assert plot._name_roles['x'] == ('row', False)

    def test_re_registering_a_persistent_name_as_transient_demotes_it(self, plot):
        plot._register_name('x', 'row')
        plot._register_name('x', 'row', transient=True)
        assert plot._name_roles['x'] == ('row', True)
        plot.reset_metadata()
        assert 'x' not in plot._name_roles


class TestNamingGrammar:
    """Every registered name passes one grammar: an atom is separator- and
    wildcard-free, no name is reserved, and a name carries one role. A
    refused name leaves the ledger as it was."""

    @pytest.mark.parametrize('build, name, role, atomic, match', [
        pytest.param(TestPlot, 'a.b', 'target', True, 'dotted key grammar', id='a.b'),
        pytest.param(TestPlot, 'run*', 'target', True, 'dotted key grammar', id='run*'),
        pytest.param(TestPlot, '125.09', 'target', True, 'dotted key grammar', id='125.09'),
        pytest.param(ReservingPlot, 'a.b', 'target', True, 'dotted key grammar',
                     id='reserving-a.b'),
        pytest.param(ReservingPlot, 'run*', 'target', True, 'dotted key grammar',
                     id='reserving-run*'),
        pytest.param(ReservingPlot, '', 'target', True, 'non-empty string',
                     id='reserving-empty'),
        pytest.param(ReservingPlot, None, 'target', True, 'non-empty string',
                     id='reserving-None'),
        pytest.param(ReservingPlot, '', 'row', False, 'non-empty string',
                     id='reserving-empty-nonatomic'),
        pytest.param(ReservingPlot, None, 'row', False, 'non-empty string',
                     id='reserving-None-nonatomic'),
        pytest.param(ReservingPlot, 'm=125.09', 'dataset', True, 'label_map value',
                     id='reserving-m=125.09-guidance'),
        pytest.param(WildcardPlot, '*', 'dataset', True, r"contains '\*'", id='wildcard-*'),
        pytest.param(WildcardPlot, 'run*', 'dataset', True, r"contains '\*'",
                     id='wildcard-run*'),
        pytest.param(WildcardPlot, '*sigma', 'dataset', True, r"contains '\*'",
                     id='wildcard-*sigma'),
        pytest.param(WildcardPlot, 'a*b', 'dataset', True, r"contains '\*'",
                     id='wildcard-a*b'),
        *(pytest.param(WildcardPlot, f'run{char}2', 'dataset', True, 'reserves as',
                       id=f'explains-{char}')
          for char in AbstractPlot._RESERVED_CHARS),
    ])
    def test_a_name_failing_the_grammar_is_refused_and_unrecorded(
        self, build, name, role, atomic, match
    ):
        plot = build()
        with pytest.raises(ValueError, match=match):
            plot._register_name(name, role, atomic=atomic)
        assert plot._name_roles == {}

    @pytest.mark.parametrize('name, role, atomic, match', [
        pytest.param('value', 'target', True, 'reserved', id='reserving-value-atomic'),
        pytest.param('value', 'row', False, 'is reserved', id='reserving-value-nonatomic'),
        pytest.param('slot_1', 'target', True, 'is reserved', id='slot_1'),
        pytest.param('slot_27', 'target', True, 'is reserved', id='slot_27'),
        pytest.param('slot_3', 'target', True, r'shape .slot_', id='slot_3-shape-in-message'),
    ])
    def test_a_reserved_name_is_refused_and_unrecorded(self, name, role, atomic, match):
        plot = ReservingPlot()
        with pytest.raises(ValueError, match=match):
            plot._register_name(name, role, atomic=atomic)
        assert plot._name_roles == {}

    def test_a_class_declaring_no_reserved_names_refuses_masked(self):
        with pytest.raises(ValueError, match='is reserved'):
            TestPlot()._register_name('masked', 'target')

    def test_a_subclass_adds_to_the_reserved_names_of_its_parents(self):
        class ChildPlot(ReservingPlot):
            RESERVED_NAMES = frozenset({'extra'})

        assert ChildPlot.RESERVED_NAMES == {'masked', 'value', r'slot_\d+', 'extra'}

    @pytest.mark.parametrize('build, first, second, match, survivor', [
        pytest.param(ReservingPlot,
                     dict(name='x', role='target'), dict(name='x', role='series'),
                     'both as a target', ('target', False), id='target-then-series'),
        pytest.param(TestPlot,
                     dict(name='125.09', role='row', atomic=False),
                     dict(name='125.09', role='column', atomic=False),
                     'both as a row', ('row', False), id='row-then-column-nonatomic'),
        pytest.param(TestPlot,
                     dict(name='x', role='row', transient=True), dict(name='x', role='series'),
                     'both as a row', ('row', True), id='transient-row-then-series'),
        pytest.param(ReservingPlot,
                     dict(name='obs', role='dataset'), dict(name='obs', role='element'),
                     'both as a dataset and as a', ('dataset', False),
                     id='dataset-then-element'),
    ])
    def test_a_name_carries_one_role(self, build, first, second, match, survivor):
        """A second role is refused and the first registration survives alone."""
        plot = build()
        plot._register_name(**first)
        with pytest.raises(ValueError, match=match):
            plot._register_name(**second)
        assert dict(plot._name_roles) == {first['name']: survivor}


class TestWildcardScopes:
    """A scope may use ``*`` within one component.

    Resolution first prefers the scope that addresses more domain components,
    then uses wildcard and literal specificity to break same-depth ties.
    """

    @pytest.fixture
    def plot(self):
        return WildcardPlot()

    # --- the ordering rule ---

    # --- the four resolvers ---

    def test_styles_reach_a_wildcard_scope(self, plot):
        assert plot.get_target_styles('fill', 'primary.2sigma')['hatch'] == 'group'

    def test_styles_layer_wildcard_under_exact(self, plot):
        styles = plot.get_target_styles('fill', 'primary.1sigma')
        assert (styles['lw'], styles['hatch'], styles['alpha'], styles['ms']) == (
            1, 'group', 0.25, 9)

    def test_a_partial_wildcard_selects_by_name_shape(self, plot):
        assert 'alpha' in plot.get_target_styles('fill', 'primary.2sigma')
        assert 'alpha' not in plot.get_target_styles('fill', 'primary.expected')

    def test_a_wildcard_scope_does_not_leak_to_another_target(self, plot):
        assert 'hatch' not in plot.get_target_styles('fill', 'secondary.1sigma')

    def test_labels_reach_a_wildcard_scope(self, plot):
        assert plot.get_target_label('expected', 'primary') == 'L-primary-any'

    def test_a_deeper_wildcard_beats_a_shallower_exact_scope(self, plot):
        assert plot.get_target_label('1sigma', 'primary') == 'L-primary-any'
        assert plot.get_target_label('1sigma', 'secondary') == 'L-1sigma'

    def test_colors_reach_a_wildcard_scope(self, plot):
        assert plot.get_target_color('expected', 'secondary') == '#ABCDEF'
        assert plot.get_target_color('expected', 'primary') is None

    def test_config_reaches_a_wildcard_scope(self, plot):
        assert plot.get_target_config('draw_it', 'primary.1sigma') is False
        assert plot.get_target_config('draw_it', 'secondary.1sigma') is True

    def test_each_wildcard_component_matches_one_domain_component(self):
        plot = AbstractPlot(color_map={
            'primary.*': 'red',
            'primary.*.*': 'blue',
        })
        assert plot.get_target_color('expected', 'primary') == 'red'
        assert plot.get_target_color('expected', 'primary.row') == 'blue'

    # --- the atom ban ---

    def test_a_wildcard_free_name_is_accepted(self, plot):
        plot._register_name('run2', 'dataset')
        assert plot._name_roles['run2'].role == 'dataset'


class TestDomainAliases:
    """Whole-domain aliases resolve one object under alternative names."""

    TARGET = 'run2'
    ALIASES = ('dataset_2',)

    def test_styles_layer_name_over_position_over_bare(self):
        plot = AbstractPlot(styles={
            'plot': {'linewidth': 1},
            'dataset_2.plot': {'linewidth': 2, 'linestyle': '--'},
            'run2.plot': {'marker': 'D'}})
        styles = plot.get_target_styles(
            'plot', self.TARGET, aliases=self.ALIASES)
        assert styles['marker'] == 'D'          # the name's own entry
        assert styles['linestyle'] == '--'      # the position fills in
        assert styles['linewidth'] == 2         # position over bare

    def test_an_explicit_none_suppresses_later_aliases(self):
        plot = AbstractPlot(
            color_map={'run2': None, 'dataset_2': 'gray'},
            label_map={'run2': None, 'dataset_2': 'Second'},
        )
        styles = plot.get_target_styles(
            'plot', self.TARGET, aliases=self.ALIASES)
        assert 'color' not in styles
        assert 'label' not in styles


class TestTargetAliases:
    """Aliases contribute to one precedence order after the primary target."""

    TARGET = 'run2.observed'
    ALIASES = ('dataset_2.observed',)

    def test_styles_take_the_primary_target(self):
        plot = AbstractPlot(styles={
            'plot': {'linewidth': 1},
            'observed.plot': {'linewidth': 2, 'marker': 'o'},
            'dataset_2.observed.plot': {'marker': 's'},
            'run2.observed.plot': {'marker': 'D'}})
        styles = plot.get_target_styles(
            'plot', self.TARGET, aliases=self.ALIASES)
        assert styles['marker'] == 'D'
        assert styles['linewidth'] == 2

    def test_an_alias_applies_where_the_primary_target_is_silent(self):
        plot = AbstractPlot(styles={
            'observed.plot': {'marker': 'o'},
            'dataset_2.observed.plot': {'marker': 's'},
            'run2.observed.plot': {'linewidth': 9}})
        styles = plot.get_target_styles(
            'plot', self.TARGET, aliases=self.ALIASES)
        assert styles['linewidth'] == 9
        assert styles['marker'] == 's'

    def test_an_entry_restating_the_base_value_still_ranks(self):
        # provenance, not value: an entry asking for what the bare key
        # already carries is still an entry naming its domain
        plot = AbstractPlot(color_map={'observed': 'k',
                                       'dataset_2.observed': 'blue',
                                       'run2.observed': 'k'})
        assert plot.get_target_color(
            'observed', 'run2', aliases=('dataset_2',)) == 'k'

    def test_lookup_methods_accept_explicit_aliases(self):
        plot = AbstractPlot(
            color_map={'observed': 'k', 'dataset_2.observed': 'blue'},
            label_map={'observed': 'Obs', 'run2.observed': 'Run 2'},
            config_map={'dataset_2': {'wide': True}})
        plot.cmap_map['dataset_2.observed'] = 'viridis'
        aliases = ('dataset_2',)
        assert plot.get_target_color(
            'observed', 'run2', aliases=aliases) == 'blue'
        assert plot.get_target_label(
            'observed', 'run2', aliases=aliases) == 'Run 2'
        assert plot.get_target_cmap(
            'observed', 'run2', aliases=aliases) == 'viridis'
        assert plot.get_target_config(
            'wide', 'run2', aliases=aliases) is True

    def test_label_placeholders_use_the_same_aliases(self):
        plot = AbstractPlot(label_map={
            'dataset_2.observed': 'Estimate (%(units)s)',
            'dataset_2.units': 'standard deviations',
        })
        assert plot.get_target_label(
            'observed',
            'run2',
            aliases=('dataset_2',),
        ) == 'Estimate (standard deviations)'

    def test_whole_styles_accept_domain_aliases(self):
        plot = AbstractPlot(styles={
            'run2.plot': {'marker': 'x'},
            'dataset_2.plot': {'marker': 'o', 'linewidth': 9},
        })
        styles = plot.get_target_styles(
            None, 'run2', aliases=('dataset_2',))
        assert styles['plot']['marker'] == 'x'
        assert styles['plot']['linewidth'] == 9

    def test_aliases_must_be_an_ordered_sequence(self):
        plot = AbstractPlot()
        with pytest.raises(TypeError, match='ordered sequence'):
            plot.get_target_color('thing', 'run2', aliases='dataset_2')

    def test_one_target_needs_no_aliases(self):
        plot = AbstractPlot(styles={'plot': {'linewidth': 1},
                                    'a.b.plot': {'linewidth': 5}})
        assert plot.get_target_styles('plot', 'a.b')['linewidth'] == 5

    @pytest.mark.parametrize('maps, target, aliases, expected', [
        pytest.param({'color_map': {'run2': 'green', 'dataset_2': 'gray'}},
                     'run2', ('dataset_2',), {'color': 'green'},
                     id='depth1-primary-mapped'),
        pytest.param({'color_map': {'dataset_2': 'gray'}},
                     'run2', ('dataset_2',), {'color': 'gray'},
                     id='depth1-primary-unmapped'),
        pytest.param({'color_map': {'observed': 'k', 'dataset_2.observed': 'blue',
                                    'run2.observed': 'red'},
                      'label_map': {'observed': 'Obs', 'dataset_2.observed': 'Second',
                                    'run2.observed': 'Run 2'}},
                     'run2.observed', ('dataset_2.observed',),
                     {'color': 'red', 'label': 'Run 2'},
                     id='depth2-primary-mapped'),
        pytest.param({'color_map': {'observed': 'k', 'dataset_2.observed': 'blue'}},
                     'run2.observed', ('dataset_2.observed',), {'color': 'blue'},
                     id='depth2-primary-unmapped'),
    ])
    def test_the_maps_follow_the_alias_order(self, maps, target, aliases, expected):
        """The mapped color and label rank the primary target before its aliases."""
        styles = AbstractPlot(**maps).get_target_styles('plot', target, aliases=aliases)
        for key, value in expected.items():
            assert styles[key] == value

    @pytest.mark.parametrize('options, target, aliases, match', [
        pytest.param({}, 'a.b', ('c.d',), 'must have final component',
                     id='final-component'),
        pytest.param({}, 'a.b', ('c',), 'must have depth', id='shallower-alias'),
        pytest.param({}, 'run2.observed', ('archive.run2.observed',), 'must have depth',
                     id='deeper-alias'),
        pytest.param({'styles': {'named.foo.plot': {'marker': 'x'}},
                      'color_map': {'role.bar': 'blue'}},
                     'named.foo', ('role.bar',), 'must have final component',
                     id='different-objects'),
    ])
    def test_incompatible_aliases_are_refused(self, options, target, aliases, match):
        plot = AbstractPlot(**options)
        with pytest.raises(ValueError, match=match):
            plot.get_target_styles('plot', target, aliases=aliases)

    @pytest.mark.parametrize('resolver', ['color', 'label', 'cmap', 'config', 'styles'])
    def test_every_resolver_checks_its_target_arguments(self, resolver):
        """A target must be a string, and aliases need a target to follow."""
        plot = AbstractPlot(color_map={'thing': 'k'},
                            label_map={'thing': 'Thing'},
                            config_map={'other': {'opt': 1}},
                            config={'opt': 0},
                            styles={'plot': {'linewidth': 1}})
        plot.cmap_map['thing'] = 'viridis'
        resolve = getattr(plot, f'get_target_{resolver}')
        key = {'config': 'opt', 'styles': 'plot'}.get(resolver, 'thing')
        options = {'default': None} if resolver == 'cmap' else {}
        with pytest.raises(TypeError, match='must be a string'):
            resolve(key, ('run2',), **options)
        with pytest.raises(ValueError, match='aliases require a target'):
            resolve(key, aliases=('run2',), **options)


class TestLegendLabelOverrides:
    """`update_legend_handles(labels=)`: per-name label overrides that replace
    the artist-derived label at registration, without mutating the artist."""

    @pytest.fixture
    def plot(self):
        return TestPlot()

    def test_override_replaces_artist_label(self, plot):
        line = Line2D([0], [0], label='from-artist')
        plot.update_legend_handles({'a': line}, labels={'a': 'from-override'})
        assert plot.legend_data.get('a').label == 'from-override'
        # the artist itself is untouched
        assert line.get_label() == 'from-artist'

    def test_unlisted_names_keep_artist_label(self, plot):
        plot.update_legend_handles(
            {'a': Line2D([0], [0], label='A'), 'b': Line2D([0], [0], label='B')},
            labels={'a': 'A-custom'},
        )
        assert plot.legend_data.get('a').label == 'A-custom'
        assert plot.legend_data.get('b').label == 'B'

    def test_one_artist_two_entries_two_labels(self, plot):
        # the registration pattern the override channel exists for: the same
        # artist serves a generic entry and a domain-scoped entry with
        # different labels
        line = Line2D([0], [0], label='raw')
        plot.update_legend_handles({'value': line}, labels={'value': 'Generic'})
        plot.update_legend_handles(
            {'value': line}, domain='chan A', labels={'value': 'Chan A only'}
        )
        assert plot.legend_data.get('value').label == 'Generic'
        assert plot.legend_data.get('chan A.value').label == 'Chan A only'
        assert plot.legend_data.get('value').handle is line
        assert plot.legend_data.get('chan A.value').handle is line

    def test_none_override_falls_back_to_artist(self, plot):
        # unfiltered get_target_label output (None for unmapped) is safe
        plot.update_legend_handles(
            {'a': Line2D([0], [0], label='A')}, labels={'a': None}
        )
        assert plot.legend_data.get('a').label == 'A'

    def test_empty_override_raises(self, plot):
        with pytest.raises(PlottingError, match='empty string'):
            plot.update_legend_handles(
                {'a': Line2D([0], [0], label='A')}, labels={'a': ''}
            )

    def test_unknown_override_name_raises(self, plot):
        with pytest.raises(PlottingError, match='not in handles'):
            plot.update_legend_handles(
                {'a': Line2D([0], [0], label='A')}, labels={'typo': 'X'}
            )

    def test_underscore_override_hides_entry(self, plot):
        plot.update_legend_handles(
            {'a': Line2D([0], [0], label='A'), 'b': Line2D([0], [0], label='B')},
            labels={'a': '_hidden'},
        )
        plot.legend_order = ['a', 'b']
        handles, labels = plot.get_legend_handles_labels()
        assert labels == ['B']

    def test_duplicate_guard_still_armed(self, plot):
        line = Line2D([0], [0], label='A')
        plot.update_legend_handles({'a': line}, labels={'a': 'X'})
        with pytest.raises(PlottingError, match='already registered'):
            plot.update_legend_handles({'a': line}, labels={'a': 'Y'})

    def test_non_string_override_raises(self, plot):
        with pytest.raises(PlottingError, match='must be a string'):
            plot.update_legend_handles(
                {'a': Line2D([0], [0], label='A')}, labels={'a': 5}
            )


class StandardObjectPlot(AbstractPlot):
    """A canonical LEGEND_ORDER and no method override, so the default legend
    order comes from the class attribute plus any trailing labeled artists."""
    LEGEND_ORDER = ('observed', 'expected', '1sigma', '2sigma')


class PlainPlot(AbstractPlot):
    """No LEGEND_ORDER and no order override: the default is registration order."""


class TestGlobalLegendHandles:
    """`update_legend_handles(globalize=True)`: of several domains
    registering the same names, the first drawn also provides the global
    (bare-name) handles, so the default legend shows each name once while
    the domain-scoped entries stay addressable through an explicit order."""

    class _Plot(AbstractPlot):
        # a plain plot: no seeded legend order, so the default resolves
        # through _default_legend_targets
        pass

    @pytest.fixture
    def plot(self):
        return self._Plot()

    @staticmethod
    def _line(label):
        return Line2D([0], [0], label=label)

    def test_the_first_domain_provides_the_global_handle(self, plot):
        plot.update_legend_handles({'sig': self._line('Signal')},
                                   domain='a', globalize=True)
        plot.update_legend_handles({'sig': self._line('Signal')},
                                   domain='b', globalize=True)
        assert plot.get_handle('sig') is plot.get_handle('a.sig')
        assert plot.get_handle('sig') is not plot.get_handle('b.sig')

    def test_the_default_legend_shows_each_name_once(self, plot):
        plot.update_legend_handles({'sig': self._line('Signal')},
                                   domain='a', globalize=True)
        plot.update_legend_handles({'sig': self._line('Signal')},
                                   domain='b', globalize=True)
        _, labels = plot.get_legend_handles_labels()
        assert labels == ['Signal']

    def test_an_explicit_order_reaches_the_scoped_entries(self, plot):
        plot.update_legend_handles({'sig': self._line('Signal A')},
                                   domain='a', globalize=True)
        plot.update_legend_handles({'sig': self._line('Signal B')},
                                   domain='b', globalize=True)
        _, labels = plot.get_legend_handles_labels(
            targets=['a.sig', 'b.sig'])
        assert labels == ['Signal A', 'Signal B']

    def test_a_bare_registration_claims_the_name_from_the_alias(self, plot):
        plot.update_legend_handles({'sig': self._line('Scoped')},
                                   domain='a', globalize=True)
        own = self._line('Global')
        plot.update_legend_handles({'sig': own})
        assert plot.get_handle('sig') is own
        # and the claimed name is no longer replaceable without overwrite
        with pytest.raises(PlottingError, match='already registered'):
            plot.update_legend_handles({'sig': self._line('Again')})

    def test_without_globalize_nothing_changes(self, plot):
        plot.update_legend_handles({'sig': self._line('Signal')},
                                   domain='a')
        assert plot.get_handle('sig') is None
        _, labels = plot.get_legend_handles_labels()
        assert labels == ['Signal']

    def test_a_composite_name_is_refused(self, plot):
        # the shadowing test reads a key's last component, so a name
        # carrying the separator could not be told apart from a scoped
        # entry and its duplicates would survive the default legend
        with pytest.raises(PlottingError, match='atom names'):
            plot.update_legend_handles({'x.y': self._line('A')},
                                       domain='a', globalize=True)

    def test_a_redraw_starts_clean(self, plot):
        plot.update_legend_handles({'sig': self._line('Signal')},
                                   domain='a', globalize=True)
        plot.reset_legend_data()
        assert plot.get_handle('sig') is None
        assert plot._global_legend_aliases == set()


class TestLegendOrderAttribute:
    """The class-level ``LEGEND_ORDER`` drives the default legend order: the
    canonical names first (ones not drawn are dropped), then any further
    labeled artist in registration order. An explicit ``legend_order`` still
    wins verbatim."""

    @pytest.fixture
    def plot(self):
        return StandardObjectPlot()

    @staticmethod
    def _register(plot, *names):
        plot.update_legend_handles(
            {name: Line2D([0], [0], label=name.upper()) for name in names}
        )

    def test_canonical_order_regardless_of_registration(self, plot):
        self._register(plot, '2sigma', 'observed', 'expected', '1sigma')
        _, labels = plot.get_legend_handles_labels()
        assert labels == ['OBSERVED', 'EXPECTED', '1SIGMA', '2SIGMA']

    def test_missing_names_are_dropped(self, plot):
        self._register(plot, 'observed', '1sigma')       # expected, 2sigma absent
        _, labels = plot.get_legend_handles_labels()
        assert labels == ['OBSERVED', '1SIGMA']

    def test_extra_artists_trail_in_registration_order(self, plot):
        self._register(plot, 'observed', 'expected', '1sigma', '2sigma')
        self._register(plot, 'zline', 'aline')           # non-standard names
        _, labels = plot.get_legend_handles_labels()
        assert labels == ['OBSERVED', 'EXPECTED', '1SIGMA', '2SIGMA',
                          'ZLINE', 'ALINE']

    def test_registry_artist_named_after_a_canonical_key_trails(self, plot):
        # a registry artist (a user add_hline / add_point) that reuses a
        # standard name is an extra, not the standard object: it trails rather
        # than taking the canonical slot, matching a registration-order default
        self._register(plot, 'observed', '1sigma', 'expected')  # 2sigma not drawn
        plot._artists['expected'] = object()             # mark it registry-owned
        _, labels = plot.get_legend_handles_labels()
        assert labels == ['OBSERVED', '1SIGMA', 'EXPECTED']     # 'expected' trails

    def test_explicit_order_wins_verbatim(self, plot):
        # an explicit legend_order is used as-is: no canonical names, no extras
        self._register(plot, 'observed', 'expected', 'extra')
        plot.legend_order = ['extra', 'observed']
        _, labels = plot.get_legend_handles_labels()
        assert labels == ['EXTRA', 'OBSERVED']

    def test_empty_attribute_is_registration_order(self):
        plot = PlainPlot()
        plot.update_legend_handles(
            {'b': Line2D([0], [0], label='B'), 'a': Line2D([0], [0], label='A')}
        )
        _, labels = plot.get_legend_handles_labels()
        assert labels == ['B', 'A']


class TestLegendEntryRegistration:
    """update_legend_handles registers each name once, replacing an entry only
    on overwrite=True, and scopes an entry to the axes it is given."""

    @staticmethod
    def _line(label):
        return Line2D([0], [0], label=label)

    def test_overwrite_replaces_an_entry(self):
        plot = AbstractPlot()
        plot.update_legend_handles({'x': self._line('First')})
        replacement = self._line('Second')
        with pytest.raises(PlottingError, match='already registered'):
            plot.update_legend_handles({'x': replacement})
        plot.update_legend_handles({'x': replacement}, overwrite=True)
        assert plot.get_handle('x') is replacement
        assert plot.legend_data.get('x').label == 'Second'

    def test_per_axes_entries_stay_with_their_axes(self):
        plot = AbstractPlot()
        ax, ax_ratio = plot.draw_frame(frametype='double')
        plot.update_legend_handles({'m': self._line('M')}, ax=ax)
        plot.update_legend_handles({'r': self._line('R')}, ax=ax_ratio)
        plot.update_legend_handles({'g': self._line('G')})
        assert [plot.legend_data.get(name).axis_index for name in 'mrg'] == [0, 1, None]
        assert plot.get_legend_handles_labels()[1] == ['M', 'R', 'G']
        assert plot.get_legend_handles_labels(ax=ax)[1] == ['M', 'G']
        assert plot.get_legend_handles_labels(ax=ax_ratio)[1] == ['R', 'G']
        plot.draw_legend(ax)
        plot.draw_legend(ax_ratio)
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ['M', 'G']
        assert [t.get_text() for t in ax_ratio.get_legend().get_texts()] == ['R', 'G']
        foreign_figure, foreign = plt.subplots()
        try:
            with pytest.raises(ValueError, match='not an axis in the current figure'):
                plot.get_legend_handles_labels(ax=foreign)
        finally:
            plt.close(foreign_figure)


class TestPolygonLegendBorder:
    """The one config key that borders a filled legend handle."""

    @staticmethod
    def _filled_plot(**config):
        plot = TestPlot(config=config)
        ax = plot.draw_frame()
        handle = ax.fill_between([0, 1], [0, 0], [1, 1], label='Test Label')
        plot.update_legend_handles({'test': handle})
        return plot, ax

    @staticmethod
    def _handle_parts(ax):
        legend = ax.get_legend()
        return [[type(a).__name__ for a in h.get_children()]
                if hasattr(h, 'get_children') else [type(h).__name__]
                for h in legend.legend_handles]

    def test_declared_in_the_base_config(self):
        # the default is declared, not inlined at the draw_legend read
        assert AbstractPlot.CONFIG['polygon_legend_border'] is False
        assert AbstractPlot.CONFIG['polygon_legend_handle'] == 'box'

    def test_border_changes_the_render_when_enabled(self, tmp_path):
        import hashlib

        def render(**config):
            plot, ax = self._filled_plot(**config)
            plot.draw_legend(ax)
            path = tmp_path / f"border_{config['polygon_legend_border']}.png"
            ax.figure.savefig(path, dpi=72)
            return hashlib.sha256(path.read_bytes()).hexdigest()

        assert (render(polygon_legend_border=True)
                != render(polygon_legend_border=False))

    @pytest.fixture
    def remake_handles_spy(self, monkeypatch):
        """The keyword arguments draw_legend forwards to remake_handles."""
        import quickstats.plots.abstract_plot as abstract_plot
        forwarded = {}
        original = abstract_plot.remake_handles

        def spy(handles, **kwargs):
            forwarded.update(kwargs)
            return original(handles, **kwargs)

        monkeypatch.setattr(abstract_plot, 'remake_handles', spy)
        return forwarded

    @pytest.mark.parametrize('config, legend_border, expected', [
        pytest.param({'polygon_legend_border': True}, None,
                     {'fill_border': True, 'polygon_to_line': False,
                      'border_styles.edgecolor': 'black'},
                     id='border'),
        pytest.param({'polygon_legend_handle': 'box'}, None,
                     {'polygon_to_line': False}, id='box'),
        pytest.param({'polygon_legend_handle': 'line'}, None,
                     {'polygon_to_line': True}, id='line'),
        pytest.param({'polygon_legend_border': True},
                     {'edgecolor': 'red', 'linewidth': 3},
                     {'border_styles.linewidth': 3}, id='border-styles'),
    ])
    def test_draw_legend_forwards_the_border_options(
        self, remake_handles_spy, config, legend_border, expected
    ):
        """draw_legend remakes the handles centrally from the two config keys
        and the legend_border styles entry."""
        plot, ax = self._filled_plot(**config)
        if legend_border is not None:
            plot.styles['legend_border'] = legend_border
        plot.draw_legend(ax)
        for key, value in expected.items():
            forwarded = remake_handles_spy
            for part in key.split('.'):
                forwarded = forwarded[part]
            assert forwarded == value

    def test_polygon_legend_handle_rejects_other_values(self):
        plot, ax = self._filled_plot(polygon_legend_handle=True)
        with pytest.raises(ValueError, match="must be 'box' or 'line'"):
            plot.draw_legend(ax)


class TestDrawLegendGate:
    """``config['draw_legend']`` gates the legend the base ``draw`` adds."""

    @staticmethod
    def _plot(**config):
        plot = TestPlot(config=config)
        plot.add_point(0.5, 0.5, label='Test Label')
        return plot

    def test_the_default_draws_the_legend(self):
        ax = self._plot().draw()
        assert ax.get_legend() is not None
        plt.close(ax.figure)

    def test_the_gate_turns_the_legend_off(self):
        ax = self._plot(draw_legend=False).draw()
        assert ax.get_legend() is None
        plt.close(ax.figure)


class StylesPriorityPlot(AbstractPlot):
    """A base artist and two class-level per-object defaults, one written as a
    dotted STYLES key and one as a STYLES_MAP entry."""
    STYLES = {
        'errorbar': {'marker': 'base', 'capsize': 3},
        'expected.errorbar': {'marker': 'class-dotted', 'ls': '-'},
    }
    STYLES_MAP = {
        'expected': {'errorbar': {'marker': 'class-map', 'ms': 8}},
        'observed': {'errorbar': {'color': 'k'}},
    }


class TestStylesPriorityContract:
    """One store. A domain-scoped style may be written as STYLES['<d>.<a>'] or
    STYLES_MAP['<d>']['<a>']; both mean the same thing. Priority is
    user > class defaults, and styles > styles_map at the same key."""

    def _marker(self, plot, target='expected'):
        return plot.get_target_styles('errorbar', target=target)['marker']

    @pytest.mark.parametrize('options, marker', [
        pytest.param({}, 'class-dotted', id='class-only'),
        pytest.param({'styles': {'expected.errorbar': {'marker': 'user'}}}, 'user',
                     id='user-styles'),
        pytest.param({'styles_map': {'expected': {'errorbar': {'marker': 'user'}}}}, 'user',
                     id='user-styles_map'),
        pytest.param({'styles': {'expected.errorbar': {'marker': 'from-styles'}},
                      'styles_map': {'expected': {'errorbar': {'marker': 'from-map'}}}},
                     'from-styles', id='user-styles-over-user-styles_map'),
    ])
    def test_the_precedence_ladder(self, options, marker):
        """class STYLES_MAP < class STYLES < user styles_map < user styles."""
        assert self._marker(StylesPriorityPlot(**options)) == marker

    # --- the cascade still layers, and the layers keep their non-colliding keys ---

    def test_a_scoped_default_layers_over_the_base_artist(self):
        styles = StylesPriorityPlot().get_target_styles('errorbar', target='expected')
        assert styles['marker'] == 'class-dotted'   # scoped
        assert styles['capsize'] == 3               # base artist
        assert styles['ms'] == 8                     # from the STYLES_MAP form
        assert styles['ls'] == '-'                   # from the STYLES dotted form

    def test_merge_false_omits_only_the_base_artist(self):
        styles = StylesPriorityPlot().get_target_styles(
            'errorbar',
            target='run2.expected',
            merge=False,
        )

        assert styles['marker'] == 'class-dotted'
        assert styles['ms'] == 8
        assert 'capsize' not in styles

    def test_a_non_colliding_key_survives_from_each_writer(self):
        plot = StylesPriorityPlot(styles={'expected.errorbar': {'marker': 'user'}})
        styles = plot.get_target_styles('errorbar', target='expected')
        assert styles['marker'] == 'user'   # user wins the collision
        assert styles['ms'] == 8            # class STYLES_MAP key survives
        assert styles['capsize'] == 3       # base survives

    # --- specificity is the primary axis; provenance only breaks a tie ---

    def test_a_more_specific_class_default_beats_a_broad_user_entry(self):
        """User does NOT beat class when the class entry is more specific:
        specificity is the primary axis, provenance only breaks an exact tie."""
        plot = StylesPriorityPlot(styles={'errorbar': {'marker': 'broad-user'}})
        # target 'expected' resolves the scoped class default over the broad user base
        assert self._marker(plot) == 'class-dotted'

    def test_styles_map_only_reaches_its_own_target(self):
        """observed's default does not leak onto expected."""
        plot = StylesPriorityPlot()
        assert plot.get_target_styles('errorbar', target='observed').get('color') == 'k'
        assert 'color' not in plot.get_target_styles('errorbar', target='expected')

    # --- the caller's styles_map stays the most specific channel they have ---

    def test_styles_map_is_more_specific_than_broad_styles(self):
        """The realistic use: a per-target styles_map overrides a broad styles."""
        plot = StylesPriorityPlot(
            styles={'errorbar': {'marker': 'broad'}},
            styles_map={'expected': {'errorbar': {'marker': 'per-target'}}},
        )
        assert self._marker(plot) == 'per-target'
        assert self._marker(plot, target='observed') == 'broad'

    # --- no mutation of the class dicts ---

    def test_the_class_dicts_are_not_mutated(self):
        before_styles = copy.deepcopy(StylesPriorityPlot.STYLES)
        before_map = copy.deepcopy(StylesPriorityPlot.STYLES_MAP)
        StylesPriorityPlot(styles={'expected.errorbar': {'marker': 'user'}}).get_target_styles(
            'errorbar', target='expected')
        assert StylesPriorityPlot.STYLES == before_styles
        assert StylesPriorityPlot.STYLES_MAP == before_map

    # --- a subclass overrides one entry and keeps the rest (MRO merge) ---

    def test_a_subclass_overrides_one_entry(self):
        class Sub(StylesPriorityPlot):
            STYLES_MAP = {'expected': {'errorbar': {'marker': 'sub'}}}

        styles = Sub().get_target_styles('errorbar', target='expected')
        # the STYLES dotted form still beats the (now sub) STYLES_MAP form
        assert styles['marker'] == 'class-dotted'
        assert styles['capsize'] == 3   # parent base kept


class ClassDictPlot(AbstractPlot):
    """A plot carrying one entry in each of its class-level mappings."""
    STYLES = {'point': {'marker': 'o'}}
    STYLES_MAP = {'expected': {'point': {'markersize': 8}}}
    COLOR_MAP = {'expected': 'red'}
    LABEL_MAP = {'expected': 'Expected'}
    CONFIG = {'opt': 'default'}
    CONFIG_MAP = {'expected': {'opt': 'scoped'}}


CLASS_DICT_NAMES = ('STYLES', 'STYLES_MAP', 'COLOR_MAP', 'LABEL_MAP',
                    'CONFIG', 'CONFIG_MAP')

# Taken at import, before any test draws: a class dict a draw writes into
# stays wrong for every later test, so the reference cannot be a snapshot
# the test itself takes.
CLASS_DICTS_AT_IMPORT = {
    (owner, name): copy.deepcopy(getattr(owner, name))
    for owner in (AbstractPlot, ClassDictPlot)
    for name in CLASS_DICT_NAMES
}


class TestClassDictsSurviveADraw:
    """A draw resolves from the class mappings and writes nothing back."""

    def test_the_class_dicts_hold_their_import_values(self):
        """Drawing with user overrides leaves every class mapping as it was."""
        plot = ClassDictPlot(
            styles={'point': {'marker': 'x'}},
            color_map={'observed': 'blue'},
            config={'opt': 'user'},
        )
        plot.add_point(0.5, 0.5, label='Expected', name='expected')
        plot.draw()
        plot.draw()

        for (owner, name), snapshot in CLASS_DICTS_AT_IMPORT.items():
            assert getattr(owner, name) == snapshot


class ConfigPlot(AbstractPlot):
    """A plot with a global config default and a class CONFIG_MAP default."""
    CONFIG = {'opt': 'default'}
    CONFIG_MAP = {'d': {'a': 1}}


class ScopedConfigPlot(AbstractPlot):
    """A plot with one config option that is scoped to a dataset name."""
    DOMAIN_SCOPED_CONFIG = {'show_summary': 'dataset'}


class TestLookupScopeMaps:
    """Scalar plotting lookups use flat, scope-aware mappings."""

    def test_lookup_maps_expose_the_scope_api(self):
        plot = AbstractPlot(color_cycle_map={'run3': 'viridis'})

        for scope_map in (
            plot.styles,
            plot.config,
            plot.color_map,
            plot.label_map,
            plot.cmap_map,
            plot.color_cycle_map,
        ):
            assert isinstance(scope_map, ScopeMap)
            assert scope_map.separator == plot.SCOPE_SEPARATOR
        assert isinstance(plot.base_styles, ScopeMapView)
        assert isinstance(plot.base_config, ScopeMapView)
        assert plot.legend_data.separator == plot.SCOPE_SEPARATOR

    def test_color_and_label_maps_expose_all_scoped_values(self):
        plot = AbstractPlot(
            color_map={
                'estimate': 'black',
                'robust.estimate': 'tab:blue',
            },
            label_map={
                'estimate': 'Estimate',
                'robust.estimate': 'Robust estimate',
            },
        )

        assert dict(plot.color_map) == {
            'estimate': 'black',
            'robust.estimate': 'tab:blue',
        }
        assert dict(plot.label_map) == {
            **AbstractPlot.LABEL_MAP,
            'estimate': 'Estimate',
            'robust.estimate': 'Robust estimate',
        }
        assert plot.get_target_color('estimate', 'robust') == 'tab:blue'
        assert plot.get_target_label('estimate', 'robust') == 'Robust estimate'

    def test_base_cycle_values_are_separate_from_scoped_overrides(self):
        plot = AbstractPlot(
            color_cycle='plasma',
            color_cycle_map={'robust': 'viridis'},
        )

        assert plot.cmap.name == 'plasma'
        assert set(plot.cmap_map) == {'robust'}
        assert plot.cmap_map['robust'].name == 'viridis'
        assert set(plot.color_cycle_map) == {'robust'}


class TestConfigStore:
    """Global and scoped configuration share one flat mapping."""

    def test_dotted_config_resolves_as_a_scoped_option(self):
        plot = ConfigPlot(config={'d.opt': 'scoped'})
        assert plot.get_target_config('opt', 'd') == 'scoped'
        # The global default remains at its first-level key.
        assert plot.get_target_config('opt') == 'default'

    def test_class_config_map_merges_with_caller(self):
        # the class CONFIG_MAP default and the caller's config_map entry both
        # survive at the same domain (merge, not replace), as STYLES_MAP and
        # styles_map do
        plot = ConfigPlot(config_map={'d': {'b': 2}})
        assert plot.get_target_config('a', 'd') == 1
        assert plot.get_target_config('b', 'd') == 2

    def test_constructor_merges_all_config_layers_in_precedence_order(self):
        class LayeredConfigPlot(AbstractPlot):
            CONFIG_MAP = {
                'bootstrap': {
                    'summary': {'class_map': True, 'source': 'class map'},
                },
            }
            CONFIG = {
                'bootstrap.summary': {
                    'class_config': True,
                    'source': 'class config',
                },
            }

        plot = LayeredConfigPlot(
            config_map={
                'bootstrap': {
                    'summary': {
                        'caller_map': True,
                        'source': 'caller map',
                    },
                },
            },
            config={
                'bootstrap.summary': {
                    'caller_config': True,
                    'source': 'caller config',
                },
            },
        )

        assert plot.config['bootstrap.summary'] == {
            'class_map': True,
            'class_config': True,
            'caller_map': True,
            'caller_config': True,
            'source': 'caller config',
        }

    def test_merge_recursively_combines_mapping_values(self):
        config = PlotConfigMap({
            'summary': {'precision': 2, 'interval': {'level': 0.95}},
        })

        config.merge({
            'summary': {'interval': {'method': 'percentile'}},
        })

        assert config['summary'] == {
            'precision': 2,
            'interval': {'level': 0.95, 'method': 'percentile'},
        }

    def test_scope_policy_is_enforced_atomically(self):
        config = PlotConfigMap(
            {'show_summary': True},
            scoped_options={'show_summary'},
        )

        with pytest.raises(ValueError, match='cannot use a target prefix'):
            config.update({
                'bootstrap.show_summary': False,
                'bootstrap.draw_grid': False,
            })

        assert dict(config) == {'show_summary': True}

    def test_config_scope_must_end_with_a_concrete_option(self):
        with pytest.raises(ValueError, match='option name without a wildcard'):
            PlotConfigMap({'bootstrap.*': False})

    def test_scope_policy_uses_the_configured_separator(self):
        config = PlotConfigMap(
            {'bootstrap/show_summary': False},
            scoped_options={'show_summary'},
            separator='/',
        )

        assert config['bootstrap/show_summary'] is False

    def test_repr_describes_the_public_constructor(self):
        config = PlotConfigMap(
            {'bootstrap/show_summary': False},
            scoped_options={'show_summary'},
            separator='/',
        )

        assert repr(config) == (
            "PlotConfigMap({'bootstrap/show_summary': False}, "
            "scoped_options=['show_summary'], separator='/')"
        )

    @pytest.mark.parametrize('scoped_options', [
        'show_summary',
        ('',),
        ('nested.option',),
        ('wild*card',),
        (1,),
    ])
    def test_invalid_scope_policy_is_rejected(self, scoped_options):
        with pytest.raises((TypeError, ValueError)):
            PlotConfigMap(scoped_options=scoped_options)

    def test_non_fallback_lookup_checks_only_the_exact_scope(self):
        plot = ConfigPlot(config={
            'a.opt': 'suffix',
            'x.a.opt': 'exact',
        })

        assert plot.get_target_config('opt', fallback=False) == 'default'
        assert plot.get_target_config('opt', 'x.a', fallback=False) == 'exact'
        with pytest.raises(ValueError, match='config option not set'):
            plot.get_target_config('opt', 'y.a', fallback=False)

    def test_missing_base_config_raises_regardless_of_fallback(self):
        plot = ConfigPlot()

        for fallback in (True, False):
            with pytest.raises(ValueError, match='config option not set'):
                plot.get_target_config('missing', fallback=fallback)

    @pytest.mark.parametrize('build, registrations, match', [
        pytest.param(lambda: ScopedConfigPlot(config={'a.show_summary': False}),
                     [('a', 'dataset')], None, id='registered-dataset'),
        pytest.param(lambda: ScopedConfigPlot(config={'b.show_summary': False}),
                     [], 'not a registered name', id='unregistered'),
        pytest.param(lambda: ScopedConfigPlot(config={'b.show_summary': False}),
                     [('b', 'target')], "'b' is a target", id='another-role'),
        pytest.param(lambda: ScopedConfigPlot(config={'*.show_summary': False}),
                     [], None, id='wildcard'),
        pytest.param(lambda: ScopedConfigPlot(config={'run*.show_summary': False}),
                     [], None, id='partial-wildcard'),
        pytest.param(AbstractPlot, [], None, id='nothing-scoped'),
    ])
    def test_a_scoped_option_must_name_a_registered_role(self, build, registrations, match):
        """A scoped option's prefix names a registered dataset or carries a wildcard."""
        plot = build()
        for name, role in registrations:
            plot._register_name(name, role)
        with pytest.raises(ValueError, match=match) if match else nullcontext():
            plot._validate_config_scope_names()

    def test_is_domain_scoped_config(self):
        plot = ScopedConfigPlot()
        assert plot.is_domain_scoped_config('show_summary') is True
        assert plot.is_domain_scoped_config('draw_grid') is False

    def test_a_non_fallback_lookup_reads_an_alias(self):
        plot = AbstractPlot(config={'opt': 0, 'dataset_2.opt': 5})
        aliases = ('dataset_2',)
        assert plot.get_target_config('opt', 'run2', fallback=False, aliases=aliases) == 5
        with pytest.raises(ValueError, match='config option not set'):
            plot.get_target_config('opt', 'run2', fallback=False)
        assert plot.get_target_config('opt', 'run2') == 0
        plot.config['run2.opt'] = 7
        assert plot.get_target_config('opt', 'run2', fallback=False, aliases=aliases) == 7


@dataclass(frozen=True)
class StoreSpec:
    """One scoped store of a plot, described for the shared store contract."""
    plot: type
    store: str
    view: str
    update: str
    flat_kwarg: str
    nested_kwarg: str
    store_type: type
    prefix_key: str
    scoped_key: str
    scoped_read: Callable[[Any], Any]
    scoped_value: Any
    base_key: str
    base_read: Callable[[Any], Any]
    base_value: Any
    view_value: Any
    out_of_view_key: str
    runtime_key: str
    runtime_value: Any
    resolve: Callable[[AbstractPlot], Any]
    runtime_resolved: Any
    flat_ctor: dict
    nested_ctor: dict
    owner: type
    owner_key: str
    mapping_key: str
    mapping_value: dict
    merges: tuple
    merged_key: str
    merged_expected: dict
    update_payload: dict
    after_update: dict


STORES = [
    pytest.param(StoreSpec(
        plot=StylesPriorityPlot,
        store='styles', view='base_styles', update='update_styles_map',
        flat_kwarg='styles', nested_kwarg='styles_map',
        store_type=ScopeMap,
        prefix_key='expected',
        scoped_key='expected.errorbar',
        scoped_read=lambda store: store['expected.errorbar']['marker'],
        scoped_value='class-dotted',
        base_key='errorbar',
        base_read=lambda store: store['errorbar']['marker'],
        base_value='base',
        view_value={'marker': 'updated'},
        out_of_view_key='expected.errorbar',
        runtime_key='expected.errorbar',
        runtime_value={'marker': 'runtime'},
        resolve=lambda plot: plot.get_target_styles('errorbar', target='expected')['marker'],
        runtime_resolved='runtime',
        flat_ctor={'expected.errorbar': {'marker': 'user'}},
        nested_ctor={'expected': {'errorbar': {'marker': 'user'}}},
        owner=StylesPriorityPlot,
        owner_key='errorbar',
        mapping_key='metadata',
        mapping_value={'alpha': 0.4},
        merges=({'errorbar': {'linewidth': 4}},),
        merged_key='errorbar',
        merged_expected={'marker': 'base', 'capsize': 3, 'linewidth': 4},
        update_payload={'expected': {'errorbar': {'marker': 'replacement'}}},
        after_update={'expected.errorbar': {'marker': 'replacement'},
                      'observed.errorbar': {'color': 'k'}},
    ), id='styles'),
    pytest.param(StoreSpec(
        plot=ConfigPlot,
        store='config', view='base_config', update='update_config_map',
        flat_kwarg='config', nested_kwarg='config_map',
        store_type=PlotConfigMap,
        prefix_key='d',
        scoped_key='d.a',
        scoped_read=lambda store: store['d.a'],
        scoped_value=1,
        base_key='opt',
        base_read=lambda store: store['opt'],
        base_value='default',
        view_value='updated',
        out_of_view_key='d.opt',
        runtime_key='d.opt',
        runtime_value='runtime',
        resolve=lambda plot: plot.get_target_config('opt', 'd'),
        runtime_resolved='runtime',
        flat_ctor={'d.b': 2},
        nested_ctor={'d': {'b': 2}},
        owner=AbstractPlot,
        owner_key='analysis',
        mapping_key='summary',
        mapping_value={'precision': 2},
        merges=({'settings': {'precision': 3}}, {'settings': {'method': 'median'}}),
        merged_key='settings',
        merged_expected={'precision': 3, 'method': 'median'},
        update_payload={'d': {'b': 2}},
        after_update={'d.a': 1, 'd.b': 2},
    ), id='config'),
]


class TestMemberResolvers:
    """One value per member of a target, read under the target's domain,
    a dotted one included, and under its aliases."""

    @pytest.mark.parametrize('target, aliases', [
        ('stack', ()),
        ('run2.stack', ()),
        ('other', ('stack',)),
    ], ids=['target', 'dotted-target', 'alias'])
    def test_an_entry_under_the_target_reaches_the_member(self, target, aliases):
        key = f'{target}.a' if not aliases else 'stack.a'
        plot = AbstractPlot(
            label_map={key: 'A'},
            color_map={key: 'red'},
            config={'inherit_color': True},
            config_map={key: {'inherit_color': False}},
        )
        options = {'aliases': aliases}
        assert plot.get_member_labels(target, ['a', 'b'], **options) == ['A', 'b']
        assert plot.get_member_colors(target, ['a'], **options) == ['red']
        assert plot.get_member_config(
            'inherit_color', target, ['a', 'b'], **options) == [False, True]

    def test_a_member_without_a_color_takes_the_next_of_the_cycle(self):
        plot = AbstractPlot(color_cycle=['red', 'green'], color_map={'b': 'blue'})
        assert plot.get_member_colors('stack', ['a', 'b', 'c']) == [
            'red', 'blue', 'green']

    def test_a_member_without_a_config_entry_reads_its_target(self):
        plot = AbstractPlot(config_map={
            'stack': {'inherit_color': False}, 'a': {'inherit_color': True}})
        assert plot.get_member_config('inherit_color', 'stack', ['a', 'b']) == [
            True, False]


class TestMaskedStyles:
    """The masked part of a target, on a class declaring no masked keys."""

    def test_the_bare_artist_entry_leaves_the_masked_part_out(self):
        assert AbstractPlot().get_masked_styles('errorbar', 'data') is None

    def test_a_masked_entry_takes_the_default_label(self):
        plot = AbstractPlot(styles={'masked.errorbar': {'alpha': 0.5}})
        masked_styles = plot.get_masked_styles('errorbar', 'data', label='Sideband data')
        assert masked_styles['alpha'] == 0.5
        assert masked_styles['label'] == 'Sideband data (masked)'

    def test_a_target_without_a_label_leaves_the_template_out(self):
        plot = AbstractPlot(styles={'masked.errorbar': {'alpha': 0.5}})
        assert plot.get_masked_styles('errorbar', 'data')['label'] is None

    def test_a_plain_entry_labels_a_target_without_a_label(self):
        plot = AbstractPlot(styles={'masked.errorbar': {'alpha': 0.5}},
                            label_map={'masked': 'Blinded region'})
        assert plot.get_masked_styles('errorbar', 'data')['label'] == 'Blinded region'

    def test_a_suppressed_label_stays_explicit(self):
        plot = AbstractPlot(styles={'masked.errorbar': {'alpha': 0.5}},
                            label_map={'masked': None})
        assert plot.get_masked_styles('errorbar', 'data')['label'] is None


class TestScopedStores:
    """styles and config are each one flat scoped store: a live first-level
    view, a nested update channel and a nested constructor form all address
    the same entries. The color and label maps are flat scoped stores of the
    same kind with none of those channels; only their ownership is pinned
    here."""

    @pytest.fixture(params=STORES)
    def spec(self, request):
        return request.param

    def test_the_store_exposes_complete_flat_scopes(self, spec):
        plot = spec.plot()
        store = getattr(plot, spec.store)
        assert isinstance(store, spec.store_type)
        assert store.separator == plot.SCOPE_SEPARATOR
        assert spec.scoped_read(store) == spec.scoped_value
        assert spec.base_read(store) == spec.base_value
        assert spec.prefix_key not in store

    def test_the_base_view_is_a_live_first_level_view(self, spec):
        plot = spec.plot()
        store, view = getattr(plot, spec.store), getattr(plot, spec.view)
        assert isinstance(view, ScopeMapView)
        assert spec.base_key in view
        assert spec.scoped_key not in view
        view[spec.base_key] = spec.view_value
        assert store[spec.base_key] == spec.view_value
        with pytest.raises(KeyError, match='outside this view'):
            view[spec.out_of_view_key] = spec.view_value

    def test_runtime_scoped_assignment_resolves_immediately(self, spec):
        plot = spec.plot()
        getattr(plot, spec.store)[spec.runtime_key] = spec.runtime_value
        assert spec.resolve(plot) == spec.runtime_resolved

    def test_nested_constructor_form_flattens_to_the_same_store(self, spec):
        flat = spec.plot(**{spec.flat_kwarg: spec.flat_ctor})
        nested = spec.plot(**{spec.nested_kwarg: spec.nested_ctor})
        assert dict(getattr(flat, spec.store)) == dict(getattr(nested, spec.store))

    def test_initialization_owns_mappings_but_shares_other_values(self, spec):
        payload = np.arange(1000)
        incoming = {spec.mapping_key: dict(spec.mapping_value), 'payload': payload}
        plot = spec.owner(**{spec.flat_kwarg: {spec.owner_key: incoming}})
        stored = getattr(plot, spec.store)[spec.owner_key]
        assert stored[spec.mapping_key] == spec.mapping_value
        assert stored[spec.mapping_key] is not incoming[spec.mapping_key]
        assert stored['payload'] is payload
        incoming[spec.mapping_key].clear()
        assert stored[spec.mapping_key] == spec.mapping_value

    def test_the_store_preserves_its_merge_behavior_when_pickled(self, spec):
        restored = pickle.loads(pickle.dumps(getattr(spec.plot(), spec.store)))
        for payload in spec.merges:
            restored.merge(payload)
        for option, value in spec.merged_expected.items():
            assert restored[spec.merged_key][option] == value

    def test_nested_update_replaces_only_addressed_entries(self, spec):
        plot = spec.plot()
        getattr(plot, spec.update)(spec.update_payload)
        store = getattr(plot, spec.store)
        for key, value in spec.after_update.items():
            assert store[key] == value

    @pytest.mark.parametrize('attribute, store, class_value', [
        pytest.param('COLOR_MAP', 'color_map', 'red', id='color_map'),
        pytest.param('LABEL_MAP', 'label_map', 'Expected', id='label_map'),
    ])
    def test_a_lookup_map_is_owned_by_the_plot(self, attribute, store, class_value):
        """Writing through a plot's color_map or label_map leaves the class
        dict and the caller's mapping alone."""
        incoming = {'observed': 'caller'}
        plot = ClassDictPlot(**{store: incoming})
        lookup = getattr(plot, store)
        assert dict(lookup) == {**getattr(AbstractPlot, attribute),
                                'expected': class_value, 'observed': 'caller'}

        lookup['expected'] = 'reassigned'
        lookup['observed'] = 'reassigned'
        assert getattr(ClassDictPlot, attribute) == {'expected': class_value}
        assert incoming == {'observed': 'caller'}


class TestLookupMapsDrawThrough:
    """A registered artist resolves its colour from color_map and its legend
    text from label_map by its registry name when the plot draws; an artist
    with no colour entry takes the next colour of the plot's cycle."""

    @staticmethod
    def _color(plot, name):
        return to_hex(plot.get_handle(name).get_color())

    @staticmethod
    def _legend_texts(ax):
        return [text.get_text() for text in ax.get_legend().get_texts()]

    def test_a_color_map_entry_colors_the_drawn_artist(self):
        """color_map['<name>'] is the colour of the artist drawn as <name>."""
        plot = ClassDictPlot(color_map={'observed': 'blue'})
        plot.add_point(0.5, 0.5, name='observed')
        plot.draw()
        assert self._color(plot, 'observed') == to_hex('blue')

    def test_a_label_map_entry_is_the_legend_text(self):
        """label_map['<name>'] is the legend text of the artist drawn as <name>."""
        plot = ClassDictPlot(label_map={'observed': 'Observed'})
        plot.add_point(0.5, 0.5, name='observed')
        ax = plot.draw()
        assert self._legend_texts(ax) == ['Observed']

    def test_an_unmapped_artist_takes_the_next_cycle_color(self):
        """Artists without a color_map entry take the cycle colours in
        registration order; a mapped artist consumes no cycle slot."""
        plot = ClassDictPlot()
        plot.add_point(0.5, 0.5, name='expected')
        plot.add_point(0.4, 0.4, name='observed')
        plot.add_point(0.3, 0.3, name='other')
        plot.draw()
        first, second = (to_hex(color) for color in plot.get_colors()[:2])
        assert self._color(plot, 'observed') == first
        assert self._color(plot, 'other') == second

    def test_the_class_maps_draw_through(self):
        """A class-level COLOR_MAP and LABEL_MAP entry reach the drawn artist
        as a default, which a constructor entry replaces."""
        plot = ClassDictPlot()
        plot.add_point(0.5, 0.5, name='expected')
        ax = plot.draw()
        assert self._color(plot, 'expected') == to_hex('red')
        assert self._legend_texts(ax) == ['Expected']

        plot = ClassDictPlot(color_map={'expected': 'blue'})
        plot.add_point(0.5, 0.5, name='expected')
        plot.draw()
        assert self._color(plot, 'expected') == to_hex('blue')


class TemplatePlot(AbstractPlot):
    """Plot shipping a named template configuration."""
    COLOR_MAP = {'signal': 'black'}
    LABEL_MAP = {'signal': 'Signal'}
    STYLES = {'plot': {'linewidth': 2, 'linestyle': '-'}}
    STYLES_MAP = {'signal': {'plot': {'marker': 'o', 'zorder': 2}}}
    CONFIG = {'draw_markers': True}
    TEMPLATES = {
        'dark': {
            'color_map': {'signal': 'cyan'},
            'label_map': {'signal': 'Signal (dark)'},
            'styles': {'plot': {'linewidth': 4}},
            'styles_map': {'signal': {'plot': {'marker': 's'}}},
            'config': {'draw_markers': False},
        },
    }


class TestTemplateConfiguration:
    """The template option and use_template: fragments merge beneath the
    explicit constructor options, and over a built instance's settings."""

    def test_template_fragments_apply(self):
        plot = TemplatePlot(template='dark')
        assert plot.color_map.get('signal') == 'cyan'
        assert plot.label_map.get('signal') == 'Signal (dark)'
        assert plot.styles['plot']['linewidth'] == 4
        assert plot.get_target_styles('plot', 'signal')['marker'] == 's'
        assert plot.config['draw_markers'] is False

    def test_explicit_options_override_the_template(self):
        plot = TemplatePlot(template='dark', color_map={'signal': 'red'},
                            styles={'plot': {'linewidth': 5}})
        assert plot.color_map.get('signal') == 'red'
        assert plot.styles['plot']['linewidth'] == 5
        # non-overlapping template entries still land
        assert plot.config['draw_markers'] is False

    def test_template_merges_do_not_drop_class_defaults(self):
        plot = TemplatePlot(template='dark')
        # the class styles keys the template does not mention survive
        assert plot.styles['plot']['linestyle'] == '-'
        assert plot.get_target_styles('plot', 'signal')['zorder'] == 2

    def test_unknown_template_raises(self):
        with pytest.raises(ValueError, match='unknown template'):
            TemplatePlot(template='no-such-template')

    def test_invalid_fragment_key_raises(self):
        with pytest.raises(ValueError, match='invalid template configuration'):
            TemplatePlot(template={'pull': {'marker': 's'}})

    @pytest.mark.parametrize('suffix, text, config', [
        pytest.param('yaml',
                     "color_map:\n  signal: 'magenta'\nconfig:\n  draw_markers: false\n",
                     {'draw_markers': False}, id='yaml'),
        pytest.param('json', '{"color_map": {"signal": "magenta"}}', {}, id='json'),
        pytest.param('toml', '[color_map]\nsignal = "magenta"\n', {}, id='toml'),
    ])
    def test_a_template_file_loads_by_suffix(self, tmp_path, suffix, text, config):
        template_file = tmp_path / f'template.{suffix}'
        template_file.write_text(text)
        plot = TemplatePlot(template=str(template_file))
        assert plot.color_map.get('signal') == 'magenta'
        for option, value in config.items():
            assert plot.config[option] is value

    def test_non_mapping_yaml_template_raises(self, tmp_path):
        template_file = tmp_path / 'template.yaml'
        template_file.write_text('- styles\n- config\n')
        with pytest.raises(ValueError, match='must be a mapping'):
            TemplatePlot(template=str(template_file))

    def test_subclass_inherits_parent_templates(self):
        class DerivedPlot(TemplatePlot):
            TEMPLATES = {'light': {'color_map': {'signal': 'white'}}}
        assert DerivedPlot(template='dark').color_map.get('signal') == 'cyan'
        assert DerivedPlot(template='light').color_map.get('signal') == 'white'

    def test_use_template_applies_to_a_built_instance(self):
        plot = TemplatePlot(color_map={'signal': 'red'})
        plot.use_template('dark')
        assert plot.color_map.get('signal') == 'cyan'
        assert plot.styles['plot']['linewidth'] == 4
        assert plot.config['draw_markers'] is False
        # entries the fragment does not mention are kept, per domain
        assert plot.styles['plot']['linestyle'] == '-'
        assert plot.get_target_styles('plot', 'signal')['marker'] == 's'
        assert plot.get_target_styles('plot', 'signal')['zorder'] == 2

    def test_template_leaves_class_state_untouched(self):
        import copy
        snapshot = {name: copy.deepcopy(getattr(TemplatePlot, name))
                    for name in ('STYLES', 'STYLES_MAP', 'COLOR_MAP',
                                 'LABEL_MAP', 'CONFIG', 'TEMPLATES')}
        plot = TemplatePlot(template='dark')
        plot.use_template('dark')
        plot.use_template({'styles': {'plot': {'linewidth': 9}}})
        for name, expected in snapshot.items():
            assert getattr(TemplatePlot, name) == expected


class TestAtomicUpdates:
    """A refused update leaves its store exactly as it was."""

    @pytest.mark.parametrize('build, snapshot, update, exception, match', [
        pytest.param(
            lambda: TestPlot(color_cycle_map={'estimate': 'viridis'}),
            lambda plot: (dict(plot.cmap_map), dict(plot.color_cycle_map)),
            lambda plot: plot.update_color_cycle_map({
                'interval': 'magma',
                'invalid': 'not-a-colormap',
            }),
            PlottingError, 'Failed to update', id='color_cycle_map'),
        pytest.param(
            StylesPriorityPlot,
            lambda plot: dict(plot.styles),
            lambda plot: plot.update_styles_map({
                'expected': {'errorbar': {'marker': 'replacement'}},
                'invalid..scope': {'errorbar': {'marker': 'invalid'}},
            }),
            PlottingError, 'Failed to update styles map', id='styles_map'),
        pytest.param(
            ScopedConfigPlot,
            lambda plot: dict(plot.config),
            lambda plot: plot.update_config_map({
                'bootstrap': {'show_summary': False},
                'resampling': {'draw_grid': False},
            }),
            PlottingError, 'Failed to update config map', id='config_map'),
        pytest.param(
            TemplatePlot,
            lambda plot: dict(plot.color_map),
            lambda plot: plot.use_template({'color_map': {'valid': 'value', 1: 'invalid'}}),
            TypeError, 'scope must be a string', id='template-color_map'),
        pytest.param(
            TemplatePlot,
            lambda plot: dict(plot.label_map),
            lambda plot: plot.use_template({'label_map': {'valid': 'value', 1: 'invalid'}}),
            TypeError, 'scope must be a string', id='template-label_map'),
        pytest.param(
            TestPlot,
            lambda plot: list(plot.legend_data.domains),
            lambda plot: plot.update_legend_handles(
                {'a': Line2D([0], [0], label='A'), 'b': Line2D([0], [0], label='B')},
                labels={'b': ''},
            ),
            PlottingError, 'empty string', id='legend_labels'),
    ])
    def test_a_failed_update_leaves_the_store_untouched(
        self, build, snapshot, update, exception, match
    ):
        plot = build()
        before = snapshot(plot)
        with pytest.raises(exception, match=match):
            update(plot)
        assert snapshot(plot) == before


class TestFrameworkAuditFixes:
    """Framework defects from the 2026-08-06 modernization audit."""

    def test_ratio_frame_does_not_mutate_instance_styles(self):
        import copy
        plot = TestPlot()
        before = copy.deepcopy(dict(plot.styles))
        plot.draw_frame(frametype='ratio')
        plot.draw_frame(frametype='single')
        assert dict(plot.styles) == before

    def test_figure_index_reuses_the_slot_without_leaking(self):
        plot = TestPlot(figure_index=7)
        ax = plot.draw_frame()
        assert ax.figure.number == 7
        ax = plot.draw_frame()
        assert ax.figure.number == 7
        assert plt.get_fignums() == [7]


class TypedPlot(AbstractPlot):
    """A plot accepting one DataFrame, its columns named."""
    parse_dataset = staticmethod(as_dataframe)

    def register_data_names(self, data):
        self._unregister_names('column')
        for name in data.columns:
            self._register_name(name, 'column')


class TestDataIntake:
    """Every plot takes its data through load_data: the constructor routes to
    it, None loads nothing, and a rejected input leaves the plot untouched."""

    @staticmethod
    def _frame(*columns):
        return pd.DataFrame({name: [1.0, 2.0] for name in columns})

    def test_the_constructor_loads_through_load_data(self):
        frame = self._frame('a', 'b')
        assert TypedPlot(frame).data is frame

    def test_no_data_loads_nothing(self):
        plot = TypedPlot()
        assert plot.data is None
        assert plot._name_roles == {}

    def test_data_can_be_loaded_after_construction(self):
        plot = TypedPlot()
        plot.load_data(self._frame('a'))
        assert list(plot.data.columns) == ['a']
        assert plot._name_roles['a'].role == 'column'

    def test_the_declared_type_is_enforced(self):
        with pytest.raises(TypeError, match='cannot read str as DataFrame'):
            TypedPlot('not a frame')

    def test_an_undeclared_type_accepts_anything(self):
        # DATA_TYPE stays None for a plot whose intake is not one kind of object
        assert TestPlot(data=[1, 2, 3]).data == [1, 2, 3]

    def test_reloading_releases_the_previous_names(self):
        plot = TypedPlot(self._frame('a', 'b'))
        plot.load_data(self._frame('c'))
        assert list(plot._name_roles) == ['c']
        assert list(plot.data.columns) == ['c']

    @pytest.mark.parametrize('build, bad_input, exception', [
        pytest.param(lambda: TypedPlot(TestDataIntake._frame('a')),
                     lambda: TestDataIntake._frame('b', 'x.y'), ValueError,
                     id='dotted-column'),
        pytest.param(lambda: TypedPlot(TestDataIntake._frame('a')),
                     lambda: 'not a frame', TypeError, id='wrong-type'),
        pytest.param(lambda: TestPlot(data={'a': [1.0]}),
                     lambda: {}, ValueError, id='empty-reload'),
    ])
    def test_a_refused_reload_leaves_the_plot_pristine(self, build, bad_input, exception):
        """A refused reload keeps the loaded data and the names it registered."""
        plot = build()
        loaded = plot.data
        with pytest.raises(exception):
            plot.load_data(bad_input())
        assert plot.data is loaded
        assert list(plot._name_roles) == ['a']

    @pytest.mark.parametrize('build', [
        pytest.param(lambda: TestPlot(data={}), id='undeclared-format'),
        pytest.param(lambda: MappingPlot(data={}), id='mapping-format'),
    ])
    def test_an_empty_mapping_is_refused(self, build):
        # a mapping must hold at least one dataset: an empty dict would
        # construct a plot that can never draw
        with pytest.raises(ValueError, match='at least one dataset'):
            build()

    def test_load_data_of_none_keeps_the_loaded_data(self):
        plot = TypedPlot(self._frame('a'))
        plot.load_data()
        assert list(plot.data.columns) == ['a']


class NamedDatasetPlot(AbstractPlot):
    """A frame-or-dict plot; dict keys are registered dataset atoms."""
    parse_dataset = staticmethod(as_dataframe)


class PredominantDatasetPlot(NamedDatasetPlot):
    """A plot built around one predominant dataset: a draw of dict-form
    data must name the datasets it wants."""
    DATASETS_REQUIRED = True


class TestNamedDatasets:
    """Dict-form data's keys are validated dataset atoms; get_dataset reads
    one dataset, and resolve_datasets resolves a draw's datasets=
    selection."""

    @staticmethod
    def _frame(value=1.0):
        return pd.DataFrame({'x': [value, 2.0]})

    def test_dict_keys_are_registered_as_datasets(self):
        plot = NamedDatasetPlot({'a': self._frame(), 'b': self._frame()})
        assert plot._name_roles['a'].role == 'dataset'
        assert plot._name_roles['b'].role == 'dataset'

    def test_single_frame_data_names_nothing(self):
        assert NamedDatasetPlot(self._frame())._name_roles == {}

    def test_a_dotted_key_is_refused(self):
        with pytest.raises(ValueError, match='scope separator'):
            NamedDatasetPlot({'a.b': self._frame()})

    def test_a_none_key_is_refused_at_parse(self):
        with pytest.raises(ValueError, match='not under a None key'):
            NamedDatasetPlot({None: self._frame()})

    def test_a_non_string_key_is_refused_at_parse(self):
        with pytest.raises(ValueError, match='non-empty string'):
            NamedDatasetPlot({1: self._frame()})

    def test_a_reload_releases_the_previous_names(self):
        plot = NamedDatasetPlot({'a': self._frame()})
        plot.load_data({'b': self._frame()})
        assert list(plot._name_roles) == ['b']

    def test_get_dataset_reads_one_dataset(self):
        plot = NamedDatasetPlot({'a': self._frame(1.0), 'b': self._frame(9.0)})
        assert plot.get_dataset('b').iloc[0, 0] == 9.0

    def test_get_dataset_defaults_to_a_copy(self):
        plot = NamedDatasetPlot({'a': self._frame()})
        dataset = plot.get_dataset('a')
        dataset.iloc[0, 0] = -1.0
        assert plot.data['a'].iloc[0, 0] == 1.0

    def test_get_dataset_without_copy_returns_the_stored_object(self):
        plot = NamedDatasetPlot({'a': self._frame()})
        assert plot.get_dataset('a', copy=False) is plot.data['a']

    def test_get_dataset_error_paths(self):
        named = NamedDatasetPlot({'a': self._frame()})
        with pytest.raises(ValueError, match='named datasets'):
            named.get_dataset()
        with pytest.raises(ValueError, match='unknown dataset'):
            named.get_dataset('zzz')
        single = NamedDatasetPlot(self._frame())
        with pytest.raises(ValueError, match='name=None'):
            single.get_dataset('a')

    def test_single_data_and_dataset_names(self):
        single = NamedDatasetPlot(self._frame())
        assert single.is_single_data() and single.dataset_names == []
        named = NamedDatasetPlot({'a': self._frame(), 'b': self._frame()})
        assert not named.is_single_data()
        assert named.dataset_names == ['a', 'b']

    def test_resolve_datasets_single_frame(self):
        plot = NamedDatasetPlot(self._frame())
        assert plot.resolve_datasets(None) == [None]
        with pytest.raises(ValueError, match='single-frame'):
            plot.resolve_datasets(['a'])

    def test_resolve_datasets_dict_form(self):
        plot = NamedDatasetPlot({'a': self._frame(), 'b': self._frame()})
        # co-equal datasets: no selection draws them all, in data order
        assert plot.resolve_datasets(None) == ['a', 'b']
        assert plot.resolve_datasets(['b', 'a']) == ['b', 'a']
        with pytest.raises(ValueError, match='at least one dataset'):
            plot.resolve_datasets([])
        with pytest.raises(TypeError, match='wrap the name'):
            plot.resolve_datasets('a')
        with pytest.raises(ValueError, match='unknown dataset'):
            plot.resolve_datasets(['zzz'])
        with pytest.raises(ValueError, match='must not contain duplicates'):
            plot.resolve_datasets(['a', 'a'])

    def test_resolve_datasets_predominant_dataset(self):
        # a class built around one predominant dataset requires the
        # selection for dict-form data
        plot = PredominantDatasetPlot({'a': self._frame()})
        with pytest.raises(ValueError, match='requires datasets='):
            plot.resolve_datasets(None)
        assert plot.resolve_datasets(['a']) == ['a']

    def test_per_dataset_value_or_dict(self):
        assert AbstractPlot._per_dataset(True, 'a') is True
        assert AbstractPlot._per_dataset({'a': False}, 'a') is False
        assert AbstractPlot._per_dataset({'a': False}, 'b', default=True) is True

    def test_check_dataset_options(self):
        AbstractPlot._check_dataset_options(['a', 'b'], flag={'a': False})
        with pytest.raises(ValueError, match='plain value'):
            AbstractPlot._check_dataset_options([None], flag={'a': False})
        with pytest.raises(ValueError, match='not drawn'):
            AbstractPlot._check_dataset_options(['a'], flag={'b': False})


class SinglePlot(AbstractPlot):
    """Takes one dataset."""
    DATA_FORMAT = DataFormat.SINGLE
    parse_dataset = staticmethod(as_dataframe)


class MappingPlot(AbstractPlot):
    """Takes a mapping of named datasets."""
    DATA_FORMAT = DataFormat.MAPPING
    parse_dataset = staticmethod(as_dataframe)


class EitherPlot(AbstractPlot):
    """Takes one dataset or a mapping of them."""
    parse_dataset = staticmethod(as_dataframe)


class MappingOfMappingsPlot(AbstractPlot):
    """A dataset that is itself a dict, taken either way."""
    parse_dataset = staticmethod(as_instance_of(dict))


class TestDeclaredDataForm:
    """Taking one dataset, a mapping of named ones, or either is the common
    shape of a plot's input, declared once through DATA_TYPE/DATA_FORMAT."""

    @staticmethod
    def _frame():
        return pd.DataFrame({'x': [1.0, 2.0]})

    def test_single_refuses_a_mapping(self):
        with pytest.raises(TypeError, match='cannot read a mapping of frames'):
            SinglePlot({'a': self._frame()})

    def test_mapping_takes_named_datasets(self):
        assert list(MappingPlot({'a': self._frame()}).data) == ['a']

    def test_mapping_refuses_a_lone_dataset(self):
        with pytest.raises(TypeError, match='must be a dict of datasets'):
            MappingPlot(self._frame())

    def test_mapping_names_the_offending_key(self):
        with pytest.raises(TypeError, match=r"data\['b'\]: cannot read str"):
            MappingPlot({'a': self._frame(), 'b': 'not a frame'})

    def test_either_takes_both_forms(self):
        assert EitherPlot(self._frame()).data is not None
        assert list(EitherPlot({'a': self._frame()}).data) == ['a']

    def test_either_refuses_an_unreadable_input(self):
        with pytest.raises(TypeError, match='cannot read str as DataFrame'):
            EitherPlot('not a frame')

    def test_a_dict_is_a_mapping_even_when_a_dataset_is_one(self):
        # the form follows the input's own type, so a dict names datasets
        # whatever a dataset happens to be; a dict-valued dataset is one entry
        assert MappingOfMappingsPlot({'a': {'x': [1.0]}}).data == {'a': {'x': [1.0]}}
        with pytest.raises(TypeError, match=r"data\['x'\]"):
            MappingOfMappingsPlot({'x': [1.0]})

    def test_a_plot_without_a_reader_checks_only_the_form(self):
        class AnyDatasetPlot(AbstractPlot):
            DATA_FORMAT = DataFormat.MAPPING

        assert AnyDatasetPlot({'a': [1, 2]}).data == {'a': [1, 2]}
        with pytest.raises(TypeError, match='must be a dict of datasets'):
            AnyDatasetPlot([1, 2])

    def test_the_reader_is_reusable_on_its_own(self):
        assert isinstance(MappingPlot.parse_dataset({'x': [1.0]}), pd.DataFrame)
        with pytest.raises(TypeError):
            MappingPlot.parse_dataset('not a frame')


class TestDatasetConversion:
    """An input equivalent to a dataset is read as one, so a caller need not
    build the exact type the plot draws."""

    def test_a_mapping_of_columns_is_read_as_a_frame(self):
        plot = SinglePlot({'x': [1.0, 2.0], 'y': [3.0, 4.0]})
        assert list(plot.data.columns) == ['x', 'y']

    def test_a_sequence_of_points_is_read_as_an_array(self):
        class ArrayPlot(AbstractPlot):
            parse_dataset = staticmethod(as_array)

        assert ArrayPlot([[0.0, 1.0], [1.0, 2.0]]).data.shape == (2, 2)

    def test_a_dataset_of_the_declared_type_is_left_alone(self):
        frame = pd.DataFrame({'x': [1.0]})
        assert SinglePlot(frame).data is frame

    def test_shapes_carrying_no_named_columns_are_refused(self):
        # pandas would take all three, each standing for a table the caller
        # has not built: one column, one file name, one frame per key
        frame = pd.DataFrame({'x': [1.0], 'y': [2.0]})
        for data, message in (
            (frame['x'], 'holds a single column'),
            ('data.csv', 'a path names a file'),
            (pathlib.Path('data.csv'), 'a path names a file'),
            ({'a': frame, 'b': frame}, 'a mapping of frames'),
        ):
            with pytest.raises(TypeError, match=message):
                SinglePlot(data)

    def test_a_mapping_of_columns_holding_series_is_still_read(self):
        # each Series is one column, which is the column mapping's own form
        frame = pd.DataFrame({'x': [1.0], 'y': [2.0]})
        plot = SinglePlot({'x': frame['x'], 'y': frame['y']})
        assert list(plot.data.columns) == ['x', 'y']

    def test_a_reader_without_a_conversion_takes_only_its_own(self):
        class HistogramLike:
            pass

        class OpaquePlot(AbstractPlot):
            parse_dataset = staticmethod(as_instance_of(HistogramLike))

        histogram = HistogramLike()
        assert OpaquePlot(histogram).data is histogram
        with pytest.raises(TypeError, match='cannot read list as HistogramLike'):
            OpaquePlot([1, 2])
class FieldPlot(AbstractPlot):
    """A colormapped field and a scatter overlay sharing one target."""
    COLOR_MAP = {'A': 'red'}
    LABEL_MAP = {'A': 'Target A'}
    STYLES = {
        'pcolormesh': {'cmap': 'plasma'},
        'A.pcolormesh': {'shading': 'gouraud'},
        'scatter': {'marker': 'o'},
    }


class TestFieldStyles:
    """A field artist colors a scalar field through a colormap, so the
    target's mapped color and label have nothing to attach to on it and the
    resolution leaves both off."""

    def test_a_field_takes_the_cascade_without_the_mapped_color_or_label(self):
        styles = FieldPlot().get_target_styles('pcolormesh', target='A')
        assert styles['cmap'] == 'plasma'          # base entry
        assert styles['shading'] == 'gouraud'      # domain entry over it
        # passed on, the color would reach ax.pcolormesh as a scalar 'color'
        assert 'color' not in styles
        assert 'label' not in styles

    def test_a_styles_color_still_reaches_the_artist(self):
        # only the overlay is skipped; a color the user put in the styles is
        # theirs to pass on (ax.contour reads it through 'colors')
        plot = FieldPlot(styles={'contour': {'color': 'lime'}})
        assert plot.get_target_styles('contour', target='A')['color'] == 'lime'

    def test_a_discrete_artist_keeps_its_color_and_label(self):
        styles = FieldPlot().get_target_styles('scatter', target='A')
        assert (styles['c'], styles['label']) == ('red', 'Target A')

    def test_the_returned_copy_is_safe_to_modify(self):
        plot = FieldPlot()
        plot.get_target_styles('pcolormesh', target='A')['cmap'] = 'viridis'
        assert plot.get_target_styles('pcolormesh', target='A')['cmap'] == 'plasma'

    def test_a_mapped_colormap_reaches_the_field(self):
        # what a discrete artist takes from color_map, a field takes from the
        # colormap mapped to its target
        plot = FieldPlot(color_cycle_map={'A': 'viridis'})
        assert plot.get_target_styles('pcolormesh', target='A')['cmap'].name == 'viridis'

    def test_an_unmapped_target_keeps_the_artists_own_colormap(self):
        plot = FieldPlot(color_cycle_map={'A': 'viridis'})
        assert plot.get_target_styles('pcolormesh', target='B')['cmap'] == 'plasma'

    def test_the_null_target_keeps_the_artists_own_colormap(self):
        # the null domain is the base cmap every plot has, not a mapped one
        assert FieldPlot().get_target_styles('pcolormesh')['cmap'] == 'plasma'

    def test_a_discrete_artist_takes_no_colormap(self):
        plot = FieldPlot(color_cycle_map={'A': 'viridis'})
        assert 'cmap' not in plot.get_target_styles('scatter', target='A')

    def test_the_colormap_cascades_like_a_color(self):
        # right-anchored and specificity-ordered, as every other domain lookup
        plot = FieldPlot(color_cycle_map={'A': 'cividis', 'alt.A': 'magma'})
        assert plot.get_target_cmap('A', 'alt').name == 'magma'
        assert plot.get_target_cmap('A', 'other').name == 'cividis'

    def test_a_wildcard_scope_maps_a_colormap(self):
        plot = FieldPlot(color_cycle_map={'alt.*': 'viridis'})
        assert plot.get_target_cmap('A', 'alt').name == 'viridis'

    def test_a_left_prefix_maps_nothing(self):
        # 'alt' is not a suffix of 'alt.A', so it does not address it
        plot = FieldPlot(color_cycle_map={'alt': 'viridis'})
        assert plot.get_target_cmap('A', 'alt', default=None) is None

    def test_an_unmapped_object_resolves_to_the_plot_colormap(self):
        plot = FieldPlot(color_cycle='viridis')
        assert plot.get_target_cmap('A').name == 'viridis'
        assert plot.get_target_cmap('A', default=None) is None

    def test_an_object_isolates_the_axis_from_the_data(self):
        # the frame's cycle and a dataset's field are different objects of the
        # same domain, so one is set without touching the other
        plot = FieldPlot(color_cycle_map={'A': 'viridis', 'A.axis': 'magma'})
        assert plot.get_target_styles('pcolormesh', target='A')['cmap'].name == 'viridis'
        assert plot.get_target_cmap('axis', 'A').name == 'magma'

    def test_a_non_fallback_colormap_lookup_checks_only_the_exact_scope(self):
        plot = FieldPlot(color_cycle='viridis',
                         color_cycle_map={'A': 'cividis', 'alt.A': 'magma'})
        assert plot.get_target_cmap('A', 'alt', fallback=False).name == 'magma'
        assert plot.get_target_cmap('A', 'other', fallback=False, default=None) is None
        assert plot.get_target_cmap('A', 'other', fallback=False).name == 'viridis'
        assert plot.get_target_cmap('A', 'other').name == 'cividis'


class TestFieldArtistVocabulary:

    @pytest.mark.parametrize('name, expected', [
        ('pcolormesh', True), ('contour', True), ('contourf', True), ('imshow', True),
        ('plot', False), ('errorbar', False), ('scatter', False),
        ('fill_between', False), (None, False),
    ], ids=['pcolormesh', 'contour', 'contourf', 'imshow',
            'plot', 'errorbar', 'scatter', 'fill_between', 'None'])
    def test_is_field_artist(self, name, expected):
        from quickstats.plots.artists import is_field_artist
        assert bool(is_field_artist(name)) is expected


class TestComparisonAxisLabels:
    """The comparison panel's default y-labels and reference line follow
    the comparison mode; a callable mode has no default label and takes
    its reference level from the caller."""

    def decorate(self, plot, mode, **kwargs):
        fig, (ax, ax_ratio) = plt.subplots(2)
        plot.decorate_comparison_axis(ax, ax_ratio, mode=mode, **kwargs)
        label = ax_ratio.get_ylabel()
        lines = [float(line.get_ydata()[0]) for line in ax_ratio.lines]
        plt.close(fig)
        return label, lines

    @pytest.mark.parametrize('mode,label,level', [
        ('ratio', 'Ratio', 1.0), ('difference', 'Difference', 0.0)])
    def test_default_labels(self, mode, label, level):
        assert self.decorate(AbstractPlot(), mode) == (label, [level])

    def test_explicit_ylabel_wins(self):
        assert self.decorate(AbstractPlot(), 'ratio', ylabel='R')[0] == 'R'

    def test_a_callable_mode_takes_the_given_reference_value(self):
        mode = lambda target, reference: target / reference  # noqa: E731
        assert self.decorate(AbstractPlot(), mode) == ('', [])
        assert self.decorate(AbstractPlot(), mode, reference_value=1.0) == ('', [1.0])
        assert self.decorate(AbstractPlot(), 'difference', reference_value=2.0) == ('Difference', [2.0])


class TestSplatCollisions:
    """Derived values assign on resolved copies, so a user entry carrying
    the same key never raises a duplicate-kwarg TypeError."""

    def test_a_user_text_weight_survives_special_markup(self):
        # the analysis label renders bold markup; a weight in its styles
        # must not collide with the markup's font styles
        plot = TestPlot()
        plot.set_analysis_label(collab='ATLAS', extra_text=r'\bold{X}',
                                styles={'weight': 'light'})
        ax = plot.draw_frame()
        plot.finalize()
        markup = next(t for t in ax.texts if t.get_text() == 'X')
        assert markup.get_fontweight() == 'bold'

    def test_multirow_analysis_label_takes_user_styles(self):
        plot = TestPlot()
        plot.set_analysis_label('atlas_run2', styles={'fontsize': 11.0})
        axes = plot.draw_frame(frametype='multirow', nrows=2)
        plot.finalize()
        assert any(t.get_fontsize() == 11.0
                   for ax in axes for t in ax.texts)

    def test_a_user_border_facecolor_does_not_collide(self):
        plot = TestPlot(styles={'legend_border': {'facecolor': 'red'}},
                        config={'polygon_legend_border': True})
        ax = plot.draw_frame()
        band = ax.fill_between([0.0, 1.0], [0.0, 0.0], [1.0, 1.0],
                               label='Band')
        plot.update_legend_handles({'band': band})
        plot.draw_legend(ax, targets=['band'])
        assert ax.get_legend() is not None


class TestAnalysisLabelArtist:
    """set_analysis_label keeps one analysis label per plot as a registered
    artist: a later call updates it, unset_analysis_label removes it, and
    finalize() draws it with its text lines styled through the styles map."""

    @pytest.fixture
    def plot(self):
        return TestPlot()

    def finalized(self, plot, **kwargs):
        ax = plot.draw_frame(**kwargs)
        plot.finalize()
        return ax

    def texts(self, plot):
        return {t.get_text() for t in self.finalized(plot).texts}

    def elumi_line(self, ax):
        return next(t for t in ax.texts if '13 TeV' in t.get_text())

    def test_it_registers_and_draws_the_label(self, plot):
        from quickstats.plots.artists import AnalysisLabel
        plot.set_analysis_label(collab='ATLAS', loc=(0.1, 0.9))
        assert isinstance(plot._artists['analysis_label'], AnalysisLabel)
        ax = self.finalized(plot)
        colab = next(t for t in ax.texts if t.get_text() == 'ATLAS')
        assert colab.get_position() == (0.1, 0.9)

    def test_a_later_call_updates_the_given_options(self, plot):
        plot.set_analysis_label('atlas_run2', extra_text='ggF', axis_index=1)
        plot.set_analysis_label(status='prelim')
        assert list(plot.artists) == ['analysis_label']
        assert plot.artist_axis_indices['analysis_label'] == 1
        label = plot.artists['analysis_label']
        assert (label.collab, label.status, label.lumi, label.extra_text) == \
               ('ATLAS', 'prelim', '140 fb$^{-1}$', 'ggF')

    def test_a_later_styles_option_replaces_the_earlier_one(self, plot):
        plot.set_analysis_label(collab='ATLAS', styles={'color': 'green'})
        plot.set_analysis_label(status='prelim')
        assert plot.artists['analysis_label'].styles == {'color': 'green'}
        plot.set_analysis_label(styles={'fontsize': 11})
        assert plot.artists['analysis_label'].styles == {'fontsize': 11}

    def test_an_empty_string_removes_a_text_piece(self, plot):
        plot.set_analysis_label(collab='ATLAS', extra_text='ggF')
        plot.set_analysis_label(extra_text='')
        assert self.texts(plot) == {'ATLAS'}

    def test_unset_removes_the_label(self, plot):
        plot.set_analysis_label(collab='ATLAS', extra_text='ggF')
        plot.unset_analysis_label()
        assert not plot.has_artist('analysis_label')
        assert self.texts(plot) == set()
        # a label set afterwards starts from its own options alone
        plot.set_analysis_label(collab='CMS')
        assert self.texts(plot) == {'CMS'}

    def test_a_label_without_content_is_refused(self, plot):
        with pytest.raises(PlottingError, match='at least one of'):
            plot.set_analysis_label()

    def test_a_status_alone_is_refused(self, plot):
        with pytest.raises(PlottingError, match='alongside'):
            plot.set_analysis_label(status='int')

    def test_free_text_alone_is_refused(self, plot):
        with pytest.raises(PlottingError, match='text artist'):
            plot.set_analysis_label(main_text='Search', extra_text='ggF')

    def test_the_wordmark_carries_its_status(self, plot):
        plot.set_analysis_label(collab='ATLAS', status='int')
        ax = self.finalized(plot)
        texts = {t.get_text() for t in ax.texts}
        assert 'ATLAS' in texts
        assert '  Internal' in texts

    def test_a_preset_name_resolves(self, plot):
        plot.set_analysis_label('atlas_run2')
        ax = self.finalized(plot)
        elumi = self.elumi_line(ax).get_text()
        assert '140 fb' in elumi

    def test_an_explicit_kwarg_overrides_the_preset(self, plot):
        plot.set_analysis_label('atlas_run2', energy='13.6 TeV')
        ax = self.finalized(plot)
        elumi = next(t for t in ax.texts if '13.6 TeV' in t.get_text())
        # the preset's other options survive the override
        assert '140 fb' in elumi.get_text()

    def test_an_unknown_parameter_raises(self, plot):
        with pytest.raises(TypeError):
            plot.set_analysis_label(bogus=1)

    def test_the_template_helper_draws_through_the_same_artist(self):
        from quickstats.plots.template import draw_analysis_label
        plot = TestPlot()
        ax = plot.draw_frame()
        draw_analysis_label(ax, energy='13 TeV', styles={'fontsize': 11.0})
        elumi = self.elumi_line(ax)
        assert elumi.get_fontsize() == 11.0

    def test_the_text_styles_entry_reaches_the_additional_lines(self):
        plot = TestPlot(styles={'text': {'color': 'red'}})
        plot.set_analysis_label('atlas_run2')
        ax = self.finalized(plot)
        assert self.elumi_line(ax).get_color() == 'red'

    def test_the_domain_entry_overrides_the_base_entry(self):
        plot = TestPlot(styles={'text': {'color': 'red'},
                                'analysis_label.text': {'color': 'blue'}})
        plot.set_analysis_label('atlas_run2')
        ax = self.finalized(plot)
        assert self.elumi_line(ax).get_color() == 'blue'

    def test_the_styles_option_wins_over_the_styles_entries(self):
        plot = TestPlot(styles={'text': {'color': 'red'},
                                'analysis_label.text': {'color': 'blue'}})
        plot.set_analysis_label('atlas_run2', styles={'color': 'green'})
        ax = self.finalized(plot)
        assert self.elumi_line(ax).get_color() == 'green'

    def test_the_artist_persists_across_draws(self, plot):
        plot.set_analysis_label(collab='ATLAS')
        self.finalized(plot)
        ax = self.finalized(plot)
        assert any(t.get_text() == 'ATLAS' for t in ax.texts)

    def test_axis_index_routes_the_label_on_a_ratio_frame(self, plot):
        plot.set_analysis_label(collab='ATLAS', axis_index=1)
        ax, ax_ratio = plot.draw_frame(frametype='double')
        plot.finalize()
        assert not ax.texts
        assert any(t.get_text() == 'ATLAS' for t in ax_ratio.texts)



class TestAnalysisLabelLines:
    """Every line of the analysis label takes the label's text options:
    the styles, the horizontal alignment and the transforms reach the
    collaboration name and the lines below it alike, while `fontsize`
    sizes the main lines and the styles size the lines below."""

    LABEL = dict(collab='ATLAS', status='int', energy='13 TeV', extra_text='Signal region')

    @staticmethod
    def extents(**options):
        """Each drawn piece of the label: its text, its extent in axes
        coordinates and its text properties."""
        plot = TestPlot()
        plot.set_analysis_label(**{**TestAnalysisLabelLines.LABEL, **options})
        ax = plot.draw_frame()
        ax.set_xlim(0, 10)
        plot.finalize()
        ax.figure.canvas.draw()
        to_axes = ax.transAxes.inverted()
        return {text.get_text().strip(): (text.get_window_extent().transformed(to_axes), text)
                for text in ax.texts}

    def test_a_styles_color_reaches_every_line(self):
        extents = self.extents(styles={'color': 'red'})
        assert {text.get_color() for _, text in extents.values()} == {'red'}

    def test_two_sizes(self):
        extents = self.extents(fontsize=24, styles={'fontsize': 12})
        sizes = {name: text.get_fontsize() for name, (_, text) in extents.items()}
        assert sizes == {'ATLAS': 24, 'Internal': 24, r'$\sqrt{s} = $13 TeV': 12,
                         'Signal region': 12}

    @pytest.mark.parametrize('options', [
        pytest.param({'horizontal_align': 'right'}, id='field'),
        pytest.param({'styles': {'horizontalalignment': 'right'}}, id='styles'),
    ])
    def test_right_alignment_puts_every_line_end_at_loc(self, options):
        extents = self.extents(loc=(0.9, 0.95), **options)
        wordmark, status = extents['ATLAS'][0], extents['Internal'][0]
        assert status.x1 == pytest.approx(0.9, abs=1e-3)
        assert wordmark.x1 == pytest.approx(status.x0, abs=1e-3)
        for name in (r'$\sqrt{s} = $13 TeV', 'Signal region'):
            assert extents[name][0].x1 == pytest.approx(0.9, abs=1e-3)

    def test_the_alignment_field_wins_over_the_styles(self):
        extents = self.extents(horizontal_align='left',
                               styles={'horizontalalignment': 'right'})
        assert extents['Signal region'][0].x0 == pytest.approx(0.05, abs=1e-3)

    def test_a_data_transform_places_every_line_at_the_data_position(self):
        extents = self.extents(loc=(6, 0.95), transform_x='data')
        wordmark, status = extents['ATLAS'][0], extents['Internal'][0]
        assert wordmark.x0 == pytest.approx(0.6, abs=1e-3)
        assert status.x0 == pytest.approx(wordmark.x1, abs=1e-3)
        for name in (r'$\sqrt{s} = $13 TeV', 'Signal region'):
            assert extents[name][0].x0 == pytest.approx(0.6, abs=1e-3)


class TestTextMarkup:
    """A line of text draws its plain and marked-up parts in order, each
    marked part in the font its markup names."""

    def test_each_part_takes_its_markup_font(self):
        plot = TestPlot()
        plot.add_text(r'a \bold{b}\italic{c} \bolditalic{d}e', 0.1, 0.5)
        ax = plot.draw_frame()
        plot.finalize()
        assert [(text.get_text(), text.get_fontweight(), text.get_fontstyle())
                for text in ax.texts] == [
            ('a ', 'normal', 'normal'), ('b', 'bold', 'normal'),
            ('c', 'normal', 'italic'), (' ', 'normal', 'normal'),
            ('d', 'bold', 'italic'), ('e', 'normal', 'normal')]
        positions = [text.get_position()[0] for text in ax.texts]
        assert positions == sorted(positions)


class TestTextAtADataPosition:
    """Text placed at a data position stays there when the class sets its
    range after drawing it, its later parts and lines included."""

    FRAME = pd.DataFrame({'x': np.linspace(0, 10, 11), 'y': np.linspace(0, 10, 11)})

    @staticmethod
    def _left_in_data(ax, text):
        ax.figure.canvas.draw()
        return ax.transData.inverted().transform((text.get_window_extent().x0, 0))[0]

    def test_added_text_keeps_its_data_position(self):
        plot = General1DPlot(self.FRAME)
        plot.add_text(r'\bold{bold} plain//second line', 2, 0.5, transform_x='data')
        ax = plot.draw('x', 'y', xmax=20)
        first, second, line = ax.texts
        assert self._left_in_data(ax, first) == pytest.approx(2, abs=1e-3)
        assert self._left_in_data(ax, line) == pytest.approx(2, abs=1e-3)
        assert second.get_window_extent().x0 == pytest.approx(
            first.get_window_extent().x1, abs=0.5)

    def test_the_analysis_label_keeps_its_data_position(self):
        plot = General1DPlot(self.FRAME)
        plot.set_analysis_label(collab='ATLAS', status='int', energy='13 TeV',
                                loc=(2, 0.9), transform_x='data')
        ax = plot.draw('x', 'y', xmax=20)
        assert [self._left_in_data(ax, text) for text in (ax.texts[0], ax.texts[2])] == \
            pytest.approx([2, 2], abs=1e-3)

    def test_draw_text_returns_its_extent_from_the_anchor(self):
        _, ax = plt.subplots()
        left, right, bottom, top = draw_text(
            ax, 0.5, 0.5, r'\bold{a}b', offset=(10, -20),
            horizontalalignment='right', verticalalignment='top')
        assert (right, top) == pytest.approx((10, -20), abs=0.5)
        assert left < right and bottom < top


class TestTextAliases:
    """A text property may be given by its alias: the later spelling wins
    over the canonical name of the styles it is merged over."""

    def test_the_later_spelling_wins(self):
        styles = {'horizontalalignment': 'left', 'fontsize': 20, 'ha': 'right', 'size': 12}
        assert normalize_text_styles(styles) == {'horizontalalignment': 'right', 'fontsize': 12}

    def test_an_alias_keyword_aligns_added_text(self):
        plot = TestPlot()
        plot.add_text(r'plain \bold{b}', 0.9, 0.5, ha='right')
        ax = plot.draw_frame()
        plot.finalize()
        ax.figure.canvas.draw()
        right = ax.transAxes.inverted().transform(
            (ax.texts[-1].get_window_extent().x1, 0))[0]
        assert right == pytest.approx(0.9, abs=1e-3)


class TestFitAxisLabels:
    """fit_axis_labels grows the margins until an axes' tick labels, axis
    labels and title sit inside the figure, behind the shared
    autofit_labels and margin_pad config options."""

    LONG = 'a_rather_long_parameter_label_that_overflows'

    @staticmethod
    def _drawn_axes(plot):
        ax = plot.draw_frame()
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels([TestFitAxisLabels.LONG] * 3, fontsize=20)
        return ax

    @staticmethod
    def _min_label_x0(ax):
        figure = ax.figure
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        return min(
            label.get_window_extent(renderer).x0 / figure.dpi
            for label in ax.get_yticklabels()
        )

    def test_overflowing_labels_grow_the_figure(self):
        plot = AbstractPlot(styles={'figure': {'figsize': (2, 2)}})
        ax = self._drawn_axes(plot)
        assert self._min_label_x0(ax) < 0
        plot.fit_axis_labels(ax)
        assert self._min_label_x0(ax) >= 0
        assert ax.figure.get_size_inches()[0] > 2

    def test_the_autosize_gate_turns_it_off(self):
        plot = AbstractPlot(styles={'figure': {'figsize': (2, 2)}},
                            config={'autofit_labels': False})
        ax = self._drawn_axes(plot)
        plot.fit_axis_labels(ax)
        assert self._min_label_x0(ax) < 0

    def test_margin_pad_adds_clearance(self):
        plot = AbstractPlot(styles={'figure': {'figsize': (2, 2)}},
                            config={'margin_pad': 0.5})
        ax = self._drawn_axes(plot)
        plot.fit_axis_labels(ax)
        tick_pad = plot._margin_pad_inches()
        assert self._min_label_x0(ax) == pytest.approx(0.5 + tick_pad,
                                                       abs=1e-3)

    def test_out_of_view_tick_labels_are_ignored(self):
        # a fixed locator keeps ticks past the limits; matplotlib never
        # draws them, so they must not grow the figure either: with and
        # without the phantom tick, the fitted figure is the same size
        def fitted_size(ticks, labels):
            plot = AbstractPlot(styles={'figure': {'figsize': (3, 3)}})
            ax = plot.draw_frame()
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels)
            ax.set_xlim(0, 1)
            plot.fit_axis_labels(ax)
            size = tuple(ax.figure.get_size_inches())
            plt.close(ax.figure)
            return size
        with_phantom = fitted_size([0.5, 5.0], ['mid', self.LONG * 3])
        without = fitted_size([0.5], ['mid'])
        assert with_phantom == pytest.approx(without, abs=1e-6)

    def test_a_hidden_axis_contributes_nothing(self):
        plot = AbstractPlot(styles={'figure': {'figsize': (2, 2)}})
        ax = self._drawn_axes(plot)
        ax.yaxis.set_visible(False)
        ax.xaxis.set_visible(False)
        before = ax.figure.get_size_inches().copy()
        plot.fit_axis_labels(ax)
        assert tuple(ax.figure.get_size_inches()) == tuple(before)

    def test_fitting_a_colorbar_axes_through_its_neighbor(self):
        # a colorbar installs an axes locator on its own axes, so the
        # strip cannot own the layout; fitted through the plain
        # neighbor, its labels come inside while both axes hold their
        # position in inches
        import numpy as np
        from matplotlib.cm import ScalarMappable

        def inches(axes):
            fig_w, fig_h = axes.figure.get_size_inches()
            box = axes.get_position(original=True)
            return np.array([box.x0 * fig_w, box.y0 * fig_h,
                             box.width * fig_w, box.height * fig_h])

        plot = AbstractPlot(styles={'figure': {'figsize': (3, 3)}})
        ax = plot.draw_frame()
        figure = ax.figure
        cax = figure.add_axes([0.92, 0.11, 0.03, 0.77])
        colorbar = figure.colorbar(ScalarMappable(), cax=cax)
        assert cax.get_axes_locator() is not None
        colorbar.set_label('a colorbar label past the figure edge')
        ax_before, cax_before = inches(ax), inches(cax)
        plot.fit_axis_labels(cax, through=ax)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        label_x1 = (colorbar.ax.yaxis.label.get_window_extent(renderer).x1
                    / figure.dpi)
        assert label_x1 <= figure.get_size_inches()[0]
        assert inches(ax) == pytest.approx(ax_before, abs=1e-9)
        assert inches(cax) == pytest.approx(cax_before, abs=1e-9)

    LONG_MATH = (r'Reconstructed invariant mass $m_{\gamma\gamma jj}$ '
                 r'of the selected candidates [GeV]')

    @staticmethod
    def _inside(figure, artist, pad=0.0):
        figure.canvas.draw()
        box = artist.get_window_extent(figure.canvas.get_renderer())
        w, h = figure.get_size_inches() * figure.dpi
        return (box.x0 >= pad and box.y0 >= pad
                and box.x1 <= w - pad and box.y1 <= h - pad)

    def test_draw_axis_components_fits_the_labels(self):
        # a long mathtext label cannot be wrapped, and the template
        # anchors the ylabel at the axes top, so it used to run off the
        # bottom of the canvas
        plot = AbstractPlot()
        ax = plot.draw_frame()
        plot.draw_axis_components(ax, ylabel=self.LONG_MATH)
        assert self._inside(ax.figure, ax.yaxis.label)

    @pytest.mark.parametrize('config, options', [
        pytest.param({}, {'fit_labels': False}, id='fit_labels-arg'),
        pytest.param({'autofit_labels': False}, {}, id='autofit_labels-config'),
    ])
    def test_either_gate_skips_the_automatic_fit(self, config, options):
        plot = AbstractPlot(config=config)
        ax = plot.draw_frame()
        plot.draw_axis_components(ax, ylabel=self.LONG_MATH, **options)
        assert not self._inside(ax.figure, ax.yaxis.label)

    def test_sibling_panels_hold_their_gap(self):
        import numpy as np

        def inches(axes):
            fig_w, fig_h = axes.figure.get_size_inches()
            box = axes.get_position()
            return np.array([box.x0 * fig_w, box.y0 * fig_h,
                             box.width * fig_w, box.height * fig_h])

        plot = AbstractPlot()
        ax, ax_ratio = plot.draw_frame(frametype='double')
        main_before, ratio_before = inches(ax), inches(ax_ratio)
        gap_before = main_before[1] - (ratio_before[1] + ratio_before[3])
        plot.draw_axis_components(ax_ratio, ylabel=self.LONG_MATH)
        assert self._inside(ax.figure, ax_ratio.yaxis.label)
        # the sibling panel rode along anchored: both boxes keep their
        # size, and the vertical gap between the panels is unchanged
        main_after, ratio_after = inches(ax), inches(ax_ratio)
        assert main_after[2:] == pytest.approx(main_before[2:], abs=1e-9)
        assert ratio_after[2:] == pytest.approx(ratio_before[2:], abs=1e-9)
        gap_after = main_after[1] - (ratio_after[1] + ratio_after[3])
        assert gap_after == pytest.approx(gap_before, abs=1e-9)

    @staticmethod
    def _box_inches(axes):
        fig_w, fig_h = axes.figure.get_size_inches()
        box = axes.get_position()
        return np.array([box.x0 * fig_w, box.y0 * fig_h,
                         box.width * fig_w, box.height * fig_h])

    @staticmethod
    def _overflow_right(ax):
        ax.yaxis.tick_right()
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels([TestFitAxisLabels.LONG] * 3, fontsize=20)
        return ax.get_yticklabels()[0]

    @staticmethod
    def _overflow_top(ax):
        ax.set_position([0.2, 0.2, 0.6, 0.78])
        ax.set_title('first line\nsecond line\nthird line')
        return ax.title

    @staticmethod
    def _overflow_bottom(ax):
        ax.set_xlabel('one\ntwo\nthree\nfour')
        return ax.xaxis.label

    @pytest.mark.parametrize('side, dimension', [
        ('right', 0), ('top', 1), ('bottom', 1)])
    def test_overflow_grows_the_figure_on_every_side(self, side, dimension):
        plot = AbstractPlot(styles={'figure': {'figsize': (2, 2)}})
        ax = plot.draw_frame()
        artist = getattr(self, f'_overflow_{side}')(ax)
        assert not self._inside(ax.figure, artist)
        plot.fit_axis_labels(ax)
        assert self._inside(ax.figure, artist)
        assert ax.figure.get_size_inches()[dimension] > 2

    def test_fitting_through_a_sibling_panel(self):
        """Fitted through its sibling, a panel's labels come inside while both
        panels keep their size and ride along with the growth."""
        plot = AbstractPlot()
        ax, ax_ratio = plot.draw_frame(frametype='double')
        ax_ratio.set_yticks([0, 1, 2])
        ax_ratio.set_yticklabels([self.LONG] * 3, fontsize=20)
        before = {axes: self._box_inches(axes) for axes in (ax, ax_ratio)}
        width_before = ax.figure.get_size_inches()[0]
        assert self._min_label_x0(ax_ratio) < 0
        plot.fit_axis_labels(ax_ratio, through=ax)
        assert self._min_label_x0(ax_ratio) >= 0
        grown = ax.figure.get_size_inches()[0] - width_before
        assert grown > 0
        for axes, box in before.items():
            after = self._box_inches(axes)
            assert after[2:] == pytest.approx(box[2:], abs=1e-9)
            assert after[0] == pytest.approx(box[0] + grown, abs=1e-9)
        other = plt.figure().add_subplot()
        try:
            with pytest.raises(ValueError, match='another figure'):
                plot.fit_axis_labels(ax_ratio, through=other)
        finally:
            plt.close(other.figure)


class TestTickLabelComponentStyles:
    """The 'xticklabel' / 'yticklabel' styles entries of
    draw_axis_components may carry 'pad' and 'position' besides text
    options; both are applied to the axis, not splatted into the text."""

    def _drawn(self, axis, styles):
        plot = AbstractPlot()
        ax = plot.draw_frame()
        plot.draw_axis_components(
            ax, **{f'{axis}ticks': [0.2, 0.8], f'{axis}ticklabels': ['lo', 'hi']},
            combined_styles={**plot.base_styles, f'{axis}ticklabel': styles},
        )
        return ax

    @pytest.mark.parametrize('axis, position', [('x', 'top'), ('y', 'right')])
    def test_pad_and_position_reach_the_axis(self, axis, position):
        styles = {'rotation': 45, 'pad': 12, 'position': position}
        ax = self._drawn(axis, styles)
        axis_object = getattr(ax, f'{axis}axis')
        assert axis_object.get_ticks_position() == position
        assert axis_object.get_major_ticks()[0].get_pad() == 12
        assert getattr(ax, f'get_{axis}ticklabels')()[0].get_rotation() == 45
        # the caller's styles entry is copied, never mutated
        assert styles == {'rotation': 45, 'pad': 12, 'position': position}

    @pytest.mark.parametrize('axis', ['x', 'y'])
    def test_absent_keys_leave_the_axis_alone(self, axis):
        ax = self._drawn(axis, {'rotation': 30})
        assert getattr(ax, f'{axis}axis').get_ticks_position() == 'default'


class TestStylesOverrides:
    """Draw arguments override resolved styles through the overrides
    channels; a None value means the argument was not given."""

    def test_overrides_apply_last_on_the_copy(self):
        plot = AbstractPlot(styles={'plot': {'linewidth': 3}})
        styles = plot.get_target_styles(
            'plot', overrides={'linewidth': 5, 'marker': 'o'})
        assert styles['linewidth'] == 5
        assert styles['marker'] == 'o'

    def test_a_none_value_keeps_the_resolved_option(self):
        plot = AbstractPlot(styles={'plot': {'linewidth': 3}})
        styles = plot.get_target_styles(
            'plot', overrides={'linewidth': None})
        assert styles['linewidth'] == 3

    def test_the_class_styles_are_not_mutated(self):
        plot = AbstractPlot()
        before = dict(plot.styles.get('plot', {}))
        plot.get_target_styles('plot', overrides={'linewidth': 9})
        assert dict(plot.styles.get('plot', {})) == before

    def test_component_overrides_reach_the_tick_labels(self):
        plot = AbstractPlot()
        ax = plot.draw_frame()
        plot.draw_axis_components(
            ax, xticks=[0.2, 0.8], xticklabels=['lo', 'hi'],
            styles_overrides={'xticklabel': {'fontsize': 23,
                                             'rotation': None}},
        )
        label = ax.get_xticklabels()[0]
        assert label.get_fontsize() == 23
        assert label.get_rotation() == 0

    def test_component_overrides_compose_with_combined_styles(self):
        plot = AbstractPlot()
        ax = plot.draw_frame()
        combined = {**plot.base_styles, 'xticklabel': {'rotation': 45}}
        plot.draw_axis_components(
            ax, xticks=[0.5], xticklabels=['mid'],
            combined_styles=combined,
            styles_overrides={'xticklabel': {'fontsize': 19}},
        )
        label = ax.get_xticklabels()[0]
        assert label.get_rotation() == 45
        assert label.get_fontsize() == 19
        # the caller's dict is untouched
        assert combined['xticklabel'] == {'rotation': 45}


class TestGetTargetStylesLabelArguments:
    """get_target_styles fills the label from default_label when neither the
    label map nor the styles name one, and values= fills a label template."""

    @pytest.mark.parametrize('build, artist, label', [
        pytest.param(AbstractPlot, 'plot', 'run2', id='default-label'),
        pytest.param(lambda: AbstractPlot(label_map={'run2': 'Run 2'}), 'plot', 'Run 2',
                     id='label-map'),
        pytest.param(lambda: AbstractPlot(styles={'plot': {'label': 'from-styles'}}),
                     'plot', 'from-styles', id='styles'),
        pytest.param(AbstractPlot, 'pcolormesh', None, id='field-artist'),
    ])
    def test_default_label_fills_an_unlabeled_target(self, build, artist, label):
        styles = build().get_target_styles(artist, 'run2', default_label='run2')
        assert styles.get('label') == label

    def test_values_fill_a_label_template(self):
        plot = AbstractPlot(label_map={'fit': 'Best fit %(x).2f'})
        styles = plot.get_target_styles('plot', 'fit', values={'x': 1.234})
        assert styles['label'] == 'Best fit 1.23'
