import pathlib
import pickle

import pytest
import pandas as pd
from typing import get_type_hints
import matplotlib.pyplot as plt
from matplotlib.colors import is_color_like
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from quickstats import AbstractObject, ScopeMap, ScopeMapView
from quickstats.plots import (
    AbstractPlot,
    LegendEntry,
    PlotConfigMap,
    PlottingError,
)
from quickstats.plots.core import (
    DataFormat, as_array, as_dataframe, as_instance_of,
)

class TestPlot(AbstractPlot):
    """Test implementation of AbstractPlot."""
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

    def test_initialization(self, plot):
        """Test plot initialization."""
        assert isinstance(plot, AbstractObject)
        assert plot.color_map.get('test') == 'red'
        assert plot.label_map.get('test') == 'Test Label'
        assert hasattr(plot, 'cmap')
        assert hasattr(plot, 'color_cycle')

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

    def test_color_cycle_map_update_is_atomic(self):
        plot = TestPlot(color_cycle_map={'estimate': 'viridis'})
        cmap_before = dict(plot.cmap_map)
        cycle_before = dict(plot.color_cycle_map)

        with pytest.raises(PlottingError, match='Failed to update'):
            plot.update_color_cycle_map({
                'interval': 'magma',
                'invalid': 'not-a-colormap',
            })

        assert dict(plot.cmap_map) == cmap_before
        assert dict(plot.color_cycle_map) == cycle_before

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

    def test_point_handling(self, plot):
        """Test point addition."""
        plot.add_point(1.0, 2.0, label='test_point')
        assert len(plot._artists) == 1
        point = plot._artists['test_point']
        assert point.x == 1.0
        assert point.y == 2.0
        assert point.label == 'test_point'

        # Test duplicate name handling
        with pytest.raises(PlottingError):
            plot.add_point(3.0, 4.0, name='test_point')

    def test_annotation_handling(self, plot):
        """Test annotation addition."""
        plot.add_annotation('test', (0.5, 0.5), name='test_annotation')
        assert len(plot._artists) == 1
        ann = plot._artists['test_annotation']
        assert ann.text == 'test'
        assert ann.xy == (0.5, 0.5)

        # Test duplicate name handling
        with pytest.raises(PlottingError):
            plot.add_annotation('test2', (0.1, 0.1), name='test_annotation')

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

    def test_drawing(self, plot):
        """Test frame drawing."""
        # Test single frame
        ax = plot.draw_frame()
        assert isinstance(ax, plt.Axes)

        # Test ratio frame
        ax_main, ax_ratio = plot.draw_frame('double')
        assert isinstance(ax_main, plt.Axes)
        assert isinstance(ax_ratio, plt.Axes)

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

    def test_non_string_value_coerced(self, plot):
        assert plot._fill_label_templates('n=%(numeric)s') == 'n=5'

    def test_plain_label_unchanged(self, plot):
        assert plot._fill_label_templates('Just a plain label') == 'Just a plain label'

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
    """add_errorband builds its own styles_map, so an absent style must be an
    absent entry rather than a None one."""

    @pytest.fixture
    def plot(self):
        return TestPlot()

    def test_it_adds_without_styles(self, plot):
        # the documented default call: both style arguments omitted
        plot.add_errorband([1., 2.], [1., 2.], [0., 0.], [1., 1.], label='band')
        assert len(plot._artists) == 1

    def test_it_adds_with_one_style(self, plot):
        plot.add_errorband([1., 2.], [1., 2.], [0., 0.], [1., 1.],
                           label='band', plot_styles={'lw': 2})
        artist = plot._artists['band']
        assert artist.styles_map == {'plot': {'lw': 2}}

    def test_it_adds_with_both_styles(self, plot):
        plot.add_errorband([1., 2.], [1., 2.], [0., 0.], [1., 1.],
                           label='band', plot_styles={'lw': 2},
                           fill_styles={'alpha': 0.3})
        assert plot._artists['band'].styles_map == {
            'plot': {'lw': 2}, 'fill_between': {'alpha': 0.3}}

    def test_absolute_band_edges_are_the_default(self):
        import numpy as np
        from quickstats.plots.artists import ErrorBand
        fig, ax = plt.subplots()
        try:
            band = ErrorBand(x=np.array([0., 1.]), y=np.array([1., 1.]),
                             yerrlo=np.array([0.5, 0.5]),
                             yerrhi=np.array([1.5, 1.5]))
            band.draw(ax)
            ys = ax.collections[0].get_paths()[0].vertices[:, 1]
            assert ys.min() == pytest.approx(0.5)
            assert ys.max() == pytest.approx(1.5)
        finally:
            plt.close(fig)

    def test_offset_error_band_sits_around_the_line(self):
        import numpy as np
        from quickstats.plots.artists import ErrorBand
        fig, ax = plt.subplots()
        try:
            band = ErrorBand(x=np.array([0., 1.]), y=np.array([1., 1.]),
                             yerrlo=np.array([0.25, 0.25]),
                             yerrhi=np.array([0.5, 0.5]),
                             offset_error=True)
            band.draw(ax)
            ys = ax.collections[0].get_paths()[0].vertices[:, 1]
            assert ys.min() == pytest.approx(0.75)
            assert ys.max() == pytest.approx(1.5)
        finally:
            plt.close(fig)

    def test_offset_error_with_a_dedicated_x_grid_raises(self):
        import numpy as np
        from quickstats.plots.artists import ErrorBand
        fig, ax = plt.subplots()
        try:
            x = np.array([0., 1.])
            band = ErrorBand(x=x, y=np.array([1., 1.]),
                             yerrlo=np.array([0.25, 0.25]),
                             yerrhi=np.array([0.5, 0.5]),
                             xerr=x, offset_error=True)
            with pytest.raises(ValueError, match='x grid'):
                band.draw(ax)
        finally:
            plt.close(fig)

    def test_add_errorband_forwards_offset_error(self, plot):
        plot.add_errorband([1., 2.], [1., 2.], [0.5, 0.5], [0.5, 0.5],
                           offset_error=True, label='band')
        assert plot._artists['band'].offset_error is True

    def test_it_draws_with_an_ndarray_xerr(self):
        # regression: ErrorBand.draw did `self.xerr or self.x`, raising ValueError
        # on the truth value of an ndarray xerr (its only sensible type)
        import numpy as np
        from quickstats.plots.artists import ErrorBand
        fig, ax = plt.subplots()
        try:
            x = np.array([0., 1., 2.])
            band = ErrorBand(x=x, y=np.array([1., 1., 1.]),
                             yerrlo=np.array([0.5, 0.5, 0.5]),
                             yerrhi=np.array([1.5, 1.5, 1.5]), xerr=x)
            band.draw(ax)                     # raised ValueError pre-fix
            assert len(ax.collections) == 1   # the fill_between band drew
        finally:
            plt.close(fig)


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

    def test_numpy_scalars_are_accepted(self):
        # regression: the fields validated as exact float, so a numpy integer
        # or float32 scalar (any value pulled from a numpy array) was rejected
        import numpy as np
        from quickstats.plots.artists import AnalysisLabel, Ellipse, VLine
        VLine(x=np.int64(1), ymin=np.int64(0), ymax=np.float32(1))
        Ellipse(xy=(np.int64(0), np.float32(1)), width=np.int64(2), height=2, angle=0)
        AnalysisLabel(collab='ATLAS', fontsize=np.int64(25),
                      loc=(np.float64(0.05), np.int64(1)))

    def test_int_values_on_other_artists(self):
        from quickstats.plots.artists import HLine, Point, Text
        HLine(y=0, xmin=0, xmax=1)
        Point(x=0, y=1)
        Text(text='t', x=0, y=1, dy=0)

    def test_a_numpy_scalar_assigns_after_construction(self):
        # the fields are validated on set as well as on init
        import numpy as np
        from quickstats.plots.artists import VLine
        line = VLine(x=1.0, ymin=0.0, ymax=1.0)
        line.ymin = np.int64(0)
        assert line.ymin == 0

    def test_bool_values_remain_accepted(self):
        # bool subclasses int, so it has always passed the numeric validation;
        # widening to real numbers keeps that unchanged
        from quickstats.plots.artists import VLine
        VLine(x=1.0, ymin=True, ymax=1.0)

    def test_non_numeric_values_still_raise(self):
        from quickstats.core.type_validation import ValidationError
        from quickstats.plots.artists import VLine
        with pytest.raises(ValidationError):
            VLine(x='1', ymin=0.0, ymax=1.0)
        with pytest.raises(ValidationError):
            VLine(x=1.0, ymin=None, ymax=1.0)


class TestAnnotationsResolve:
    """The annotations are strings under `from __future__ import annotations`,
    so only get_type_hints evaluates them, which is what a dataclass, a
    validator or documentation tooling calls."""

    @pytest.mark.parametrize('method', ['get_colors', 'get_next_color'])
    def test_a_public_signature_resolves(self, method):
        get_type_hints(getattr(AbstractPlot, method))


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

    def test_a_label_is_sanitised_rather_than_rejected(self, plot):
        plot.add_point(1.0, 2.0, label='SM pred.')
        assert list(plot._artists) == ['SM pred_']

    def test_a_sanitised_name_is_registered(self, plot):
        plot.add_point(1.0, 2.0, label='SM pred.')
        assert plot._name_roles['SM pred_'] == ('artist', False)

    def test_a_sanitised_name_cannot_steal_a_bare_entry(self, plot):
        # 'my.point' would split into domain 'my' + key 'point' and inherit
        # every entry keyed on 'point'; 'my_point' cannot split
        plot.add_point(1.0, 2.0, label='my.point')
        styles = plot.get_target_styles('plot', list(plot._artists)[0])
        assert 'linestyle' not in styles
        assert 'color' not in styles
        assert styles.get('label') != 'STOLEN LABEL'

    def test_the_unsanitised_name_would_have_stolen_it(self, plot):
        # the counterpart of the test above: what the sanitisation prevents
        styles = plot.get_target_styles('plot', 'my.point')
        assert styles['linestyle'] == ':'
        assert styles['label'] == 'STOLEN LABEL'

    def test_the_label_still_reaches_the_artist(self, plot):
        plot.add_point(1.0, 2.0, label='SM pred.')
        assert plot._artists['SM pred_'].label == 'SM pred.'

    def test_a_label_free_artist_stays_anonymous(self, plot):
        plot.add_point(1.0, 2.0)
        assert list(plot._artists)[0].startswith('_')
        assert plot._name_roles == {}

    def test_an_anonymous_name_is_not_registered(self, plot):
        # an anonymous artist draws without a domain, so it addresses nothing
        plot.add_point(1.0, 2.0)
        plot.add_point(3.0, 4.0)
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


class TestRegistrationIsAllOrNothing:
    """A refused name must not be left in the ledger: a ghost there refuses
    that name to another role for the life of the plot."""

    @pytest.fixture
    def plot(self):
        return ReservingPlot()

    @pytest.mark.parametrize('name', ['a.b', 'run*', 'value', '', None])
    def test_a_refused_atomic_name_leaves_the_ledger_empty(self, plot, name):
        with pytest.raises(ValueError):
            plot._register_name(name, 'target')
        assert plot._name_roles == {}

    @pytest.mark.parametrize('name', ['value', '', None])
    def test_a_refused_non_atomic_name_leaves_the_ledger_empty(self, plot, name):
        with pytest.raises(ValueError):
            plot._register_name(name, 'row', atomic=False)
        assert plot._name_roles == {}

    def test_a_clash_keeps_the_first_registration(self, plot):
        plot._register_name('x', 'target')
        with pytest.raises(ValueError, match='both as a target'):
            plot._register_name('x', 'series')
        assert plot._name_roles['x'] == ('target', False)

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
    def test_an_atomic_name_must_survive_the_grammar(self, plot, name):
        with pytest.raises(ValueError, match='dotted key grammar'):
            plot._register_name(name, 'target')

    @pytest.mark.parametrize('name', ['a.b', 'run*', '125.09'])
    def test_a_non_atomic_name_need_not(self, plot, name):
        plot._register_name(name, 'row', atomic=False)
        assert plot._name_roles[name].role == 'row'

    def test_atomic_is_the_default(self, plot):
        # a class author who says nothing gets the strict rule
        with pytest.raises(ValueError, match='dotted key grammar'):
            plot._register_name('a.b', 'target')

    def test_a_non_atomic_name_still_carries_one_role(self, plot):
        # `atomic` waives the grammar, never the ledger
        plot._register_name('125.09', 'row', atomic=False)
        with pytest.raises(ValueError, match='both as a row'):
            plot._register_name('125.09', 'column', atomic=False)

    def test_a_non_atomic_name_still_honours_reserved_names(self):
        reserving = ReservingPlot()
        with pytest.raises(ValueError, match='is reserved'):
            reserving._register_name('value', 'row', atomic=False)

    def test_a_reserved_shape_refuses_every_name_it_matches(self):
        # an entry may reserve a name shape, for a class whose own keys are
        # generated from a template
        reserving = ReservingPlot()
        for name in ('slot_1', 'slot_27'):
            with pytest.raises(ValueError, match='is reserved'):
                reserving._register_name(name, 'target')

    def test_a_reserved_shape_names_itself_in_the_error(self):
        reserving = ReservingPlot()
        with pytest.raises(ValueError, match=r'shape .slot_'):
            reserving._register_name('slot_3', 'target')

    def test_a_reserved_word_matches_the_whole_name_only(self):
        # 'value' reserves itself, not every name containing it
        reserving = ReservingPlot()
        reserving._register_name('values', 'target')
        reserving._register_name('my_value', 'series')
        assert 'slot_x' not in reserving.RESERVED_NAMES
        reserving._register_name('slot_x', 'row')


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

    def test_a_transient_name_still_cannot_take_a_second_role(self, plot):
        plot._register_name('x', 'row', transient=True)
        with pytest.raises(ValueError, match='both as a row'):
            plot._register_name('x', 'series')

    def test_registering_persistently_over_a_transient_atom_promotes_it(self, plot):
        plot._register_name('x', 'row', transient=True)
        plot._register_name('x', 'row')
        plot.reset_metadata()
        assert plot._name_roles['x'] == ('row', False)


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

    @pytest.mark.parametrize('atom', ['*', 'run*', '*sigma', 'a*b'])
    def test_a_name_carrying_the_wildcard_is_rejected(self, plot, atom):
        # a name merely containing '*' addresses unrelated targets, so the ban
        # is on the character rather than on the bare name
        with pytest.raises(ValueError, match=r"contains '\*'"):
            plot._register_name(atom, 'dataset')

    def test_the_reserved_characters_survive_a_subclass_reserving_names(self):
        # ReservingPlot replaces RESERVED_NAMES, so the grammar's characters
        # cannot live there
        reserving = ReservingPlot()
        assert reserving.RESERVED_NAMES == frozenset({'value', r'slot_\d+'})
        for atom in ('run*', 'a.b'):
            with pytest.raises(ValueError, match='dotted key grammar'):
                reserving._register_name(atom, 'dataset')

    def test_every_reserved_character_explains_itself(self, plot):
        for char in AbstractPlot._RESERVED_CHARS:
            with pytest.raises(ValueError, match='reserves as'):
                plot._register_name(f'run{char}2', 'dataset')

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

    def test_the_identity_color_takes_the_earlier_alias(self):
        plot = AbstractPlot(color_map={'run2': 'green',
                                       'dataset_2': 'gray'})
        styles = plot.get_target_styles(
            'plot', self.TARGET, aliases=self.ALIASES)
        assert styles['color'] == 'green'

    def test_a_later_alias_colors_where_the_earlier_is_unmapped(self):
        plot = AbstractPlot(color_map={'dataset_2': 'gray'})
        styles = plot.get_target_styles(
            'plot', self.TARGET, aliases=self.ALIASES)
        assert styles['color'] == 'gray'

    def test_an_explicit_none_suppresses_later_aliases(self):
        plot = AbstractPlot(
            color_map={'run2': None, 'dataset_2': 'gray'},
            label_map={'run2': None, 'dataset_2': 'Second'},
        )
        styles = plot.get_target_styles(
            'plot', self.TARGET, aliases=self.ALIASES)
        assert 'color' not in styles
        assert 'label' not in styles

    def test_dotted_aliases_share_their_final_component(self):
        plot = AbstractPlot()
        with pytest.raises(ValueError, match='must have final component'):
            plot.get_target_styles('plot', 'a.b', aliases=('c.d',))

    def test_a_mixed_pair_is_refused(self):
        plot = AbstractPlot()
        with pytest.raises(ValueError, match='must have depth'):
            plot.get_target_styles('plot', 'a.b', aliases=('c',))

    def test_aliases_with_different_depths_are_refused(self):
        plot = AbstractPlot()
        with pytest.raises(ValueError, match='must have depth'):
            plot.get_target_styles(
                'plot',
                'run2.observed',
                aliases=('archive.run2.observed',),
            )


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

    def test_the_mapped_color_and_label_follow_the_same_order(self):
        # the maps must not disagree with the styles they are overlaid onto
        plot = AbstractPlot(
            color_map={'observed': 'k', 'dataset_2.observed': 'blue',
                       'run2.observed': 'red'},
            label_map={'observed': 'Obs', 'dataset_2.observed': 'Second',
                       'run2.observed': 'Run 2'})
        styles = plot.get_target_styles(
            'plot', self.TARGET, aliases=self.ALIASES)
        assert styles['color'] == 'red'
        assert styles['label'] == 'Run 2'

    def test_an_alias_colors_what_the_primary_target_does_not(self):
        plot = AbstractPlot(color_map={'observed': 'k',
                                       'dataset_2.observed': 'blue'})
        styles = plot.get_target_styles(
            'plot', self.TARGET, aliases=self.ALIASES)
        assert styles['color'] == 'blue'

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

    def test_aliases_naming_different_objects_are_refused(self):
        plot = AbstractPlot(styles={'named.foo.plot': {'marker': 'x'}},
                            color_map={'role.bar': 'blue'})
        with pytest.raises(ValueError, match='must have final component'):
            plot.get_target_styles(
                'plot', 'named.foo', aliases=('role.bar',))

    def test_whole_styles_accept_domain_aliases(self):
        plot = AbstractPlot(styles={
            'run2.plot': {'marker': 'x'},
            'dataset_2.plot': {'marker': 'o', 'linewidth': 9},
        })
        styles = plot.get_target_styles(
            None, 'run2', aliases=('dataset_2',))
        assert styles['plot']['marker'] == 'x'
        assert styles['plot']['linewidth'] == 9

    def test_target_must_be_a_string(self):
        plot = AbstractPlot(color_map={'thing': 'k'},
                            label_map={'thing': 'Thing'},
                            config_map={'other': {'opt': 1}},
                            config={'opt': 0},
                            styles={'plot': {'linewidth': 1}})
        plot.cmap_map['thing'] = 'viridis'
        for resolve in (lambda t: plot.get_target_color('thing', t),
                        lambda t: plot.get_target_label('thing', t),
                        lambda t: plot.get_target_cmap('thing', t, default=None),
                        lambda t: plot.get_target_config('opt', t),
                        lambda t: plot.get_target_styles('plot', t)):
            with pytest.raises(TypeError, match='must be a string'):
                resolve(('run2',))

    def test_aliases_require_a_target(self):
        plot = AbstractPlot(config={'opt': 0})
        resolvers = (
            lambda: plot.get_target_color('thing', aliases=('run2',)),
            lambda: plot.get_target_label('thing', aliases=('run2',)),
            lambda: plot.get_target_cmap(
                'thing', default=None, aliases=('run2',)),
            lambda: plot.get_target_config('opt', aliases=('run2',)),
            lambda: plot.get_target_styles('plot', aliases=('run2',)),
        )
        for resolve in resolvers:
            with pytest.raises(ValueError, match='aliases require a target'):
                resolve()

    def test_aliases_must_be_an_ordered_sequence(self):
        plot = AbstractPlot()
        with pytest.raises(TypeError, match='ordered sequence'):
            plot.get_target_color('thing', 'run2', aliases='dataset_2')

    def test_one_target_needs_no_aliases(self):
        plot = AbstractPlot(styles={'plot': {'linewidth': 1},
                                    'a.b.plot': {'linewidth': 5}})
        assert plot.get_target_styles('plot', 'a.b')['linewidth'] == 5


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

    def test_invalid_override_registers_nothing(self, plot):
        # overrides are validated before anything is stored: a bad label for
        # one name must not leave the other names half-registered
        handles = {
            'a': Line2D([0], [0], label='A'),
            'b': Line2D([0], [0], label='B'),
        }
        with pytest.raises(PlottingError):
            plot.update_legend_handles(handles, labels={'b': ''})
        assert plot.legend_data.get('a') is None
        assert plot.legend_data.get('b') is None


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


class ReservingPlot(AbstractPlot):
    """AbstractPlot with reserved role words, for atom-registry tests."""
    RESERVED_NAMES = frozenset({'value', r'slot_\d+'})

    def get_default_legend_order(self) -> list[str]:
        return []


class TestAtomRegistry:
    """The naming-atom ledger: one role per name, dot-free, non-reserved."""

    @pytest.fixture
    def plot(self):
        return ReservingPlot()

    def test_register_and_reregister(self, plot):
        plot._register_name('obs', 'dataset')
        plot._register_name('obs', 'dataset')   # same role: no-op
        assert plot._name_roles == {'obs': ('dataset', False)}

    def test_two_roles_raise(self, plot):
        plot._register_name('obs', 'dataset')
        with pytest.raises(ValueError, match='both as a dataset and as a'):
            plot._register_name('obs', 'element')

    def test_dotted_name_raises_with_guidance(self, plot):
        with pytest.raises(ValueError, match='label_map value'):
            plot._register_name('m=125.09', 'dataset')

    def test_reserved_name_raises(self, plot):
        with pytest.raises(ValueError, match='reserved'):
            plot._register_name('value', 'dataset')

    def test_non_string_raises(self, plot):
        with pytest.raises(ValueError, match='non-empty string'):
            plot._register_name('', 'dataset')


class TestTemplateTypeHierarchy:
    """The template's type scale, inherited by every plot class."""

    @staticmethod
    def _template():
        import quickstats.plots.template_styles as template_styles
        return template_styles.get('default')

    @pytest.mark.parametrize('axis_label', ['xlabel', 'ylabel'])
    def test_title_outranks_the_axis_labels(self, axis_label):
        template = self._template()
        assert (template['title']['fontsize']
                > template[axis_label]['fontsize'])

    def test_no_class_pins_a_title_below_its_axis_label(self):
        # a class-level 'title' shadows the template, so a pin that repeats
        # an older default would reintroduce the inversion for that class
        import quickstats.plots as plots
        template = self._template()
        offenders = []
        for name in dir(plots):
            cls = getattr(plots, name)
            styles = getattr(cls, 'STYLES', None)
            if not isinstance(styles, dict):
                continue
            title = {**template['title'], **styles.get('title', {})}
            xlabel = {**template['xlabel'], **styles.get('xlabel', {})}
            if title['fontsize'] <= xlabel['fontsize']:
                offenders.append(name)
        assert not offenders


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

    def test_border_changes_the_render_when_enabled(self):
        import hashlib

        def render(**config):
            plot, ax = self._filled_plot(**config)
            plot.draw_legend(ax)
            path = f"/tmp/_border_{config.get('polygon_legend_border')}.png"
            ax.figure.savefig(path, dpi=72)
            return hashlib.sha256(open(path, 'rb').read()).hexdigest()

        assert (render(polygon_legend_border=True)
                != render(polygon_legend_border=False))

    def test_draw_legend_adds_the_border_centrally(self):
        # the point of the key: no plot class remakes its own handles
        import quickstats.plots.abstract_plot as abstract_plot
        forwarded = {}
        original = abstract_plot.remake_handles

        def spy(handles, **kwargs):
            forwarded.update(kwargs)
            return original(handles, **kwargs)

        abstract_plot.remake_handles = spy
        try:
            plot, ax = self._filled_plot(polygon_legend_border=True)
            plot.draw_legend(ax)
        finally:
            abstract_plot.remake_handles = original
        assert forwarded['fill_border'] is True
        assert forwarded['polygon_to_line'] is False        # 'box'
        assert forwarded['border_styles']['edgecolor'] == 'black'

    @pytest.mark.parametrize('setting, to_line', [('box', False), ('line', True)])
    def test_polygon_legend_handle_picks_box_or_line(self, setting, to_line):
        # the adjacent knob is a separate key and a choice, not a flag
        import quickstats.plots.abstract_plot as abstract_plot
        forwarded = {}
        original = abstract_plot.remake_handles

        def spy(handles, **kwargs):
            forwarded.update(kwargs)
            return original(handles, **kwargs)

        abstract_plot.remake_handles = spy
        try:
            plot, ax = self._filled_plot(polygon_legend_handle=setting)
            plot.draw_legend(ax)
        finally:
            abstract_plot.remake_handles = original
        assert forwarded['polygon_to_line'] is to_line

    def test_polygon_legend_handle_rejects_other_values(self):
        plot, ax = self._filled_plot(polygon_legend_handle=True)
        with pytest.raises(ValueError, match="must be 'box' or 'line'"):
            plot.draw_legend(ax)

    def test_border_styles_resolve_through_the_getter(self):
        # the border takes the legend_border styles entry, user-overridable
        plot, ax = self._filled_plot(polygon_legend_border=True)
        plot.styles['legend_border'] = {'edgecolor': 'red', 'linewidth': 3}
        import quickstats.plots.abstract_plot as abstract_plot
        forwarded = {}
        original = abstract_plot.remake_handles

        def spy(handles, **kwargs):
            forwarded.update(kwargs)
            return original(handles, **kwargs)

        abstract_plot.remake_handles = spy
        try:
            plot.draw_legend(ax)
        finally:
            abstract_plot.remake_handles = original
        assert forwarded['border_styles']['linewidth'] == 3


class TestLegendBorderKeyIsUnified:
    """No class may reintroduce a private spelling of the shared key."""

    @staticmethod
    def _plot_classes():
        import quickstats.plots as plots
        return [getattr(plots, n) for n in dir(plots)
                if isinstance(getattr(getattr(plots, n), 'CONFIG', None), dict)]

    @pytest.mark.parametrize('retired', ['fill_polygon_border', 'box_legend_border',
                                        'box_legend_handle'])
    def test_no_class_declares_a_retired_name(self, retired):
        offenders = [c.__name__ for c in self._plot_classes() if retired in c.CONFIG]
        assert not offenders

    def test_border_setters_use_the_shared_key(self):
        # the classes that want a bordered legend say so through the one key
        from quickstats.plots import HypoTestInverterPlot, UpperLimit1DPlot
        from quickstats.plots.upper_limit_benchmark_plot import UpperLimitBenchmarkPlot
        for cls in (UpperLimit1DPlot, HypoTestInverterPlot, UpperLimitBenchmarkPlot):
            assert cls.CONFIG['polygon_legend_border'] is True

    def test_handle_setters_use_the_shared_key(self):
        # the classes that want a line swatch say so through the one key
        from quickstats.plots import BumpHunt1DPlot, HistogramPlot
        from quickstats.plots.variable_distribution_plot import VariableDistributionPlot
        assert HistogramPlot.CONFIG['polygon_legend_handle'] == 'box'
        for cls in (VariableDistributionPlot, BumpHunt1DPlot):
            assert cls.CONFIG['polygon_legend_handle'] == 'line'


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

    # --- the store is one thing ---

    def test_styles_exposes_complete_flat_scopes(self):
        plot = StylesPriorityPlot()
        assert isinstance(plot.styles, ScopeMap)
        assert plot.styles.separator == plot.SCOPE_SEPARATOR
        assert plot.styles['expected.errorbar']['marker'] == 'class-dotted'
        assert 'expected' not in plot.styles

    def test_base_styles_is_a_live_first_level_view(self):
        plot = StylesPriorityPlot()
        assert isinstance(plot.base_styles, ScopeMapView)
        assert 'errorbar' in plot.base_styles
        assert 'expected.errorbar' not in plot.base_styles

        plot.base_styles['errorbar'] = {'marker': 'updated'}
        assert plot.styles['errorbar'] == {'marker': 'updated'}
        with pytest.raises(KeyError, match='outside this view'):
            plot.base_styles['expected.errorbar'] = {'marker': 'invalid'}

    def test_runtime_scoped_assignment_resolves_immediately(self):
        plot = StylesPriorityPlot()
        plot.styles['expected.errorbar'] = {'marker': 'runtime'}
        assert self._marker(plot) == 'runtime'

    def test_nested_constructor_form_flattens_to_the_same_store(self):
        flat = StylesPriorityPlot(
            styles={'expected.errorbar': {'marker': 'user'}},
        )
        nested = StylesPriorityPlot(
            styles_map={'expected': {'errorbar': {'marker': 'user'}}},
        )
        assert dict(flat.styles) == dict(nested.styles)

    def test_initialization_owns_mappings_but_shares_non_mapping_values(self):
        import numpy as np

        payload = np.arange(1000)
        incoming = {
            'metadata': {'alpha': 0.4},
            'payload': payload,
        }
        plot = StylesPriorityPlot(styles={'errorbar': incoming})

        merged = plot.styles['errorbar']
        assert merged['metadata'] == {'alpha': 0.4}
        assert merged['metadata'] is not incoming['metadata']
        assert merged['payload'] is payload
        incoming['metadata']['alpha'] = 0.9
        assert merged['metadata']['alpha'] == 0.4

    def test_styles_store_preserves_its_merge_behavior_when_pickled(self):
        restored = pickle.loads(pickle.dumps(StylesPriorityPlot().styles))

        restored.merge({'errorbar': {'linewidth': 4}})
        assert restored['errorbar']['marker'] == 'base'
        assert restored['errorbar']['capsize'] == 3
        assert restored['errorbar']['linewidth'] == 4

    def test_nested_update_replaces_only_addressed_entries(self):
        plot = StylesPriorityPlot()
        plot.update_styles_map({
            'expected': {'errorbar': {'marker': 'replacement'}},
        })

        assert plot.styles['expected.errorbar'] == {
            'marker': 'replacement',
        }
        assert plot.styles['observed.errorbar'] == {'color': 'k'}

    def test_nested_update_is_atomic(self):
        plot = StylesPriorityPlot()
        before = dict(plot.styles)

        with pytest.raises(PlottingError, match='Failed to update styles map'):
            plot.update_styles_map({
                'expected': {'errorbar': {'marker': 'replacement'}},
                'invalid..scope': {'errorbar': {'marker': 'invalid'}},
            })

        assert dict(plot.styles) == before

    def test_styles_beats_styles_map_within_the_class(self):
        """At the same key, the STYLES (dotted) form wins over the STYLES_MAP form."""
        assert self._marker(StylesPriorityPlot()) == 'class-dotted'

    # --- user > class ---

    def test_user_styles_override_a_class_default(self):
        plot = StylesPriorityPlot(styles={'expected.errorbar': {'marker': 'user'}})
        assert self._marker(plot) == 'user'

    def test_user_styles_map_overrides_a_class_default(self):
        plot = StylesPriorityPlot(styles_map={'expected': {'errorbar': {'marker': 'user'}}})
        assert self._marker(plot) == 'user'

    def test_user_styles_beat_user_styles_map_at_the_same_key(self):
        plot = StylesPriorityPlot(
            styles={'expected.errorbar': {'marker': 'from-styles'}},
            styles_map={'expected': {'errorbar': {'marker': 'from-map'}}},
        )
        assert self._marker(plot) == 'from-styles'

    def test_the_full_precedence_ladder(self):
        """class STYLES_MAP < class STYLES < user styles_map < user styles."""
        plot = StylesPriorityPlot(
            styles={'expected.errorbar': {'marker': 'user-styles'}},
            styles_map={'expected': {'errorbar': {'marker': 'user-map'}}},
        )
        assert self._marker(plot) == 'user-styles'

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
        import copy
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


class ConfigPlot(AbstractPlot):
    """A plot with a global config default and a class CONFIG_MAP default."""
    CONFIG = {'opt': 'default'}
    CONFIG_MAP = {'d': {'a': 1}}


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

    def test_config_exposes_complete_flat_scopes(self):
        plot = ConfigPlot()

        assert isinstance(plot.config, PlotConfigMap)
        assert plot.config.separator == plot.SCOPE_SEPARATOR
        assert plot.config['opt'] == 'default'
        assert plot.config['d.a'] == 1
        assert 'd' not in plot.config

    def test_base_config_is_a_live_first_level_view(self):
        plot = ConfigPlot()

        assert dict(plot.base_config)['opt'] == 'default'
        assert 'd.a' not in plot.base_config
        plot.base_config['opt'] = 'updated'
        assert plot.config['opt'] == 'updated'
        with pytest.raises(KeyError, match='outside this view'):
            plot.base_config['d.opt'] = 'invalid'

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

    def test_nested_update_replaces_only_addressed_options(self):
        plot = ConfigPlot()

        plot.update_config_map({'d': {'b': 2}})

        assert plot.config['d.a'] == 1
        assert plot.config['d.b'] == 2

    def test_nested_constructor_form_flattens_to_the_same_store(self):
        flat = ConfigPlot(config={'d.b': 2})
        nested = ConfigPlot(config_map={'d': {'b': 2}})

        assert dict(flat.config) == dict(nested.config)

    def test_runtime_scoped_assignment_resolves_immediately(self):
        plot = ConfigPlot()
        plot.config['d.opt'] = 'runtime'

        assert plot.get_target_config('opt', 'd') == 'runtime'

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

    def test_initialization_owns_mappings_but_shares_other_values(self):
        import numpy as np

        payload = np.arange(1000)
        incoming = {
            'summary': {'precision': 2},
            'payload': payload,
        }
        plot = AbstractPlot(config={'analysis': incoming})

        stored = plot.config['analysis']
        assert stored['summary'] == {'precision': 2}
        assert stored['summary'] is not incoming['summary']
        assert stored['payload'] is payload
        incoming['summary']['precision'] = 4
        assert stored['summary']['precision'] == 2

    def test_store_preserves_its_merge_behavior_when_pickled(self):
        restored = pickle.loads(pickle.dumps(ConfigPlot().config))

        restored.merge({'settings': {'precision': 3}})
        restored.merge({'settings': {'method': 'median'}})
        assert restored['settings'] == {
            'precision': 3,
            'method': 'median',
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

    def test_update_config_map_is_atomic(self):
        class ScopedConfigPlot(AbstractPlot):
            DOMAIN_SCOPED_CONFIG = {'show_summary': 'dataset'}

        plot = ScopedConfigPlot()
        before = dict(plot.config)

        with pytest.raises(PlottingError, match='Failed to update config map'):
            plot.update_config_map({
                'bootstrap': {'show_summary': False},
                'resampling': {'draw_grid': False},
            })

        assert dict(plot.config) == before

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

    def test_yaml_template(self, tmp_path):
        template_file = tmp_path / 'template.yaml'
        template_file.write_text(
            "color_map:\n  signal: 'magenta'\nconfig:\n  draw_markers: false\n"
        )
        plot = TemplatePlot(template=str(template_file))
        assert plot.color_map.get('signal') == 'magenta'
        assert plot.config['draw_markers'] is False

    def test_json_template(self, tmp_path):
        template_file = tmp_path / 'template.json'
        template_file.write_text('{"color_map": {"signal": "magenta"}}')
        plot = TemplatePlot(template=str(template_file))
        assert plot.color_map.get('signal') == 'magenta'

    def test_toml_template(self, tmp_path):
        template_file = tmp_path / 'template.toml'
        template_file.write_text('[color_map]\nsignal = "magenta"\n')
        plot = TemplatePlot(template=str(template_file))
        assert plot.color_map.get('signal') == 'magenta'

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

    @pytest.mark.parametrize('map_name', ('color_map', 'label_map'))
    def test_template_lookup_map_updates_are_atomic(self, map_name):
        plot = TemplatePlot()
        scope_map = getattr(plot, map_name)
        before = dict(scope_map)

        with pytest.raises(TypeError, match='scope must be a string'):
            plot.use_template({map_name: {'valid': 'value', 1: 'invalid'}})

        assert dict(scope_map) == before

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

class TestFrameworkAuditFixes:
    """Framework defects from the 2026-08-06 modernization audit."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_add_conveniences_accept_python_ints(self):
        # the numeric tower: int is acceptable where a float field is expected
        plot = TestPlot()
        plot.add_point(1, 1, label='p1')
        plot.add_vline(2)
        plot.add_hline(3)
        assert len(plot._artists) == 3

    def test_ratio_frame_accepts_default_styles(self):
        from quickstats.plots.template import ratio_frame
        figure, (ax, ax_ratio) = ratio_frame()
        assert ax.figure is figure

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

    def test_invalid_axis_style_raises(self):
        from quickstats.plots.template import format_axis_ticks
        fig, ax = plt.subplots()
        with pytest.raises(ValueError):
            format_axis_ticks(ax, x_axis_styles={'bogus_attr': 1})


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

    def test_a_refused_name_leaves_the_plot_pristine(self):
        # the ledger is restored, so a rejected reload neither drops the old
        # names nor leaves the new ones half-registered
        plot = TypedPlot(self._frame('a'))
        loaded = plot.data
        with pytest.raises(ValueError):
            plot.load_data(self._frame('b', 'x.y'))
        assert list(plot._name_roles) == ['a']
        assert plot.data is loaded

    def test_an_empty_mapping_is_refused(self):
        # a mapping must hold at least one dataset: an empty dict would
        # construct a plot that can never draw
        with pytest.raises(ValueError, match='at least one dataset'):
            TestPlot(data={})

    def test_a_mapping_format_refuses_an_empty_dict_too(self):
        class MappingPlot(AbstractPlot):
            DATA_FORMAT = DataFormat.MAPPING
        with pytest.raises(ValueError, match='at least one dataset'):
            MappingPlot(data={})

    def test_a_refused_empty_reload_leaves_the_data(self):
        plot = TestPlot(data={'a': [1.0]})
        with pytest.raises(ValueError, match='at least one dataset'):
            plot.load_data({})
        assert list(plot.data) == ['a']

    def test_a_refused_type_leaves_the_plot_pristine(self):
        plot = TypedPlot(self._frame('a'))
        loaded = plot.data
        with pytest.raises(TypeError):
            plot.load_data('not a frame')
        assert plot.data is loaded
        assert list(plot._name_roles) == ['a']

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
        plot.get_dataset('a').iloc[0, 0] = -1.0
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

    def test_single_takes_one_dataset(self):
        assert SinglePlot(self._frame()).data is not None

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

    def test_the_cascade_still_applies(self):
        styles = FieldPlot().get_target_styles('pcolormesh', target='A')
        assert styles['cmap'] == 'plasma'          # base entry
        assert styles['shading'] == 'gouraud'      # domain entry over it

    def test_the_mapped_color_is_left_off(self):
        # passed on, it would reach ax.pcolormesh as a scalar 'color'
        assert 'color' not in FieldPlot().get_target_styles('pcolormesh', target='A')

    def test_the_mapped_label_is_left_off(self):
        assert 'label' not in FieldPlot().get_target_styles('pcolormesh', target='A')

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


class TestFieldArtistVocabulary:

    def test_the_colormapped_artists_are_field_artists(self):
        from quickstats.plots.artists import is_field_artist
        assert all(is_field_artist(name) for name in
                   ('pcolormesh', 'contour', 'contourf', 'imshow'))

    def test_a_line_artist_is_not(self):
        from quickstats.plots.artists import is_field_artist
        assert not any(is_field_artist(name) for name in
                       ('plot', 'errorbar', 'scatter', 'fill_between', None))


class TestComparisonAxisLabels:
    """The comparison panel's default y-labels follow the comparison mode."""

    def decorate(self, plot, mode, **kwargs):
        fig, (ax, ax_ratio) = plt.subplots(2)
        plot.decorate_comparison_axis(ax, ax_ratio, mode=mode, **kwargs)
        label = ax_ratio.get_ylabel()
        plt.close(fig)
        return label

    @pytest.mark.parametrize('mode,label', [
        ('ratio', 'Ratio'), ('difference', 'Difference')])
    def test_default_labels(self, mode, label):
        assert self.decorate(AbstractPlot(), mode) == label

    def test_explicit_ylabel_wins(self):
        assert self.decorate(AbstractPlot(), 'ratio', ylabel='R') == 'R'


class TestSplatCollisions:
    """Derived values assign on resolved copies, so a user entry carrying
    the same key never raises a duplicate-kwarg TypeError."""

    @pytest.fixture(autouse=True)
    def _close(self):
        yield
        plt.close('all')

    def test_a_user_text_weight_survives_special_markup(self):
        # the analysis label renders bold markup; a weight in its text
        # options must not collide with the markup's font styles
        plot = TestPlot()
        plot.add_analysis_label(collab='ATLAS', extra_text=r'\bold{X}',
                                text_options={'weight': 'light'})
        ax = plot.draw_frame()
        plot.finalize()
        markup = next(t for t in ax.texts if t.get_text() == 'X')
        assert markup.get_fontweight() == 'bold'

    def test_multirow_analysis_label_takes_user_text_options(self):
        plot = TestPlot()
        plot.add_analysis_label('atlas_run2', text_options={'fontsize': 11.0})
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
    """add_analysis_label registers the label block as a named artist:
    finalize() draws it and its text lines style through the styles map."""

    @pytest.fixture(autouse=True)
    def _close(self):
        yield
        plt.close('all')

    @pytest.fixture
    def plot(self):
        return TestPlot()

    def finalized(self, plot, **kwargs):
        ax = plot.draw_frame(**kwargs)
        plot.finalize()
        return ax

    def elumi_line(self, ax):
        return next(t for t in ax.texts if '13 TeV' in t.get_text())

    def test_it_registers_and_draws_the_label(self, plot):
        from quickstats.plots.artists import AnalysisLabel
        plot.add_analysis_label(collab='ATLAS', loc=(0.1, 0.9))
        assert isinstance(plot._artists['analysis_label'], AnalysisLabel)
        ax = self.finalized(plot)
        colab = next(t for t in ax.texts if t.get_text() == 'ATLAS')
        assert colab.get_position() == (0.1, 0.9)

    def test_a_label_without_content_is_refused(self, plot):
        with pytest.raises(PlottingError, match='at least one of'):
            plot.add_analysis_label()

    def test_a_status_alone_is_refused(self, plot):
        with pytest.raises(PlottingError, match='alongside'):
            plot.add_analysis_label(status='int')

    def test_free_text_alone_is_refused(self, plot):
        with pytest.raises(PlottingError, match='text artist'):
            plot.add_analysis_label(main_text='Search', extra_text='ggF')

    def test_the_wordmark_carries_its_status(self, plot):
        plot.add_analysis_label(collab='ATLAS', status='int')
        ax = self.finalized(plot)
        texts = {t.get_text() for t in ax.texts}
        assert 'ATLAS' in texts
        assert '  Internal' in texts

    def test_a_preset_name_resolves(self, plot):
        plot.add_analysis_label('atlas_run2')
        ax = self.finalized(plot)
        elumi = self.elumi_line(ax).get_text()
        assert '140 fb' in elumi

    def test_an_explicit_kwarg_overrides_the_preset(self, plot):
        plot.add_analysis_label('atlas_run2', energy='13.6 TeV')
        ax = self.finalized(plot)
        elumi = next(t for t in ax.texts if '13.6 TeV' in t.get_text())
        # the preset's other options survive the override
        assert '140 fb' in elumi.get_text()

    def test_an_unknown_parameter_raises(self, plot):
        with pytest.raises(TypeError):
            plot.add_analysis_label(bogus=1)

    def test_the_template_helper_draws_through_the_same_artist(self):
        from quickstats.plots.template import draw_analysis_label
        plot = TestPlot()
        ax = plot.draw_frame()
        draw_analysis_label(ax, energy='13 TeV', text_options={'fontsize': 11.0})
        elumi = self.elumi_line(ax)
        assert elumi.get_fontsize() == 11.0

    def test_the_text_styles_entry_reaches_the_additional_lines(self):
        plot = TestPlot(styles={'text': {'color': 'red'}})
        plot.add_analysis_label('atlas_run2')
        ax = self.finalized(plot)
        assert self.elumi_line(ax).get_color() == 'red'

    def test_the_domain_entry_overrides_the_base_entry(self):
        plot = TestPlot(styles={'text': {'color': 'red'},
                                'analysis_label.text': {'color': 'blue'}})
        plot.add_analysis_label('atlas_run2')
        ax = self.finalized(plot)
        assert self.elumi_line(ax).get_color() == 'blue'

    def test_a_text_options_kwarg_wins_over_the_styles(self):
        plot = TestPlot(styles={'text': {'color': 'red'},
                                'analysis_label.text': {'color': 'blue'}})
        plot.add_analysis_label('atlas_run2', text_options={'color': 'green'})
        ax = self.finalized(plot)
        assert self.elumi_line(ax).get_color() == 'green'

    def test_the_artist_persists_across_draws(self, plot):
        plot.add_analysis_label(collab='ATLAS')
        self.finalized(plot)
        ax = self.finalized(plot)
        assert any(t.get_text() == 'ATLAS' for t in ax.texts)

    def test_axis_index_routes_the_label_on_a_ratio_frame(self, plot):
        plot.add_analysis_label(collab='ATLAS', axis_index=1)
        ax, ax_ratio = plot.draw_frame(frametype='double')
        plot.finalize()
        assert not ax.texts
        assert any(t.get_text() == 'ATLAS' for t in ax_ratio.texts)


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

    def test_draw_axis_components_fit_labels_false_skips(self):
        plot = AbstractPlot()
        ax = plot.draw_frame()
        plot.draw_axis_components(ax, ylabel=self.LONG_MATH,
                                  fit_labels=False)
        assert not self._inside(ax.figure, ax.yaxis.label)

    def test_the_config_gate_covers_the_automatic_fit(self):
        plot = AbstractPlot(config={'autofit_labels': False})
        ax = plot.draw_frame()
        plot.draw_axis_components(ax, ylabel=self.LONG_MATH)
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


class TestTickLabelComponentStyles:
    """The 'xticklabel' / 'yticklabel' styles entries of
    draw_axis_components may carry 'pad' and 'position' besides text
    options; both are applied to the axis, not splatted into the text."""

    def _drawn(self, styles):
        plot = AbstractPlot()
        ax = plot.draw_frame()
        plot.draw_axis_components(
            ax, xticks=[0.2, 0.8], xticklabels=['lo', 'hi'],
            combined_styles={**plot.base_styles, 'xticklabel': styles},
        )
        return ax

    def test_pad_and_position_reach_the_axis(self):
        styles = {'rotation': 45, 'pad': 12, 'position': 'top'}
        ax = self._drawn(styles)
        assert ax.xaxis.get_ticks_position() == 'top'
        assert ax.xaxis.get_major_ticks()[0].get_pad() == 12
        assert ax.get_xticklabels()[0].get_rotation() == 45
        # the caller's styles entry is copied, never mutated
        assert styles == {'rotation': 45, 'pad': 12, 'position': 'top'}

    def test_absent_keys_leave_the_axis_alone(self):
        ax = self._drawn({'rotation': 30})
        assert ax.xaxis.get_ticks_position() == 'default'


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
