import pytest
import matplotlib.pyplot as plt
from matplotlib.colors import is_color_like
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from quickstats import AbstractObject
from quickstats.plots import AbstractPlot, LegendEntry, PlottingError

class TestPlot(AbstractPlot):
    """Test implementation of AbstractPlot."""
    COLOR_MAP = {'test': 'red'}
    COLOR_CYCLE = 'viridis'
    LABEL_MAP = {'test': 'Test Label'}

    def get_default_legend_order(self) -> list[str]:
        return ['test']

class TestAbstractPlot:
    """Test suite for AbstractPlot class."""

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
        """Test color cycle functionality."""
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
        # 'coolwarm' is a LinearSegmentedColormap -> the sampled-cycle branch;
        # regression: this used to raise on init and on reset_color_cycle
        p = TestPlot(color_cycle='coolwarm')
        assert is_color_like(next(p.color_cycle))
        p.reset_color_cycle()
        assert is_color_like(next(p.color_cycle))

    def test_legend_handling(self, plot, ax):
        """Test legend related functionality."""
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
        """Test point addition functionality."""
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
        """Test annotation functionality."""
        plot.add_annotation('test', (0.5, 0.5), name='test_annotation')
        assert len(plot._artists) == 1
        ann = plot._artists['test_annotation']
        assert ann.text == 'test'
        assert ann.xy == (0.5, 0.5)

        # Test duplicate name handling
        with pytest.raises(PlottingError):
            plot.add_annotation('test2', (0.1, 0.1), name='test_annotation')

    def test_drawing(self, plot):
        """Test drawing functionality."""
        # Test single frame
        ax = plot.draw_frame()
        assert isinstance(ax, plt.Axes)

        # Test ratio frame
        ax_main, ax_ratio = plot.draw_frame('double')
        assert isinstance(ax_main, plt.Axes)
        assert isinstance(ax_ratio, plt.Axes)

    def test_cleanup(self, plot):
        """Test cleanup functionality."""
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
        # an empty label_map value is a user error -- reject it rather than
        # silently hide (the standard way to hide is a '_'-prefixed label)
        plot = ResolverPlot(label_map={'blank': ''})
        with pytest.raises(PlottingError):
            plot.get_target_label('blank')

    def test_all_unresolved_template_raises(self):
        # a label that is entirely an unresolved placeholder collapses to '' -> reject
        plot = ResolverPlot(label_map={'lonely': '%(nonexistent)s'})
        with pytest.raises(PlottingError):
            plot.get_target_label('lonely')

    def test_underscore_label_not_rejected(self):
        # a '_'-prefixed label hides the entry (matplotlib convention); not empty
        plot = ResolverPlot(label_map={'hide': '_secret'})
        assert plot.get_target_label('hide') == '_secret'
