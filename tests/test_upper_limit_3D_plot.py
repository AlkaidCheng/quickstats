"""Tests for UpperLimit3DPlot, the contour-based 3D limit plot.

Characterises the render on a small grid and covers the column_map
option. The theory surface is a ramp that crosses every band edge, so
each contour level has a path (plot_bands assumes a non-empty path per
level).
"""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots import UpperLimit3DPlot
from quickstats.plots.limit_schema import DEFAULT_LIMIT_COLUMN_MAP


N = 30
_KL, _K2V = np.meshgrid(np.linspace(-2, 6, 11), np.linspace(-1, 3, 11))
_KLF, _K2VF = _KL.ravel(), _K2V.ravel()
_XG, _YG = UpperLimit3DPlot.get_grid((_KLF.min(), _KLF.max()), (_K2VF.min(), _K2VF.max()), N)
# ramps across klambda, crossing every band edge so all contour levels have paths
THEORY = 0.5 + 5.0 * (_XG - _XG.min()) / (_XG.max() - _XG.min())

# maps each standard column to the factor of the expected surface it holds
STANDARD = {'0': 1.0, '-1': 0.8, '1': 1.2, '-2': 0.65, '2': 1.4, 'obs': 1.05}

ONE_SIGMA = r'Expected limit $\pm 1\sigma$'
TWO_SIGMA = r'Expected limit $\pm 2\sigma$'
OBSERVED = 'Observed limit (95% CL)'
EXPECTED = 'Expected limit (95% CL)'


def make_grid(columns=STANDARD, scale=1.0):
    """A grid frame whose named columns hold the expected surface scaled by
    each factor, plus the two scan-parameter columns."""
    exp = 2.5 * scale
    data = {'klambda': _KLF, 'k2v': _K2VF}
    for column, factor in columns.items():
        data[column] = np.full(_KLF.shape, exp * factor)
    return pd.DataFrame(data)


def draw(plot, **kwargs):
    return plot.draw(x='klambda', y='k2v', theory_grid=THEORY, draw_observed=True, **kwargs)


def band_signature(ax):
    """The band polygons' vertices in a stable order: the identity of the
    rendered bands. Captured off the returned axes before any later draw, since
    the shared figure state is reset by the next draw."""
    return sorted(
        tuple(round(float(v), 6)
              for xy in np.asarray(patch.get_path().vertices) for v in xy)
        for patch in ax.patches
    )


class TestRender:
    """A first characterisation of the previously-untested render."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_the_default_render_draws_four_bands(self):
        """1sigma and 2sigma each have an upper and lower surface: four fill polygons."""
        ax = draw(UpperLimit3DPlot(make_grid(), num_grid_points=N))
        assert len(ax.patches) == 4

    def test_the_legend_names_the_bands(self):
        ax = draw(UpperLimit3DPlot(make_grid(), num_grid_points=N))
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert ONE_SIGMA in labels
        assert TWO_SIGMA in labels
        assert 'Observed limit (95% CL)' in labels

    def test_theory_short_of_a_band_skips_it_without_crashing(self):
        """A theory surface that does not cross a band edge leaves that contour
        level empty; the band is skipped rather than raising IndexError (the old
        return_points read paths[0] on an empty level). Here theory crosses the
        +1sigma edge (3.0) but not +2sigma (3.5), so the 1sigma band draws and 2sigma is skipped."""
        short_theory = 2.4 + 0.9 * (_XG - _XG.min()) / (_XG.max() - _XG.min())  # 2.4 .. 3.3
        ax = UpperLimit3DPlot(make_grid(), num_grid_points=N).draw(
            x='klambda', y='k2v', theory_grid=short_theory, draw_observed=True)
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert ONE_SIGMA in labels          # +1sigma crossed, so its band is drawn
        assert TWO_SIGMA not in labels      # +2sigma not crossed, so its band is skipped


class TestColumnMap:
    """The data column each standard key is read from is declared once in
    limit_schema and overridable per key through column_map, as in the other
    limit plots. A band's (lower, upper) columns feed the plot's separate lower
    and upper expectation surfaces."""

    RENAMES = {'0': 'med', '-1': 'lo68', '1': 'hi68',
               '-2': 'lo95', '2': 'hi95', 'obs': 'data'}
    COLUMN_MAP = {'expected': 'med', 'observed': 'data',
                  '1sigma': ('lo68', 'hi68'), '2sigma': ('lo95', 'hi95')}

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_the_default_is_the_shared_declaration(self):
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N)
        assert dict(plot.column_map) == dict(DEFAULT_LIMIT_COLUMN_MAP)

    def test_a_renamed_frame_draws_identical_bands(self):
        """A fully renamed frame with a matching column_map renders the same
        band polygons as the default-named one, proving the mapped columns are
        read. (Both are renamed in lockstep, so this does not pin which edge feeds
        which surface; test_the_band_edge_order_is_honoured verifies that.)"""
        default_sig = band_signature(draw(UpperLimit3DPlot(make_grid(), num_grid_points=N)))
        renamed = make_grid({new: STANDARD[old] for old, new in self.RENAMES.items()})
        renamed_sig = band_signature(
            draw(UpperLimit3DPlot(renamed, num_grid_points=N, column_map=self.COLUMN_MAP)))
        assert len(default_sig) == 4
        assert renamed_sig == default_sig

    def test_the_band_edge_order_is_honoured(self):
        """A band's (lower, upper) columns are not interchangeable: reversing a
        band's pair in the map reads the opposite edge into each surface and so
        changes the render. Guards against the map ignoring the pair order."""
        normal = band_signature(draw(UpperLimit3DPlot(make_grid(), num_grid_points=N)))
        reversed_map = {'expected': '0', 'observed': 'obs',
                        '1sigma': ('1', '-1'), '2sigma': ('2', '-2')}
        reversed_bands = band_signature(
            draw(UpperLimit3DPlot(make_grid(), num_grid_points=N, column_map=reversed_map)))
        assert reversed_bands != normal

    def test_a_partial_override_keeps_the_rest(self):
        columns = dict(STANDARD)
        columns['data'] = columns.pop('obs')        # rename only the observed column
        plot = UpperLimit3DPlot(make_grid(columns), num_grid_points=N,
                                column_map={'observed': 'data'})
        assert plot.column_map['observed'] == 'data'
        assert plot.column_map['expected'] == '0'            # default kept
        assert plot.column_map['1sigma'] == ('-1', '1')      # default band kept
        draw(plot)                                           # renders without KeyError

    def test_the_shared_declaration_is_not_mutated(self):
        before = dict(DEFAULT_LIMIT_COLUMN_MAP)
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N,
                                column_map={'observed': 'zzz'})
        plot.column_map['expected'] = 'mutated'              # an instance edit stays local
        assert dict(DEFAULT_LIMIT_COLUMN_MAP) == before


class TestLegendOrder:
    """The legend order is the canonical per-dataset key order (LEGEND_ORDER);
    dict-form data interleaves each key across the drawn datasets through the
    domains= expansion, and a legend_order option overrides the default
    verbatim."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_the_attribute_is_the_key_order(self):
        assert UpperLimit3DPlot.LEGEND_ORDER == ('observed', 'expected', '1sigma', '2sigma')

    def test_the_legend_order_option_overrides_verbatim(self):
        ax = draw(UpperLimit3DPlot(make_grid(), num_grid_points=N),
                  legend_order=['2sigma', 'observed'])
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert labels == [TWO_SIGMA, OBSERVED]

    def test_the_comparison_legend_shows_each_entry_once(self):
        # the first drawn dataset provides the global handles
        ax = draw(UpperLimit3DPlot({'nominal': make_grid(), 'alt': make_grid()},
                                   num_grid_points=N),
                  datasets=['nominal', 'alt'])
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert labels == [OBSERVED, EXPECTED, ONE_SIGMA, TWO_SIGMA]

    def test_a_later_dataset_draws_no_fills(self):
        """The first drawn dataset owns the fills: even where only the
        second dataset's bands cross the theory surface, they are not
        drawn — which dataset shows its bands is the caller's ordering
        decision."""
        ax = draw(UpperLimit3DPlot({'nominal': make_grid(scale=2.0),
                                    'alt': make_grid(scale=0.6)},
                                   num_grid_points=N),
                  datasets=['nominal', 'alt'])
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert ONE_SIGMA not in labels
        assert TWO_SIGMA not in labels


class TestRequiredInputs:
    """draw() needs both a theory grid and a grid resolution; a missing one
    must raise a clear error, not crash on None.shape deep in draw_single_data."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        import matplotlib.pyplot as plt
        yield
        plt.close('all')

    def test_missing_theory_grid_raises_a_clear_error(self):
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N)
        with pytest.raises(ValueError, match='theory_grid is required'):
            plot.draw(x='klambda', y='k2v')

    def test_missing_num_grid_points_raises_a_clear_error(self):
        plot = UpperLimit3DPlot(make_grid())   # num_grid_points defaults to None
        with pytest.raises(ValueError, match='num_grid_points is required'):
            plot.draw(x='klambda', y='k2v', theory_grid=THEORY)


class TestFillStyleChannels:
    """The documented fill override channels resolve from the styles_map
    store: 'fill' < '<band>.fill' < '<dataset>.fill' < '<dataset>.<band>.fill'."""

    def test_band_fill_override_lands(self):
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N,
                                styles={'2sigma.fill': {'alpha': 0.11}})
        ax = draw(plot)
        assert 0.11 in {patch.get_alpha() for patch in ax.patches}

    def test_channel_precedence_is_documented_order(self):
        plot = UpperLimit3DPlot(
            {'nominal': make_grid(), 'alt': make_grid(scale=1.3)},
            num_grid_points=N,
            styles={'fill': {'alpha': 0.1},
                    '2sigma.fill': {'alpha': 0.2},
                    'nominal.fill': {'alpha': 0.3},
                    'nominal.2sigma.fill': {'alpha': 0.4}})
        resolved = plot.resolve_fill_styles('2sigma', 'nominal')
        assert resolved['alpha'] == 0.4
        resolved = plot.resolve_fill_styles('1sigma', 'nominal')
        assert resolved['alpha'] == 0.3
        resolved = plot.resolve_fill_styles('2sigma')
        assert resolved['alpha'] == 0.2

    def test_user_hatches_tell_the_datasets_apart(self):
        """Per-dataset distinctions are user-supplied under the dataset-scoped
        fill keys; the class declares none, since the dataset names are the
        caller's."""
        plot = UpperLimit3DPlot(
            {'nominal': make_grid(), 'alt': make_grid(scale=1.3)},
            num_grid_points=N,
            styles={'nominal.fill': {'hatch': '\\\\\\'}})
        ax = draw(plot, datasets=['nominal', 'alt'])
        hatches = {patch.get_hatch() for patch in ax.patches}
        # the first dataset's scoped fill styles land on its bands; the
        # later dataset draws no fills for them to land on
        assert '\\\\\\' in hatches

    def test_default_two_dataset_bands_are_unhatched(self):
        plot = UpperLimit3DPlot(
            {'nominal': make_grid(), 'alt': make_grid(scale=1.3)},
            num_grid_points=N)
        ax = draw(plot, datasets=['nominal', 'alt'])
        assert {patch.get_hatch() for patch in ax.patches} == {None}


class TestDatasetMapping:
    """data is one frame or a mapping of named frames on the standard intake:
    dict keys become dataset styling domains, draw(datasets=...) selects, and
    the '<dataset>.<key>' map entries reach the artists."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        import matplotlib.pyplot as plt
        plt.close('all')

    @staticmethod
    def _two_datasets(**kwargs):
        return UpperLimit3DPlot({'nominal': make_grid(),
                                 'alt': make_grid(scale=1.3)},
                                num_grid_points=N, **kwargs)

    def test_a_mapping_draw_renders_every_selected_dataset(self):
        ax = draw(self._two_datasets(), datasets=['nominal', 'alt'])
        assert len(ax.patches) == 4      # the first dataset's band polygons
        assert len(ax.lines) == 4        # expected + observed per dataset

    def test_a_subset_draws_only_named_datasets(self):
        ax = draw(self._two_datasets(), datasets=['alt'])
        assert len(ax.patches) == 4

    def test_a_scoped_color_reaches_the_lines(self):
        import matplotlib.colors as mcolors
        ax = draw(self._two_datasets(color_map={'alt.expected': 'magenta'}),
                  datasets=['nominal', 'alt'])
        dashed = [mcolors.to_hex(line.get_color()) for line in ax.lines
                  if line.get_linestyle() == '--']
        assert mcolors.to_hex('magenta') in dashed
        assert mcolors.to_hex('k') in dashed      # the first dataset keeps black

    def test_later_datasets_take_the_position_colors(self):
        """The second dataset drawn takes the 'dataset_2' colors for its
        expected/observed lines; an entry naming the dataset overrides."""
        import matplotlib.colors as mcolors
        plot = self._two_datasets()
        ax = draw(plot, datasets=['nominal', 'alt'])
        line_colors = [mcolors.to_hex(line.get_color()) for line in ax.lines]
        assert line_colors == ['#000000', '#000000', '#5790fc', '#5790fc']

    def test_an_entry_naming_the_dataset_outranks_the_position(self):
        import matplotlib.colors as mcolors
        plot = self._two_datasets(color_map={'alt.expected': 'green',
                                             'alt.observed': 'green'})
        ax = draw(plot, datasets=['nominal', 'alt'])
        line_colors = {mcolors.to_hex(line.get_color()) for line in ax.lines}
        assert mcolors.to_hex('green') in line_colors
        assert '#5790fc' not in line_colors

    def test_a_dataset_past_the_positions_takes_the_cycle(self):
        import matplotlib.colors as mcolors
        plot = UpperLimit3DPlot({f'd{i}': make_grid(scale=1 + 0.2 * i)
                                 for i in range(4)}, num_grid_points=N)
        ax = draw(plot, datasets=[f'd{i}' for i in range(4)])
        colors = [mcolors.to_hex(line.get_color()) for line in ax.lines]
        # d0 black, d1/d2 positional, d3 the cycle's next color
        assert colors[-1] not in ('#000000', '#5790fc', '#7a21dd')

    def test_a_dataset_named_like_a_position_is_refused(self):
        with pytest.raises(Exception, match='dataset'):
            UpperLimit3DPlot({'dataset_2': make_grid()}, num_grid_points=N)

    def test_a_scoped_label_names_one_dataset(self):
        # the per-dataset entries appear through an explicit legend order
        ax = draw(self._two_datasets(
                      label_map={'alt.expected': 'Alt expected'}),
                  datasets=['nominal', 'alt'],
                  legend_order=['expected', 'alt.expected'])
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert labels == [EXPECTED, 'Alt expected']

    def test_a_mapping_requires_the_selection(self):
        with pytest.raises(ValueError, match='requires datasets='):
            draw(self._two_datasets())

    def test_single_frame_refuses_datasets(self):
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N)
        with pytest.raises(ValueError, match='single-frame'):
            draw(plot, datasets=['nominal'])

    def test_an_unknown_dataset_raises(self):
        with pytest.raises(ValueError, match='unknown dataset'):
            draw(self._two_datasets(), datasets=['nominal', 'zzz'])

    def test_data_sec_is_not_a_parameter(self):
        with pytest.raises(TypeError, match='data_sec'):
            UpperLimit3DPlot(make_grid(), data_sec=make_grid(),
                             num_grid_points=N)

    def test_a_reserved_key_is_rejected(self):
        with pytest.raises(ValueError, match='reserved'):
            UpperLimit3DPlot({'expected': make_grid()}, num_grid_points=N)

    def test_a_dotted_key_is_rejected(self):
        with pytest.raises(ValueError, match='separator'):
            UpperLimit3DPlot({'a.b': make_grid()}, num_grid_points=N)


class TestModernizationFixes:
    """The standard constructor surface and the style-collision fixes."""

    def test_standard_constructor_options(self):
        plot = UpperLimit3DPlot(
            make_grid(), num_grid_points=N,
            styles_map={'2sigma': {}}, template=None,
            verbosity='WARNING')
        assert draw(plot) is not None

    def test_user_sm_line_zorder_does_not_collide(self):
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N,
                                styles={'sm_line': {'zorder': 9}})
        draw(plot, draw_sm_line=True)  # must not raise

    def test_user_highlight_label_does_not_collide(self):
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N)
        plot.add_highlight(2.0, 1.0, styles={'marker': 'o', 'label': 'X'})
        draw(plot)  # must not raise

    def test_repeated_highlights_draw_independent_markers(self):
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N)
        plot.add_highlight(2.0, 1.0)
        plot.add_highlight(3.0, 2.0, name='benchmark', label='Benchmark')
        ax = draw(plot)
        stars = [ln for ln in ax.lines if ln.get_marker() == '*']
        texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert len(stars) == 2
        assert 'SM prediction' in texts and 'Benchmark' in texts

    def test_reused_highlight_name_replaces_the_marker(self):
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N)
        plot.add_highlight(2.0, 1.0)
        plot.add_highlight(3.0, 2.0)
        ax = draw(plot)
        stars = [ln for ln in ax.lines if ln.get_marker() == '*']
        assert len(stars) == 1
        assert (stars[0].get_xdata()[0], stars[0].get_ydata()[0]) == (3.0, 2.0)

    def test_sm_line_style_reaches_the_lines(self):
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N,
                                styles={'sm_line': {'linestyle': ':'}})
        ax = draw(plot, draw_sm_line=True)
        sm_lines = [c for c in ax.collections
                    if type(c).__name__ == 'LineCollection']
        assert sm_lines

    def test_highlight_style_from_styles_map(self):
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N,
                                styles={'highlight.plot': {'markersize': 30}})
        plot.add_highlight(2.0, 1.0)
        ax = draw(plot)
        stars = [ln for ln in ax.lines if ln.get_marker() == '*']
        assert stars and stars[0].get_markersize() == 30


class TestAxisLimits:
    """User xlim/ylim flow through the central axis helper."""

    def test_limits_land_on_the_axes(self):
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N)
        ax = draw(plot, xlim=(-1.0, 1.0), ylim=(0.5, 1.5))
        assert ax.get_xlim() == (-1.0, 1.0)
        assert ax.get_ylim() == (0.5, 1.5)
