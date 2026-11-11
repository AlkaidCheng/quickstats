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


def with_nan():
    """A grid frame missing one expected-limit value."""
    frame = make_grid()
    frame.loc[3, '0'] = np.nan
    return frame


def two_datasets(**kwargs):
    """A comparison plot: a nominal grid and a scaled alternative."""
    return UpperLimit3DPlot({'nominal': make_grid(),
                             'alt': make_grid(scale=1.3)},
                            num_grid_points=N, **kwargs)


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
    """The render on a small grid: the band polygons, the contour lines and
    the legend that names them."""

    @pytest.mark.parametrize('build, datasets, patches, lines', [
        pytest.param(lambda: UpperLimit3DPlot(make_grid(), num_grid_points=N),
                     None, 4, 2, id='single-frame'),
        pytest.param(two_datasets, ['alt'], 4, 2, id='subset'),
        pytest.param(two_datasets, ['nominal', 'alt'], 4, 4, id='comparison'),
    ])
    def test_the_selection_draws_the_bands_and_the_limit_lines(
            self, build, datasets, patches, lines):
        """1sigma and 2sigma each have an upper and a lower surface: four fill
        polygons, drawn for the first selected dataset. Every selected dataset
        adds its expected and observed contour lines."""
        options = {} if datasets is None else {'datasets': datasets}
        ax = draw(build(), **options)
        assert len(ax.patches) == patches
        assert len(ax.lines) == lines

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


class TestDrawOptions:
    """The draw options that change what the limit surfaces show."""

    def test_scale_factor_scales_the_limits(self):
        """The factor multiplies the limit surfaces, so the render is the one
        the same data scaled by hand gives."""
        scaled = band_signature(draw(UpperLimit3DPlot(make_grid(), num_grid_points=N),
                                     scale_factor=2.0))
        by_hand = band_signature(draw(UpperLimit3DPlot(make_grid(scale=2.0),
                                                       num_grid_points=N)))
        unscaled = band_signature(draw(UpperLimit3DPlot(make_grid(), num_grid_points=N)))
        assert scaled == by_hand
        assert scaled != unscaled

    def test_draw_observed_false_leaves_the_observed_contour_out(self):
        """Without the observed contour only the expected line is drawn, and
        the legend names the expectation and its bands."""
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N)
        ax = plot.draw(x='klambda', y='k2v', theory_grid=THEORY, draw_observed=False)
        assert len(ax.lines) == 1
        assert [text.get_text() for text in ax.get_legend().get_texts()] == [
            EXPECTED, ONE_SIGMA, TWO_SIGMA]


class TestColumnMap:
    """The data column each standard key is read from is declared once in
    limit_schema and overridable per key through column_map, as in the other
    limit plots. A band's (lower, upper) columns feed the plot's separate lower
    and upper expectation surfaces."""

    RENAMES = {'0': 'med', '-1': 'lo68', '1': 'hi68',
               '-2': 'lo95', '2': 'hi95', 'obs': 'data'}
    COLUMN_MAP = {'expected': 'med', 'observed': 'data',
                  '1sigma': ('lo68', 'hi68'), '2sigma': ('lo95', 'hi95')}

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


class TestLegendOrder:
    """The legend order is the canonical per-dataset key order (LEGEND_ORDER);
    dict-form data interleaves each key across the drawn datasets through the
    domains= expansion."""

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
    """draw() needs a grid resolution, a theory grid of the interpolation
    grid's shape and data without NaN values."""

    @pytest.mark.parametrize('num_grid_points, kwargs, match', [
        pytest.param(N, {}, 'theory_grid is required', id='no-theory-grid'),
        pytest.param(None, {'theory_grid': THEORY}, 'num_grid_points is required',
                     id='no-num-grid-points'),
    ])
    def test_a_missing_input_raises_a_clear_error(self, num_grid_points, kwargs, match):
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=num_grid_points)
        with pytest.raises(ValueError, match=match):
            plot.draw(x='klambda', y='k2v', **kwargs)

    @pytest.mark.parametrize('data, theory_grid, match', [
        pytest.param(make_grid(), THEORY[:-1], r'shape \(30, 30\)', id='theory-grid-shape'),
        pytest.param(with_nan(), THEORY, 'The data contains NaN values', id='nan'),
        pytest.param({'nominal': make_grid(), 'alt': with_nan()}, THEORY,
                     "Dataset 'alt' contains NaN values", id='nan-in-a-named-dataset'),
    ])
    def test_invalid_input_raises_before_a_figure_opens(self, data, theory_grid, match):
        import matplotlib.pyplot as plt
        plt.close('all')
        plot = UpperLimit3DPlot(data, num_grid_points=N)
        datasets = list(data) if isinstance(data, dict) else None
        with pytest.raises(ValueError, match=match):
            plot.draw(x='klambda', y='k2v', theory_grid=theory_grid, datasets=datasets)
        assert not plt.get_fignums()


class TestFillStyleChannels:
    """The documented fill entries, from the least to the most specific:
    'fill', '<band>.fill', '<dataset>.*.fill', '<dataset>.<band>.fill'."""

    STYLES = {'fill': {'alpha': 0.1},
              '2sigma.fill': {'alpha': 0.2},
              '1sigma.fill': {'alpha': 0.25},
              'nominal.*.fill': {'alpha': 0.3},
              'nominal.2sigma.fill': {'alpha': 0.4}}

    @staticmethod
    def band_alphas(ax):
        return {patch.get_label(): patch.get_alpha() for patch in ax.patches
                if patch.get_label() in (ONE_SIGMA, TWO_SIGMA)}

    def test_band_entries_apply_without_a_dataset(self):
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N, styles=self.STYLES)
        assert self.band_alphas(draw(plot)) == {TWO_SIGMA: 0.2, ONE_SIGMA: 0.25}

    def test_dataset_entries_override_the_band_entries(self):
        ax = draw(two_datasets(styles=self.STYLES), datasets=['nominal', 'alt'])
        assert self.band_alphas(ax) == {TWO_SIGMA: 0.4, ONE_SIGMA: 0.3}


class TestFillHatching:
    """Hatching tells the datasets apart where the caller asks for it."""

    @pytest.mark.parametrize('styles, hatches', [
        pytest.param({}, {None}, id='default'),
        pytest.param({'nominal.*.fill': {'hatch': '\\\\\\'}},
                     {'\\\\\\', None}, id='scoped'),
    ])
    def test_the_bands_hatch_only_where_a_scoped_style_asks(self, styles, hatches):
        """Per-dataset distinctions are user-supplied under the dataset-scoped
        fill keys; the class declares none, since the dataset names are the
        caller's. Only the first drawn dataset has fills for them to land on,
        and its excluded-region mask is never hatched."""
        ax = draw(two_datasets(styles=styles), datasets=['nominal', 'alt'])
        assert {patch.get_hatch() for patch in ax.patches} == hatches


class TestDatasetMapping:
    """data is one frame or a mapping of named frames on the standard intake:
    dict keys become dataset styling domains, draw(datasets=...) selects, and
    the '<dataset>.<key>' map entries reach the artists."""

    _two_datasets = staticmethod(two_datasets)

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

    def test_data_sec_is_not_a_parameter(self):
        with pytest.raises(TypeError, match='data_sec'):
            UpperLimit3DPlot(make_grid(), data_sec=make_grid(),
                             num_grid_points=N)


class TestDatasetNames:
    """The dataset keys the intake refuses: the class's own band vocabulary
    and the domain separator."""

    @pytest.mark.parametrize('name, match', [
        pytest.param('expected', 'reserved', id='reserved-expected'),
        pytest.param('a.b', 'separator', id='dotted'),
    ])
    def test_a_dataset_key_failing_the_grammar_is_refused(self, name, match):
        with pytest.raises(ValueError, match=match):
            UpperLimit3DPlot({name: make_grid()}, num_grid_points=N)


class TestModernizationFixes:
    """The standard constructor surface and the highlight markers it draws."""

    def test_standard_constructor_options(self):
        plot = UpperLimit3DPlot(
            make_grid(), num_grid_points=N,
            styles_map={'2sigma': {}}, template=None,
            verbosity='WARNING')
        assert draw(plot) is not None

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


class TestSMLine:
    """draw_sm_line marks the Standard Model point with a crossed pair of
    lines drawn from the styles store."""

    @staticmethod
    def _segments(ax):
        return [np.asarray(segment).round(6).tolist()
                for collection in ax.collections
                if type(collection).__name__ == 'LineCollection'
                for segment in collection.get_segments()]

    @pytest.mark.parametrize('config, segments', [
        pytest.param({}, [[[1.0, 0.0], [1.0, 1.0]], [[0.0, 1.0], [1.0, 1.0]]],
                     id='default'),
        pytest.param({'sm_values': (2.0, 0.5)},
                     [[[2.0, 0.0], [2.0, 1.0]], [[0.0, 0.5], [1.0, 0.5]]],
                     id='moved'),
    ])
    def test_the_lines_cross_at_the_sm_values(self, config, segments):
        """The lines mark config['sm_values']: the vertical spans the axes at
        the SM x, the horizontal spans it at the SM y. Each is drawn on a
        blended transform, so its spanning coordinate is an axes fraction."""
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N, config=config)
        assert self._segments(draw(plot, draw_sm_line=True)) == segments

    def test_no_sm_line_is_drawn_by_default(self):
        """The marker is opt-in: without draw_sm_line the axes carry no line
        collection."""
        assert self._segments(draw(UpperLimit3DPlot(make_grid(), num_grid_points=N))) == []

    def test_user_sm_line_styles_reach_the_lines(self):
        """The draw site takes its options as defaults, so a user zorder and
        linestyle land instead of colliding with the literals."""
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N,
                                styles={'sm_line': {'zorder': 9, 'linestyle': ':'}})
        ax = draw(plot, draw_sm_line=True)
        collections = [c for c in ax.collections
                       if type(c).__name__ == 'LineCollection']
        assert collections
        for collection in collections:
            assert collection.get_zorder() == 9
            _, pattern = collection.get_linestyle()[0]
            assert pattern is not None          # dotted, not the solid default


class TestHighlightStyles:
    """A highlight marker takes styles from two channels: add_highlight's own
    styles= argument and the plot's 'highlight.plot' store entry."""

    def test_a_styles_entry_reaches_the_marker(self):
        """add_highlight's styles carry the artist's own options, the label
        included, without colliding with the draw site's."""
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N)
        plot.add_highlight(2.0, 1.0, styles={'marker': 'o', 'label': 'X'})
        ax = draw(plot)
        assert 'o' in [line.get_marker() for line in ax.lines]
        assert 'X' in [text.get_text() for text in ax.get_legend().get_texts()]

    def test_a_styles_store_entry_reaches_the_marker(self):
        """A 'highlight.plot' entry overrides the class default the marker
        would otherwise take."""
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N,
                                styles={'highlight.plot': {'markersize': 30}})
        plot.add_highlight(2.0, 1.0)
        ax = draw(plot)
        stars = [line for line in ax.lines if line.get_marker() == '*']
        assert stars and stars[0].get_markersize() == 30


class TestAxisLimits:
    """User xlim/ylim flow through the central axis helper."""

    def test_limits_land_on_the_axes(self):
        plot = UpperLimit3DPlot(make_grid(), num_grid_points=N)
        ax = draw(plot, xlim=(-1.0, 1.0), ylim=(0.5, 1.5))
        assert ax.get_xlim() == (-1.0, 1.0)
        assert ax.get_ylim() == (0.5, 1.5)
