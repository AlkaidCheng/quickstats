"""Tests for Likelihood2DPlot."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgba

from quickstats.maths.statistics import sigma_to_chi2
from quickstats.plots import Likelihood2DPlot
from tests.helpers import legend_texts


@pytest.fixture
def nll():
    grid = np.linspace(-2, 2, 15)
    x, y = np.meshgrid(grid, grid)
    return pd.DataFrame({'mu': x.ravel(), 'k': y.ravel(),
                         'qmu': (x ** 2 + y ** 2).ravel()})


def _nll(shift=0.0):
    grid = np.linspace(-2, 2, 15)
    x, y = np.meshgrid(grid, grid)
    return pd.DataFrame({'mu': x.ravel(), 'k': y.ravel(),
                         'qmu': ((x - shift) ** 2 + y ** 2).ravel()})


def level_color(plot, target, artist, key='1_sigma'):
    color, _ = plot._get_color_for_level(
        target, artist, key, [], plot.get_colors(), 0)
    return color


class TestReservedArtistNames:
    """A level's color is keyed by the artist drawing it, so an artist name
    is a domain component and a target may not take one."""

    @pytest.mark.parametrize('name, accepted', [
        pytest.param('contour', False, id='contour'),
        pytest.param('contourf', False, id='contourf'),
        pytest.param('dataset_2', False, id='drawing-position'),
        # only the names in a domain position collide; a key-position name
        # such as 'bestfit' resolves through its own scope and is left alone
        pytest.param('bestfit', True, id='bestfit'),
        pytest.param('polygon', True, id='polygon'),
        pytest.param('ds', True, id='plain'),
    ])
    def test_a_target_named_after_an_artist(self, nll, name, accepted):
        """A target naming an artist or a drawing position is refused; any
        other name is loaded under itself."""
        if accepted:
            assert list(Likelihood2DPlot({name: nll}).data) == [name]
        else:
            with pytest.raises(ValueError, match='reserved'):
                Likelihood2DPlot({name: nll})


class TestColorScopeResolution:
    """Every component of a contour color scope keeps its assigned role."""

    def test_a_scope_cannot_skip_the_artist_component(self, nll):
        plot = Likelihood2DPlot({'ds': nll}, color_map={'ds.1_sigma': 'red'})
        assert level_color(plot, 'ds', 'contourf') == \
            Likelihood2DPlot.COLOR_MAP['contourf.1_sigma']

    def test_the_full_scope_beats_the_artist_default(self, nll):
        plot = Likelihood2DPlot({'ds': nll},
                                color_map={'contourf.1_sigma': 'red',
                                           'ds.contourf.1_sigma': 'blue'})
        assert level_color(plot, 'ds', 'contourf') == 'blue'

    def test_a_wildcard_scope_colors_the_matching_artist(self, nll):
        plot = Likelihood2DPlot(
            {'ds': nll}, color_map={'ds.*.3_sigma': 'red'})
        plot.draw('mu', 'k', elements=('contourf', 'bestfit'),
                  sigma_levels=(3,))
        facecolors = plot.get_handle('ds.contourf').get_facecolor()
        assert tuple(facecolors[0]) == pytest.approx(to_rgba('red', 0.5))

    def test_a_used_color_falls_through_to_the_next_scope(self, nll):
        plot = Likelihood2DPlot(
            {'ds': nll},
            color_map={'ds.contourf.1_sigma': 'red',
                       'contourf.1_sigma': 'blue'},
            config={'distinct_colors': True},
        )
        color, color_index = plot._get_color_for_level(
            'ds', 'contourf', '1_sigma', ['red'], plot.get_colors(), 0)
        assert color == 'blue'
        assert color_index == 0


class TestBestfitStyles:
    """draw_bestfit resolves its artist entries through the styles getter and
    its color through the color map."""

    @staticmethod
    def _star(ax):
        stars = [line for line in ax.lines if line.get_marker() == '*']
        assert stars
        return stars[0]

    @pytest.mark.parametrize('options, color, markersize', [
        pytest.param({}, Likelihood2DPlot.COLOR_MAP['bestfit'], 20.0,
                     id='defaults'),
        pytest.param({'styles': {'bestfit': {'color': 'purple'}}},
                     Likelihood2DPlot.COLOR_MAP['bestfit'], 20.0,
                     id='mapped-color-beats-a-styles-color'),
        pytest.param({'color_map': {'bestfit': 'red'}}, 'red', 20.0,
                     id='color-map'),
        pytest.param({'styles': {'ds.bestfit': {'markersize': 3}}},
                     Likelihood2DPlot.COLOR_MAP['bestfit'], 3.0,
                     id='domain-scoped-markersize'),
    ])
    def test_the_bestfit_marker(self, nll, options, color, markersize):
        """The mapped color outranks a styles color, and entries no override
        touches keep the class defaults."""
        ax = Likelihood2DPlot({'ds': nll}, **options).draw('mu', 'k', 'qmu')
        marker = self._star(ax)
        assert to_rgba(marker.get_color()) == to_rgba(color)
        assert marker.get_markersize() == markersize


class TestNanShapeStyles:

    def test_nan_shape_domain_styles_resolve(self, nll):
        class _Coords:
            xy = (np.array([0.0, 1.0, 1.0, 0.0]),
                  np.array([0.0, 0.0, 1.0, 1.0]))

        class _Exterior:
            coords = _Coords()

        class _Shape:
            exterior = _Exterior()

        plot = Likelihood2DPlot({'ds': nll},
                                styles={'ds.polygon': {'hatch': 'x'}})
        _, ax = plt.subplots()
        plot.draw_nan_shapes(ax, [_Shape()], domain='ds')
        patch = ax.patches[0]
        assert patch.get_hatch() == 'x'
        # untouched entries keep the class defaults
        assert patch.get_alpha() == 0.5


class TestDegenerateLevels:
    """draw() must survive an empty or single-entry level specification."""

    def test_no_levels_skips_the_level_contours(self, nll):
        plot = Likelihood2DPlot(nll)
        plot.draw('mu', 'k', sigma_levels=None)
        assert plot.get_handle('contour') is None
        assert plot.get_handle('contourf') is None

    def test_no_levels_still_draws_the_colormesh(self, nll):
        plot = Likelihood2DPlot(nll)
        plot.draw('mu', 'k', sigma_levels=None,
                  elements=('colormesh', 'contour', 'bestfit'))
        assert plot.get_handle('pcm') is not None

    def test_a_single_sigma_level_fills(self, nll):
        plot = Likelihood2DPlot(nll)
        plot.draw('mu', 'k', elements=('contourf', 'bestfit'),
                  sigma_levels=(1,))
        handle = plot.get_handle('contourf')
        assert handle.levels[0] == pytest.approx(sigma_to_chi2(1, k=2))
        assert np.isinf(handle.levels[-1])

    @pytest.mark.parametrize('styles, first', [
        pytest.param({}, Likelihood2DPlot.COLOR_MAP['contourf.1_sigma'],
                     id='mapped-level-color'),
        pytest.param({'contourf': {'colors': ['red']}}, 'red',
                     id='one-user-color'),
        # the artificial [level, +inf) band covers everything outside the
        # contour; a second user color must not end up on it
        pytest.param({'contourf': {'colors': ['red', 'green']}}, 'red',
                     id='extra-user-colors'),
    ])
    def test_the_single_level_fill_colors(self, nll, styles, first):
        """A one-level fill takes its color at the styles alpha, and the band
        closing the level at +inf stays invisible."""
        plot = Likelihood2DPlot(nll, styles=styles)
        plot.draw('mu', 'k', elements=('contourf', 'bestfit'),
                  sigma_levels=(1,))
        facecolors = plot.get_handle('contourf').get_facecolor()
        assert tuple(facecolors[0]) == pytest.approx(to_rgba(first, 0.5))
        assert facecolors[-1][-1] == 0.0

    def test_two_levels_are_untouched(self, nll):
        plot = Likelihood2DPlot(nll)
        plot.draw('mu', 'k', elements=('contourf', 'bestfit'))
        handle = plot.get_handle('contourf')
        assert len(handle.levels) == 2
        assert np.isfinite(handle.levels).all()
        assert handle.get_alpha() == 0.5


class TestColorbar:
    """The colorbar label default lives in the draw signature; the colorbar
    itself is opt-out and can be restricted to named datasets."""

    def _colorbar_labels(self, nll, label_map=None, **draw_kwargs):
        plot = Likelihood2DPlot(nll, label_map=label_map)
        ax = plot.draw('mu', 'k', elements=('colormesh', 'contour', 'bestfit'),
                       **draw_kwargs)
        # the colorbar axes is appended beside the main axes
        return [a.get_ylabel() for a in ax.figure.axes if a is not ax]

    @pytest.mark.parametrize('label_map, draw_kwargs, expected', [
        pytest.param(None, {}, r'$-2\Delta ln(L)$', id='signature-default'),
        pytest.param(None, {'zlabel': 'q'}, 'q', id='explicit-zlabel'),
        pytest.param({'zlabel': 'q'}, {'zlabel': 'z'}, 'z',
                     id='explicit-beats-the-map'),
    ])
    def test_the_colorbar_label(self, nll, label_map, draw_kwargs, expected):
        """The colorbar takes the zlabel of the draw call, falling back to the
        signature default rather than to the label map."""
        labels = self._colorbar_labels(nll, label_map=label_map, **draw_kwargs)
        assert labels and labels[0] == expected

    def test_draw_colorbar_off_leaves_one_axes(self, nll):
        """draw_colorbar=False appends no colorbar axes."""
        assert self._colorbar_labels(nll, draw_colorbar=False) == []

    def test_colorbar_targets_selects_the_datasets(self):
        """colorbar_targets restricts the colorbars to the named datasets."""
        plot = Likelihood2DPlot({'a': _nll(), 'b': _nll(0.6)})
        ax = plot.draw('mu', 'k', datasets=['a', 'b'],
                       elements=('colormesh', 'contour'),
                       colorbar_targets=['a'])
        assert len([a for a in ax.figure.axes if a is not ax]) == 1

    def test_the_cmap_and_norm_arguments_reach_the_colormesh(self, nll):
        """The cmap and norm of the draw call reach the colormesh handle."""
        plot = Likelihood2DPlot(nll)
        plot.draw('mu', 'k', elements=('colormesh',), cmap='viridis',
                  norm=Normalize(0.0, 2.0))
        pcm = plot.get_handle('pcm')
        assert pcm.get_cmap().name == 'viridis'
        assert pcm.get_clim() == (0.0, 2.0)

    def test_the_interpolation_config_reaches_the_grid(self, nll):
        """The interpolation config entries size the interpolated grid."""
        plot = Likelihood2DPlot(nll, config={'interpolation': 'linear',
                                             'num_grid_points': 40})
        x, y, z = (nll[c].values for c in ('mu', 'k', 'qmu'))
        assert plot.get_interp_data(x, y, z)[0].shape == (40, 40)


class TestElements:

    def test_the_scatter_element_draws_the_sampled_points(self, nll):
        """The scatter element draws one point per input row."""
        plot = Likelihood2DPlot(nll)
        ax = plot.draw('mu', 'k', 'qmu', elements=('scatter',))
        assert ax.collections
        assert len(ax.collections[0].get_offsets()) == len(nll)

    @pytest.mark.parametrize('draw_clabel, expected', [
        pytest.param(False, set(), id='off'),
        pytest.param(True, {'2.296', '6.180'}, id='on'),
    ])
    def test_draw_clabel_labels_the_contours(self, nll, draw_clabel, expected):
        """draw_clabel labels the contours with their chi-square thresholds."""
        plot = Likelihood2DPlot(nll)
        ax = plot.draw('mu', 'k', elements=('contour',),
                       draw_clabel=draw_clabel)
        assert {t.get_text() for t in ax.texts} == expected


class TestBestfitWithNanGrid:
    """The bestfit is the minimum of the interpolated surface; NaN grid
    points (e.g. outside the convex hull of the samples) are not minima."""

    @pytest.fixture
    def cornerless(self, nll):
        # removing a corner leaves the cubic interpolation grid with NaN
        # outside the convex hull of the remaining samples
        return nll[~((nll['mu'] > 0.5) & (nll['k'] > 0.5))].reset_index(drop=True)

    def test_the_bestfit_ignores_nan_grid_points(self, cornerless):
        plot = Likelihood2DPlot(cornerless)
        x, y, z = (cornerless[c].values for c in ('mu', 'k', 'qmu'))
        assert np.isnan(plot.get_interp_data(x, y, z)[2]).any()
        bx, by, bz = plot.get_bestfit(x, y, z)
        assert np.isfinite(bz)
        # cubic interpolation may overshoot the sampled minimum slightly
        assert bz == pytest.approx(0.0, abs=1e-2)
        assert (bx, by) == (pytest.approx(0.0, abs=0.2),
                            pytest.approx(0.0, abs=0.2))

    def test_an_all_nan_surface_raises_clearly(self, nll, monkeypatch):
        plot = Likelihood2DPlot(nll)
        grid = np.full((4, 4), np.nan)
        monkeypatch.setattr(
            Likelihood2DPlot, 'get_interp_data',
            lambda self, x, y, z, domain=None: (grid, grid, grid))
        with pytest.raises(ValueError, match='all NaN'):
            plot.get_bestfit(nll['mu'].values, nll['k'].values,
                             nll['qmu'].values)


class _FakeShape:
    """Stands in for a shapely polygon: only the exterior ring is read."""

    class _Exterior:
        class _Coords:
            xy = ([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0])

        coords = _Coords()

    exterior = _Exterior()


class TestNanShapeShading:
    """shade_nan_points stores the NaN-region shapes under the target that
    produced them, so named targets shade too."""

    @pytest.fixture
    def holed(self, nll):
        holed = nll.copy()
        hole = (nll['mu'].abs() < 0.5) & (nll['k'].abs() < 0.5)
        holed.loc[hole, 'qmu'] = np.nan
        return holed

    @pytest.fixture
    def fake_shapes(self, monkeypatch):
        # the alphashape dependency is optional; the storage and drawing
        # around it are what is under test
        def get_nan_shapes(x, y, z, alpha=0.0):
            return [_FakeShape()] if np.isnan(z).any() else []

        monkeypatch.setattr(
            'quickstats.plots.likelihood_2D_plot.get_nan_shapes',
            get_nan_shapes)

    def test_a_named_target_stores_and_shades(self, holed, fake_shapes):
        plot = Likelihood2DPlot({'ds': holed},
                                config={'shade_nan_points': True})
        # zmax pins the normalization: the NaN values must not feed it
        ax = plot.draw('mu', 'k', 'qmu', zmax=8)
        assert 'ds' in plot.nan_shapes and plot.nan_shapes['ds']
        labels = [patch.get_label() for patch in ax.patches]
        assert Likelihood2DPlot.LABEL_MAP['nan_region'] in labels

    def test_a_single_dataframe_stores_and_shades(self, holed, fake_shapes):
        plot = Likelihood2DPlot(holed, config={'shade_nan_points': True})
        ax = plot.draw('mu', 'k', 'qmu', zmax=8)
        assert plot.nan_shapes.get(None)
        labels = [patch.get_label() for patch in ax.patches]
        assert Likelihood2DPlot.LABEL_MAP['nan_region'] in labels


class TestDatasetIdentity:
    """Overlaid scans are told apart by drawing position: the second takes
    the 'dataset_2' colors and dashes, an entry naming the dataset outranks
    the position's, and the sigma fills belong to the first scan alone."""

    @staticmethod
    def _pair(**kwargs):
        return Likelihood2DPlot({'LR': _nll(), 'Fisher': _nll(0.6)}, **kwargs)

    @staticmethod
    def _contour_sets(ax):
        return [c for c in ax.collections if len(c.get_edgecolor())]

    def test_the_second_dataset_takes_the_position_colors(self):
        ax = self._pair().draw('mu', 'k', datasets=['LR', 'Fisher'])
        first, second = self._contour_sets(ax)
        assert [to_rgba(c) for c in ('#000000', '#F2385A')] == \
            [tuple(c) for c in first.get_edgecolor()[:2]]
        assert [to_rgba(c) for c in ('#5790FC', '#7A21DD')] == \
            [tuple(c) for c in second.get_edgecolor()[:2]]

    def test_the_second_dataset_draws_dashed(self):
        ax = self._pair().draw('mu', 'k', datasets=['LR', 'Fisher'])
        first, second = self._contour_sets(ax)
        assert first.get_linestyle()[0][1] is None      # solid
        assert second.get_linestyle()[0][1] is not None

    @pytest.mark.parametrize('options, expected', [
        pytest.param({}, ['#000000', '#5790FC'], id='positional-defaults'),
        pytest.param({'color_map': {'Fisher.contour.1_sigma': 'green'}},
                     ['#000000', 'green'], id='name-outranks-position'),
        pytest.param({'color_map': {'contour.1_sigma': 'green'}},
                     ['green', '#5790FC'], id='bare-reaches-the-first'),
    ])
    def test_the_first_level_colors_of_each_dataset(self, options, expected):
        """A color entry naming the dataset outranks the position's, while a
        bare entry reaches the first scan alone."""
        ax = self._pair(**options).draw('mu', 'k', datasets=['LR', 'Fisher'])
        assert [tuple(c.get_edgecolor()[0]) for c in self._contour_sets(ax)] \
            == [to_rgba(color) for color in expected]

    @pytest.mark.parametrize('color_cycle_map, expected', [
        pytest.param({'Fisher': 'plasma'}, ['GnBu', 'plasma'],
                     id='dataset-level'),
        pytest.param({'Fisher.contourf': 'plasma'}, ['GnBu', 'plasma'],
                     id='artist-scoped'),
        pytest.param({'dataset_2': 'plasma'}, ['GnBu', 'plasma'],
                     id='position'),
        pytest.param({'Fisher': 'plasma', 'dataset_2': 'magma'},
                     ['GnBu', 'plasma'], id='name-outranks-position'),
        pytest.param({'LR': 'plasma'}, ['plasma', 'GnBu'],
                     id='first-dataset'),
    ])
    def test_the_mapped_colormap_of_each_dataset(self, color_cycle_map,
                                                 expected):
        """A colormap entry naming the second scan, or its position, reaches
        its filled contours as an entry naming the first scan reaches the
        first's; a scan no entry names keeps the class colormap."""
        plot = self._pair(color_cycle_map=color_cycle_map)
        cmaps = [plot.get_target_styles('contourf', 'LR')['cmap'],
                 plot.get_target_styles('contourf', 'Fisher',
                                        aliases=('dataset_2',))['cmap']]
        assert [getattr(cmap, 'name', cmap) for cmap in cmaps] == expected

    def test_every_dataset_draws_at_the_sigma_levels(self):
        """The contour lines and fills of every scan sit at the sigma
        levels, the second scan's included."""
        plot = self._pair()
        plot.draw('mu', 'k', datasets=['LR', 'Fisher'],
                  elements=('contour', 'contourf', 'bestfit'))
        sigma_levels = [sigma_to_chi2(1, k=2), sigma_to_chi2(2, k=2)]
        for name in ('LR', 'Fisher'):
            for artist in ('contour', 'contourf'):
                handle = plot.get_handle(plot.legend_data.format(name, artist))
                assert list(handle.levels) == pytest.approx(sigma_levels), \
                    (name, artist)

    @pytest.mark.parametrize('key', [
        pytest.param('Fisher.contourf', id='by-name'),
        pytest.param('dataset_2.contourf', id='by-position'),
    ])
    def test_user_colors_fill_the_second_dataset(self, key):
        """A colors entry addressing the second scan, by name or by
        position, fills its levels in those colors."""
        plot = self._pair(styles={key: {'colors': ['red', 'blue']}})
        plot.draw('mu', 'k', datasets=['LR', 'Fisher'],
                  elements=('contour', 'contourf', 'bestfit'))
        handle = plot.get_handle(plot.legend_data.format('Fisher', 'contourf'))
        assert [tuple(c) for c in handle.get_facecolor()] == \
            [to_rgba('red', 0.5), to_rgba('blue', 0.5)]

    def test_a_position_entry_reaches_the_scattered_points(self):
        """A styles entry naming the second position restyles the second
        scan's sampled points."""
        plot = self._pair(styles={'dataset_2.scatter': {'s': 99}})
        ax = plot.draw('mu', 'k', datasets=['LR', 'Fisher'],
                       elements=('scatter',))
        assert [c.get_sizes()[0] for c in ax.collections] == [40, 99]

    @staticmethod
    def _filled(ax):
        return [c for c in ax.collections
                if len(c.get_facecolor()) and c.get_facecolor()[0][3] > 0]

    def test_a_dict_selection_draws_per_dataset(self):
        # the reference form: the first scan filled, the second lines only
        ax = self._pair().draw(
            'mu', 'k', datasets=['LR', 'Fisher'],
            elements={'LR': ('contour', 'contourf', 'bestfit'),
                     'Fisher': ('contour', 'bestfit')})
        assert len(self._filled(ax)) == 1

    def test_a_shared_selection_draws_every_dataset(self):
        ax = self._pair().draw('mu', 'k', datasets=['LR', 'Fisher'],
                               elements=('contour', 'contourf', 'bestfit'))
        assert len(self._filled(ax)) == 2

    def test_a_dataset_the_dict_omits_keeps_the_default(self):
        ax = self._pair().draw(
            'mu', 'k', datasets=['LR', 'Fisher'],
            elements={'LR': ('contourf',)})
        # LR: fills only; Fisher: the default contour lines and bestfit
        assert len(self._filled(ax)) == 1
        stars = [ln for ln in ax.get_lines() if ln.get_marker() == '*']
        assert len(stars) == 1

    def test_a_bare_string_selects_one_element(self):
        ax = self._pair().draw('mu', 'k', datasets=['LR', 'Fisher'],
                               elements='contour')
        assert not self._filled(ax)
        assert not [ln for ln in ax.get_lines() if ln.get_marker() == '*']

    @pytest.mark.parametrize('elements, match', [
        pytest.param('histogram', 'unknown element', id='unknown-element'),
        pytest.param({'run3': ('contour',)}, 'not being drawn',
                     id='undrawn-dataset'),
    ])
    def test_a_refused_element_selection(self, elements, match):
        """An elements selection naming an unknown element or an undrawn
        dataset is refused."""
        with pytest.raises(ValueError, match=match):
            self._pair().draw('mu', 'k', datasets=['LR', 'Fisher'],
                              elements=elements)

    def test_the_bestfit_markers_take_the_position_tint(self):
        ax = self._pair().draw('mu', 'k', datasets=['LR', 'Fisher'])
        stars = [ln for ln in ax.get_lines() if ln.get_marker() == '*']
        colors = [to_rgba(s.get_markerfacecolor()) for s in stars]
        assert colors == [to_rgba('#E9F1DF'), to_rgba('#ABC8FE')]

    @pytest.mark.parametrize('options, draw_kwargs, expected', [
        pytest.param({}, {}, None, id='each-entry-once'),
        pytest.param({'label_map': {'LR.1_sigma': 'LR 1 sigma',
                                    'Fisher.1_sigma': 'Fisher 1 sigma'}},
                     {'legend_order': ['LR.1_sigma', 'Fisher.1_sigma']},
                     ['LR 1 sigma', 'Fisher 1 sigma'],
                     id='scoped-and-ordered'),
    ])
    def test_the_legend_entries(self, options, draw_kwargs, expected):
        """The default legend shows each entry once; scoped labels name the
        datasets and legend_order fixes their order."""
        ax = self._pair(**options).draw('mu', 'k', datasets=['LR', 'Fisher'],
                                        **draw_kwargs)
        labels = legend_texts(ax)
        if expected is None:
            # 1 sigma, 2 sigma, one bestfit
            assert len(labels) == len(set(labels)) == 3
        else:
            assert labels == expected

    def test_a_third_dataset_takes_the_third_position(self):
        plot = Likelihood2DPlot({'a': _nll(), 'b': _nll(0.4), 'c': _nll(0.8)})
        ax = plot.draw('mu', 'k', datasets=['a', 'b', 'c'])
        third = self._contour_sets(ax)[2]
        assert tuple(third.get_edgecolor()[0]) == to_rgba('#F89C20')

    @pytest.mark.parametrize('names, warns', [
        pytest.param(['a', 'b', 'c'], False,
                     id='colored-positions-are-silent'),
        pytest.param(['d0', 'd1', 'd2', 'd3'], True, id='past-the-last-warns'),
    ])
    def test_the_position_warning(self, capsys, names, warns):
        """A dataset drawn past the last colored position is warned about; the
        colored positions are silent."""
        plot = Likelihood2DPlot(
            {name: _nll(0.3 * index) for index, name in enumerate(names)})
        plot.draw('mu', 'k', datasets=names)
        printed = 'repeat the colors of the first' in capsys.readouterr().out
        assert printed is warns

    def test_a_lone_dataset_keeps_the_standard_identity(self):
        plot = Likelihood2DPlot({'only': _nll()})
        ax = plot.draw('mu', 'k', datasets=['only'])
        first = self._contour_sets(ax)[0]
        assert tuple(first.get_edgecolor()[0]) == to_rgba('#000000')
        assert first.get_linestyle()[0][1] is None
