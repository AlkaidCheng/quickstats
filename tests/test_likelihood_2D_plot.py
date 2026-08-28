"""Tests for Likelihood2DPlot."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

from quickstats.maths.statistics import sigma_to_chi2
from quickstats.plots import Likelihood2DPlot


@pytest.fixture
def nll():
    grid = np.linspace(-2, 2, 15)
    x, y = np.meshgrid(grid, grid)
    return pd.DataFrame({'mu': x.ravel(), 'k': y.ravel(),
                         'qmu': (x ** 2 + y ** 2).ravel()})


def level_color(plot, target, artist, key='1_sigma'):
    color, _ = plot._get_color_for_level(
        target, artist, key, [], plot.get_colors(), 0)
    return color


class TestReservedArtistNames:
    """A level's color is keyed by the artist drawing it, so an artist name
    is a domain component and a target may not take one."""

    @pytest.mark.parametrize('name', ['contour', 'contourf'])
    def test_a_target_named_after_an_artist_is_rejected(self, nll, name):
        with pytest.raises(ValueError, match='is reserved'):
            Likelihood2DPlot({name: nll})

    @pytest.mark.parametrize('name', ['bestfit', 'polygon', 'ds'])
    def test_a_target_not_naming_an_artist_is_accepted(self, nll, name):
        # only the names in a domain position collide; a key-position name
        # such as 'bestfit' resolves through its own scope and is left alone
        plot = Likelihood2DPlot({name: nll})
        assert list(plot.data) == [name]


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

    @pytest.mark.parametrize('artist,key', [
        ('contour', 'contour.1_sigma'), ('contourf', 'contourf.1_sigma')])
    def test_the_artist_defaults_still_resolve(self, nll, artist, key):
        plot = Likelihood2DPlot({'ds': nll})
        assert level_color(plot, 'ds', artist) == \
            Likelihood2DPlot.COLOR_MAP[key]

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


class TestBestfitColorResolution:
    """The mapped bestfit color overrides a styles color; recoloring goes
    through color_map."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    @staticmethod
    def _star(ax):
        star, = [line for line in ax.lines if line.get_marker() == '*']
        return star

    def test_the_mapped_color_beats_a_styles_color(self, nll):
        ax = Likelihood2DPlot(nll, styles={'bestfit': {'color': 'purple'}}).draw(
            'mu', 'k', 'qmu')
        assert to_rgba(self._star(ax).get_color()) == to_rgba('#E9F1DF')

    def test_color_map_recolors_the_bestfit(self, nll):
        ax = Likelihood2DPlot(nll, color_map={'bestfit': 'red'}).draw(
            'mu', 'k', 'qmu')
        assert to_rgba(self._star(ax).get_color()) == to_rgba('red')


class TestDomainScopedArtistStyles:
    """draw_bestfit and draw_nan_shapes resolve their artist entries through
    the styles getter, so domain-qualified overrides reach them."""

    @staticmethod
    def _bestfit_marker(ax):
        stars = [line for line in ax.lines if line.get_marker() == '*']
        assert stars
        return stars[0]

    def test_bestfit_domain_styles_resolve(self, nll):
        plot = Likelihood2DPlot({'ds': nll},
                                styles={'ds.bestfit': {'markersize': 3}})
        ax = plot.draw('mu', 'k', 'qmu')
        marker = self._bestfit_marker(ax)
        assert marker.get_markersize() == 3.0
        # untouched entries keep the class defaults
        assert marker.get_color() == Likelihood2DPlot.COLOR_MAP['bestfit']
        plt.close('all')

    def test_bestfit_defaults_unchanged(self, nll):
        ax = Likelihood2DPlot({'ds': nll}).draw('mu', 'k', 'qmu')
        marker = self._bestfit_marker(ax)
        assert marker.get_markersize() == 20.0
        assert marker.get_color() == Likelihood2DPlot.COLOR_MAP['bestfit']
        plt.close('all')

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
        plt.close('all')


class TestDegenerateLevels:
    """draw() must survive an empty or single-entry level specification."""

    @pytest.fixture(autouse=True)
    def _close(self):
        yield
        import matplotlib.pyplot as plt
        plt.close('all')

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

    def test_the_single_level_fill_keeps_the_level_color(self, nll):
        plot = Likelihood2DPlot(nll)
        plot.draw('mu', 'k', elements=('contourf', 'bestfit'),
                  sigma_levels=(1,))
        facecolors = plot.get_handle('contourf').get_facecolor()
        # the fill keeps the 1-sigma color at the styles alpha; the band
        # closing the level at +inf stays invisible
        assert tuple(facecolors[0]) == pytest.approx(
            to_rgba(Likelihood2DPlot.COLOR_MAP['contourf.1_sigma'], 0.5))
        assert facecolors[-1][-1] == 0.0

    def test_two_levels_are_untouched(self, nll):
        plot = Likelihood2DPlot(nll)
        plot.draw('mu', 'k', elements=('contourf', 'bestfit'))
        handle = plot.get_handle('contourf')
        assert len(handle.levels) == 2
        assert np.isfinite(handle.levels).all()
        assert handle.get_alpha() == 0.5

    def test_a_user_color_fills_the_single_level(self, nll):
        plot = Likelihood2DPlot(nll, styles={'contourf': {'colors': ['red']}})
        plot.draw('mu', 'k', elements=('contourf', 'bestfit'),
                  sigma_levels=(1,))
        facecolors = plot.get_handle('contourf').get_facecolor()
        assert tuple(facecolors[0]) == pytest.approx(to_rgba('red', 0.5))
        assert facecolors[-1][-1] == 0.0

    def test_extra_user_colors_never_paint_the_closing_band(self, nll):
        # the artificial [level, +inf) band covers everything outside the
        # contour; a second user color must not end up on it
        plot = Likelihood2DPlot(
            nll, styles={'contourf': {'colors': ['red', 'green']}})
        plot.draw('mu', 'k', elements=('contourf', 'bestfit'),
                  sigma_levels=(1,))
        facecolors = plot.get_handle('contourf').get_facecolor()
        assert tuple(facecolors[0]) == pytest.approx(to_rgba('red', 0.5))
        assert facecolors[-1][-1] == 0.0


class TestConstructorSurface:

    def test_standard_options_accepted(self, nll):
        plot = Likelihood2DPlot(
            {'ds': nll}, color_cycle_map={},
            template={'label_map': {'from_template': 'Templated'}},
            figure_index=None, verbosity='WARNING')
        assert plot.label_map['from_template'] == 'Templated'


class TestColorbarLabel:
    """The colorbar label default lives in the draw signature."""

    def draw(self, nll, label_map=None, **draw_kwargs):
        plot = Likelihood2DPlot(nll, label_map=label_map)
        ax = plot.draw('mu', 'k', elements=('colormesh', 'contour', 'bestfit'),
                       **draw_kwargs)
        # the colorbar axes is appended beside the main axes
        labels = [a.get_ylabel() for a in ax.figure.axes if a is not ax]
        plt.close('all')
        assert labels, 'no colorbar axes drawn'
        return labels[0]

    def test_the_default_is_the_signature_default(self, nll):
        assert self.draw(nll) == r'$-2\Delta ln(L)$'

    def test_explicit_zlabel_wins(self, nll):
        assert self.draw(nll, zlabel='q') == 'q'

    def test_explicit_parameter_wins(self, nll):
        assert self.draw(nll, label_map={'zlabel': 'q'}, zlabel='z') == 'z'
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


def _nll(shift=0.0):
    grid = np.linspace(-2, 2, 15)
    x, y = np.meshgrid(grid, grid)
    return pd.DataFrame({'mu': x.ravel(), 'k': y.ravel(),
                         'qmu': ((x - shift) ** 2 + y ** 2).ravel()})


class TestDatasetIdentity:
    """Overlaid scans are told apart by drawing position: the second takes
    the 'dataset_2' colors and dashes, an entry naming the dataset outranks
    the position's, and the sigma fills belong to the first scan alone."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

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

    def test_an_entry_naming_the_dataset_outranks_the_position(self):
        plot = self._pair(color_map={'Fisher.contour.1_sigma': 'green'})
        ax = plot.draw('mu', 'k', datasets=['LR', 'Fisher'])
        _, second = self._contour_sets(ax)
        assert tuple(second.get_edgecolor()[0]) == to_rgba('green')

    def test_a_bare_override_reaches_the_first_dataset(self):
        plot = self._pair(color_map={'contour.1_sigma': 'green'})
        ax = plot.draw('mu', 'k', datasets=['LR', 'Fisher'])
        first, second = self._contour_sets(ax)
        assert tuple(first.get_edgecolor()[0]) == to_rgba('green')
        assert tuple(second.get_edgecolor()[0]) == to_rgba('#5790FC')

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

    def test_an_unknown_element_is_refused(self):
        with pytest.raises(ValueError, match='unknown element'):
            self._pair().draw('mu', 'k', datasets=['LR', 'Fisher'],
                              elements='histogram')

    def test_a_selection_naming_an_undrawn_dataset_is_refused(self):
        with pytest.raises(ValueError, match='not being drawn'):
            self._pair().draw('mu', 'k', datasets=['LR', 'Fisher'],
                              elements={'run3': ('contour',)})

    def test_the_bestfit_markers_take_the_position_tint(self):
        ax = self._pair().draw('mu', 'k', datasets=['LR', 'Fisher'])
        stars = [ln for ln in ax.get_lines() if ln.get_marker() == '*']
        colors = [to_rgba(s.get_markerfacecolor()) for s in stars]
        assert colors == [to_rgba('#E9F1DF'), to_rgba('#ABC8FE')]

    def test_the_default_legend_shows_each_entry_once(self):
        ax = self._pair().draw('mu', 'k', datasets=['LR', 'Fisher'])
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert len(labels) == 3          # 1 sigma, 2 sigma, one bestfit
        assert len(set(labels)) == 3

    def test_scoped_labels_name_the_datasets_in_an_explicit_order(self):
        plot = self._pair(label_map={'LR.1_sigma': 'LR 1 sigma',
                                     'Fisher.1_sigma': 'Fisher 1 sigma'})
        ax = plot.draw('mu', 'k', datasets=['LR', 'Fisher'],
                       legend_order=['LR.1_sigma', 'Fisher.1_sigma'])
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels == ['LR 1 sigma', 'Fisher 1 sigma']

    def test_a_third_dataset_takes_the_third_position(self):
        plot = Likelihood2DPlot({'a': _nll(), 'b': _nll(0.4), 'c': _nll(0.8)})
        ax = plot.draw('mu', 'k', datasets=['a', 'b', 'c'])
        third = self._contour_sets(ax)[2]
        assert tuple(third.get_edgecolor()[0]) == to_rgba('#F89C20')

    def test_a_dataset_past_the_last_position_warns(self, capsys):
        plot = Likelihood2DPlot({f'd{i}': _nll(0.3 * i) for i in range(4)})
        plot.draw('mu', 'k', datasets=[f'd{i}' for i in range(4)])
        assert 'repeat the colors of the first' in capsys.readouterr().out

    def test_the_colored_positions_are_silent(self, capsys):
        plot = Likelihood2DPlot({'a': _nll(), 'b': _nll(0.4), 'c': _nll(0.8)})
        plot.draw('mu', 'k', datasets=['a', 'b', 'c'])
        assert 'repeat the colors' not in capsys.readouterr().out

    def test_a_dataset_named_like_a_position_is_refused(self):
        with pytest.raises(Exception, match='dataset'):
            Likelihood2DPlot({'dataset_2': _nll()})

    def test_a_lone_dataset_keeps_the_standard_identity(self):
        plot = Likelihood2DPlot({'only': _nll()})
        ax = plot.draw('mu', 'k', datasets=['only'])
        first = self._contour_sets(ax)[0]
        assert tuple(first.get_edgecolor()[0]) == to_rgba('#000000')
        assert first.get_linestyle()[0][1] is None
