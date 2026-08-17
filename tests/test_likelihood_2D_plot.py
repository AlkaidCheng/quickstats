"""Tests for Likelihood2DPlot's reserved artist names."""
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
    """A level's colour is keyed by the artist drawing it, so an artist name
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

    def test_the_rejected_name_is_the_one_that_misresolved(self, nll):
        # a target named 'contour' spelled the line artist's key when asking
        # for its own fill colour, and took the line's colour for its fill
        plot = Likelihood2DPlot({'ds': nll})
        assert Likelihood2DPlot.COLOR_MAP['contour.1_sigma'] != \
            Likelihood2DPlot.COLOR_MAP['contourf.1_sigma']
        assert level_color(plot, 'contour', 'contourf') == \
            Likelihood2DPlot.COLOR_MAP['contour.1_sigma']


class TestColorPrecedenceIsUnchanged:
    """The lookup order is not the defect and must stay: a caller's
    target-scoped colour outranks the class's artist default."""

    def test_a_target_scoped_color_beats_the_artist_default(self, nll):
        plot = Likelihood2DPlot({'ds': nll}, color_map={'ds.1_sigma': 'red'})
        assert level_color(plot, 'ds', 'contourf') == 'red'

    def test_a_target_and_artist_scoped_color_beats_both(self, nll):
        plot = Likelihood2DPlot({'ds': nll},
                                color_map={'ds.1_sigma': 'red',
                                           'ds.contourf.1_sigma': 'blue'})
        assert level_color(plot, 'ds', 'contourf') == 'blue'

    @pytest.mark.parametrize('artist,key', [
        ('contour', 'contour.1_sigma'), ('contourf', 'contourf.1_sigma')])
    def test_the_artist_defaults_still_resolve(self, nll, artist, key):
        plot = Likelihood2DPlot({'ds': nll})
        assert level_color(plot, 'ds', artist) == \
            Likelihood2DPlot.COLOR_MAP[key]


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
        plot.draw('mu', 'k', sigma_levels=None, draw_colormesh=True)
        assert plot.get_handle('pcm') is not None

    def test_a_single_sigma_level_fills(self, nll):
        plot = Likelihood2DPlot(nll)
        plot.draw('mu', 'k', draw_contour=False, draw_contourf=True,
                  sigma_levels=(1,))
        handle = plot.get_handle('contourf')
        assert handle.levels[0] == pytest.approx(sigma_to_chi2(1, k=2))
        assert np.isinf(handle.levels[-1])

    def test_the_single_level_fill_keeps_the_level_color(self, nll):
        plot = Likelihood2DPlot(nll)
        plot.draw('mu', 'k', draw_contour=False, draw_contourf=True,
                  sigma_levels=(1,))
        facecolors = plot.get_handle('contourf').get_facecolor()
        # the fill keeps the 1-sigma color at the styles alpha; the band
        # closing the level at +inf stays invisible
        assert tuple(facecolors[0]) == pytest.approx(
            to_rgba(Likelihood2DPlot.COLOR_MAP['contourf.1_sigma'], 0.5))
        assert facecolors[-1][-1] == 0.0

    def test_two_levels_are_untouched(self, nll):
        plot = Likelihood2DPlot(nll)
        plot.draw('mu', 'k', draw_contour=False, draw_contourf=True)
        handle = plot.get_handle('contourf')
        assert len(handle.levels) == 2
        assert np.isfinite(handle.levels).all()
        assert handle.get_alpha() == 0.5

    def test_a_user_color_fills_the_single_level(self, nll):
        plot = Likelihood2DPlot(nll, styles={'contourf': {'colors': ['red']}})
        plot.draw('mu', 'k', draw_contour=False, draw_contourf=True,
                  sigma_levels=(1,))
        facecolors = plot.get_handle('contourf').get_facecolor()
        assert tuple(facecolors[0]) == pytest.approx(to_rgba('red', 0.5))
        assert facecolors[-1][-1] == 0.0

    def test_extra_user_colors_never_paint_the_closing_band(self, nll):
        # the artificial [level, +inf) band covers everything outside the
        # contour; a second user color must not end up on it
        plot = Likelihood2DPlot(
            nll, styles={'contourf': {'colors': ['red', 'green']}})
        plot.draw('mu', 'k', draw_contour=False, draw_contourf=True,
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
        ax = plot.draw('mu', 'k', draw_colormesh=True, **draw_kwargs)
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
