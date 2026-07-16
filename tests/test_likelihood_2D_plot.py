"""Tests for Likelihood2DPlot's reserved artist names."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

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
        assert list(plot.data_map) == [name]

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
