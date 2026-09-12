"""Tests of quickstats/plots/artists.py."""
import numpy as np
import pandas as pd
import pytest

from quickstats.plots import UpperLimit2DPlot
from quickstats.plots.artists import ErrorBand, GLOBAL_BASE, has_color_specification, inherit_style_colors


def make_limits(n=9, offset=0.0):
    x = np.linspace(1, 5, n)
    return pd.DataFrame({'m': x, '-2': x - 2 + offset, '-1': x - 1 + offset,
                         '0': x + offset, '1': x + 1 + offset,
                         '2': x + 2 + offset, 'obs': x + 0.5 + offset})


@pytest.fixture
def limits():
    return make_limits()


class TestArtistBaseStyles:
    """One parameter says what an artist's own styles merge onto: the global
    entry, another domain's entry in its place, or nothing."""

    @pytest.fixture
    def plot(self, limits):
        return UpperLimit2DPlot(limits, theory_func=lambda v: v * 2)

    def test_the_default_is_the_global_entry(self, plot):
        artist = ErrorBand(x=[1., 2.], y=[1., 2.])
        assert artist.base_domain is GLOBAL_BASE
        assert artist.select_base_styles(plot.styles, 'plot')[0] == \
            plot.styles['plot']

    def test_a_named_base_stands_in_for_the_global_one(self, plot):
        artist = ErrorBand(x=[1., 2.], y=[1., 2.], base_domain='curve')
        assert artist.select_base_styles(plot.styles, 'plot')[0] == \
            plot.styles['curve.plot']

    def test_no_base_leaves_the_styles_alone(self, plot):
        # nothing to merge onto: the artist's own styles are all there is
        artist = ErrorBand(x=[1., 2.], y=[1., 2.], base_domain=None)
        assert artist.select_base_styles(plot.styles, 'plot') == ()

    def test_no_base_still_reads_the_instance_entry(self, plot):
        # the artist's own name always addresses it; only the base is refused
        plot.styles['run2.plot'] = {'color': 'blue'}
        artist = ErrorBand(x=[1., 2.], y=[1., 2.], base_domain=None)
        assert artist.select_base_styles(plot.styles, 'plot', domain='run2') \
            == ({'color': 'blue'},)

    def test_the_instance_entry_layers_over_the_base(self, plot):
        artist = ErrorBand(x=[1., 2.], y=[1., 2.], base_domain='curve')
        plot.styles['run2.plot'] = {'color': 'blue'}
        base, instance = artist.select_base_styles(
            plot.styles, 'plot', domain='run2')
        assert base == {'color': 'darkred'}
        assert instance == {'color': 'blue'}


class TestColorSpecification:
    """A styles dict pins an artist's color when it names the color the
    artist reads as; a key coloring another component leaves it open."""

    def test_color_counts_for_every_artist(self):
        assert has_color_specification({'color': 'k'}, 'errorbar')
        assert has_color_specification({'c': 'k'}, 'text')
        assert has_color_specification({'color': 'k'})

    def test_a_component_color_is_not_a_specification(self):
        assert not has_color_specification({'ecolor': 'k'}, 'errorbar')
        assert not has_color_specification({'markersize': 3}, 'plot')
        assert not has_color_specification({}, 'fill_between')

    def test_the_identity_keys_of_the_artist_count(self):
        assert has_color_specification({'markeredgecolor': 'k'}, 'errorbar')
        assert has_color_specification({'facecolor': 'red'}, 'fill_between')
        assert has_color_specification({'colors': 'red'}, 'hlines')
        assert not has_color_specification({'facecolor': 'red'}, 'plot')

    def test_aliases_read_as_their_long_names(self):
        assert has_color_specification({'fc': 'red'}, 'bar')
        assert has_color_specification({'mec': 'k'}, 'plot')

    def test_without_an_artist_any_identity_key_counts(self):
        assert has_color_specification({'facecolor': 'red'})
        assert has_color_specification({'markerfacecolor': 'red'}, 'unregistered')
        assert not has_color_specification({'ecolor': 'red'})


class TestInheritedStyleColors:
    """A styles dict takes every color key another dict for the same artist
    names, except the ones it names itself under either spelling; naming
    color takes nothing."""

    def test_the_unnamed_colors_are_taken_in_the_source_spelling(self):
        styles = {'alpha': 0.5, 'ec': 'blue'}
        inherit_style_colors(styles, {'fc': 'red', 'edgecolor': 'black', 'mfc': 'white',
                                      'ecolor': 'gray', 'linewidth': 2})
        assert styles == {'alpha': 0.5, 'ec': 'blue', 'fc': 'red', 'mfc': 'white', 'ecolor': 'gray'}

    def test_a_named_color_takes_nothing(self):
        for styles in ({'color': 'green'}, {'c': 'green'}):
            inherit_style_colors(styles, {'facecolor': 'red', 'edgecolor': 'black'})
            assert len(styles) == 1

    def test_a_source_color_is_taken(self):
        styles = {'alpha': 0.5}
        inherit_style_colors(styles, {'c': 'red'})
        assert styles == {'alpha': 0.5, 'c': 'red'}
