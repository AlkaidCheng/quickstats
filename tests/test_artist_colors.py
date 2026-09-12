"""Tests for reading the visible identity color off a drawn artist."""
import matplotlib
matplotlib.use('Agg')

import pytest
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

from quickstats.plots.colors import is_transparent_color, select_visible_colors
from quickstats.plots.template import get_artist_colors, inherit_artist_colors, resolve_artist_color


@pytest.fixture
def ax():
    figure, axis = plt.subplots()
    yield axis
    plt.close(figure)


class TestDrawnArtists:
    """The color an artist reads as is the one it was drawn with, whichever
    attribute happens to carry it."""

    def test_a_line_reads_as_its_color(self, ax):
        line, = ax.plot([0, 1], [0, 1], color='red')
        assert to_hex(resolve_artist_color(line)) == to_hex('red')

    def test_a_marker_line_reads_as_its_marker_edge(self, ax):
        line, = ax.plot([0, 1], [0, 1], color='blue', marker='o',
                        markeredgecolor='green')
        assert to_hex(resolve_artist_color(line)) == to_hex('green')

    def test_a_step_histogram_reads_as_its_outline(self, ax):
        # a step histogram has a transparent face, so the face must not win
        _, _, patches = ax.hist([1, 2, 2, 3], bins=3, histtype='step',
                                color='purple')
        assert to_hex(resolve_artist_color(patches)) == to_hex('purple')

    def test_a_filled_histogram_reads_as_its_face(self, ax):
        _, _, patches = ax.hist([1, 2, 2, 3], bins=3, histtype='stepfilled',
                                facecolor='orange', edgecolor='none')
        assert to_hex(resolve_artist_color(patches)) == to_hex('orange')

    def test_an_errorbar_reads_through_its_line(self, ax):
        container = ax.errorbar([0, 1], [0, 1], yerr=[0.1, 0.1],
                                color='teal', marker='s')
        assert to_hex(resolve_artist_color(container)) == to_hex('teal')


class TestHandleShapes:
    """A draw call's return value is passed as it stands, whatever shape it
    has."""

    @pytest.mark.parametrize('container', [list, tuple],
                             ids=['list', 'tuple'])
    def test_a_sequence_is_read_from_its_first_entry(self, ax, container):
        line, = ax.plot([0, 1], [0, 1], color='red')
        other, = ax.plot([0, 1], [1, 0], color='blue')
        handle = container((line, other))
        assert to_hex(resolve_artist_color(handle)) == to_hex('red')

    def test_index_selects_a_collection_member(self, ax):
        collection = ax.scatter([0, 1], [0, 1], c=['red', 'blue'])
        assert to_hex(resolve_artist_color(collection)) == to_hex('red')
        assert to_hex(resolve_artist_color(collection, index=1)) \
            == to_hex('blue')
        assert resolve_artist_color(collection, index=9) is None

    def test_nothing_drawn_reads_as_nothing(self):
        # a domain that drew no single artist, such as a stacked histogram
        assert resolve_artist_color(None) is None
        assert resolve_artist_color([]) is None

    def test_a_non_artist_is_refused(self):
        with pytest.raises(TypeError, match='expected a matplotlib artist'):
            resolve_artist_color('text')
        with pytest.raises(TypeError, match='expected a matplotlib artist'):
            inherit_artist_colors({}, object())


class TestAdaptability:
    """The attribute order is the caller's to set when the default reading
    is not the one wanted."""

    def test_an_explicit_priority_overrides_the_default(self, ax):
        line, = ax.plot([0, 1], [0, 1], color='blue', marker='o',
                        markeredgecolor='green')
        assert to_hex(resolve_artist_color(line)) == to_hex('green')
        assert to_hex(resolve_artist_color(line, priority=('color',))) \
            == to_hex('blue')

    def test_an_unheld_attribute_reads_as_nothing(self, ax):
        line, = ax.plot([0, 1], [0, 1], color='red')
        assert resolve_artist_color(line, priority=('facecolor',)) is None

    def test_transparency_can_be_taken_at_face_value(self, ax):
        _, _, patches = ax.hist([1, 2, 2, 3], bins=3, histtype='step',
                                color='purple')
        # the face is transparent: skipped by default, returned when asked
        kept = resolve_artist_color(patches, priority=('facecolor',),
                                    skip_transparent=False)
        assert kept is not None and is_transparent_color(kept)
        assert resolve_artist_color(patches, priority=('facecolor',)) is None

    def test_an_artist_without_colors_reads_as_none(self, ax):
        assert get_artist_colors(ax.bar([], [])) == {}
        assert get_artist_colors(ax.bar([0], [1]), index=3) == {}
        with pytest.raises(TypeError, match='expected a matplotlib artist'):
            get_artist_colors('text')

    def test_skip_transparent_keeps_only_the_colors_that_show(self, ax):
        _, _, patches = ax.hist([1, 2, 2, 3], bins=3, histtype='step',
                                color='purple')
        colors = get_artist_colors(patches[0])
        assert is_transparent_color(colors['facecolor'])
        shown = get_artist_colors(patches[0], skip_transparent=True)
        assert set(shown) == {'edgecolor'}
        assert to_hex(shown['edgecolor']) == to_hex('purple')

    def test_a_collection_reads_as_its_face(self, ax):
        collection = ax.scatter([0, 1], [0, 1], c=['red', 'red'])
        assert to_hex(resolve_artist_color(collection)) == to_hex('red')


class TestTransparencyPredicate:
    """A color either is or is not transparent; anything that is not a
    color, None included, is refused rather than answered."""

    @pytest.mark.parametrize('color, expected', [
        pytest.param('#00000000', True, id='hex-alpha0'),
        pytest.param((1.0, 0.0, 0.0, 0.0), True, id='rgba-alpha0'),
        pytest.param('red', False, id='red'),
        pytest.param(None, ValueError, id='None'),
        pytest.param('not_a_color', ValueError, id='not_a_color'),
    ])
    def test_is_transparent_color(self, color, expected):
        if expected is ValueError:
            with pytest.raises(ValueError, match='Invalid color format'):
                is_transparent_color(color)
        else:
            assert is_transparent_color(color) is expected



class TestVisibleColors:
    """select_visible_colors keeps the entries whose color shows."""

    def test_transparent_and_unspecified_entries_are_left_out(self):
        colors = {'facecolor': '#00000000', 'edgecolor': 'k', 'color': None}
        assert select_visible_colors(colors) == {'edgecolor': 'k'}

    def test_a_value_that_is_not_a_color_is_left_out(self):
        assert select_visible_colors({'cmap': plt.get_cmap('viridis')}) == {}


class TestInheritedColors:
    """A styles dict takes the colors a drawn artist shows, except the ones
    it names itself; naming color takes none."""

    def test_the_unnamed_colors_are_taken(self, ax):
        line, = ax.plot([0, 1], [0, 1], color='blue', marker='o',
                        markerfacecolor='white', markeredgecolor='green')
        styles = {'markerfacecolor': 'red', 'linestyle': '--'}
        inherit_artist_colors(styles, line)
        assert to_hex(styles['color']) == to_hex('blue')
        assert to_hex(styles['markeredgecolor']) == to_hex('green')
        assert styles['markerfacecolor'] == 'red' and styles['linestyle'] == '--'

    def test_a_named_color_takes_nothing(self, ax):
        line, = ax.plot([0, 1], [0, 1], color='blue', marker='o', markeredgecolor='green')
        styles = {'color': 'red'}
        inherit_artist_colors(styles, line)
        assert styles == {'color': 'red'}

    def test_an_artist_without_colors_gives_none(self, ax):
        styles = {'alpha': 0.5}
        inherit_artist_colors(styles, ax.bar([], []))
        assert styles == {'alpha': 0.5}

    def test_a_transparent_color_is_not_inherited(self, ax):
        bar = ax.bar([0], [1])
        styles = {'alpha': 0.5}
        inherit_artist_colors(styles, bar)
        assert 'edgecolor' not in styles and 'facecolor' in styles
