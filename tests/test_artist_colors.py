"""Tests for reading the visible identity color off a drawn artist."""
import matplotlib
matplotlib.use('Agg')

import pytest
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

from quickstats.plots.colors import is_transparent_color
from quickstats.plots.template import (
    resolve_artist_color,
    DEFAULT_IDENTITY_COLOR_PRIORITY,
)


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

    def test_a_list_is_read_from_its_first_entry(self, ax):
        _, _, patches = ax.hist([1, 2, 2, 3], bins=3, histtype='step',
                                color='crimson')
        assert (resolve_artist_color(list(patches))
                == resolve_artist_color(patches[0]))

    def test_a_tuple_is_read_from_its_first_entry(self, ax):
        line, = ax.plot([0, 1], [0, 1], color='red')
        other, = ax.plot([0, 1], [1, 0], color='blue')
        assert to_hex(resolve_artist_color((line, other))) == to_hex('red')

    def test_nothing_drawn_reads_as_nothing(self):
        # a domain that drew no single artist, such as a stacked histogram
        assert resolve_artist_color(None) is None
        assert resolve_artist_color([]) is None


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

    def test_the_generic_order_is_used_for_an_unlisted_type(self, ax):
        collection = ax.scatter([0, 1], [0, 1], c=['red', 'red'])
        assert 'color' in DEFAULT_IDENTITY_COLOR_PRIORITY
        assert resolve_artist_color(collection) is not None


class TestTransparencyPredicate:
    """A color either is or is not transparent; anything that is not a
    color, None included, is refused rather than answered."""

    def test_alpha_zero_is_transparent(self):
        assert is_transparent_color('#00000000')
        assert is_transparent_color((1.0, 0.0, 0.0, 0.0))

    def test_an_opaque_color_is_not(self):
        assert not is_transparent_color('red')

    @pytest.mark.parametrize('not_a_color', [None, 'not_a_color'])
    def test_a_non_color_is_refused(self, not_a_color):
        with pytest.raises(ValueError, match='Invalid color format'):
            is_transparent_color(not_a_color)


class TestBandMatchingALine:
    """The use the utility exists for: an artist that must match another
    one is matched against what was drawn, not against what was asked for,
    since a cycle or colormap only resolves at draw time."""

    def test_a_band_matches_a_cycled_line(self, ax):
        # nothing names the color; it comes from the cycle at draw time
        line, = ax.plot([0, 1], [0, 1])
        color = resolve_artist_color(line)
        band = ax.fill_between([0, 1], [0, 0], [1, 1], color=color)
        assert to_hex(band.get_facecolor()[0]) == to_hex(line.get_color())
