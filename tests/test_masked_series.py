"""Unit tests for quickstats.plots.masked_series.MaskedSeries."""
import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.collections import PolyCollection
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.lines import Line2D

from quickstats.concepts import Histogram1D
from quickstats.plots.masked_series import MaskedSeries


@pytest.fixture
def ax():
    _, ax = plt.subplots()
    yield ax
    plt.close('all')


@pytest.fixture
def xy():
    x = np.linspace(0, 10, 40)
    return x, np.exp(-(x - 5) ** 2 / 2) + 0.5


def _two_windows(x, y):
    return ((x > 2) & (x < 3)) | ((x > 7) & (x < 8))


class TestMask:

    def test_no_condition_masks_nothing(self, xy):
        series = MaskedSeries(*xy)
        assert not series.is_masked()
        assert not series.masked.any() and series.visible.all()
        assert series.runs() == [slice(0, 40)] and series.runs(masked=True) == []

    def test_a_range_masks_its_open_interval(self, xy):
        x, y = xy
        series = MaskedSeries(x, y, [4, 6])
        assert series.is_masked()
        np.testing.assert_array_equal(series.masked, (x > 4) & (x < 6))

    def test_a_predicate_takes_x_and_y(self, xy):
        x, y = xy
        series = MaskedSeries(x, y, lambda x, y: y > 1.0)
        np.testing.assert_array_equal(series.masked, y > 1.0)

    def test_the_flags_themselves(self, xy):
        x, y = xy
        flags = x > 5
        np.testing.assert_array_equal(MaskedSeries(x, y, flags).masked, flags)

    def test_an_empty_mask_keeps_the_condition(self, xy):
        series = MaskedSeries(*xy, [100, 200])
        assert series.is_masked() and not series.masked.any()
        assert series.runs(masked=True) == []

    def test_runs(self, xy):
        x, y = xy
        series = MaskedSeries(x, y, _two_windows)
        first, second = np.split(np.flatnonzero(series.masked), 2)
        assert series.runs(masked=True) == [slice(first[0], first[-1] + 1),
                                            slice(second[0], second[-1] + 1)]
        assert len(series.runs()) == 3

    def test_a_strip_meets_its_neighbours_at_the_bin_edges(self, xy):
        """A run's strip adds the point on the bin edge towards each
        neighbouring run, interpolated between the two points; the ends of
        the series are not extended."""
        x, y = xy
        series = MaskedSeries(x, y, _two_windows)
        run = series.runs(masked=True)[0]
        sx, sy, low, high, points = series.strip(run)
        assert sx[1:-1] == pytest.approx(x[run]) and points.tolist() == list(range(1, sx.size - 1))
        assert sx[0] == pytest.approx((x[run.start - 1] + x[run.start]) / 2)
        assert sy[0] == pytest.approx((y[run.start - 1] + y[run.start]) / 2)
        assert sx[-1] == pytest.approx((x[run.stop - 1] + x[run.stop]) / 2)
        assert low[0] == pytest.approx(sy[0]) and high[-1] == pytest.approx(sy[-1])
        first = series.runs()[0]
        sx, _, _, _, points = series.strip(first)
        assert sx[0] == x[0] and points[0] == 0 and sx.size == first.stop + 1

    def test_a_single_point_series_draws_without_edges(self, ax):
        series = MaskedSeries([1.0], [1.0])
        assert series.edges is None
        assert isinstance(series.draw(ax, 'plot', {}), Line2D)
        assert isinstance(series.draw(ax, 'errorbar', {}), ErrorbarContainer)
        assert isinstance(series.draw(ax, 'fill_between', {}), PolyCollection)

    def test_a_selection_is_a_series_and_a_slice_keeps_its_edges(self, xy):
        x, y = xy
        series = MaskedSeries(x, y, [4, 6], xerr=0.1 * np.ones_like(x),
                              yerr=(0.1 * np.ones_like(x), 0.2 * np.ones_like(x)))
        part = series[series.visible]
        assert isinstance(part, MaskedSeries) and part.size == series.visible.sum()
        assert part.xerr[0].size == part.yerr_raw[1].size == part.size
        assert part.edges is None and not part.masked.any()
        sliced = series[2:5]
        assert sliced.edges == pytest.approx(series.edges[2:6])
        assert series.copy().edges == pytest.approx(series.edges)
        assert MaskedSeries(x, y)[0:3].xerr is None


class TestDraw:

    def test_an_unmasked_series_draws_one_artist(self, ax, xy):
        series = MaskedSeries(*xy)
        assert isinstance(series.draw(ax, 'plot', {}), Line2D)
        assert isinstance(series.draw(ax, 'bar', {'width': 0.2}), BarContainer)
        assert isinstance(series.draw(ax, 'errorbar', {}), ErrorbarContainer)

    def test_an_unknown_artist_raises(self, ax, xy):
        with pytest.raises(ValueError, match='unsupported artist'):
            MaskedSeries(*xy).draw(ax, 'scatter', {})

    def test_error_boxes_span_the_band_one_bin_wide(self, ax):
        series = MaskedSeries([0.5, 1.5, 2.5], [1.0, 2.0, 3.0], yerr=([0.1, 0.2, 0.3], [0.2, 0.4, 0.6]),
                              edges=[0, 1, 2, 3])
        boxes = series.draw(ax, 'error_box', {'alpha': 0.3})
        assert isinstance(boxes, BarContainer) and len(boxes) == 3
        assert [box.get_height() for box in boxes] == pytest.approx([0.3, 0.6, 0.9])
        assert [box.get_y() for box in boxes] == pytest.approx([0.9, 1.8, 2.7])
        assert [box.get_width() for box in boxes] == pytest.approx([1.0, 1.0, 1.0])
        narrow = series.draw(ax, 'error_box', {'width': 0.5})
        assert [box.get_width() for box in narrow] == pytest.approx([0.5] * 3)

    def test_masked_error_boxes_follow_the_visible_boxes(self, ax):
        series = MaskedSeries([0.5, 1.5, 2.5, 3.5], [1.0, 2.0, 3.0, 4.0], [1.0, 3.0], yerr=0.5)
        visible, masked = series.draw(ax, 'error_box', {'alpha': 0.3}, {'alpha': 0.3, 'hatch': '//'})
        assert len(visible) == 2 and len(masked) == 2
        assert masked[0].get_facecolor()[:3] == pytest.approx(visible[0].get_facecolor()[:3])
        assert masked[0].get_hatch() == '//' and [box.get_x() for box in masked] == pytest.approx([1.0, 2.0])
        assert isinstance(series.draw(ax, 'error_box', {'alpha': 0.3}), BarContainer)

    def test_a_masked_curve_draws_per_run(self, ax, xy):
        x, y = xy
        series = MaskedSeries(x, y, _two_windows)
        visible, masked = series.draw(ax, 'plot', {'label': 'A'},
                                      {'linestyle': '--', 'label': 'A (masked)'})
        solid = [line for line in ax.lines if line.get_linestyle() == '-']
        dashed = [line for line in ax.lines if line.get_linestyle() == '--']
        assert (len(solid), len(dashed)) == (3, 2)
        assert visible is solid[0] and masked is dashed[0]
        assert len({to_hex(line.get_color()) for line in ax.lines}) == 1
        assert [line.get_label() for line in solid + dashed][:1] == ['A']
        assert masked.get_label() == 'A (masked)'
        assert dashed[1].get_label().startswith('_')
        for line, run in zip(dashed, series.runs(masked=True)):
            # the dashed segment runs from bin edge to bin edge around its points
            assert line.get_xdata()[1:-1] == pytest.approx(x[run])
            assert line.get_xdata()[0] == pytest.approx((x[run.start - 1] + x[run.start]) / 2)
            assert line.get_xdata()[-1] == pytest.approx((x[run.stop - 1] + x[run.stop]) / 2)
        # the visible curve meets it there
        assert solid[0].get_xdata()[-1] == pytest.approx(dashed[0].get_xdata()[0])
        assert solid[0].get_markevery() == list(range(solid[0].get_xdata().size - 1))

    def test_a_masked_curve_without_masked_styles_leaves_a_gap(self, ax, xy):
        x, y = xy
        handle = MaskedSeries(x, y, [4, 6]).draw(ax, 'plot', {})
        assert isinstance(handle, Line2D) and len(ax.lines) == 2
        assert sum(len(line.get_markevery()) for line in ax.lines) == (~((x > 4) & (x < 6))).sum()

    def test_markers_without_a_line_draw_the_points_as_one_artist_each(self, ax, xy):
        x, y = xy
        visible, masked = MaskedSeries(x, y, [4, 6]).draw(
            ax, 'plot', {'marker': 'o', 'linestyle': 'none'}, {'alpha': 0.5})
        assert len(ax.lines) == 2
        masked_points = (x > 4) & (x < 6)
        assert visible.get_xdata() == pytest.approx(x[~masked_points])
        assert masked.get_xdata() == pytest.approx(x[masked_points])
        assert masked.get_alpha() == 0.5 and to_hex(masked.get_color()) == to_hex(visible.get_color())

    def test_a_mask_leaving_no_masked_run_gives_the_visible_handle_alone(self, ax, xy):
        x, y = xy
        for artist, styles in (('plot', {}), ('bar', {'width': 0.2}), ('errorbar', {})):
            handle = MaskedSeries(x, y, [100, 200]).draw(ax, artist, styles, dict(styles, alpha=0.5))
            assert type(handle) is not tuple
        # the curve and the error-bar data line; the bar and error-bar containers
        assert len(ax.lines) == 2 and len(ax.containers) == 2

    def test_masked_bars_share_one_color(self, ax, xy):
        x, y = xy
        series = MaskedSeries(x, y, [4, 6])
        visible, masked = series.draw(ax, 'bar', {'width': 0.2}, {'width': 0.2, 'alpha': 0.5})
        assert len(visible) + len(masked) == len(x)
        assert visible[0].get_facecolor()[:3] == masked[0].get_facecolor()[:3]
        assert masked[0].get_alpha() == 0.5
        # the next bar draw takes the following cycle slot, not the third
        following = ax.bar([0], [1])
        cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
        assert to_hex(following[0].get_facecolor()) == cycle[1]

    def test_masked_bars_do_not_inherit_a_transparent_edge(self, ax, xy):
        """The visible bars' transparent edge is no color; under the masked
        alpha it would otherwise show as a half-visible black edge."""
        x, y = xy
        visible, masked = MaskedSeries(x, y, [4, 6]).draw(
            ax, 'bar', {'width': 0.2}, {'width': 0.2, 'alpha': 0.5})
        assert visible[0].get_edgecolor()[3] == 0
        assert masked[0].get_edgecolor()[3] == 0

    def test_bars_with_an_edge_color_only_still_take_one_slot(self, ax, xy):
        x, y = xy
        visible, masked = MaskedSeries(x, y, [4, 6]).draw(
            ax, 'bar', {'width': 0.2, 'edgecolor': 'black'}, {'width': 0.2, 'edgecolor': 'black'})
        assert visible[0].get_facecolor()[:3] == masked[0].get_facecolor()[:3]
        assert to_hex(masked[0].get_edgecolor()) == '#000000'
        cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
        assert to_hex(ax.bar([0], [1])[0].get_facecolor()) == cycle[1]

    def test_error_bars_keep_their_component_colors_across_runs(self, ax, xy):
        x, y = xy
        styles = {'marker': 'o', 'markerfacecolor': 'red', 'ecolor': 'green', 'label': 'A'}
        visible, masked = MaskedSeries(x, y, _two_windows, yerr=0.1 * np.ones_like(x)).draw(
            ax, 'errorbar', styles, {'alpha': 0.4})
        containers = ax.containers
        assert len(containers) == 5
        assert len({to_hex(c[0].get_color()) for c in containers}) == 1
        assert all(to_hex(c[0].get_markerfacecolor()) == '#ff0000' for c in containers[:3])
        assert all(to_hex(c[2][0].get_edgecolor()[0]) == '#008000' for c in containers[:3])
        assert [c.get_label() for c in containers][:1] == ['A']
        assert all(c.get_label().startswith('_') for c in containers[1:3])

    def test_an_all_masked_bar_series_takes_the_colors_the_visible_styles_name(self, ax, xy):
        """With no visible bar there is no drawn color to follow: the visible
        part is an empty container and the masked bars take the colors the
        visible styles name, keeping the ones they name themselves."""
        x, y = xy
        series = MaskedSeries(x, y, [-1, 11])
        visible, masked = series.draw(ax, 'bar', {'color': 'red'}, {'alpha': 0.5})
        assert len(visible) == 0 and len(masked) == len(x)
        assert to_hex(masked[0].get_facecolor()) == '#ff0000' and masked[0].get_alpha() == 0.5
        _, masked = series.draw(ax, 'bar', {'fc': 'red', 'edgecolor': 'black'}, {'ec': 'blue'})
        assert to_hex(masked[0].get_facecolor()) == '#ff0000'
        assert to_hex(masked[0].get_edgecolor()) == '#0000ff'
        _, masked = series.draw(ax, 'bar', {'facecolor': 'red'}, {'color': 'green'})
        assert to_hex(masked[0].get_facecolor()) == '#008000'
        _, masked = series.draw(ax, 'bar', {}, {})
        assert masked[0].get_facecolor()[3] > 0

    @pytest.mark.parametrize('artist, styles, masked_styles, read', [
        ('plot', {}, {'linestyle': '--'},
         lambda h: h.get_color()),
        ('bar', {'width': 0.2}, {'width': 0.2},
         lambda h: h[0].get_facecolor()),
        ('errorbar', {'fmt': 'o'}, {'fmt': 'o'},
         lambda h: h[0].get_color()),
    ])
    def test_an_explicit_masked_color_wins_over_the_visible_one(
            self, ax, xy, artist, styles, masked_styles, read):
        """The masked part follows the visible color, unless its styles name
        one of their own."""
        x, y = xy
        series = MaskedSeries(x, y, [4, 6], yerr=0.1 * np.ones_like(x))
        visible, masked = series.draw(ax, artist, styles, dict(masked_styles, color='red'))
        assert to_hex(read(masked)) == '#ff0000'
        assert to_hex(read(visible)) != '#ff0000'

        _, ax2 = plt.subplots()
        visible, masked = series.draw(ax2, artist, styles, masked_styles)
        assert to_hex(read(masked)) == to_hex(read(visible))

    def test_masked_error_bars_draw_per_run_or_skip_the_masked_points(self, ax, xy):
        x, y = xy
        yerr = 0.1 * np.ones_like(x)
        series = MaskedSeries(x, y, _two_windows, yerr=yerr)
        visible, masked = series.draw(ax, 'errorbar', {'marker': 'o', 'linestyle': '-', 'label': 'A'},
                                      {'alpha': 0.4, 'label': 'A (masked)'})
        assert len(ax.containers) == 5
        assert to_hex(visible[0].get_color()) == to_hex(masked[0].get_color())
        assert masked[0].get_alpha() == 0.4
        # four masked points and the two bin-edge ends of the dashed line
        assert len(masked[0].get_xdata()) == 6 and len(masked[0].get_markevery()) == 4

        _, ax2 = plt.subplots()
        handle = series.draw(ax2, 'errorbar', {'marker': 'o', 'linestyle': 'none'})
        assert isinstance(handle, ErrorbarContainer) and len(ax2.containers) == 1
        assert len(handle[0].get_xdata()) == series.visible.sum()


def _histogram(content, mask=None, errors=None):
    content = np.asarray(content, dtype=float)
    histogram = Histogram1D(bin_content=content, bin_edges=np.arange(content.size + 1, dtype=float),
                            bin_errors=errors, error_mode='sumw2')
    if mask is not None:
        histogram.mask(mask)
    return histogram


class TestHistogramSeries:
    """A series built from a Histogram1D: its mask and masked content, a
    condition overriding them, its edges and the change-over of its runs."""

    def test_an_unmasked_histogram_has_no_mask(self):
        series = MaskedSeries.from_histogram(_histogram([1, 2, 3]))
        assert not series.is_masked() and series.visible.all()
        assert series.edges == pytest.approx([0, 1, 2, 3])

    def test_a_masked_histogram_stays_masked(self):
        histogram = _histogram([1, 2, 3, 4], mask=[0.9, 2.6], errors=[0.1, 0.2, 0.3, 0.4])
        series = MaskedSeries.from_histogram(histogram, xerr=True)
        assert series.is_masked()
        np.testing.assert_array_equal(series.masked, [False, True, True, False])
        # the blinded bins stay blinded: zero content and errors, as given
        assert series.y_raw == pytest.approx([1, 0, 0, 4])
        assert series.yerr_raw[0] == pytest.approx([0.1, 0, 0, 0.4])
        assert series.xerr[0] == pytest.approx([0.5] * 4) and series.xerr[1] == pytest.approx([0.5] * 4)
        assert MaskedSeries.from_histogram(histogram, yerr=False).yerr is None

    def test_a_condition_overrides_the_histogram_mask_and_warns(self, capsys):
        histogram = _histogram([1, 2, 3, 4], mask=[0.9, 2.6], errors=[0.1, 0.2, 0.3, 0.4])
        series = MaskedSeries.from_histogram(histogram, condition=[2.4, 4.1])
        assert 'masked already' in capsys.readouterr().out
        np.testing.assert_array_equal(series.masked, [False, False, True, True])
        assert series.y_raw == pytest.approx([1, 2, 3, 4])
        assert series.yerr_raw[0] == pytest.approx([0.1, 0.2, 0.3, 0.4])
        # no warning without a mask on the histogram
        series = MaskedSeries.from_histogram(_histogram([1, 2, 3, 4]), condition=[2.4, 4.1])
        assert capsys.readouterr().out == ''
        np.testing.assert_array_equal(series.masked, [False, False, True, True])

    def test_the_points_are_checked_and_sorted(self):
        with pytest.raises(ValueError, match='shape of x'):
            MaskedSeries([0, 1, 2], [0, 1])
        with pytest.raises(ValueError, match='duplicates'):
            MaskedSeries([0, 1, 1], [0, 1, 2])
        with pytest.raises(ValueError, match='shape of x'):
            MaskedSeries([0, 1], [0, 1], [True])
        series = MaskedSeries([2.5, 0.5, 1.5], [2, 0, 1], edges=[0, 1, 2, 3])
        assert series.x == pytest.approx([0.5, 1.5, 2.5]) and series.y_raw == pytest.approx([0, 1, 2])

    def test_given_edges_must_bound_the_points(self):
        with pytest.raises(ValueError, match='one more than the 2 points, got 2'):
            MaskedSeries([0.5, 1.5], [0, 1], edges=[0, 1])
        with pytest.raises(ValueError, match='edges must be strictly increasing'):
            MaskedSeries([0.5, 1.5], [0, 1], edges=[0, 2, 1])
        with pytest.raises(ValueError, match='do not match x'):
            MaskedSeries([0.5, 1.5], [0, 1], edges=[0, 1, 3])
        series = MaskedSeries([0.5, 2.0], [0, 1], edges=[0, 1, 3])
        assert series.edges == pytest.approx([0, 1, 3])

    def test_edges_are_deduced_from_the_points(self):
        assert MaskedSeries([0.5, 1.5, 2.5], [0, 1, 2]).edges == pytest.approx([0, 1, 2, 3])
        assert MaskedSeries([0.5, 2.0, 4.5], [0, 1, 2]).edges == pytest.approx([-0.25, 1.25, 3.25, 5.75])
        assert MaskedSeries([1.0], [1.0]).edges is None

    def test_fully_masked_means_no_visible_point(self):
        x = np.arange(0.5, 6.0)
        assert not MaskedSeries(x, x).fully_masked
        assert MaskedSeries(x, x, [-1, 7]).fully_masked
        assert not MaskedSeries(x, x, [True, True, False, True, True, True]).fully_masked

    def test_a_strip_of_a_histogram_stops_at_the_bin_edges(self):
        series = MaskedSeries.from_histogram(_histogram([1, 2, 3, 4], mask=[1.4, 3.6]))
        run = series.runs(masked=True)[0]
        assert series[run].x == pytest.approx([1.5, 2.5, 3.5])
        x, y, _, _, points = series.strip(run)
        # extended onto the edge at 1.0 towards the visible bin, not past the
        # last bin; the masked bins carry their masked (zero) content
        assert x == pytest.approx([1.0, 1.5, 2.5, 3.5]) and y == pytest.approx([0.5, 0, 0, 0])
        assert points.tolist() == [1, 2, 3]

    def test_error_bars_change_over_at_the_bin_edges(self, ax):
        series = MaskedSeries.from_histogram(
            _histogram(np.arange(1, 9), mask=[2.4, 5.6], errors=np.full(8, 0.5)))
        visible, masked = series.draw(ax, 'errorbar', {'marker': 'o', 'linestyle': '-'},
                                      {'linestyle': '--'})
        assert visible[0].get_xdata() == pytest.approx([0.5, 1.5, 2.0])
        assert visible[0].get_ydata() == pytest.approx([1.0, 2.0, 1.0])
        assert visible[0].get_markevery() == [0, 1]
        # the masked bins are blinded: the dashed line meets the edges from zero
        assert masked[0].get_xdata() == pytest.approx([2.0, 2.5, 3.5, 4.5, 5.5, 6.0])
        assert masked[0].get_ydata() == pytest.approx([1.0, 0.0, 0.0, 0.0, 0.0, 3.5])
        # the error bars sit on the bins only
        segments = visible[2][0].get_segments()
        assert [segment[0][0] for segment in segments] == pytest.approx([0.5, 1.5])
        assert segments[0][1][1] - segments[0][0][1] == pytest.approx(1.0)

    def test_a_curve_changes_over_at_the_bin_edges(self, ax):
        series = MaskedSeries.from_histogram(_histogram(np.arange(1, 9), mask=[2.4, 5.6]))
        _, masked = series.draw(ax, 'plot', {}, {'linestyle': '--'})
        assert masked.get_xdata() == pytest.approx([2.0, 2.5, 3.5, 4.5, 5.5, 6.0])

    def test_a_single_point_run_spans_its_bin(self, ax):
        x = np.arange(0.5, 6.0)
        series = MaskedSeries(x, x, [True, True, False, True, True, False])
        visible, masked = series.draw(ax, 'errorbar', {'marker': 'o'}, {'linestyle': '--'})
        assert visible[0].get_xdata() == pytest.approx([2.0, 2.5, 3.0])
        assert visible[0].get_markevery() == [1]
        assert masked[0].get_xdata() == pytest.approx([0.5, 1.5, 2.0])
        band = series.draw(ax, 'fill_between', {})
        assert band.get_paths()[0].vertices[:, 0].min() == pytest.approx(2.0)
        assert band.get_paths()[0].vertices[:, 0].max() == pytest.approx(3.0)

    def test_the_band_covers_the_visible_bins_and_stops_at_the_masked_edge(self, ax):
        histogram = _histogram(np.arange(1, 9), mask=[2.4, 5.6], errors=np.full(8, 0.5))
        series = MaskedSeries.from_histogram(histogram)
        handle = series.draw(ax, 'fill_between', {'alpha': 0.3})
        assert isinstance(handle, PolyCollection) and len(ax.collections) == 2
        first = ax.collections[0].get_paths()[0].vertices
        # from the first bin center, as unmasked, to the edge of the masked
        # bins, where the band closes in towards the blinded (zero) bin
        assert first[:, 0].min() == pytest.approx(0.5) and first[:, 0].max() == pytest.approx(2.0)
        assert first[:, 1].min() == pytest.approx(0.5) and first[:, 1].max() == pytest.approx(2.5)
        assert ax.collections[1].get_facecolor()[0] == pytest.approx(ax.collections[0].get_facecolor()[0])

    def test_a_band_in_masked_styles_covers_the_masked_bins(self, ax):
        histogram = _histogram(np.arange(1, 9), mask=[2.4, 5.6], errors=np.full(8, 0.5))
        visible, masked = MaskedSeries.from_histogram(histogram).draw(
            ax, 'fill_between', {'alpha': 0.3}, {'alpha': 0.1})
        vertices = masked.get_paths()[0].vertices
        assert vertices[:, 0].min() == pytest.approx(2.0) and vertices[:, 0].max() == pytest.approx(6.0)
        assert masked.get_alpha() == 0.1
        assert masked.get_facecolor()[0][:3] == pytest.approx(visible.get_facecolor()[0][:3])

    def test_the_band_without_errors_collapses_onto_the_values(self, ax):
        series = MaskedSeries([0, 1, 2], [1, 2, 3])
        low, high = series.y_bounds
        assert low == pytest.approx([1, 2, 3]) and high == pytest.approx([1, 2, 3])
        assert isinstance(series.draw(ax, 'fill_between', {}), PolyCollection)
