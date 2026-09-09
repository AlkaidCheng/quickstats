"""Unit tests for quickstats.plots.masked_series.MaskedSeries."""
import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.lines import Line2D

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
        assert not series.has_mask
        assert not series.mask.any() and series.visible.all()
        assert series.runs() == [slice(0, 40)] and series.runs(masked=True) == []

    def test_a_range_masks_its_open_interval(self, xy):
        x, y = xy
        series = MaskedSeries(x, y, [4, 6])
        assert series.has_mask
        np.testing.assert_array_equal(series.mask, (x > 4) & (x < 6))

    def test_a_predicate_takes_x_and_y(self, xy):
        x, y = xy
        series = MaskedSeries(x, y, lambda x, y: y > 1.0)
        np.testing.assert_array_equal(series.mask, y > 1.0)

    def test_an_empty_mask_keeps_the_condition(self, xy):
        series = MaskedSeries(*xy, [100, 200])
        assert series.has_mask and not series.mask.any()
        assert series.runs(masked=True) == []

    def test_runs_and_their_bridging(self, xy):
        x, y = xy
        series = MaskedSeries(x, y, _two_windows)
        first, second = np.split(np.flatnonzero(series.mask), 2)
        assert series.runs(masked=True) == [slice(first[0], first[-1] + 1),
                                            slice(second[0], second[-1] + 1)]
        assert series.runs(masked=True, bridge=1) == [slice(first[0] - 1, first[-1] + 2),
                                                      slice(second[0] - 1, second[-1] + 2)]
        assert len(series.runs()) == 3
        # bridging clamps at the data edges
        assert MaskedSeries(x, y, [-1, 5]).runs(masked=True, bridge=1)[0].start == 0
        assert MaskedSeries(x, y, [5, 100]).runs(masked=True, bridge=1)[0].stop == len(x)

    def test_select_carries_the_errors(self, xy):
        x, y = xy
        series = MaskedSeries(x, y, [4, 6], xerr=0.1 * np.ones_like(x),
                              yerr=(0.1 * np.ones_like(x), 0.2 * np.ones_like(x)))
        xs, ys, xerr, yerr = series.select(series.visible)
        assert len(xs) == len(ys) == len(xerr) == len(yerr[0]) == len(yerr[1]) == series.visible.sum()
        assert MaskedSeries(x, y).select(slice(0, 3))[2:] == (None, None)


class TestDraw:

    def test_an_unmasked_series_draws_one_artist(self, ax, xy):
        series = MaskedSeries(*xy)
        assert isinstance(series.draw(ax, 'plot', {}), Line2D)
        assert isinstance(series.draw(ax, 'bar', {'width': 0.2}), BarContainer)
        assert isinstance(series.draw(ax, 'errorbar', {}), ErrorbarContainer)

    def test_an_unknown_artist_raises(self, ax, xy):
        with pytest.raises(ValueError, match='unsupported artist'):
            MaskedSeries(*xy).draw(ax, 'scatter', {})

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
        for line, run in zip(dashed, series.runs(masked=True, bridge=1)):
            assert line.get_xdata() == pytest.approx(x[run])

    def test_a_masked_curve_without_masked_styles_draws_the_visible_runs(self, ax, xy):
        handle = MaskedSeries(*xy, [4, 6]).draw(ax, 'plot', {})
        assert isinstance(handle, Line2D) and len(ax.lines) == 2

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

    def test_an_all_masked_bar_series_keeps_the_color(self, ax, xy):
        x, y = xy
        visible, masked = MaskedSeries(x, y, [-1, 11]).draw(ax, 'bar', {}, {})
        assert len(visible) == 0 and len(masked) == len(x)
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
        visible, masked = series.draw(ax, 'errorbar', {'fmt': 'o', 'label': 'A'},
                                      {'fmt': 'o', 'alpha': 0.4, 'label': 'A (masked)'})
        assert len(ax.containers) == 5
        assert to_hex(visible[0].get_color()) == to_hex(masked[0].get_color())
        assert masked[0].get_alpha() == 0.4
        assert len(masked[0].get_xdata()) == 4

        _, ax2 = plt.subplots()
        handle = series.draw(ax2, 'errorbar', {'fmt': 'o'})
        assert isinstance(handle, ErrorbarContainer) and len(ax2.containers) == 1
        assert len(handle[0].get_xdata()) == series.visible.sum()
