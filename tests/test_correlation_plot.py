"""Tests for CorrelationPlot's style routing."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from quickstats.plots import CorrelationPlot


@pytest.fixture
def data():
    values = np.corrcoef(np.random.default_rng(0).normal(size=(4, 50)))
    return pd.DataFrame(values, columns=list('abcd'), index=list('abcd'))


@pytest.fixture
def corr():
    return pd.DataFrame(
        np.array([[1.0, -0.4, 0.2],
                  [-0.4, 1.0, 0.6],
                  [0.2, 0.6, 1.0]]),
        columns=['a', 'b', 'c'], index=['a', 'b', 'c'],
    )


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


class TestColorbarStyles:
    """The colorbar axes is derived at the draw site and assigned on the
    styles copy, so a user 'colorbar' entry never collides."""

    def test_a_user_cax_does_not_collide(self, data):
        plot = CorrelationPlot(data, styles={'colorbar': {'cax': None}})
        plot.draw(draw_colorbar=True)
        # the derived divider axes wins: the figure holds matrix + colorbar
        assert len(plot.figure.axes) == 2

    def test_the_default_colorbar_renders(self, data):
        plot = CorrelationPlot(data)
        plot.draw(draw_colorbar=True)
        assert len(plot.figure.axes) == 2


class TestMatshowRange:
    """The color range flows through the 'matshow' styles entry; the draw
    arguments are sentinels that override it only when given."""

    def test_default_range(self, corr):
        ax = CorrelationPlot(corr).draw()
        assert ax.images[0].get_clim() == (-1.0, 1.0)

    def test_user_styles_range(self, corr):
        plot = CorrelationPlot(corr, styles={'matshow': {'vmin': 0.0, 'vmax': 0.5}})
        ax = plot.draw()
        assert ax.images[0].get_clim() == (0.0, 0.5)

    def test_user_styles_norm(self, corr):
        plot = CorrelationPlot(
            corr, styles={'matshow': {'norm': Normalize(-0.5, 0.5)}})
        ax = plot.draw()
        assert ax.images[0].get_clim() == (-0.5, 0.5)

    def test_draw_arguments_override_styles(self, corr):
        plot = CorrelationPlot(corr, styles={'matshow': {'vmin': 0.0, 'vmax': 0.5}})
        ax = plot.draw(vmin=-2.0, vmax=2.0)
        assert ax.images[0].get_clim() == (-2.0, 2.0)

    def test_norm_argument_drops_the_plain_limits(self, corr):
        ax = CorrelationPlot(corr).draw(norm=Normalize(-0.5, 0.5))
        assert ax.images[0].get_clim() == (-0.5, 0.5)


class TestTickLength:
    """The invisible ticks are the 'axis' styles declaration, so a user
    override reaches the render."""

    def test_default_ticks_invisible(self, corr):
        ax = CorrelationPlot(corr).draw()
        for tick in ax.xaxis.get_major_ticks() + ax.yaxis.get_major_ticks():
            assert tick.tick1line.get_markersize() == 0

    def test_user_tick_length_override(self, corr):
        plot = CorrelationPlot(corr, styles={'axis': {'major_length': 5}})
        ax = plot.draw()
        assert ax.xaxis.get_major_ticks()[0].tick1line.get_markersize() == 5
        assert ax.yaxis.get_major_ticks()[0].tick1line.get_markersize() == 5


def colorbar_axes(ax):
    fig = ax.figure
    fig.canvas.draw()
    caxs = [axes for axes in fig.axes if axes is not ax]
    assert len(caxs) == 1
    return caxs[0]


class TestColorbarAxesStyles:
    """The colorbar-axes geometry is a styles entry ('axis_divider'), not a
    config value, so it rides the standard styles surface."""

    def test_the_default_geometry_in_inches(self, corr):
        ax = CorrelationPlot(corr).draw(draw_colorbar=True)
        cax = colorbar_axes(ax)
        width, height = ax.figure.get_size_inches()
        matrix, strip = ax.get_position(), cax.get_position()
        # the default strip: 0.05 in from the matrix, 5% of its width,
        # spanning its full height
        assert (strip.x0 - matrix.x1) * width == pytest.approx(0.05, abs=1e-6)
        assert strip.width * width == pytest.approx(
            0.05 * matrix.width * width, abs=1e-6)
        assert strip.y0 == pytest.approx(matrix.y0, abs=1e-9)
        assert strip.height == pytest.approx(matrix.height, abs=1e-9)

    def test_a_styles_override_reshapes_the_axes(self, corr):
        default_ax = CorrelationPlot(corr).draw(draw_colorbar=True)
        default_width = colorbar_axes(default_ax).get_position().width
        wide_ax = CorrelationPlot(
            corr, styles={'axis_divider': {'size': '10%'}}
        ).draw(draw_colorbar=True)
        wide_width = colorbar_axes(wide_ax).get_position().width
        assert wide_width == pytest.approx(2 * default_width, rel=0.05)

    def test_the_config_key_is_gone(self):
        assert 'cax_kwargs' not in CorrelationPlot.CONFIG
        assert 'axis_divider' in CorrelationPlot.STYLES


class TestLabelResolution:
    """The colorbar and tick labels resolve through get_target_label, so
    map entries and templates reach the render."""

    def test_mapped_tick_labels_render(self, corr):
        plot = CorrelationPlot(corr, label_map={'a': 'Var A [GeV]'})
        ax = plot.draw()
        assert 'Var A [GeV]' in [t.get_text() for t in ax.get_xticklabels()]

    def test_the_colorbar_label_resolves_from_the_map(self, corr):
        plot = CorrelationPlot(corr, label_map={'colorbar': 'Corr'})
        ax = plot.draw(draw_colorbar=True)
        labels = [a.get_ylabel() for a in ax.figure.axes if a is not ax]
        assert 'Corr' in labels


class TestMatrixLayout:
    """The figure sizes itself: every cell measures cell_size inches, the
    margins grow until the labels sit inside the figure, and the colorbar
    occupies its own margin strip without shrinking the matrix."""

    LONG_NAMES = ['ATLAS_JES_EffectiveNP_Detector1',
                  'ATLAS_FT_EFF_extrapolation_from_charm',
                  'ATLAS_MUON_SAGITTA_DATASTAT',
                  'alpha_SysMET_SoftTrk_ResoPerp']

    @classmethod
    def _long_corr(cls):
        n = len(cls.LONG_NAMES)
        values = np.corrcoef(np.random.default_rng(1).normal(size=(n, 50)))
        return pd.DataFrame(values, columns=cls.LONG_NAMES,
                            index=cls.LONG_NAMES)

    @staticmethod
    def _axes_inches(ax):
        width, height = ax.figure.get_size_inches()
        bounds = ax.get_position()
        return bounds.width * width, bounds.height * height

    @staticmethod
    def _label_extents(ax, extra=()):
        figure = ax.figure
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        artists = (ax.get_xticklabels() + ax.get_yticklabels()
                   + [ax.xaxis.label, ax.yaxis.label, ax.title, *extra])
        return np.array([
            artist.get_window_extent(renderer).extents
            for artist in artists
            if artist.get_visible() and artist.get_text()
        ]) / figure.dpi

    def test_cells_measure_the_configured_size(self, corr):
        ax = CorrelationPlot(corr).draw()
        assert self._axes_inches(ax) == pytest.approx((2.25, 2.25), abs=1e-6)
        ax = CorrelationPlot(corr, config={'cell_size': 1.2}).draw()
        assert self._axes_inches(ax) == pytest.approx((3.6, 3.6), abs=1e-6)

    def test_cells_stay_square_on_a_non_square_matrix(self, corr):
        ax = CorrelationPlot(corr.iloc[:2, :]).draw()
        assert self._axes_inches(ax) == pytest.approx((2.25, 1.5), abs=1e-6)

    def test_long_labels_stay_inside_the_figure(self):
        ax = CorrelationPlot(self._long_corr()).draw(
            title='NP correlations', xlabel='Parameter', ylabel='Parameter')
        boxes = self._label_extents(ax)
        width, height = ax.figure.get_size_inches()
        assert boxes[:, 0].min() >= 0.1 - 1e-6
        assert boxes[:, 1].min() >= 0.1 - 1e-6
        assert boxes[:, 2].max() <= width - 0.1 + 1e-6
        assert boxes[:, 3].max() <= height - 0.1 + 1e-6

    def test_the_colorbar_labels_stay_inside_the_figure(self):
        plot = CorrelationPlot(self._long_corr(),
                               label_map={'colorbar': 'Correlation'})
        ax = plot.draw(draw_colorbar=True)
        cax = colorbar_axes(ax)
        boxes = self._label_extents(
            ax, extra=cax.get_yticklabels() + [cax.yaxis.label])
        width = ax.figure.get_size_inches()[0]
        assert boxes[:, 2].max() <= width - 0.1 + 1e-6

    def test_the_colorbar_does_not_shrink_the_matrix(self, corr):
        bare = CorrelationPlot(corr).draw()
        with_bar = CorrelationPlot(corr).draw(draw_colorbar=True)
        assert self._axes_inches(with_bar) == pytest.approx(
            self._axes_inches(bare), abs=1e-6)

    def test_autosize_off_keeps_the_seed_margins(self):
        plot = CorrelationPlot(self._long_corr(),
                               config={'autosize_labels': False})
        ax = plot.draw()
        boxes = self._label_extents(ax)
        # the long names overflow the seed margins when nothing fits them
        assert boxes[:, 0].min() < 0

    def test_a_non_positive_cell_size_is_refused(self, corr):
        plot = CorrelationPlot(corr, config={'cell_size': 0})
        with pytest.raises(ValueError, match='cell_size'):
            plot.draw()

    def test_an_unknown_divider_position_is_refused(self, corr):
        plot = CorrelationPlot(
            corr, styles={'axis_divider': {'position': 'diagonal'}})
        with pytest.raises(ValueError, match='position'):
            plot.draw(draw_colorbar=True)

    def test_a_bottom_colorbar_spans_the_matrix_width(self, corr):
        plot = CorrelationPlot(
            corr,
            styles={'axis_divider': {'position': 'bottom', 'pad': 0.6},
                    'colorbar': {'orientation': 'horizontal'}},
        )
        ax = plot.draw(draw_colorbar=True)
        cax = colorbar_axes(ax)
        matrix, strip = ax.get_position(), cax.get_position()
        height = ax.figure.get_size_inches()[1]
        assert strip.x0 == pytest.approx(matrix.x0, abs=1e-9)
        assert strip.width == pytest.approx(matrix.width, abs=1e-9)
        assert (matrix.y0 - strip.y1) * height == pytest.approx(0.6, abs=1e-6)
