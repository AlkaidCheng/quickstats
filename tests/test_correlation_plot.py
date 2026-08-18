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

    def test_the_default_geometry_is_unchanged(self, corr):
        ax = CorrelationPlot(corr).draw(draw_colorbar=True)
        bounds = colorbar_axes(ax).get_position().bounds
        assert bounds == pytest.approx(
            (0.863889, 0.133889, 0.036111, 0.722222), abs=1e-4)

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
