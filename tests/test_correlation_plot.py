"""Tests for CorrelationPlot's colorbar styling."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt

from quickstats.plots import CorrelationPlot


@pytest.fixture
def data():
    values = np.corrcoef(np.random.default_rng(0).normal(size=(4, 50)))
    return pd.DataFrame(values, columns=list('abcd'), index=list('abcd'))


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
