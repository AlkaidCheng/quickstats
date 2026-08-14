"""Tests for Likelihood1DPlot's level-line styling."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from matplotlib.transforms import IdentityTransform

from quickstats.plots import Likelihood1DPlot


@pytest.fixture
def scan():
    x = np.linspace(-2, 2, 41)
    return pd.DataFrame({'x': x, 'qmu': x ** 2})


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


class TestLevelLineStyles:
    """User keys that the draw site also derives must land on the copy
    instead of colliding as duplicate kwargs."""

    def test_a_user_zorder_does_not_collide_and_wins(self, scan):
        plot = Likelihood1DPlot(scan, styles={'level_line': {'zorder': 5}})
        ax = plot.draw('x')
        assert any(c.get_zorder() == 5 for c in ax.collections)

    def test_a_user_transform_does_not_collide(self, scan):
        plot = Likelihood1DPlot(
            scan, styles={'level_text': {'transform': IdentityTransform()}})
        ax = plot.draw('x')
        # the derived blended transform always wins over a user entry
        assert ax.texts
        assert all(not isinstance(t.get_transform(), IdentityTransform)
                   for t in ax.texts)

    def test_the_default_level_lines_keep_zorder_zero(self, scan):
        ax = Likelihood1DPlot(scan).draw('x')
        assert any(c.get_zorder() == 0 for c in ax.collections)
