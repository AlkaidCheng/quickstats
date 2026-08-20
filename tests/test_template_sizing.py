"""Tests for the frame helpers in template.py."""
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from quickstats.plots.template import multirow_frame


class TestMultirowFrameFigures:
    """multirow_frame must not disturb the caller's other figures."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        plt.close('all')
        yield
        plt.close('all')

    def test_creating_a_frame_does_not_clear_the_previous(self):
        fig1, ax1 = multirow_frame(nrows=1)
        np.atleast_1d(ax1).ravel()[0].plot([0, 1], [0, 1])
        assert len(fig1.axes) == 1
        fig2, _ = multirow_frame(nrows=1)      # must not wipe fig1
        assert fig2 is not fig1
        assert len(fig1.axes) == 1             # fig1 keeps its axis

    def test_default_path_opens_no_stray_figure(self):
        multirow_frame(nrows=1)
        assert plt.get_fignums() == [1]        # the plot's figure, no cleared stray

    def test_figure_index_path_still_selects_that_figure(self):
        fig, ax = multirow_frame(nrows=1, figure_index=7)
        assert fig is not None
        assert len(np.atleast_1d(ax).ravel()) == 1
        assert 7 in plt.get_fignums()          # the figure_index branch still runs
