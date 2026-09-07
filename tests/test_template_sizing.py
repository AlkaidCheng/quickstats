"""Tests for the frame helpers in template.py."""
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from quickstats.plots.template import format_axis_ticks, multirow_frame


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


class TestOffsetLabelFormatting:
    """Offset-label styling belongs only to the axes being formatted."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        plt.close('all')
        yield
        plt.close('all')

    def test_size_is_applied_before_the_offset_text_is_drawn(self):
        figure, axis = plt.subplots()
        axis.plot([1e9, 1e9 + 1], [0, 1])

        format_axis_ticks(axis, offsetlabelsize=17)
        figure.canvas.draw()

        offset_text = axis.xaxis.get_offset_text()
        assert offset_text.get_text()
        assert offset_text.get_fontsize() == 17

    def test_another_current_figure_is_not_relaid_out(self, monkeypatch):
        figure, axis = plt.subplots()
        axis.plot([1e9, 1e9 + 1], [0, 1])
        figure.canvas.draw()
        original_labelpad = axis.xaxis.labelpad

        other_figure = plt.figure()
        other_figure.add_axes([0.1, 0.1, 0.8, 0.8])

        def fail_tight_layout(*args, **kwargs):
            pytest.fail('format_axis_ticks relaid out another figure')

        monkeypatch.setattr(other_figure, 'tight_layout', fail_tight_layout)
        format_axis_ticks(axis, offsetlabelsize=17)
        format_axis_ticks(axis, offsetlabelsize=17)

        assert axis.xaxis.labelpad == original_labelpad
