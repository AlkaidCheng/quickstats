"""Tests for the figure-sizing and text-measuring helpers in template.py."""
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from quickstats.plots.template import (
    get_text_extents_inches,
    multirow_frame,
    set_axes_left_margin_inches,
    set_axes_size_inches,
)


@pytest.fixture
def ax():
    figure, axis = plt.subplots(figsize=(10, 7.5))
    yield axis
    plt.close(figure)


class TestGetTextExtentsInches:

    def test_measures_one_row_per_text(self, ax):
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['short', 'much longer label'])
        extents = get_text_extents_inches(ax.get_yticklabels(), ax.figure)
        assert extents.shape == (2, 2)

    def test_skips_empty_texts(self, ax):
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['kept', ''])
        assert len(get_text_extents_inches(ax.get_yticklabels(), ax.figure)) == 1

    def test_empty_input_returns_empty(self, ax):
        assert get_text_extents_inches([], ax.figure).shape == (0, 2)

    def test_width_tracks_text_length(self, ax):
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['x', 'x' * 40])
        widths = get_text_extents_inches(ax.get_yticklabels(), ax.figure)[:, 0]
        assert widths[1] > widths[0] * 10

    def test_height_tracks_fontsize(self, ax):
        ax.set_yticks([0])
        ax.set_yticklabels(['label'], fontsize=10)
        small = get_text_extents_inches(ax.get_yticklabels(), ax.figure)[0, 1]
        ax.set_yticklabels(['label'], fontsize=30)
        big = get_text_extents_inches(ax.get_yticklabels(), ax.figure)[0, 1]
        assert big > small * 2

    def test_figure_defaults_to_the_texts_own(self, ax):
        ax.set_yticks([0])
        ax.set_yticklabels(['label'])
        assert len(get_text_extents_inches(ax.get_yticklabels())) == 1


class TestSetAxesSizeInches:

    @staticmethod
    def _size(ax):
        fig_w, fig_h = ax.figure.get_size_inches()
        box = ax.get_position()
        return box.width * fig_w, box.height * fig_h

    def test_sets_the_height(self, ax):
        set_axes_size_inches(ax, height=12.0)
        assert self._size(ax)[1] == pytest.approx(12.0, abs=1e-6)

    def test_sets_the_width(self, ax):
        set_axes_size_inches(ax, width=3.0)
        assert self._size(ax)[0] == pytest.approx(3.0, abs=1e-6)

    def test_leaves_the_other_dimension_alone(self, ax):
        before = self._size(ax)[0]
        set_axes_size_inches(ax, height=12.0)
        assert self._size(ax)[0] == pytest.approx(before, abs=1e-6)

    def test_preserves_margins_in_inches(self, ax):
        fig_h = ax.figure.get_size_inches()[1]
        bottom_before = ax.get_position().y0 * fig_h
        set_axes_size_inches(ax, height=12.0)
        fig_h = ax.figure.get_size_inches()[1]
        assert ax.get_position().y0 * fig_h == pytest.approx(bottom_before,
                                                             abs=1e-6)

    def test_repeated_calls_compose(self, ax):
        # margins held in inches let two sizers stack
        set_axes_size_inches(ax, height=8.0)
        set_axes_size_inches(ax, height=12.0)
        assert self._size(ax)[1] == pytest.approx(12.0, abs=1e-6)

    def test_grow_only_ignores_a_smaller_target(self, ax):
        before = self._size(ax)[1]
        set_axes_size_inches(ax, height=1.0, grow_only=True)
        assert self._size(ax)[1] == pytest.approx(before, abs=1e-6)

    def test_grow_only_still_grows(self, ax):
        set_axes_size_inches(ax, height=12.0, grow_only=True)
        assert self._size(ax)[1] == pytest.approx(12.0, abs=1e-6)

    def test_no_target_is_a_noop(self, ax):
        before = ax.figure.get_size_inches().copy()
        set_axes_size_inches(ax)
        assert np.allclose(ax.figure.get_size_inches(), before)

    def test_non_positive_target_is_a_noop(self, ax):
        before = self._size(ax)[1]
        set_axes_size_inches(ax, height=0.0)
        assert self._size(ax)[1] == pytest.approx(before, abs=1e-6)


class TestSetAxesLeftMarginInches:

    def test_sets_the_margin(self, ax):
        set_axes_left_margin_inches(ax, 3.0)
        fig_w = ax.figure.get_size_inches()[0]
        assert ax.get_position().x0 * fig_w == pytest.approx(3.0, abs=1e-6)

    def test_keeps_the_figure_size(self, ax):
        before = ax.figure.get_size_inches().copy()
        set_axes_left_margin_inches(ax, 3.0)
        assert np.allclose(ax.figure.get_size_inches(), before)

    def test_keeps_the_right_margin(self, ax):
        fig_w = ax.figure.get_size_inches()[0]
        box = ax.get_position()
        right_before = fig_w - (box.x0 + box.width) * fig_w
        set_axes_left_margin_inches(ax, 3.0)
        box = ax.get_position()
        assert fig_w - (box.x0 + box.width) * fig_w == pytest.approx(
            right_before, abs=1e-6)

    def test_min_width_bounds_a_runaway_margin(self, ax):
        # the width left over depends also on the right margin
        set_axes_left_margin_inches(ax, 9.9, min_width=1.0)
        fig_w = ax.figure.get_size_inches()[0]
        assert ax.get_position().width * fig_w == pytest.approx(1.0, abs=1e-6)

    def test_never_produces_a_negative_width(self, ax):
        set_axes_left_margin_inches(ax, 1e6)
        assert ax.get_position().width > 0

    def test_non_positive_margin_is_a_noop(self, ax):
        before = ax.get_position().x0
        set_axes_left_margin_inches(ax, -1.0)
        assert ax.get_position().x0 == pytest.approx(before)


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
