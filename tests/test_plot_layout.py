"""Tests for the inch-based AxesLayout helper."""
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from quickstats.plots.layout import AxesLayout


@pytest.fixture
def ax():
    figure, axis = plt.subplots(figsize=(10, 7.5))
    yield axis
    plt.close(figure)


@pytest.fixture
def layout(ax):
    return AxesLayout(ax)


def _axes_size(ax):
    fig_w, fig_h = ax.figure.get_size_inches()
    box = ax.get_position()
    return box.width * fig_w, box.height * fig_h


class TestMeasurement:

    def test_sizes_measures_one_row_per_text(self, ax, layout):
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['short', 'much longer label'])
        assert layout.sizes(ax.get_yticklabels()).shape == (2, 2)

    def test_empty_texts_are_skipped(self, ax, layout):
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['kept', ''])
        assert len(layout.sizes(ax.get_yticklabels())) == 1

    def test_empty_input_returns_empty(self, layout):
        assert layout.sizes([]).shape == (0, 2)
        assert layout.extents([]).shape == (0, 4)

    def test_measuring_another_figures_artist_is_rejected(self, ax, layout):
        other_figure, other_axis = plt.subplots()
        try:
            text = other_axis.text(0.5, 0.5, 'elsewhere')
            with pytest.raises(ValueError, match='another figure'):
                layout.extents([text])
        finally:
            plt.close(other_figure)

    def test_width_tracks_text_length(self, ax, layout):
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['x', 'x' * 40])
        widths = layout.sizes(ax.get_yticklabels())[:, 0]
        assert widths[1] > widths[0] * 10

    def test_height_tracks_fontsize(self, ax, layout):
        ax.set_yticks([0])
        ax.set_yticklabels(['label'], fontsize=10)
        small = layout.sizes(ax.get_yticklabels())[0, 1]
        ax.set_yticklabels(['label'], fontsize=30)
        big = layout.sizes(ax.get_yticklabels())[0, 1]
        assert big > small * 2

    def test_margins_report_all_four_sides_in_inches(self, ax, layout):
        margins = layout.margins()
        fig_w, fig_h = ax.figure.get_size_inches()
        box = ax.get_position()
        assert margins['left'] == pytest.approx(box.x0 * fig_w)
        assert margins['top'] == pytest.approx((1 - box.y1) * fig_h)


class TestGrow:

    def test_grows_the_named_margin_only(self, ax, layout):
        before = layout.margins()
        layout.grow(left=2.0)
        after = layout.margins()
        assert after['left'] == pytest.approx(before['left'] + 2.0)
        assert after['right'] == pytest.approx(before['right'])

    def test_preserves_the_axes_size(self, ax, layout):
        before = _axes_size(ax)
        layout.grow(left=1.0, top=2.0)
        assert _axes_size(ax) == pytest.approx(before)

    def test_the_figure_absorbs_the_growth(self, ax, layout):
        fig_w, fig_h = ax.figure.get_size_inches()
        layout.grow(right=1.5, bottom=0.5)
        assert ax.figure.get_size_inches() == pytest.approx(
            [fig_w + 1.5, fig_h + 0.5])

    def test_non_positive_amounts_are_noops(self, ax, layout):
        before = ax.figure.get_size_inches().copy()
        layout.grow(left=-3.0)
        assert np.allclose(ax.figure.get_size_inches(), before)

    @staticmethod
    def _inches(axes):
        fig_w, fig_h = axes.figure.get_size_inches()
        box = axes.get_position()
        return (box.x0 * fig_w, box.y0 * fig_h,
                box.width * fig_w, box.height * fig_h)

    def test_an_anchored_axes_keeps_its_inches(self, ax, layout):
        other = ax.figure.add_axes([0.91, 0.11, 0.03, 0.77])
        before = self._inches(other)
        layout.grow(left=1.0, right=2.0, top=0.5, anchored=[other])
        # growth on the left shifts the whole content rightward by the
        # added inch; the box itself keeps its size and every other
        # distance
        expected = (before[0] + 1.0, before[1], before[2], before[3])
        assert self._inches(other) == pytest.approx(expected, abs=1e-9)

    def test_an_unanchored_axes_keeps_its_fractions(self, ax, layout):
        other = ax.figure.add_axes([0.91, 0.11, 0.03, 0.77])
        layout.grow(right=2.0)
        assert other.get_position().bounds == pytest.approx(
            (0.91, 0.11, 0.03, 0.77), abs=1e-9)

    def test_anchoring_the_laid_out_axes_is_refused(self, ax, layout):
        with pytest.raises(ValueError, match='always anchored'):
            layout.grow(right=1.0, anchored=[ax])

    def test_anchoring_another_figures_axes_is_refused(self, ax, layout):
        figure, other = plt.subplots()
        try:
            with pytest.raises(ValueError, match='another figure'):
                layout.grow(right=1.0, anchored=[other])
        finally:
            plt.close(figure)


class TestFit:

    def _wide_labels(self, ax):
        ax.set_yticks([0])
        ax.set_yticklabels(['x' * 60])
        return ax.get_yticklabels()

    @pytest.mark.parametrize('side,coords', [
        ('right', (1.05, 0.5)), ('top', (0.5, 1.4)), ('bottom', (0.5, -0.45)),
    ])
    def test_fits_on_every_side(self, ax, layout, side, coords):
        text = ax.text(*coords, 'overhanging text', transform=ax.transAxes,
                       fontsize=24)
        grown = layout.fit([text], side=side, pad=0.1)
        assert grown > 0
        assert layout.fit([text], side=side, pad=0.1) == 0.0

    def test_invisible_artists_are_skipped(self, ax, layout):
        text = ax.text(-0.4, 0.5, 'hidden', transform=ax.transAxes,
                       visible=False)
        before = ax.figure.get_size_inches().copy()
        assert layout.fit([text], side='left', pad=0.1) == 0.0
        assert np.allclose(ax.figure.get_size_inches(), before)

    def test_a_figure_anchored_artist_is_rejected(self, ax, layout):
        text = ax.figure.text(0.95, 0.5, 'anchored to the figure')
        with pytest.raises(ValueError, match='figure-anchored'):
            layout.fit([text], side='right')

    def test_a_figure_fraction_annotation_is_rejected(self, ax, layout):
        annotation = ax.annotate('note', xy=(1.05, 0.5),
                                 xycoords='figure fraction')
        with pytest.raises(ValueError, match='figure-anchored'):
            layout.fit([annotation], side='right')

    def test_an_artist_from_another_figure_is_rejected(self, ax, layout):
        other_figure, other_axis = plt.subplots()
        try:
            text = other_axis.text(1.05, 0.5, 'elsewhere',
                                   transform=other_axis.transAxes)
            with pytest.raises(ValueError, match='another figure'):
                layout.fit([text], side='right')
        finally:
            plt.close(other_figure)

    def test_an_artist_from_another_axes_is_rejected(self, ax, layout):
        sibling = ax.figure.add_axes([0.1, 0.1, 0.2, 0.2])
        text = sibling.text(0.5, 0.5, 'sibling')
        with pytest.raises(ValueError, match='another axes'):
            layout.fit([text], side='right')

    def test_skipped_artists_are_not_validated(self, ax, layout):
        hidden = ax.figure.text(1.05, 0.5, 'hidden', visible=False)
        empty = ax.figure.text(1.05, 0.5, '')
        assert layout.fit([hidden, empty], side='right') == 0.0

    def test_an_escaping_artist_restores_the_layout_and_raises(
            self, ax, layout):
        figure = ax.figure
        annotation = ax.annotate('anchored via a callable', xy=(1.05, 0.5),
                                 xycoords=lambda renderer: figure.bbox)
        size_before = figure.get_size_inches().copy()
        position_before = ax.get_position().frozen()
        original_before = ax.get_position(original=True).frozen()
        in_layout_before = ax.get_in_layout()
        with pytest.raises(ValueError, match='did not stay with the axes'):
            layout.fit([annotation], side='right', pad=0.1)
        assert np.allclose(figure.get_size_inches(), size_before)
        assert np.allclose(ax.get_position().extents,
                           position_before.extents)
        assert np.allclose(ax.get_position(original=True).extents,
                           original_before.extents)
        assert ax.get_in_layout() == in_layout_before

    def test_a_failing_measurement_restores_the_layout(self, ax, layout):
        text = ax.text(-0.4, 0.5, 'flaky', transform=ax.transAxes)
        real = text.get_window_extent
        state = {'calls': 0}

        def flaky(renderer=None):
            state['calls'] += 1
            if state['calls'] > 1:
                raise RuntimeError('measurement failed')
            return real(renderer)

        text.get_window_extent = flaky
        size_before = ax.figure.get_size_inches().copy()
        position_before = ax.get_position().frozen()
        in_layout_before = ax.get_in_layout()
        with pytest.raises(RuntimeError, match='measurement failed'):
            layout.fit([text], side='left', pad=0.1)
        assert np.allclose(ax.figure.get_size_inches(), size_before)
        assert np.allclose(ax.get_position().extents,
                           position_before.extents)
        assert ax.get_in_layout() == in_layout_before

    def test_grows_until_the_artists_fit(self, ax, layout):
        labels = self._wide_labels(ax)
        ax.set_position([0.01, 0.1, 0.9, 0.8])  # push the labels off the edge
        grown = layout.fit(labels, side='left', pad=0.1)
        assert grown > 0
        assert layout.extents(labels)[:, 0].min() >= 0.1 - 1e-6

    def test_is_idempotent_once_fitted(self, ax, layout):
        labels = self._wide_labels(ax)
        ax.set_position([0.01, 0.1, 0.9, 0.8])
        layout.fit(labels, side='left', pad=0.1)
        assert layout.fit(labels, side='left', pad=0.1) == 0.0

    def test_a_fitting_artist_changes_nothing(self, ax, layout):
        ax.set_yticks([0])
        ax.set_yticklabels(['ok'])
        before = ax.figure.get_size_inches().copy()
        assert layout.fit(ax.get_yticklabels(), side='left') == 0.0
        assert np.allclose(ax.figure.get_size_inches(), before)

    def test_an_unknown_side_is_refused(self, layout):
        with pytest.raises(ValueError, match="side must be one of"):
            layout.fit([], side='everywhere')


class TestSetMargin:

    def test_sets_the_margin(self, ax, layout):
        layout.set_margin('left', 3.0)
        assert layout.margins()['left'] == pytest.approx(3.0, abs=1e-6)

    def test_keeps_the_figure_size_and_opposite_margin(self, ax, layout):
        fig_before = ax.figure.get_size_inches().copy()
        right_before = layout.margins()['right']
        layout.set_margin('left', 3.0)
        assert np.allclose(ax.figure.get_size_inches(), fig_before)
        assert layout.margins()['right'] == pytest.approx(right_before)

    def test_min_axes_bounds_a_runaway_margin(self, ax, layout):
        layout.set_margin('left', 9.9, min_axes=1.0)
        assert _axes_size(ax)[0] == pytest.approx(1.0, abs=1e-6)

    def test_the_right_margin_works_the_same_way(self, ax, layout):
        left_before = layout.margins()['left']
        layout.set_margin('right', 3.0)
        assert layout.margins()['right'] == pytest.approx(3.0, abs=1e-6)
        assert layout.margins()['left'] == pytest.approx(left_before)

    def test_a_non_positive_min_axes_is_rejected(self, layout):
        with pytest.raises(ValueError, match='min_axes must be positive'):
            layout.set_margin('left', 1e6, min_axes=-1.0)

    def test_a_non_finite_margin_is_rejected(self, layout):
        with pytest.raises(ValueError, match='margin must be finite'):
            layout.set_margin('left', float('inf'))

    def test_non_positive_margin_is_a_noop(self, ax, layout):
        before = ax.get_position().x0
        layout.set_margin('left', -1.0)
        assert ax.get_position().x0 == pytest.approx(before)

    def test_only_horizontal_sides_are_accepted(self, layout):
        with pytest.raises(ValueError, match="'left' or 'right'"):
            layout.set_margin('top', 1.0)


class TestSetAxesSize:

    def test_sets_width_and_height(self, ax, layout):
        layout.set_axes_size(width=3.0, height=12.0)
        assert _axes_size(ax) == pytest.approx([3.0, 12.0], abs=1e-6)

    def test_preserves_margins_in_inches(self, ax, layout):
        bottom_before = layout.margins()['bottom']
        layout.set_axes_size(height=12.0)
        assert layout.margins()['bottom'] == pytest.approx(bottom_before,
                                                           abs=1e-6)

    def test_repeated_calls_compose(self, ax, layout):
        layout.set_axes_size(height=8.0)
        layout.set_axes_size(height=12.0)
        assert _axes_size(ax)[1] == pytest.approx(12.0, abs=1e-6)

    def test_grow_only_ignores_a_smaller_target(self, ax, layout):
        before = _axes_size(ax)[1]
        layout.set_axes_size(height=1.0, grow_only=True)
        assert _axes_size(ax)[1] == pytest.approx(before, abs=1e-6)

    def test_no_target_is_a_noop(self, ax, layout):
        before = ax.figure.get_size_inches().copy()
        layout.set_axes_size()
        assert np.allclose(ax.figure.get_size_inches(), before)

    def test_a_non_finite_size_is_rejected(self, layout):
        with pytest.raises(ValueError, match='height must be finite'):
            layout.set_axes_size(height=float('nan'))


class TestFitTicklabels:

    def _long_labels(self, ax, n=3):
        ax.set_yticks(range(n))
        ax.set_yticklabels(['x' * 50] * n)

    def test_the_margin_claims_area_first(self, ax, layout):
        self._long_labels(ax)
        fig_before = ax.figure.get_size_inches().copy()
        grown = layout.fit_ticklabels('left', pad=0.1)
        needed = layout.sizes(ax.get_yticklabels())[:, 0].max() + 0.2
        assert grown == 0.0
        assert np.allclose(ax.figure.get_size_inches(), fig_before)
        assert layout.margins()['left'] >= needed - 1e-6

    def test_the_figure_grows_past_the_cap(self, ax, layout):
        self._long_labels(ax)
        fig_before = ax.figure.get_size_inches()[0]
        grown = layout.fit_ticklabels('left', pad=0.1, max_margin=1.0)
        assert grown > 0
        assert ax.figure.get_size_inches()[0] == pytest.approx(
            fig_before + grown)
        needed = layout.sizes(ax.get_yticklabels())[:, 0].max() + 0.2
        assert layout.margins()['left'] >= needed - 1e-6

    def test_min_axes_bounds_the_claim(self, ax, layout):
        self._long_labels(ax)
        layout.fit_ticklabels('left', max_margin=100.0, min_axes=6.0)
        assert _axes_size(ax)[0] >= 6.0 - 1e-6

    def test_fitting_labels_change_nothing(self, ax, layout):
        ax.set_yticks([0])
        ax.set_yticklabels(['ok'])
        margins_before = layout.margins()
        assert layout.fit_ticklabels('left', pad=0.05) == 0.0
        assert layout.margins() == pytest.approx(margins_before)

    def test_is_idempotent(self, ax, layout):
        self._long_labels(ax)
        layout.fit_ticklabels('left', pad=0.1, max_margin=1.0)
        fig_before = ax.figure.get_size_inches().copy()
        assert layout.fit_ticklabels('left', pad=0.1, max_margin=1.0) == 0.0
        assert np.allclose(ax.figure.get_size_inches(), fig_before)

    def test_no_labels_is_a_noop(self, ax, layout):
        ax.set_yticks([])
        before = ax.figure.get_size_inches().copy()
        assert layout.fit_ticklabels('left') == 0.0
        assert np.allclose(ax.figure.get_size_inches(), before)

    def test_a_vertical_side_is_refused(self, layout):
        with pytest.raises(ValueError, match="'left' or 'right'"):
            layout.fit_ticklabels('top')


class TestSetRowHeight:

    def test_floors_the_axes_at_rows_times_height(self, ax, layout):
        layout.set_row_height(10, height=1.5)
        assert _axes_size(ax)[1] == pytest.approx(15.0, abs=1e-6)

    def test_grow_only_ignores_a_smaller_target(self, ax, layout):
        before = _axes_size(ax)[1]
        layout.set_row_height(2, height=0.1)
        assert _axes_size(ax)[1] == pytest.approx(before, abs=1e-6)

    def test_shrinks_when_grow_only_is_off(self, ax, layout):
        layout.set_row_height(2, height=0.5, grow_only=False)
        assert _axes_size(ax)[1] == pytest.approx(1.0, abs=1e-6)

    def test_auto_height_tracks_the_labels(self, ax, layout):
        ax.set_yticks(range(3))
        ax.set_yticklabels(['row'] * 3, fontsize=30)
        label_height = layout.sizes(ax.get_yticklabels())[:, 1].max()
        layout.set_row_height(30, leading=1.2)
        assert _axes_size(ax)[1] == pytest.approx(
            30 * label_height * 1.2, abs=1e-6)

    def test_auto_without_labels_is_a_noop(self, ax, layout):
        ax.set_yticks([])
        before = ax.figure.get_size_inches().copy()
        layout.set_row_height(5)
        assert np.allclose(ax.figure.get_size_inches(), before)

    def test_a_fractional_row_count_scales_the_height(self, ax, layout):
        layout.set_row_height(10.5, height=1.5, grow_only=False)
        assert _axes_size(ax)[1] == pytest.approx(15.75, abs=1e-6)

    def test_zero_rows_are_refused(self, layout):
        with pytest.raises(ValueError, match='at least one'):
            layout.set_row_height(0, height=1.0)


class TestSupportedFigures:

    def test_a_layout_engine_figure_is_rejected(self):
        figure, axis = plt.subplots(constrained_layout=True)
        try:
            with pytest.raises(ValueError, match='layout engine'):
                AxesLayout(axis)
        finally:
            plt.close(figure)

    def test_a_subfigure_axes_is_rejected(self):
        figure = plt.figure()
        try:
            subfig = figure.subfigures(1, 1)
            axis = subfig.subplots()
            with pytest.raises(TypeError, match='ordinary figure'):
                AxesLayout(axis)
        finally:
            plt.close(figure)

    def test_a_box_adjusted_fixed_aspect_axes_is_rejected(self):
        figure, axis = plt.subplots()
        try:
            axis.set_aspect('equal')
            with pytest.raises(ValueError, match='aspect'):
                AxesLayout(axis)
        finally:
            plt.close(figure)

    def test_a_box_aspect_axes_is_rejected(self):
        figure, axis = plt.subplots()
        try:
            axis.set_box_aspect(1)
            with pytest.raises(ValueError, match='box aspect'):
                AxesLayout(axis)
        finally:
            plt.close(figure)

    @pytest.mark.parametrize('manage', [
        lambda a: a.set_aspect('equal'),
        lambda a: a.set_box_aspect(1),
        lambda a: a.set_axes_locator(lambda ax_, renderer: ax_.get_position()),
    ], ids=['aspect', 'box_aspect', 'locator'])
    def test_an_axes_managed_after_construction_is_refused(
            self, ax, layout, manage):
        manage(ax)
        with pytest.raises(ValueError, match='manually positioned axes'):
            layout.grow(left=1.0)
        with pytest.raises(ValueError, match='manually positioned axes'):
            layout.fit([], side='left')
        with pytest.raises(ValueError, match='manually positioned axes'):
            layout.set_margin('left', 2.0)
        with pytest.raises(ValueError, match='manually positioned axes'):
            layout.set_axes_size(width=3.0)

    def test_a_datalim_adjusted_aspect_axes_is_allowed(self):
        figure, axis = plt.subplots()
        try:
            axis.set_aspect('equal', adjustable='datalim')
            AxesLayout(axis)
        finally:
            plt.close(figure)

    def test_a_locator_managed_axes_is_rejected(self):
        figure, axis = plt.subplots()
        try:
            axis.set_axes_locator(lambda a, renderer: a.get_position())
            with pytest.raises(ValueError, match='locator'):
                AxesLayout(axis)
        finally:
            plt.close(figure)

    def test_a_one_shot_tight_layout_is_allowed(self):
        figure, axis = plt.subplots()
        try:
            figure.tight_layout()
            layout = AxesLayout(axis)
            before = layout.margins()['left']
            layout.grow(left=0.5)
            assert layout.margins()['left'] == pytest.approx(before + 0.5)
        finally:
            plt.close(figure)
