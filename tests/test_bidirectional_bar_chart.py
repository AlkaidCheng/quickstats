"""Tests for BidirectionalBarChart's map-driven styling."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots import BidirectionalBarChart


def _frame(names, seed=0):
    rng = np.random.default_rng(seed)
    n = len(names)
    return pd.DataFrame({
        'name': names,
        'up': 1.0 + rng.uniform(0, 1, n),
        'down': -1.0 - rng.uniform(0, 1, n),
        'uperr': np.full(n, 0.1),
        'downerr': np.full(n, 0.1),
    })


@pytest.fixture
def data():
    return {'A': _frame(['a', 'b', 'c']), 'B': _frame(['a', 'b', 'c'], seed=1)}


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


def _draw(plot, **kwargs):
    return plot.draw('name', 'up', 'down', yuperrattrib='uperr',
                     ydownerrattrib='downerr', **kwargs)


class TestDefaults:

    def test_single_dataframe_draws(self):
        ax = BidirectionalBarChart(_frame(['a', 'b'])).draw('name', 'up', 'down')
        assert len(ax.patches) == 4  # up + down per category

    def test_two_datasets_draw_with_line_style_distinction(self, data):
        ax = _draw(BidirectionalBarChart(data))
        linestyles = {patch.get_linestyle() for patch in ax.patches}
        assert linestyles == {'-', '--'}

    def test_direction_colors_land_on_the_bar_edges(self, data):
        ax = _draw(BidirectionalBarChart(data))
        edgecolors = {matplotlib.colors.to_hex(p.get_edgecolor()) for p in ax.patches}
        assert '#f16767' in edgecolors and '#537fe7' in edgecolors

    def test_error_boxes_are_filled_with_reduced_alpha(self, data):
        ax = _draw(BidirectionalBarChart(data))
        alphas = {patch.get_alpha() for patch in ax.patches}
        assert 0.7 in alphas and 0.4 in alphas

    def test_both_legends_are_drawn(self, data):
        ax = _draw(BidirectionalBarChart(data))
        legends = [a for a in ax.artists if hasattr(a, 'get_texts')]
        legend_texts = {t.get_text() for t in ax.get_legend().get_texts()}
        assert legend_texts == {'A', 'B'}
        assert legends and {t.get_text() for t in legends[0].get_texts()} \
            == {r'+1$\sigma$', r'-1$\sigma$'}


class TestOverrides:

    def test_partial_bar_style_override_merges(self, data):
        # a partial override must not strip the other entries (the old
        # CONFIG merge replaced the whole dict)
        plot = BidirectionalBarChart(data, styles={'primary.up.bar': {'linewidth': 5}})
        ax = _draw(plot)
        widths = {patch.get_linewidth() for patch in ax.patches}
        assert 5.0 in widths and 2.0 in widths
        edgecolors = {matplotlib.colors.to_hex(p.get_edgecolor()) for p in ax.patches}
        assert '#f16767' in edgecolors

    def test_user_zorder_does_not_collide(self, data):
        plot = BidirectionalBarChart(
            data, styles={'error.bar': {'zorder': 5}})
        _draw(plot)

    def test_direction_color_override(self, data):
        plot = BidirectionalBarChart(data, color_map={'up': 'g', 'up.error': 'g'})
        ax = _draw(plot)
        edgecolors = {matplotlib.colors.to_hex(p.get_edgecolor()) for p in ax.patches}
        assert matplotlib.colors.to_hex('g') in edgecolors

    def test_updown_labels_resolve_from_the_label_map(self, data):
        plot = BidirectionalBarChart(data, label_map={'up': 'UP', 'down': 'DOWN'})
        ax = _draw(plot)
        legends = [a for a in ax.artists if hasattr(a, 'get_texts')]
        assert {t.get_text() for t in legends[0].get_texts()} == {'UP', 'DOWN'}

    def test_dataset_labels_resolve_from_the_label_map(self, data):
        plot = BidirectionalBarChart(data, label_map={'A': 'First', 'B': 'Second'})
        ax = _draw(plot)
        assert {t.get_text() for t in ax.get_legend().get_texts()} == {'First', 'Second'}

    def test_single_dataset_updown_legend_sits_top_right(self):
        plot = BidirectionalBarChart(_frame(['a', 'b']))
        ax = plot.draw('name', 'up', 'down')
        ax.figure.canvas.draw()
        bbox = ax.get_legend().get_window_extent().transformed(
            ax.transAxes.inverted())
        assert bbox.x1 > 0.8 and bbox.y1 > 0.8

    def test_two_legends_sit_adjacent_at_top_right(self, data):
        ax = _draw(BidirectionalBarChart(data))
        ax.figure.canvas.draw()
        dataset_bbox = ax.get_legend().get_window_extent().transformed(
            ax.transAxes.inverted())
        updown = [a for a in ax.artists if hasattr(a, 'get_texts')][0]
        updown_bbox = updown.get_window_extent().transformed(
            ax.transAxes.inverted())
        assert dataset_bbox.x1 > 0.9
        assert updown_bbox.x1 == pytest.approx(dataset_bbox.x0, abs=0.02)
        assert updown_bbox.y1 == pytest.approx(dataset_bbox.y1, abs=0.02)

    def test_user_updown_loc_overrides_the_placement(self, data):
        plot = BidirectionalBarChart(
            data, styles={'updown.legend': {'loc': 'lower left'}})
        ax = _draw(plot)
        ax.figure.canvas.draw()
        updown = [a for a in ax.artists if hasattr(a, 'get_texts')][0]
        bbox = updown.get_window_extent().transformed(ax.transAxes.inverted())
        assert bbox.x0 < 0.3 and bbox.y0 < 0.3

    def test_updown_legend_inherits_the_base_fontsize(self, data):
        plot = BidirectionalBarChart(data, styles={'legend': {'fontsize': 23}})
        ax = _draw(plot)
        updown = [a for a in ax.artists if hasattr(a, 'get_texts')][0]
        assert updown.get_texts()[0].get_fontsize() == 23

    def test_updown_legend_styles_land(self, data):
        plot = BidirectionalBarChart(
            data, styles={'updown.legend': {'fontsize': 30}})
        ax = _draw(plot)
        legends = [a for a in ax.artists if hasattr(a, 'get_texts')]
        assert legends[0].get_texts()[0].get_fontsize() == 30


class TestValidation:

    def test_empty_dict_raises(self):
        with pytest.raises(ValueError, match='at least one dataset'):
            BidirectionalBarChart({})

    def test_non_dataframe_raises(self):
        with pytest.raises(TypeError, match='data'):
            BidirectionalBarChart([1, 2, 3])

    def test_dict_value_must_be_a_dataframe(self):
        with pytest.raises(TypeError, match='dataset "B"'):
            BidirectionalBarChart({'A': _frame(['a']), 'B': [1, 2]})

    def test_missing_column_raises_with_the_dataset_name(self, data):
        with pytest.raises(ValueError, match='dataset "A".*nope'):
            BidirectionalBarChart(data).draw('name', 'nope', 'down')

    def test_disjoint_intersection_raises_clearly(self):
        data = {'A': _frame(['a', 'b']), 'B': _frame(['x', 'y'])}
        with pytest.raises(ValueError, match='no common'):
            BidirectionalBarChart(data).draw('name', 'up', 'down')

    def test_disjoint_union_draws(self):
        data = {'A': _frame(['a', 'b']), 'B': _frame(['x', 'y'])}
        ax = BidirectionalBarChart(data).draw('name', 'up', 'down',
                                              merge_option='union')
        assert len(ax.get_xticks()) == 4

    def test_bar_handles_register_under_dataset_and_direction(self, data):
        plot = BidirectionalBarChart(data)
        _draw(plot)
        assert set(plot.legend_data.domains) == {'A.up', 'A.down', 'B.up', 'B.down'}

    def test_single_dataframe_registers_under_the_predefined_name(self):
        plot = BidirectionalBarChart(_frame(['a', 'b']))
        plot.draw('name', 'up', 'down')
        assert set(plot.legend_data.domains) == {'data.up', 'data.down'}

    def test_xlim_covers_the_categories_with_margin(self, data):
        ax = _draw(BidirectionalBarChart(data))
        assert ax.get_xlim() == (0.0, 4.0)  # 3 categories, width 1

    def test_xticklabel_rotation_override(self, data):
        ax = _draw(BidirectionalBarChart(data), xticklabel_rotation=45)
        assert {t.get_rotation() for t in ax.get_xticklabels()} == {45.0}

    def test_class_state_not_mutated(self, data):
        import copy
        before = copy.deepcopy(BidirectionalBarChart.STYLES)
        plot = BidirectionalBarChart(data, styles={'bar': {'linewidth': 9}})
        _draw(plot)
        _draw(plot)
        assert BidirectionalBarChart.STYLES == before
