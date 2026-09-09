"""Tests for BidirectionalBarChart's map-driven styling."""
import matplotlib
matplotlib.use('Agg')

from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.lines import Line2D

from quickstats.plots import BidirectionalBarChart
from tests.helpers import legend_texts


# the class dicts as declared, captured before any test draws
_STYLES_AT_IMPORT = deepcopy(BidirectionalBarChart.STYLES)
_CONFIG_AT_IMPORT = deepcopy(BidirectionalBarChart.CONFIG)
_COLOR_MAP_AT_IMPORT = deepcopy(BidirectionalBarChart.COLOR_MAP)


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


def _draw(plot, **kwargs):
    return plot.draw('name', 'up', 'down', yuperrattrib='uperr',
                     ydownerrattrib='downerr', **kwargs)


class TestMergedLegend:
    """The merged legend lists the direction proxies first, then one entry
    per dataset; every label resolves through the label map."""

    @pytest.mark.parametrize('build, expected', [
        pytest.param(lambda data: BidirectionalBarChart(data),
                     [r'+1$\sigma$', r'-1$\sigma$', 'A', 'B'], id='defaults'),
        pytest.param(
            lambda data: BidirectionalBarChart(
                data, label_map={'up': 'UP', 'down': 'DOWN'}),
            ['UP', 'DOWN', 'A', 'B'], id='direction-labels'),
        pytest.param(
            lambda data: BidirectionalBarChart(
                data, label_map={'A': 'First', 'B': 'Second'}),
            [r'+1$\sigma$', r'-1$\sigma$', 'First', 'Second'],
            id='dataset-labels'),
    ])
    def test_the_entries_and_their_order(self, data, build, expected):
        ax = _draw(build(data))
        assert legend_texts(ax) == expected
        # merged: no second legend artist beside the official one
        assert not [a for a in ax.artists if hasattr(a, 'get_texts')]

    def test_a_single_dataframe_lists_the_directions_only(self):
        ax = BidirectionalBarChart(_frame(['a', 'b'])).draw('name', 'up', 'down')
        assert len(ax.patches) == 4  # up + down per entry
        assert legend_texts(ax) == [r'+1$\sigma$', r'-1$\sigma$']

    def test_it_sits_top_right(self, data):
        ax = _draw(BidirectionalBarChart(data))
        ax.figure.canvas.draw()
        bbox = ax.get_legend().get_window_extent().transformed(
            ax.transAxes.inverted())
        assert bbox.x1 > 0.8 and bbox.y1 > 0.8

    def test_it_uses_two_columns(self, data):
        ax = _draw(BidirectionalBarChart(data))
        ax.figure.canvas.draw()
        texts = ax.get_legend().get_texts()
        by_label = {t.get_text(): t.get_window_extent() for t in texts}
        up, first_dataset = by_label[r'+1$\sigma$'], by_label['A']
        # side-by-side columns: the first entries of each group share a row
        assert abs(up.y0 - first_dataset.y0) < 2.0
        assert first_dataset.x0 > up.x1

    def test_it_inherits_the_base_fontsize(self, data):
        plot = BidirectionalBarChart(data, styles={'legend': {'fontsize': 23}})
        ax = _draw(plot)
        assert ax.get_legend().get_texts()[0].get_fontsize() == 23


class TestBarStyles:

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

    def test_partial_bar_style_override_merges(self, data):
        # a partial override must not strip the other entries (the old
        # CONFIG merge replaced the whole dict)
        plot = BidirectionalBarChart(data, styles={'primary.up.bar': {'linewidth': 5}})
        ax = _draw(plot)
        widths = {patch.get_linewidth() for patch in ax.patches}
        assert 5.0 in widths and 2.0 in widths
        edgecolors = {matplotlib.colors.to_hex(p.get_edgecolor()) for p in ax.patches}
        assert '#f16767' in edgecolors

    def test_a_secondary_scoped_style_reaches_the_second_dataset_alone(self, data):
        """A secondary-scoped styles key styles the second dataset alone."""
        plot = BidirectionalBarChart(
            data, styles={'secondary.up.bar': {'linewidth': 6}})
        ax = _draw(plot)
        widths = sorted({patch.get_linewidth() for patch in ax.patches})
        assert widths == [0.0, 2.0, 6.0]

    def test_direction_color_override(self, data):
        plot = BidirectionalBarChart(data, color_map={'up': 'g', 'up.error': 'g'})
        ax = _draw(plot)
        edgecolors = {matplotlib.colors.to_hex(p.get_edgecolor()) for p in ax.patches}
        assert matplotlib.colors.to_hex('g') in edgecolors

    def test_a_user_bar_width_does_not_collide(self, data):
        # the derived width assigns on the styles copy, so the draw-time
        # width wins instead of colliding with the user entry
        plot = BidirectionalBarChart(data, styles={'bar': {'width': 0.4}})
        ax = _draw(plot)
        assert {patch.get_width() for patch in ax.patches} == {1.0}

    def test_a_user_zorder_does_not_collide(self, data):
        plot = BidirectionalBarChart(data, styles={'error.bar': {'zorder': 5}})
        ax = _draw(plot)
        assert 5 in {patch.get_zorder() for patch in ax.patches}

    def test_a_redraw_leaves_the_shared_state_intact(self, data):
        """A second draw keeps the user reading and mutates no shared dict."""
        styles = {'bar': {'linewidth': 9}}
        styles_before = _STYLES_AT_IMPORT
        config_before = _CONFIG_AT_IMPORT
        color_map_before = _COLOR_MAP_AT_IMPORT
        plot = BidirectionalBarChart(data, styles=styles)
        _draw(plot)
        plt.close('all')
        ax = _draw(plot)
        assert 9.0 in {patch.get_linewidth() for patch in ax.patches}
        assert BidirectionalBarChart.STYLES == styles_before
        assert BidirectionalBarChart.CONFIG == config_before
        assert BidirectionalBarChart.COLOR_MAP == color_map_before
        assert styles == {'bar': {'linewidth': 9}}


class TestLabelAutofit:
    """Long rotated x tick labels grow the figure instead of running
    off the bottom."""

    def _long_frame(self):
        return _frame([f'signal_region_with_a_long_name_{i}'
                       for i in range(8)])

    def _label_overflow(self, ax):
        fig = ax.figure
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bottoms = [label.get_window_extent(renderer).y0 / fig.dpi
                   for label in ax.get_xticklabels()]
        return -min(bottoms)

    def test_long_labels_fit_with_clearance(self):
        plot = BidirectionalBarChart(self._long_frame())
        ax = _draw(plot)
        clearance = -self._label_overflow(ax)
        assert clearance >= plot._margin_pad_inches() - 1e-6

    def test_the_config_switch_restores_the_overflow(self):
        plot = BidirectionalBarChart(self._long_frame(),
                                     config={'autofit_labels': False})
        ax = _draw(plot)
        assert self._label_overflow(ax) > 1.0

    def test_short_labels_leave_the_figure_nearly_untouched(self):
        # the shared fit keeps a tick-length clearance, so a label
        # sitting hard against the edge may grow the figure by up to
        # that pad; short labels never grow it more
        plot = BidirectionalBarChart(_frame(['a', 'b']))
        ax = _draw(plot)
        seed = plot.get_target_styles('figure')['figsize']
        size = ax.figure.get_size_inches()
        assert size[0] == pytest.approx(seed[0], abs=1e-6)
        assert seed[1] - 1e-6 <= size[1] <= seed[1] + plot._label_margin_pad() + 1e-6


class TestUnmergedLegends:

    def test_two_legends_draw_at_their_declared_locs(self, data):
        plot = BidirectionalBarChart(data, config={'merge_legend': False})
        ax = _draw(plot)
        ax.figure.canvas.draw()
        dataset_bbox = ax.get_legend().get_window_extent().transformed(
            ax.transAxes.inverted())
        updown = [a for a in ax.artists if hasattr(a, 'get_texts')][0]
        updown_bbox = updown.get_window_extent().transformed(
            ax.transAxes.inverted())
        assert updown_bbox.x1 > 0.8              # updown.legend: upper right
        assert dataset_bbox.x0 < 0.2             # dataset.legend: upper left
        assert {t.get_text() for t in updown.get_texts()} \
            == {r'+1$\sigma$', r'-1$\sigma$'}

    def test_the_updown_legend_styles_land(self, data):
        plot = BidirectionalBarChart(
            data, config={'merge_legend': False},
            styles={'updown.legend': {'fontsize': 30}})
        ax = _draw(plot)
        updown = [a for a in ax.artists if hasattr(a, 'get_texts')][0]
        assert updown.get_texts()[0].get_fontsize() == 30


class TestErrorColumns:

    @pytest.mark.parametrize('kwargs, match', [
        pytest.param({'yuperrattrib': 'uperr'},
                     'yuperrattrib was given without ydownerrattrib',
                     id='up-alone'),
        pytest.param({'ydownerrattrib': 'downerr'},
                     'ydownerrattrib was given without yuperrattrib',
                     id='down-alone'),
    ])
    def test_a_lone_error_column_raises_naming_the_missing_one(
            self, data, kwargs, match):
        with pytest.raises(ValueError, match=match):
            BidirectionalBarChart(data).draw('name', 'up', 'down', **kwargs)

    def test_missing_column_raises_with_the_dataset_name(self, data):
        with pytest.raises(ValueError, match='dataset "A".*nope'):
            BidirectionalBarChart(data).draw('name', 'nope', 'down')


class TestMergeOption:

    @pytest.mark.parametrize('names, merge_option, expected', [
        pytest.param(('b', 'c'), 'intersection', ['b'], id='intersection'),
        pytest.param(('b', 'c'), 'union', ['a', 'b', 'c'], id='union'),
        # union is what the "no common categories" diagnostic points at:
        # fully disjoint datasets draw the two name sets side by side
        pytest.param(('x', 'y'), 'union', ['a', 'b', 'x', 'y'],
                     id='union-disjoint'),
    ])
    def test_the_entries_two_datasets_share(self, names, merge_option,
                                            expected):
        data = {'A': _frame(['a', 'b']), 'B': _frame(list(names), seed=1)}
        ax = BidirectionalBarChart(data).draw(
            'name', 'up', 'down', merge_option=merge_option)
        assert [t.get_text() for t in ax.get_xticklabels()] == expected

    def test_a_disjoint_intersection_raises_clearly(self):
        data = {'A': _frame(['a', 'b']), 'B': _frame(['x', 'y'])}
        with pytest.raises(ValueError, match='no common'):
            BidirectionalBarChart(data).draw('name', 'up', 'down')

    def test_it_is_validated_with_a_single_dataset_too(self, data):
        with pytest.raises(ValueError, match='unknown merge option: bogus'):
            _draw(BidirectionalBarChart(data), datasets=['A'],
                  merge_option='bogus')


class TestDatasetSelection:
    """The uniform datasets= selection and its diagnostics."""

    def test_the_selection_order_assigns_the_roles(self, data):
        # the first named dataset draws as primary (solid bars), the second
        # as secondary (dashed), and the dataset legend follows the order
        plot = BidirectionalBarChart(data)
        ax = _draw(plot, datasets=['B', 'A'])
        texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert texts == [r'+1$\sigma$', r'-1$\sigma$', 'B', 'A']
        b_up = plot.legend_data['B.up'].handle
        a_up = plot.legend_data['A.up'].handle
        assert {p.get_linestyle() for p in b_up.patches} == {'-'}
        assert {p.get_linestyle() for p in a_up.patches} == {'--'}

    @pytest.mark.parametrize('third, draw_kwargs, match', [
        pytest.param(False, {'datasets': ['A', 'nope']},
                     r"unknown dataset name\(s\): 'nope'; known: \['A', 'B'\]",
                     id='unknown-name'),
        pytest.param(False, {'datasets': ['A', 'A']},
                     'must not contain duplicates', id='duplicate'),
        pytest.param(True, {'datasets': ['A', 'B', 'C']},
                     'only one or two dataset names', id='three-selected'),
        pytest.param(True, {},
                     'datasets= must be given for data with more than two '
                     'datasets', id='three-loaded'),
    ])
    def test_the_selection_diagnostics(self, data, third, draw_kwargs, match):
        if third:
            data['C'] = _frame(['a', 'b', 'c'], seed=2)
        with pytest.raises(ValueError, match=match):
            _draw(BidirectionalBarChart(data), **draw_kwargs)


class TestRegistry:

    @pytest.mark.parametrize('draw_kwargs, expected', [
        pytest.param({}, {'A.up', 'A.down', 'B.up', 'B.down',
                          'up', 'down', 'primary', 'secondary'},
                     id='both-datasets'),
        # the dataset component drops only for the unnamed single frame; a
        # named dataset keeps it even when drawn alone
        pytest.param({'datasets': ['A']}, {'A.up', 'A.down', 'up', 'down'},
                     id='one-of-two'),
    ])
    def test_the_registered_domains(self, data, draw_kwargs, expected):
        plot = BidirectionalBarChart(data)
        _draw(plot, **draw_kwargs)
        assert expected <= set(plot.legend_data.domains)

    def test_a_single_dataframe_registers_under_the_bare_keys(self):
        plot = BidirectionalBarChart(_frame(['a', 'b']))
        plot.draw('name', 'up', 'down')
        domains = set(plot.legend_data.domains)
        assert {'up', 'down'} <= domains
        assert not any(domain.startswith('data.') for domain in domains)
        assert 'primary' not in domains
        # the labeled variation proxies own the bare keys, replacing the
        # unlabeled bar entries registered first
        assert isinstance(plot.legend_data['up'].handle, Line2D)
        assert plot.legend_data['up'].label == r'+1$\sigma$'


class TestAxes:

    def test_xlim_covers_the_entries_with_margin(self, data):
        ax = _draw(BidirectionalBarChart(data))
        assert ax.get_xlim() == (0.0, 4.0)  # 3 entries, width 1

    def test_the_width_sets_the_entry_spacing_and_the_bars(self, data):
        """The draw-time width sets the entry spacing and the bar width."""
        ax = _draw(BidirectionalBarChart(data), width=2.0)
        assert ax.get_xlim() == (0.0, 8.0)
        assert {patch.get_width() for patch in ax.patches} == {2.0}
        assert list(ax.get_xticks()) == [2.0, 4.0, 6.0]

    def test_xticklabel_rotation_override(self, data):
        ax = _draw(BidirectionalBarChart(data), xticklabel_rotation=45)
        assert {t.get_rotation() for t in ax.get_xticklabels()} == {45.0}

    def test_the_y_limits_reach_the_axis(self, data):
        """The draw-time ymin/ymax reach the axis."""
        ax = _draw(BidirectionalBarChart(data), ymin=-5.0, ymax=5.0)
        assert ax.get_ylim() == (-5.0, 5.0)
