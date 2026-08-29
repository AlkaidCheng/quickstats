"""Tests for BidirectionalBarChart's map-driven styling."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
from matplotlib.lines import Line2D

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
        assert len(ax.patches) == 4  # up + down per entry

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

    def test_merged_legend_lists_the_canonical_order(self, data):
        ax = _draw(BidirectionalBarChart(data))
        texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert texts == [r'+1$\sigma$', r'-1$\sigma$', 'A', 'B']
        assert not [a for a in ax.artists if hasattr(a, 'get_texts')]

    def test_merged_legend_sits_top_right(self, data):
        ax = _draw(BidirectionalBarChart(data))
        ax.figure.canvas.draw()
        bbox = ax.get_legend().get_window_extent().transformed(
            ax.transAxes.inverted())
        assert bbox.x1 > 0.8 and bbox.y1 > 0.8

    def test_merged_legend_uses_two_columns(self, data):
        ax = _draw(BidirectionalBarChart(data))
        ax.figure.canvas.draw()
        texts = ax.get_legend().get_texts()
        by_label = {t.get_text(): t.get_window_extent() for t in texts}
        up, first_dataset = by_label[r'+1$\sigma$'], by_label['A']
        # side-by-side columns: the first entries of each group share a row
        assert abs(up.y0 - first_dataset.y0) < 2.0
        assert first_dataset.x0 > up.x1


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
        texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert texts[:2] == ['UP', 'DOWN']

    def test_dataset_labels_resolve_from_the_label_map(self, data):
        plot = BidirectionalBarChart(data, label_map={'A': 'First', 'B': 'Second'})
        ax = _draw(plot)
        texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert texts[2:] == ['First', 'Second']

    def test_single_dataset_merged_legend_lists_directions_only(self):
        plot = BidirectionalBarChart(_frame(['a', 'b']))
        ax = plot.draw('name', 'up', 'down')
        texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert texts == [r'+1$\sigma$', r'-1$\sigma$']

    def test_unmerged_draws_two_legends_at_their_declared_locs(self, data):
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

    def test_unmerged_updown_legend_styles_land(self, data):
        plot = BidirectionalBarChart(
            data, config={'merge_legend': False},
            styles={'updown.legend': {'fontsize': 30}})
        ax = _draw(plot)
        updown = [a for a in ax.artists if hasattr(a, 'get_texts')][0]
        assert updown.get_texts()[0].get_fontsize() == 30

    def test_merged_legend_inherits_the_base_fontsize(self, data):
        plot = BidirectionalBarChart(data, styles={'legend': {'fontsize': 23}})
        ax = _draw(plot)
        assert ax.get_legend().get_texts()[0].get_fontsize() == 23


class TestValidation:

    def test_empty_dict_raises(self):
        with pytest.raises(ValueError, match='at least one dataset'):
            BidirectionalBarChart({})

    def test_unreadable_input_raises(self):
        with pytest.raises(TypeError, match='cannot read str as DataFrame'):
            BidirectionalBarChart('not data')

    def test_an_unreadable_dataset_names_its_key(self):
        with pytest.raises(TypeError, match=r"data\['B'\]"):
            BidirectionalBarChart({'A': _frame(['a']), 'B': 'not data'})

    def test_a_dataset_of_columns_is_read_as_a_frame(self):
        # under the 'either' form a dict names datasets, so a dataset given as
        # its columns is one entry of that mapping
        frame = _frame(['a', 'b'])
        columns = {name: list(values) for name, values in frame.items()}
        plot = BidirectionalBarChart({'A': columns})
        assert list(plot.data['A'].columns) == list(frame.columns)

    def test_missing_column_raises_with_the_dataset_name(self, data):
        with pytest.raises(ValueError, match='dataset "A".*nope'):
            BidirectionalBarChart(data).draw('name', 'nope', 'down')

    def test_an_up_error_column_alone_raises_naming_the_missing_one(self, data):
        with pytest.raises(ValueError,
                           match='yuperrattrib was given without '
                                 'ydownerrattrib'):
            BidirectionalBarChart(data).draw('name', 'up', 'down',
                                             yuperrattrib='uperr')

    def test_a_down_error_column_alone_raises_naming_the_missing_one(self, data):
        with pytest.raises(ValueError,
                           match='ydownerrattrib was given without '
                                 'yuperrattrib'):
            BidirectionalBarChart(data).draw('name', 'up', 'down',
                                             ydownerrattrib='downerr')

    def test_disjoint_intersection_raises_clearly(self):
        data = {'A': _frame(['a', 'b']), 'B': _frame(['x', 'y'])}
        with pytest.raises(ValueError, match='no common'):
            BidirectionalBarChart(data).draw('name', 'up', 'down')

    def test_disjoint_union_draws(self):
        data = {'A': _frame(['a', 'b']), 'B': _frame(['x', 'y'])}
        ax = BidirectionalBarChart(data).draw('name', 'up', 'down',
                                              merge_option='union')
        assert len(ax.get_xticks()) == 4

    def test_registry_holds_bars_and_canonical_entries(self, data):
        plot = BidirectionalBarChart(data)
        _draw(plot)
        domains = set(plot.legend_data.domains)
        assert {'A.up', 'A.down', 'B.up', 'B.down',
                'up', 'down', 'primary', 'secondary'} <= domains

    def test_single_dataframe_registers_under_the_bare_keys(self):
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

    def test_xlim_covers_the_entries_with_margin(self, data):
        ax = _draw(BidirectionalBarChart(data))
        assert ax.get_xlim() == (0.0, 4.0)  # 3 entries, width 1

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

    def test_an_unknown_dataset_name_raises_the_standard_diagnostic(self, data):
        with pytest.raises(
                ValueError,
                match=r"unknown dataset name\(s\): 'nope'; known: \['A', 'B'\]"):
            _draw(BidirectionalBarChart(data), datasets=['A', 'nope'])

    def test_a_duplicate_selection_is_rejected(self, data):
        with pytest.raises(ValueError, match='must not contain duplicates'):
            _draw(BidirectionalBarChart(data), datasets=['A', 'A'])

    def test_more_than_two_datasets_require_a_selection(self, data):
        data['C'] = _frame(['a', 'b', 'c'], seed=2)
        with pytest.raises(ValueError,
                           match='datasets= must be given for data with more '
                                 'than two datasets'):
            _draw(BidirectionalBarChart(data))

    def test_at_most_two_datasets_may_be_selected(self, data):
        data['C'] = _frame(['a', 'b', 'c'], seed=2)
        with pytest.raises(ValueError,
                           match='only one or two dataset names'):
            _draw(BidirectionalBarChart(data), datasets=['A', 'B', 'C'])

    def test_merge_option_is_validated_with_a_single_dataset_too(self, data):
        with pytest.raises(ValueError, match='unknown merge option: bogus'):
            _draw(BidirectionalBarChart(data), datasets=['A'],
                  merge_option='bogus')

    def test_a_lone_named_dataset_keeps_its_dataset_key(self, data):
        # the dataset component drops only for the unnamed single frame; a
        # named dataset keeps it even when drawn alone
        plot = BidirectionalBarChart(data)
        _draw(plot, datasets=['A'])
        domains = set(plot.legend_data.domains)
        assert {'A.up', 'A.down', 'up', 'down'} <= domains


class TestWidthCollision:
    """The derived bar width assigns on the styles copy, so a user width
    never collides."""

    def test_a_user_bar_width_does_not_collide(self, data):
        plot = BidirectionalBarChart(data, styles={'bar': {'width': 0.4}})
        _draw(plot)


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
