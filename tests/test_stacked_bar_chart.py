"""Tests for StackedBarChart, the stacked sample-composition bar chart."""
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quickstats.plots import StackedBarChart


@pytest.fixture
def df():
    return pd.DataFrame(
        {'catA': [30.0, 10.0, 25.0],
         'catB': [50.0, 60.0, 25.0],
         'catC': [20.0, 30.0, 50.0]},
        index=['ggF', 'VBF', 'ttH'])


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close('all')


def _legend_texts(ax):
    legend = ax.get_legend()
    if legend is None:
        return []
    return [text.get_text() for text in legend.get_texts()]


def _legend_ncols(ax):
    legend = ax.get_legend()
    return getattr(legend, '_ncols', getattr(legend, '_ncol', None))


def _container_color(ax, index):
    return matplotlib.colors.to_hex(ax.containers[index].patches[0].get_facecolor())


class TestDraw:

    def test_default_draw(self, df):
        ax = StackedBarChart(df).draw()
        assert len(ax.patches) == 9
        assert ax.get_xlim() == (0.0, 100.0)
        assert [t.get_text() for t in ax.get_yticklabels()] == ['ggF', 'VBF', 'ttH']
        assert _legend_texts(ax) == ['catA', 'catB', 'catC']

    def test_rows_are_normalized_to_percent(self, df):
        ax = StackedBarChart(df * 7.0).draw()
        first_row = [p.get_width() for p in ax.patches if p.get_y() < 0]
        assert sum(first_row) == pytest.approx(100.0)

    def test_selection_orders_samples_and_categories(self, df):
        ax = StackedBarChart(df).draw(samples=['VBF', 'ggF'],
                                       categories=['catC', 'catA'])
        assert [t.get_text() for t in ax.get_yticklabels()] == ['VBF', 'ggF']
        assert _legend_texts(ax) == ['catC', 'catA']

    def test_unknown_selection_raises(self, df):
        with pytest.raises(ValueError, match='sample'):
            StackedBarChart(df).draw(samples=['nope'])
        with pytest.raises(ValueError, match='category'):
            StackedBarChart(df).draw(categories=['nope'])

    def test_auto_figsize_follows_config(self, df):
        ax = StackedBarChart(df, config={'fig_bar_width': 8,
                                          'fig_bar_height': 1.0}).draw()
        assert tuple(ax.figure.get_size_inches()) == (8.0, 3.0)

    def test_explicit_figure_figsize_wins(self, df):
        ax = StackedBarChart(df, styles={'figure': {'figsize': (7.0, 5.0)}}).draw()
        assert tuple(ax.figure.get_size_inches()) == pytest.approx((7.0, 5.0))

    def test_invalid_figsize_string_raises(self, df):
        with pytest.raises(ValueError, match='figsize'):
            StackedBarChart(df, styles={'figure': {'figsize': 'tiny'}}).draw()

    def test_tall_bars_clamp_the_padding(self, df):
        ax = StackedBarChart(df, styles={'barh': {'height': 1.5}}).draw()
        ymin, ymax = ax.get_ylim()
        n = len(df.index)
        assert ymin == pytest.approx(-0.75)
        assert ymax == pytest.approx(n - 1 + 0.75)

    def test_value_text_anchor_moves_the_texts(self, df):
        centered = StackedBarChart(df).draw()
        x_centered = sorted(t.get_position()[0] for t in centered.texts)
        import matplotlib.pyplot as plt
        plt.close('all')
        shifted = StackedBarChart(
            df, config={'value_text_anchor': (1.0, 0.5)}).draw()
        x_shifted = sorted(t.get_position()[0] for t in shifted.texts)
        assert x_shifted != x_centered
        assert x_shifted[-1] == pytest.approx(100.0)

    def test_draw_legend_config_off(self, df):
        ax = StackedBarChart(df, config={'draw_legend': False}).draw()
        assert ax.get_legend() is None

    def test_height_param_overrides_the_styles(self, df):
        ax = StackedBarChart(df).draw(height=0.5)
        assert {p.get_height() for p in ax.patches} == {0.5}

    def test_add_text_off_drops_the_percentages(self, df):
        ax = StackedBarChart(df).draw(add_text=False)
        assert not ax.texts

    def test_threshold_hides_small_percentages(self, df):
        ax = StackedBarChart(df).draw(threshold=30.0)
        printed = {t.get_text() for t in ax.texts}
        assert printed == {'30.0', '50.0', '60.0'}

    def test_integer_index_draws_with_string_names(self):
        frame = pd.DataFrame({'catA': [30.0, 10.0], 'catB': [70.0, 90.0]})
        ax = StackedBarChart(frame).draw()
        assert [t.get_text() for t in ax.get_yticklabels()] == ['0', '1']

    def test_zero_sum_row_raises(self, df):
        df.loc['VBF'] = 0.0
        with pytest.raises(ValueError, match='VBF'):
            StackedBarChart(df).draw()

    def test_non_finite_data_raises(self, df):
        df.loc['ttH', 'catB'] = np.nan
        with pytest.raises(ValueError, match='ttH'):
            StackedBarChart(df).draw()

    def test_unreadable_input_raises(self):
        with pytest.raises(TypeError, match='cannot read str as DataFrame'):
            StackedBarChart('not a composition')

    def test_a_mapping_of_columns_is_read_as_a_frame(self):
        plot = StackedBarChart({'catA': [0.6, 0.4], 'catB': [0.4, 0.6]})
        assert list(plot.data.columns) == ['catA', 'catB']

    def test_empty_dataframe_raises(self):
        with pytest.raises(ValueError, match='at least one'):
            StackedBarChart(pd.DataFrame())

    def test_duplicated_names_raise(self, df):
        duplicated = pd.concat([df, df.iloc[[0]]])
        with pytest.raises(ValueError, match='ggF'):
            StackedBarChart(duplicated)

    def test_caller_frame_is_not_aliased(self, df):
        plot = StackedBarChart(df)
        df.loc['ggF', 'catA'] = 1e6
        ax = plot.draw()
        assert max(p.get_width() for p in ax.patches) <= 100.0


class TestResolution:
    """Colors, labels and styles resolve through the target maps under the
    category/sample grammar."""

    def test_color_map_bare_key_reaches_the_category(self, df):
        ax = StackedBarChart(df, color_map={'catB': 'r'}).draw()
        assert _container_color(ax, 1) == matplotlib.colors.to_hex('r')

    def test_color_map_domain_key_reaches_the_category(self, df):
        ax = StackedBarChart(df, color_map={'category.catB': 'b'}).draw()
        assert _container_color(ax, 1) == matplotlib.colors.to_hex('b')

    def test_unmapped_categories_keep_the_cycle_colors(self, df):
        default_ax = StackedBarChart(df).draw()
        default_colors = [_container_color(default_ax, i) for i in range(3)]
        plt.close('all')
        ax = StackedBarChart(df, color_map={'catA': 'r'}).draw()
        assert _container_color(ax, 0) == matplotlib.colors.to_hex('r')
        assert [_container_color(ax, 1), _container_color(ax, 2)] \
            == default_colors[1:]

    def test_label_map_reaches_the_legend(self, df):
        ax = StackedBarChart(df, label_map={'category.catA': 'Cat A'}).draw()
        assert _legend_texts(ax) == ['Cat A', 'catB', 'catC']

    def test_label_map_reaches_the_yticklabels(self, df):
        ax = StackedBarChart(df, label_map={'sample.ggF': 'gg fusion'}).draw()
        assert [t.get_text() for t in ax.get_yticklabels()] \
            == ['gg fusion', 'VBF', 'ttH']

    def test_user_barh_color_does_not_collide(self, df):
        # a user styles color previously crashed with a duplicate-kwarg
        # TypeError; it now paints every unmapped category
        ax = StackedBarChart(df, styles={'barh': {'color': 'red'}}).draw()
        assert {_container_color(ax, i) for i in range(3)} \
            == {matplotlib.colors.to_hex('red')}

    def test_user_barh_label_does_not_collide(self, df):
        StackedBarChart(df, styles={'barh': {'label': 'x'}}).draw()

    def test_per_category_barh_styles(self, df):
        ax = StackedBarChart(
            df, styles={'category.catA.barh': {'hatch': '//'}}).draw()
        assert all(p.get_hatch() == '//' for p in ax.containers[0].patches)
        assert all(p.get_hatch() is None for p in ax.containers[1].patches)

    def test_value_text_color_override_is_honored(self, df):
        ax = StackedBarChart(
            df, styles={'value_text': {'color': 'magenta'}}).draw()
        assert {t.get_color() for t in ax.texts} == {'magenta'}

    def test_text_contrast_pair_resolves_through_color_map(self, df):
        ax = StackedBarChart(
            df, color_map={'text_on_dark': 'yellow',
                           'text_on_light': 'black'}).draw()
        assert {t.get_color() for t in ax.texts} <= {'yellow', 'black'}
        assert 'yellow' in {t.get_color() for t in ax.texts}

    def test_text_color_threshold_config(self, df):
        # with a zero threshold no section counts as dark
        ax = StackedBarChart(
            df, config={'text_color_threshold': 0.0}).draw()
        assert {t.get_color() for t in ax.texts} == {'darkgrey'}

    def test_dotted_category_name_raises(self, df):
        frame = df.rename(columns={'catA': 'cat.A'})
        with pytest.raises(ValueError, match='cat.A'):
            StackedBarChart(frame).draw()

    def test_reserved_name_is_refused(self, df):
        frame = df.rename(index={'ggF': 'text_on_dark'})
        with pytest.raises(ValueError, match='reserved'):
            StackedBarChart(frame).draw()

    def test_name_shared_by_sample_and_category_raises(self, df):
        frame = df.rename(index={'ggF': 'catA'})
        with pytest.raises(ValueError, match='one role'):
            StackedBarChart(frame).draw()


class TestLegend:

    def test_ncol_auto_matches_the_categories(self, df):
        ax = StackedBarChart(df).draw(categories=['catA', 'catB'])
        assert _legend_ncols(ax) == 2

    def test_ncol_styles_override(self, df):
        ax = StackedBarChart(df, styles={'legend': {'ncol': 2}}).draw()
        assert _legend_ncols(ax) == 2

    def test_legend_styles_reach_the_legend(self, df):
        ax = StackedBarChart(df, styles={'legend': {'fontsize': 20}}).draw()
        assert ax.get_legend().get_texts()[0].get_fontsize() == 20

    def test_registry_keys_are_the_raw_names(self, df):
        plot = StackedBarChart(df, label_map={'category.catA': 'Cat A'})
        plot.draw()
        assert plot.get_handle('catA') is not None

    def test_labelled_artist_trails_the_legend(self, df):
        plot = StackedBarChart(df)
        plot.add_vline(50.0, label='Half')
        ax = plot.draw()
        assert _legend_texts(ax) == ['catA', 'catB', 'catC', 'Half']


class TestNoMutation:

    def test_class_dicts_not_mutated(self, df):
        styles_before = {key: dict(value) for key, value in
                         StackedBarChart.STYLES.items()}
        config_before = dict(StackedBarChart.CONFIG)
        color_map_before = dict(StackedBarChart.COLOR_MAP)
        StackedBarChart(df, color_map={'catA': 'r'},
                         styles={'barh': {'height': 0.3}}).draw(height=0.6)
        assert {key: dict(value) for key, value in
                StackedBarChart.STYLES.items()} == styles_before
        assert dict(StackedBarChart.CONFIG) == config_before
        assert dict(StackedBarChart.COLOR_MAP) == color_map_before

    def test_caller_styles_not_mutated(self, df):
        styles = {'barh': {'height': 0.3}, 'value_text': {'fontsize': 8}}
        StackedBarChart(df, styles=styles).draw()
        assert styles == {'barh': {'height': 0.3}, 'value_text': {'fontsize': 8}}

    def test_redraw_on_one_instance(self, df):
        plot = StackedBarChart(df)
        plot.draw()
        plt.close('all')
        ax = plot.draw()
        assert _legend_texts(ax) == ['catA', 'catB', 'catC']
