"""Tests for StackedBarChart, the stacked sample-composition bar chart."""
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quickstats.plots import StackedBarChart
from tests.helpers import legend_texts


@pytest.fixture
def df():
    return pd.DataFrame(
        {'catA': [30.0, 10.0, 25.0],
         'catB': [50.0, 60.0, 25.0],
         'catC': [20.0, 30.0, 50.0]},
        index=['ggF', 'VBF', 'ttH'])


def _legend_columns(ax):
    """Return the column count of the drawn legend, as the distinct x
    positions of its entry texts."""
    legend = ax.get_legend()
    legend.figure.canvas.draw()
    return len({round(text.get_window_extent().x0, 1)
                for text in legend.get_texts()})


def _container_color(ax, index):
    return matplotlib.colors.to_hex(ax.containers[index].patches[0].get_facecolor())


class TestDraw:

    def test_default_draw(self, df):
        ax = StackedBarChart(df).draw()
        assert len(ax.patches) == 9
        assert ax.get_xlim() == (0.0, 100.0)
        assert [t.get_text() for t in ax.get_yticklabels()] == ['ggF', 'VBF', 'ttH']
        assert legend_texts(ax) == ['catA', 'catB', 'catC']

    def test_rows_are_normalized_to_percent(self, df):
        ax = StackedBarChart(df * 7.0).draw()
        first_row = [p.get_width() for p in ax.patches if p.get_y() < 0]
        assert sum(first_row) == pytest.approx(100.0)

    def test_selection_orders_samples_and_categories(self, df):
        ax = StackedBarChart(df).draw(samples=['VBF', 'ggF'],
                                       categories=['catC', 'catA'])
        assert [t.get_text() for t in ax.get_yticklabels()] == ['VBF', 'ggF']
        assert legend_texts(ax) == ['catC', 'catA']

    def test_unknown_selection_raises(self, df):
        with pytest.raises(ValueError, match='sample'):
            StackedBarChart(df).draw(samples=['nope'])
        with pytest.raises(ValueError, match='category'):
            StackedBarChart(df).draw(categories=['nope'])

    def test_tall_bars_clamp_the_padding(self, df):
        ax = StackedBarChart(df, styles={'barh': {'height': 1.5}}).draw()
        ymin, ymax = ax.get_ylim()
        n = len(df.index)
        assert ymin == pytest.approx(-0.75)
        assert ymax == pytest.approx(n - 1 + 0.75)

    def test_height_param_overrides_the_styles(self, df):
        ax = StackedBarChart(df).draw(height=0.5)
        assert {p.get_height() for p in ax.patches} == {0.5}

    def test_integer_index_draws_with_string_names(self):
        frame = pd.DataFrame({'catA': [30.0, 10.0], 'catB': [70.0, 90.0]})
        ax = StackedBarChart(frame).draw()
        assert [t.get_text() for t in ax.get_yticklabels()] == ['0', '1']

    def test_caller_frame_is_not_aliased(self, df):
        plot = StackedBarChart(df)
        df.loc['ggF', 'catA'] = 1e6
        ax = plot.draw()
        assert max(p.get_width() for p in ax.patches) <= 100.0


class TestFigsize:
    """The 'auto' figure figsize sizes the figure from the bar-count config;
    an explicit pair wins and any other string is refused."""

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


class TestLabelFit:

    def test_labels_inside_the_figure_leave_its_size(self, df):
        fitted = StackedBarChart(df).draw().figure.get_size_inches()
        unfitted = StackedBarChart(
            df, config={'autofit_labels': False}).draw().figure.get_size_inches()
        assert tuple(fitted) == tuple(unfitted)


class TestValueText:
    """The percentage printed in each bar section takes its precision, place
    and color from the draw arguments, the config and the color map."""

    def test_add_text_off_drops_the_percentages(self, df):
        ax = StackedBarChart(df).draw(add_text=False)
        assert not ax.texts

    def test_threshold_hides_small_percentages(self, df):
        ax = StackedBarChart(df).draw(threshold=30.0)
        printed = {t.get_text() for t in ax.texts}
        assert printed == {'30.0', '50.0', '60.0'}

    @pytest.mark.parametrize('precision, expected', [
        pytest.param(1, '33.3', id='default'),
        pytest.param(3, '33.333', id='three-places'),
    ])
    def test_the_precision_sets_the_printed_decimals(self, precision, expected):
        thirds = pd.DataFrame({'catA': [1.0], 'catB': [1.0], 'catC': [1.0]},
                              index=['ggF'])
        ax = StackedBarChart(thirds).draw(precision=precision)
        assert {t.get_text() for t in ax.texts} == {expected}

    @pytest.mark.parametrize('anchor, expected', [
        # None leaves the class default (0.5, 0.5) in place
        pytest.param(None, (15.0, 0.0), id='default'),
        pytest.param((1.0, 0.5), (30.0, 0.0), id='right-edge'),
        pytest.param((0.5, 1.0), (15.0, 0.4), id='bar-top'),
    ])
    def test_value_text_anchor_places_the_texts(self, df, anchor, expected):
        # the first text is the first sample's first category ('30.0')
        config = {} if anchor is None else {'value_text_anchor': anchor}
        ax = StackedBarChart(df, config=config).draw()
        assert ax.texts[0].get_text() == '30.0'
        assert ax.texts[0].get_position() == pytest.approx(expected)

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
        assert {t.get_color() for t in ax.texts} == {'darkgray'}


class TestResolution:
    """Colors, labels and styles resolve through the target maps under the
    category/sample grammar."""

    @pytest.mark.parametrize('color_map, expected', [
        pytest.param({'catB': 'r'}, '#ff0000', id='bare-key'),
        pytest.param({'category.catB': 'b'}, '#0000ff', id='domain-key'),
    ])
    def test_a_color_map_key_reaches_the_category(self, df, color_map, expected):
        ax = StackedBarChart(df, color_map=color_map).draw()
        assert _container_color(ax, 1) == expected

    def test_unmapped_categories_keep_the_cycle_colors(self, df):
        default_ax = StackedBarChart(df).draw()
        default_colors = [_container_color(default_ax, i) for i in range(3)]
        plt.close('all')
        ax = StackedBarChart(df, color_map={'catA': 'r'}).draw()
        assert _container_color(ax, 0) == matplotlib.colors.to_hex('r')
        assert [_container_color(ax, 1), _container_color(ax, 2)] \
            == default_colors[1:]

    def test_the_color_cycle_supplies_the_fallback_colors(self, df):
        ax = StackedBarChart(df, color_cycle='viridis').draw()
        default = StackedBarChart(df).draw()
        assert [_container_color(ax, i) for i in range(3)] \
            != [_container_color(default, i) for i in range(3)]
        assert len({_container_color(ax, i) for i in range(3)}) == 3

    def test_label_map_reaches_the_legend(self, df):
        ax = StackedBarChart(df, label_map={'category.catA': 'Cat A'}).draw()
        assert legend_texts(ax) == ['Cat A', 'catB', 'catC']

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

    def test_a_user_barh_label_takes_every_legend_entry(self, df):
        ax = StackedBarChart(df, styles={'barh': {'label': 'x'}}).draw()
        assert legend_texts(ax) == ['x', 'x', 'x']

    def test_per_category_barh_styles(self, df):
        ax = StackedBarChart(
            df, styles={'category.catA.barh': {'hatch': '//'}}).draw()
        assert all(p.get_hatch() == '//' for p in ax.containers[0].patches)
        assert all(p.get_hatch() is None for p in ax.containers[1].patches)


class TestNameValidation:
    """Sample and category names must follow the grammar, and the composition
    they carry must be usable."""

    @pytest.mark.parametrize('rename, match', [
        pytest.param(lambda df: df.rename(columns={'catA': 'cat.A'}), 'cat.A',
                     id='dotted-category'),
        pytest.param(lambda df: df.rename(index={'ggF': 'text_on_dark'}),
                     'reserved', id='reserved-name'),
        pytest.param(lambda df: df.rename(index={'ggF': 'catA'}), 'one role',
                     id='shared-by-both-roles'),
    ])
    def test_a_refused_name(self, df, rename, match):
        with pytest.raises(ValueError, match=match):
            StackedBarChart(rename(df)).draw()

    def test_a_draw_binds_its_names_until_the_next_draw(self, df):
        plot = StackedBarChart(df)
        plot.draw(samples=['ggF'])
        with pytest.raises(ValueError, match='one role'):
            plot.add_text('text', 0.5, 0.5, name='ggF')
        plot.draw(samples=['VBF'])
        plot.add_text('text', 0.5, 0.5, name='ggF')
        assert 'ggF' in plot.artists

    @pytest.mark.parametrize('build, match', [
        pytest.param(lambda df: df.assign(catA=[30.0, 0.0, 25.0],
                                          catB=[50.0, 0.0, 25.0],
                                          catC=[20.0, 0.0, 50.0]),
                     'VBF', id='zero-sum-row'),
        pytest.param(lambda df: df.assign(catB=[50.0, 60.0, np.nan]), 'ttH',
                     id='non-finite'),
        pytest.param(lambda df: pd.concat([df, df.iloc[[0]]]), 'ggF',
                     id='duplicated-name'),
        pytest.param(lambda df: pd.DataFrame(), 'at least one',
                     id='empty-frame'),
    ])
    def test_bad_data_raises_naming_the_row(self, df, build, match):
        with pytest.raises(ValueError, match=match):
            StackedBarChart(build(df)).draw()


class TestLegend:

    @pytest.mark.parametrize('options, draw_kwargs, expected', [
        pytest.param({}, {'categories': ['catA', 'catB']}, 2, id='auto'),
        pytest.param({'styles': {'legend': {'ncol': 2}}}, {}, 2,
                     id='styles-override'),
        pytest.param({}, {}, 3, id='auto-all-categories'),
    ])
    def test_the_legend_column_count(self, df, options, draw_kwargs, expected):
        ax = StackedBarChart(df, **options).draw(**draw_kwargs)
        assert _legend_columns(ax) == expected

    def test_legend_styles_reach_the_legend(self, df):
        ax = StackedBarChart(df, styles={'legend': {'fontsize': 20}}).draw()
        assert ax.get_legend().get_texts()[0].get_fontsize() == 20

    def test_draw_legend_config_off(self, df):
        ax = StackedBarChart(df, config={'draw_legend': False}).draw()
        assert ax.get_legend() is None

    def test_registry_keys_are_the_raw_names(self, df):
        plot = StackedBarChart(df, label_map={'category.catA': 'Cat A'})
        plot.draw()
        assert plot.get_handle('catA') is not None

    def test_labeled_artist_trails_the_legend(self, df):
        plot = StackedBarChart(df)
        plot.add_vline(50.0, label='Half')
        ax = plot.draw()
        assert legend_texts(ax) == ['catA', 'catB', 'catC', 'Half']


class TestNoMutation:

    def test_a_redraw_leaves_the_shared_state_intact(self, df):
        styles = {'barh': {'height': 0.3}, 'value_text': {'fontsize': 8}}
        styles_before = {key: dict(value) for key, value in
                         StackedBarChart.STYLES.items()}
        config_before = dict(StackedBarChart.CONFIG)
        color_map_before = dict(StackedBarChart.COLOR_MAP)
        plot = StackedBarChart(df, color_map={'catA': 'r'}, styles=styles)
        plot.draw(height=0.6)
        plt.close('all')
        ax = plot.draw()
        assert legend_texts(ax) == ['catA', 'catB', 'catC']
        assert {key: dict(value) for key, value in
                StackedBarChart.STYLES.items()} == styles_before
        assert dict(StackedBarChart.CONFIG) == config_before
        assert dict(StackedBarChart.COLOR_MAP) == color_map_before
        assert styles == {'barh': {'height': 0.3},
                          'value_text': {'fontsize': 8}}
