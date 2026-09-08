"""Tests for TestStatisticDistributionPlot's record intake and styling."""
from copy import deepcopy

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.legend import Legend

from quickstats.concepts import HypoTestData, HypoTestPValues
from quickstats.plots import TestStatisticDistributionPlot as DistributionPlot

PVALUES = {'CLsplusb': 0.05, 'CLsplusbError': 0.01, 'CLb': 0.5,
           'CLbError': 0.01, 'CLs': 0.1, 'CLsError': 0.02}


def make_data():
    rng = np.random.default_rng(1)
    null = np.abs(rng.normal(size=200))
    alt = np.abs(rng.normal(size=200))
    return HypoTestData(
        null_teststats=null, null_weights=np.ones(200),
        alt_teststats=alt, alt_weights=np.ones(200),
        observed_teststat=1.0,
        observed_pvalues=HypoTestPValues(**PVALUES),
        expected_teststats={0: 1.0, 1: 1.5, 2: 2.0, -1: 0.5, -2: 0.25},
        expected_pvalues=HypoTestPValues(**PVALUES),
    )


@pytest.fixture
def data():
    return make_data()


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


class TestQuantileStyles:
    """The line extent derives from the ymax parameter via setdefault, so a
    user 'quantile' styles entry may carry ymin/ymax without colliding."""

    def test_a_user_ymax_does_not_collide_and_wins(self, data):
        plot = DistributionPlot(data, styles={'quantile': {'ymax': 0.5}})
        ax = plot.draw_frame()
        handles = plot.draw_quantiles(ax, data)
        assert handles
        for handle in handles.values():
            assert tuple(handle.get_ydata()) == (0, 0.5)

    def test_the_default_extent_is_unchanged(self, data):
        plot = DistributionPlot(data)
        ax = plot.draw_frame()
        handles = plot.draw_quantiles(ax, data)
        for key, handle in handles.items():
            assert tuple(handle.get_ydata()) == (0, 0.7)
            # only the m2sigma line escapes clipping
            assert handle.get_clip_on() is (key != 'm2sigma')


def make_plot(*args, **kwargs):
    return DistributionPlot(*args, **kwargs)


def toy_data(seed=3, offset=0.0):
    rng = np.random.RandomState(seed)
    null = rng.chisquare(1, 200)
    alt = rng.chisquare(1, 200) * 1.5
    return HypoTestData(
        null_teststats=null, null_weights=np.ones_like(null),
        alt_teststats=alt, alt_weights=np.ones_like(alt),
        observed_teststat=2.3 + offset,
        observed_pvalues=HypoTestPValues(
            CLsplusb=0.05, CLsplusbError=0.011, CLb=0.5, CLbError=0.012,
            CLs=0.1, CLsError=0.021),
        expected_teststats={0: 2.0 + offset, 1: 3.0 + offset,
                            2: 4.0 + offset, -1: 1.5 + offset,
                            -2: 1.0 + offset},
        expected_pvalues=HypoTestPValues(
            CLsplusb=0.06, CLsplusbError=0.013, CLb=0.5, CLbError=0.014,
            CLs=0.12, CLsError=0.022),
    )


def two_records(offset=0.25):
    return {'frequentist': toy_data(), 'hybrid': toy_data(7, offset=offset)}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def vline_at(ax, x):
    for line in ax.lines:
        xdata = np.asarray(line.get_xdata())
        if xdata.size == 2 and xdata[0] == xdata[1] and xdata[0] == x:
            return line
    raise AssertionError(f'no vertical line at x={x}')


def legends_of(ax):
    return [artist for artist in ax.get_children() if isinstance(artist, Legend)]


def errorbar_colors(ax):
    return [to_rgba(container.lines[0].get_color()) for container in ax.containers]


class TestRecordIntake:

    def test_a_single_record_is_one_unnamed_dataset(self):
        plot = make_plot(toy_data())
        assert plot.is_single_data()
        assert plot.dataset_names == []
        assert plot.resolve_datasets() == [None]

    def test_a_mapping_names_its_records(self):
        plot = make_plot(two_records())
        assert not plot.is_single_data()
        assert plot.dataset_names == ['frequentist', 'hybrid']
        assert plot.resolve_datasets() == ['frequentist', 'hybrid']
        assert plot.resolve_datasets(['hybrid']) == ['hybrid']

    def test_an_empty_mapping_is_refused(self):
        with pytest.raises(ValueError, match='at least one dataset'):
            make_plot({})

    def test_a_non_record_mapping_value_is_refused(self):
        with pytest.raises(TypeError,
                           match=r"data\['a'\].*hypothesis-test record"):
            make_plot({'a': 5})

    def test_a_dict_mapping_value_is_refused(self):
        with pytest.raises(TypeError,
                           match=r"data\['a'\].*HypoTestData"):
            make_plot({'a': {'some': 'dict'}})

    def test_field_like_mapping_keys_hit_the_reserved_names(self):
        # a dict is always a mapping, so quasi-record keys are caught by
        # the reserved-name refusal
        with pytest.raises(ValueError, match='reserved'):
            make_plot({'null': toy_data(), 'alt': toy_data(7)})

    def test_a_reserved_record_name_is_refused(self):
        with pytest.raises(ValueError, match='reserved'):
            make_plot({'quantile': toy_data()})

    def test_sec_data_is_removed(self):
        with pytest.raises(TypeError):
            make_plot(toy_data(), sec_data=toy_data(7))

    def test_datasets_selection_applies_to_mappings_only(self):
        with pytest.raises(ValueError, match='dict-form data only'):
            make_plot(toy_data()).draw(datasets=['frequentist'])

    def test_an_unknown_dataset_selection_is_refused(self):
        with pytest.raises(ValueError, match='unknown dataset'):
            make_plot(two_records()).draw(datasets=['run2'])


class TestSingleRecordParity:
    """A single record keeps the classic rendering: the standard distribution
    colors, solid quantile lines, and one two-column legend at the top-right
    anchor."""

    def test_the_standard_colors_and_quantile_style(self):
        ax = make_plot(toy_data()).draw(xmax=18)
        assert errorbar_colors(ax) == [to_rgba('#3B6FB6'), to_rgba('#C0392B')]
        line = vline_at(ax, 2.3)  # observed quantile
        assert line.get_linestyle() == '-'
        assert to_rgba(line.get_color()) == to_rgba('#1A1A1A')

    def test_one_legend_at_the_standard_anchor(self):
        ax = make_plot(toy_data()).draw(xmax=18)
        legends = legends_of(ax)
        assert len(legends) == 1
        legend = legends[0]
        assert legend._bbox_to_anchor._bbox.bounds[:2] == (0.58, 0.99)
        texts = [t.get_text() for t in legend.get_texts()]
        assert texts == [
            r'$\~{q}_{\mu}^{obs}$', r'$\~{q}_{\mu}^{exp}(-1\sigma)$',
            r'$\~{q}_{\mu}^{exp}(-2\sigma)$', r'$f(\~{q}_{\mu}|\mu)$ toys',
            r'$\~{q}_{\mu}^{exp}$', r'$\~{q}_{\mu}^{exp}(+1\sigma)$',
            r'$\~{q}_{\mu}^{exp}(+2\sigma)$', r'$f(\~{q}_{\mu}|0)$ toys',
        ]

    def test_repeated_draws_do_not_mutate_class_state(self):
        color_map = deepcopy(DistributionPlot.COLOR_MAP)
        styles = deepcopy(DistributionPlot.STYLES)
        plot = make_plot(toy_data())
        plot.draw(xmax=18)
        plot.draw(xmax=18)
        assert DistributionPlot.COLOR_MAP == color_map
        assert DistributionPlot.STYLES == styles


class TestMappingRecords:

    def test_records_after_the_first_take_their_positional_colors(self):
        ax = make_plot(two_records()).draw(xmax=18)
        assert errorbar_colors(ax) == [
            to_rgba('#3B6FB6'), to_rgba('#C0392B'),
            to_rgba('#9DC3E6'), to_rgba('#F1A9A0'),
        ]

    def test_a_positional_color_entry_recolors_that_position(self):
        ax = make_plot(two_records(),
                       color_map={'dataset_2.null': '#112233',
                                  'dataset_2.alt': '#445566'}).draw(xmax=18)
        assert errorbar_colors(ax) == [
            to_rgba('#3B6FB6'), to_rgba('#C0392B'),
            to_rgba('#112233'), to_rgba('#445566'),
        ]

    def test_a_record_named_like_a_position_is_refused(self):
        # 'dataset_2' names the second drawing position, so a record of
        # that name would take whichever record draws there
        with pytest.raises(ValueError, match='is reserved by the name shape'):
            make_plot({'dataset_2': toy_data(), 'other': toy_data(7)})

    def test_records_past_the_last_position_warn(self):
        import contextlib
        import io
        five = {f'r{i}': toy_data(seed=i, offset=0.1 * i)
                for i in range(1, 6)}
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            make_plot(five).draw(xmax=18)
        assert 'dataset_5' in buffer.getvalue()

    def test_a_position_entry_colors_a_late_record(self):
        five = {f'r{i}': toy_data(seed=i, offset=0.1 * i)
                for i in range(1, 6)}
        ax = make_plot(five, color_map={'dataset_5.null': '#00FF00',
                                        'dataset_5.alt': '#FF00FF'}
                       ).draw(xmax=18)
        assert errorbar_colors(ax)[-2:] == [to_rgba('#00FF00'),
                                            to_rgba('#FF00FF')]

    def test_a_record_name_wins_over_its_positional_entry(self):
        ax = make_plot(two_records(),
                       color_map={'dataset_2.null': '#112233',
                                  'hybrid.null': '#654321'}).draw(xmax=18)
        assert errorbar_colors(ax)[2] == to_rgba('#654321')

    def test_merged_legend_blocks_place_through_their_styles_entries(self):
        plot = make_plot(two_records(), styles={
            'quantiles.legend': {'bbox_to_anchor': (1.02, 0.85)},
            'distributions.legend': {'bbox_to_anchor': (1.02, 0.45)}})
        ax = plot.draw()
        legends = [ax.get_legend()] + [a for a in ax.artists
                                       if isinstance(a, Legend)]
        anchors = sorted(
            round(legend.get_bbox_to_anchor().transformed(
                ax.transAxes.inverted()).y1, 2)
            for legend in legends if legend is not None)
        assert anchors == [0.45, 0.85]

    def test_a_record_named_after_a_legend_block_is_refused(self):
        with pytest.raises(ValueError, match='reserved'):
            make_plot({'quantiles': toy_data(), 'hybrid': toy_data(7)})

    def test_the_second_record_quantiles_are_dashed_and_unclipped(self):
        ax = make_plot(two_records()).draw()
        line = vline_at(ax, 1.25)  # second record's -2 sigma quantile
        assert line.get_linestyle() == '--'
        assert line.get_clip_on() is False

    def test_the_legends_merge_and_stack(self):
        ax = make_plot(two_records()).draw(xmax=18)
        legends = legends_of(ax)
        assert len(legends) == 2
        quantile_legend, distribution_legend = legends
        assert quantile_legend._bbox_to_anchor._bbox.bounds[:2] == (0.58, 0.99)
        assert distribution_legend._bbox_to_anchor._bbox.bounds[:2] == \
            pytest.approx((0.58, 0.73))
        assert quantile_legend._ncols == 2
        assert distribution_legend._ncols == 1
        # the shared quantiles with one linestyle key per record, then the
        # four distributions
        assert len(quantile_legend.get_texts()) == 8
        assert [text.get_text() for text in quantile_legend.get_texts()][3::4] == [
            'frequentist', 'hybrid',
        ]
        assert [t.get_text() for t in distribution_legend.get_texts()] == [
            r'frequentist: $f(\~{q}_{\mu}|\mu)$ toys',
            r'hybrid: $f(\~{q}_{\mu}|\mu)$ toys',
            r'frequentist: $f(\~{q}_{\mu}|0)$ toys',
            r'hybrid: $f(\~{q}_{\mu}|0)$ toys',
        ]

    def test_record_labels_and_distribution_format_are_customizable(self):
        plot = make_plot(two_records(), label_map={
            'frequentist': 'Frequentist',
            'hybrid': 'Hybrid',
            'record_distribution': '%(distribution)s (%(record)s)',
        })
        legends = legends_of(plot.draw(xmax=18))
        quantile_legend, distribution_legend = legends
        assert [text.get_text() for text in quantile_legend.get_texts()][3::4] == [
            'Frequentist', 'Hybrid',
        ]
        assert [text.get_text() for text in distribution_legend.get_texts()] == [
            r'$f(\~{q}_{\mu}|\mu)$ toys (Frequentist)',
            r'$f(\~{q}_{\mu}|\mu)$ toys (Hybrid)',
            r'$f(\~{q}_{\mu}|0)$ toys (Frequentist)',
            r'$f(\~{q}_{\mu}|0)$ toys (Hybrid)',
        ]

    def test_a_record_specific_distribution_label_is_used_verbatim(self):
        plot = make_plot(two_records(), label_map={
            'hybrid.null': 'Hybrid null toys',
        })
        distribution_legend = legends_of(plot.draw(xmax=18))[1]
        assert [text.get_text() for text in distribution_legend.get_texts()] == [
            r'frequentist: $f(\~{q}_{\mu}|\mu)$ toys',
            'Hybrid null toys',
            r'frequentist: $f(\~{q}_{\mu}|0)$ toys',
            r'hybrid: $f(\~{q}_{\mu}|0)$ toys',
        ]

    def test_distinct_quantile_colors_fall_back_to_per_record_legends(self):
        plot = make_plot(two_records(),
                         color_map={'hybrid.observed': 'red'})
        ax = plot.draw(xmax=18)
        legends = legends_of(ax)
        assert len(legends) == 2
        for legend in legends:
            assert len(legend.get_texts()) == 8

    def test_the_annotation_blocks_stack(self):
        ax = make_plot(two_records()).draw(xmax=18)
        positions = [tuple(np.round(t.xy, 6)) for t in ax.texts]
        assert positions == [
            (1.02, 0.94), (1.02, 1.0),   # first record: box, header
            (1.02, 0.5), (1.02, 0.56),   # second record: box, header
        ]

    def test_a_single_named_record_draws_under_its_domain(self):
        plot = make_plot({'frequentist': toy_data()})
        ax = plot.draw(xmax=18)
        assert errorbar_colors(ax) == [to_rgba('#3B6FB6'), to_rgba('#C0392B')]
        # a named record's block carries its header
        assert len(ax.texts) == 2
        assert 'frequentist.null' in plot.legend_data.domains


class TestMappingOverrides:

    def test_a_record_scoped_color_reaches_the_artists(self):
        plot = make_plot(two_records(),
                         color_map={'hybrid.null': '#123456'})
        ax = plot.draw(xmax=18)
        # the record-scoped color wins for the null distribution; the
        # unscoped alt keeps its positional color
        assert errorbar_colors(ax) == [
            to_rgba('#3B6FB6'), to_rgba('#C0392B'),
            to_rgba('#123456'), to_rgba('#F1A9A0'),
        ]

    def test_a_record_scoped_source_reaches_its_stats_box(self):
        plot = make_plot(two_records(offset=1.0),
                         label_map={'hybrid.source': 'hybrid toys'})
        ax = plot.draw()
        assert '(toys)' in ax.texts[0].get_text()
        assert '(hybrid toys)' in ax.texts[2].get_text()

    def test_a_record_scoped_quantile_style_wins_over_the_default(self):
        plot = make_plot(two_records(),
                         styles={'hybrid.quantile': {'linestyle': ':'}})
        ax = plot.draw()
        assert vline_at(ax, 1.25).get_linestyle() == ':'


class TestAxisLabels:

    def test_the_defaults_carry_the_filled_placeholders(self):
        ax = make_plot(toy_data()).draw(xmax=18, nbins=75)
        assert ax.get_xlabel() == r'$\~{q}_{\mu}$'
        assert ax.get_ylabel() == 'Normalized Entries / 0.240'

    def test_teststat_override_reaches_the_xlabel(self):
        plot = make_plot(
            toy_data(), label_map={'teststat': r'q_{\mu}'})
        assert plot.draw().get_xlabel() == r'$q_{\mu}$'

    def test_a_plain_user_label_passes_through(self):
        ax = make_plot(toy_data()).draw(xlabel='q', ylabel='Entries (50%)')
        assert ax.get_xlabel() == 'q'
        assert ax.get_ylabel() == 'Entries (50%)'

    def test_explicit_parameters_win(self):
        ax = make_plot(toy_data()).draw(
            xlabel='q', ylabel='N')
        assert ax.get_xlabel() == 'q'
        assert ax.get_ylabel() == 'N'


class TestStatsBox:

    def test_default_text_carries_the_source_tag(self):
        ax = make_plot(toy_data()).draw()
        text = ax.texts[0].get_text()
        assert r'$p_{\mu}^{obs}$(toys)    = 0.0500 $\pm$ 0.0110' in text
        assert '     # converged null : 200' in text

    def test_source_override_reaches_the_stats_box(self):
        plot = make_plot(
            toy_data(), label_map={'source': 'asimov'})
        text = plot.draw().texts[0].get_text()
        assert '(asimov)' in text
        assert '(toys)' not in text

    def test_stats_box_template_override(self):
        plot = make_plot(
            toy_data(), label_map={'stats_box': 'CLs = %(obs_CLs).2f'})
        ax = plot.draw()
        assert ax.texts[0].get_text() == 'CLs = 0.10'


class TestQuantileClipOn:

    def test_m2sigma_line_is_unclipped_by_default(self):
        ax = make_plot(toy_data()).draw()
        assert vline_at(ax, 1.0).get_clip_on() is False
        assert vline_at(ax, 2.0).get_clip_on() is True

    def test_the_styles_entry_overrides_it(self):
        plot = make_plot(
            toy_data(), styles={'m2sigma.quantile': {'clip_on': True}})
        assert vline_at(plot.draw(), 1.0).get_clip_on() is True
