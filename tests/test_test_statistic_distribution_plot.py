"""Tests for TestStatisticDistributionPlot's record intake and styling."""
from copy import deepcopy

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.legend import Legend

from quickstats.concepts import HypoTestData, HypoTestPValues
from quickstats.plots import TestStatisticDistributionPlot as DistributionPlot


# the class dicts as declared, captured before any test draws
_STYLES_AT_IMPORT = deepcopy(DistributionPlot.STYLES)
_CONFIG_AT_IMPORT = deepcopy(DistributionPlot.CONFIG)
_COLOR_MAP_AT_IMPORT = deepcopy(DistributionPlot.COLOR_MAP)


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


def make_plot(*args, **kwargs):
    return DistributionPlot(*args, **kwargs)


def two_records(offset=0.25):
    return {'frequentist': toy_data(), 'hybrid': toy_data(7, offset=offset)}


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


class TestQuantileStyles:
    """The line extent derives from the ymax parameter via setdefault, so a
    user 'quantile' styles entry may carry ymin/ymax without colliding."""

    def test_a_user_ymax_does_not_collide_and_wins(self):
        data = toy_data()
        plot = make_plot(data, styles={'quantile': {'ymax': 0.5}})
        ax = plot.draw_frame()
        handles = plot.draw_quantiles(ax, data)
        assert handles
        for handle in handles.values():
            assert tuple(handle.get_ydata()) == (0, 0.5)

    def test_the_default_extent_is_unchanged(self):
        data = toy_data()
        plot = make_plot(data)
        ax = plot.draw_frame()
        handles = plot.draw_quantiles(ax, data)
        for key, handle in handles.items():
            assert tuple(handle.get_ydata()) == (0, 0.7)
            # only the m2sigma line escapes clipping
            assert handle.get_clip_on() is (key != 'm2sigma')


class TestRecordIntake:
    """A record or a mapping of records; the mapping's keys name the drawn
    datasets."""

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

    @pytest.mark.parametrize('value, match', [
        pytest.param(5, r"data\['a'\].*hypothesis-test record",
                     id='not-a-record'),
        pytest.param({'some': 'dict'}, r"data\['a'\].*HypoTestData",
                     id='a-dict'),
    ])
    def test_a_non_record_mapping_value_is_refused(self, value, match):
        with pytest.raises(TypeError, match=match):
            make_plot({'a': value})

    @pytest.mark.parametrize('names, match', [
        # a dict is always a mapping, so quasi-record keys are caught by
        # the reserved-name refusal
        pytest.param(['null', 'alt'], 'reserved', id='record-fields'),
        pytest.param(['quantile'], 'reserved', id='quantile-artist'),
        pytest.param(['quantiles', 'other'], 'reserved', id='legend-block'),
        # 'dataset_2' names the second drawing position, so a record of
        # that name would take whichever record draws there
        pytest.param(['dataset_2', 'other'], 'is reserved by the name shape',
                     id='drawing-position'),
    ])
    def test_a_reserved_record_name_is_refused(self, names, match):
        with pytest.raises(ValueError, match=match):
            make_plot({name: toy_data(seed=index + 3)
                       for index, name in enumerate(names)})

    def test_sec_data_is_removed(self):
        with pytest.raises(TypeError):
            make_plot(toy_data(), sec_data=toy_data(7))

    def test_a_dataset_subset_draws_only_its_record(self):
        plot = make_plot(two_records())
        ax = plot.draw(xmax=18, datasets=['hybrid'])
        assert len(ax.containers) == 2      # the selected record's null and alt
        assert 'hybrid.null' in plot.legend_data.domains
        assert 'frequentist.null' not in plot.legend_data.domains

    def test_datasets_selection_applies_to_mappings_only(self):
        with pytest.raises(ValueError, match='dict-form data only'):
            make_plot(toy_data()).draw(datasets=['frequentist'])


class TestSingleRecordParity:
    """A single record keeps the classic rendering: the standard distribution
    colors and one two-column legend at the top-right anchor."""

    def test_a_redraw_leaves_the_shared_state_intact(self):
        color_map_before = _COLOR_MAP_AT_IMPORT
        styles_before = _STYLES_AT_IMPORT
        config_before = _CONFIG_AT_IMPORT
        plot = make_plot(toy_data())
        plot.draw(xmax=18)
        ax = plot.draw(xmax=18)
        # the second draw still paints the standard distribution colors
        assert errorbar_colors(ax) == [to_rgba('#3B6FB6'), to_rgba('#C0392B')]
        assert DistributionPlot.COLOR_MAP == color_map_before
        assert DistributionPlot.STYLES == styles_before
        assert DistributionPlot.CONFIG == config_before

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


class TestRecordColors:
    """A record takes the colors of its drawing position; an entry naming
    the record outranks the position's."""

    @pytest.mark.parametrize('build, expected', [
        pytest.param(lambda: make_plot(toy_data()),
                     ['#3B6FB6', '#C0392B'], id='single-record'),
        pytest.param(lambda: make_plot({'frequentist': toy_data()}),
                     ['#3B6FB6', '#C0392B'], id='single-named-record'),
        pytest.param(lambda: make_plot(two_records()),
                     ['#3B6FB6', '#C0392B', '#9DC3E6', '#F1A9A0'],
                     id='positional-defaults'),
        pytest.param(lambda: make_plot(two_records(),
                                       color_map={'dataset_2.null': '#112233',
                                                  'dataset_2.alt': '#445566'}),
                     ['#3B6FB6', '#C0392B', '#112233', '#445566'],
                     id='position-entry'),
        pytest.param(lambda: make_plot(two_records(),
                                       color_map={'dataset_2.null': '#112233',
                                                  'hybrid.null': '#654321'}),
                     ['#3B6FB6', '#C0392B', '#654321', '#F1A9A0'],
                     id='record-name-wins'),
        pytest.param(lambda: make_plot(two_records(),
                                       color_map={'hybrid.null': '#123456'}),
                     ['#3B6FB6', '#C0392B', '#123456', '#F1A9A0'],
                     id='record-scoped-color'),
    ])
    def test_the_distribution_colors(self, build, expected):
        ax = build().draw(xmax=18)
        assert errorbar_colors(ax) == [to_rgba(color) for color in expected]

    def test_records_past_the_last_position_warn(self, capsys):
        five = {f'r{i}': toy_data(seed=i, offset=0.1 * i)
                for i in range(1, 6)}
        make_plot(five).draw(xmax=18)
        assert 'dataset_5' in capsys.readouterr().out

    def test_a_position_entry_colors_a_late_record(self):
        five = {f'r{i}': toy_data(seed=i, offset=0.1 * i)
                for i in range(1, 6)}
        ax = make_plot(five, color_map={'dataset_5.null': '#00FF00',
                                        'dataset_5.alt': '#FF00FF'}
                       ).draw(xmax=18)
        assert errorbar_colors(ax)[-2:] == [to_rgba('#00FF00'),
                                            to_rgba('#FF00FF')]


class TestQuantileLines:

    @pytest.mark.parametrize('options, x, linestyle, clip_on', [
        pytest.param({}, 2.3, '-', True, id='observed-solid-and-clipped'),
        pytest.param({}, 1.0, '-', False, id='m2sigma-unclipped'),
        pytest.param({}, 2.0, '-', True, id='median-clipped'),
        pytest.param({'styles': {'m2sigma.quantile': {'clip_on': True}}},
                     1.0, '-', True, id='styles-entry-clips-m2sigma'),
    ])
    def test_a_single_records_quantile_line(self, options, x, linestyle,
                                            clip_on):
        line = vline_at(make_plot(toy_data(), **options).draw(), x)
        assert line.get_linestyle() == linestyle
        assert line.get_clip_on() is clip_on

    def test_the_observed_line_takes_the_standard_color(self):
        line = vline_at(make_plot(toy_data()).draw(xmax=18), 2.3)
        assert to_rgba(line.get_color()) == to_rgba('#1A1A1A')

    @pytest.mark.parametrize('options, expected', [
        pytest.param({}, '--', id='positional-linestyle'),
        pytest.param({'styles': {'hybrid.quantile': {'linestyle': ':'}}}, ':',
                     id='record-scoped-style'),
    ])
    def test_the_second_records_quantile_line(self, options, expected):
        ax = make_plot(two_records(), **options).draw()
        line = vline_at(ax, 1.25)   # the second record's -2 sigma quantile
        assert line.get_linestyle() == expected
        assert line.get_clip_on() is False


class TestMappingLegends:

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

    def test_merge_quantile_legend_off_gives_per_record_blocks(self):
        ax = make_plot(two_records()).draw(xmax=18,
                                           merge_quantile_legend=False)
        legends = legends_of(ax)
        assert len(legends) == 2
        for legend in legends:
            assert len(legend.get_texts()) == 8


class TestStatsBox:

    def test_the_annotation_blocks_stack(self):
        ax = make_plot(two_records()).draw(xmax=18)
        positions = [tuple(np.round(t.xy, 6)) for t in ax.texts]
        assert positions == [
            (1.02, 0.94), (1.02, 1.0),   # first record: box, header
            (1.02, 0.5), (1.02, 0.56),   # second record: box, header
        ]

    def test_a_named_record_carries_a_header(self):
        plot = make_plot({'frequentist': toy_data()})
        ax = plot.draw(xmax=18)
        assert len(ax.texts) == 2
        assert 'frequentist.null' in plot.legend_data.domains

    def test_draw_annotation_off_drops_the_boxes(self):
        ax = make_plot(two_records()).draw(xmax=18, draw_annotation=False)
        assert not ax.texts

    @pytest.mark.parametrize('label_map, present, absent', [
        pytest.param({}, ['(toys)'], [], id='default-source-tag'),
        pytest.param({'source': 'asimov'}, ['(asimov)'], ['(toys)'],
                     id='source-override'),
    ])
    def test_the_source_tag(self, label_map, present, absent):
        text = make_plot(toy_data(),
                         label_map=label_map).draw().texts[0].get_text()
        for fragment in present:
            assert fragment in text
        for fragment in absent:
            assert fragment not in text

    def test_default_text_carries_the_pvalues_and_counts(self):
        ax = make_plot(toy_data()).draw()
        text = ax.texts[0].get_text()
        assert r'$p_{\mu}^{obs}$(toys)    = 0.0500 $\pm$ 0.0110' in text
        assert '     # converged null : 200' in text

    def test_a_record_scoped_source_reaches_its_stats_box(self):
        plot = make_plot(two_records(offset=1.0),
                         label_map={'hybrid.source': 'hybrid toys'})
        ax = plot.draw()
        assert '(toys)' in ax.texts[0].get_text()
        assert '(hybrid toys)' in ax.texts[2].get_text()

    def test_stats_box_template_override(self):
        plot = make_plot(
            toy_data(), label_map={'stats_box': 'CLs = %(obs_CLs).2f'})
        ax = plot.draw()
        assert ax.texts[0].get_text() == 'CLs = 0.10'


class TestAxes:

    @pytest.mark.parametrize('draw_kwargs, xlabel, ylabel', [
        pytest.param({'xmax': 18, 'nbins': 75}, r'$\~{q}_{\mu}$',
                     'Normalized Entries / 0.240', id='filled-placeholders'),
        pytest.param({'xlabel': 'q', 'ylabel': 'Entries (50%)'}, 'q',
                     'Entries (50%)', id='plain-user-labels'),
    ])
    def test_the_axis_labels(self, draw_kwargs, xlabel, ylabel):
        ax = make_plot(toy_data()).draw(**draw_kwargs)
        assert ax.get_xlabel() == xlabel
        assert ax.get_ylabel() == ylabel

    def test_teststat_override_reaches_the_xlabel(self):
        plot = make_plot(
            toy_data(), label_map={'teststat': r'q_{\mu}'})
        assert plot.draw().get_xlabel() == r'$q_{\mu}$'

    def test_nbins_sets_the_histogram_binning(self):
        ax = make_plot(toy_data()).draw(xmax=10, nbins=20)
        centers = ax.containers[0].lines[0].get_xdata()
        assert len(centers) == 20
        assert centers[0] == pytest.approx(0.25)

    def test_the_limits_follow_xmax_and_ymax(self):
        ax = make_plot(toy_data()).draw(xmax=12, ymax=50.0)
        assert ax.get_xlim() == (0.0, 12.0)
        assert ax.get_ylim()[1] == pytest.approx(50.0)

    def test_the_label_styles_reach_the_axis_labels(self):
        ax = make_plot(toy_data(), styles={'xlabel': {'fontsize': 9},
                                           'ylabel': {'fontsize': 30}}).draw()
        assert ax.xaxis.label.get_fontsize() == 9
        assert ax.yaxis.label.get_fontsize() == 30

    def test_the_linebreak_config_wraps_the_axis_labels(self):
        ax = make_plot(toy_data(), config={'xlabellinebreak': 10,
                                           'ylabellinebreak': 12}).draw(
            xlabel='test statistic value', ylabel='Normalized entries per bin')
        assert ax.get_xlabel() == 'test\nstatistic\nvalue'
        assert ax.get_ylabel() == 'Normalized\nentries per\nbin'


class TestAsymptoticCurves:
    """set_asymptotic_params arms the asymptotic overlay; draw() then adds
    the two curves and their legend entries."""

    def test_without_the_parameters_nothing_is_drawn(self):
        plot = make_plot(toy_data())
        ax = plot.draw(xmax=18)
        assert plot.get_handle('asymptotic.null') is None
        assert not [t.get_text() for t in legends_of(ax)[0].get_texts()
                    if 'asymptotic' in t.get_text()]

    def test_the_curves_join_the_first_legend_block(self):
        plot = make_plot(toy_data())
        plot.set_asymptotic_params(mu=1.0, sigma=1.0)
        ax = plot.draw(xmax=18, nbins=30)
        curve = plot.get_handle('asymptotic.null')
        assert len(curve.get_xdata()) == 30
        assert [t.get_text() for t in legends_of(ax)[0].get_texts()][-2:] == [
            r'$f(\~{q}_{\mu}|\mu)$ asymptotic',
            r'$f(\~{q}_{\mu}|0)$ asymptotic',
        ]

    def test_drawing_them_unarmed_is_refused(self):
        plot = make_plot(toy_data())
        ax = plot.draw_frame()
        with pytest.raises(RuntimeError, match='not initialized'):
            plot.draw_asymptotic(ax, xmax=18, nbins=30)
