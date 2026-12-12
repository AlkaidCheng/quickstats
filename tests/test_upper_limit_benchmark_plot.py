import copy

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

from quickstats.plots import (UpperLimitBenchmarkPlot, BenchmarkComparisonComponent,
                              BenchmarkComparisonOptions)


def _data(scale=1.0):
    """Limit data: expected in '0', bands in '-2'/'-1'/'1'/'2', observed in 'obs'."""
    exp = np.array([10.0, 20.0, 15.0]) * scale
    return pd.DataFrame(
        {
            '0': exp,
            '-2': exp * 0.5,
            '-1': exp * 0.75,
            '1': exp * 1.25,
            '2': exp * 1.5,
            'obs': exp * 1.1,
        },
        index=['BM1', 'BM2', 'BM3'],
    )


def _frame(index, scale=1.0):
    exp = np.array([10.0 + 5 * i for i in range(len(index))]) * scale
    return pd.DataFrame(
        {'0': exp, '-2': exp * 0.5, '-1': exp * 0.75,
         '1': exp * 1.25, '2': exp * 1.5, 'obs': exp * 1.1},
        index=index,
    )


def _points_at(ax, index):
    """The single-point markers drawn in a benchmark's slot."""
    return [line for line in ax.lines if isinstance(line, Line2D)
            and len(line.get_xdata()) == 1
            and abs(float(line.get_xdata()[0]) - index) < 0.5]


class TestUpperLimitBenchmarkPlot:
    """The draw surface: the data and options a draw accepts, and the handles
    it leaves in the legend."""

    @pytest.fixture
    def plot(self):
        return UpperLimitBenchmarkPlot(_data())

    def test_draw_legend_config_off_draws_no_legend(self, plot):
        ax = UpperLimitBenchmarkPlot(_data(), config={'draw_legend': False}).draw()
        assert ax.get_legend() is None

    def test_mapping_data_requires_the_selection(self):
        """Dict-form data draws nothing implicitly: datasets= is required and
        names the dict keys."""
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        with pytest.raises(ValueError, match='requires datasets='):
            plot.draw()

    def test_single_frame_refuses_a_dataset_selection(self, plot):
        """Single-frame data holds one unnamed dataset; there is no name for
        datasets= to select."""
        with pytest.raises(ValueError, match='dict-form data only'):
            plot.draw(datasets=['nominal'])

    def test_user_style_collision(self):
        """User styles carrying artist kwargs must not raise a duplicate-kwarg TypeError."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _data(), 'run2': _data(1.4)},
            styles={
                'plot': {'marker': 'v', 'color': 'orange'},
                'fill_between': {'facecolor': 'pink', 'label': 'x', 'alpha': 0.3},
            },
        )
        plot.draw(datasets=['nominal', 'run2'])  # must not raise

    def test_no_class_state_mutation(self):
        """Drawing never mutates the shared class-level maps."""
        before_styles = copy.deepcopy(UpperLimitBenchmarkPlot.STYLES_MAP)
        before_colors = copy.deepcopy(UpperLimitBenchmarkPlot.COLOR_MAP)
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _data(), 'run2': _data(1.1)},
            color_map={'run2.*.expected': 'cyan'},
            styles_map={'run2.*.expected': {'plot': {'marker': 'X'}}},
        )
        plot.draw(datasets=['nominal', 'run2'])
        assert UpperLimitBenchmarkPlot.STYLES_MAP == before_styles
        assert UpperLimitBenchmarkPlot.COLOR_MAP == before_colors

    def test_comparison_options_not_consumed(self):
        """draw() takes a copy: the caller's comparison_options dict stays
        untouched and reusable for a second draw."""
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        options = {'components': [{'reference': 'nominal', 'target': 'run2'}]}
        snapshot = copy.deepcopy(options)
        plot.draw(datasets=['nominal', 'run2'], comparison_options=options)
        assert options == snapshot
        plot.draw(datasets=['nominal', 'run2'],
                  comparison_options=options)     # a reused dict draws again
        assert options == snapshot

    def test_comparison_defaults_to_expected_and_observed(self):
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        ax, ax_ratio = plot.draw(
            datasets=['nominal', 'run2'],
            comparison_options={'components': [
                {'reference': 'nominal', 'target': 'run2'}]})
        # expected + observed lines per benchmark row, no band collections
        assert ax_ratio.lines and not ax_ratio.collections

    def test_the_options_object_draws_the_dict_panel(self):
        """The panel reads as a BenchmarkComparisonOptions as readily as the dict."""
        def plot():
            return UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        as_dict = {'components': [{'reference': 'nominal', 'target': 'run2',
                                   'compare_keys': ['expected', '1sigma']}],
                   'mode': 'difference', 'ylabel': 'run2 - nominal', 'ylim': (-1, 1)}
        _, from_dict = plot().draw(datasets=['nominal', 'run2'], comparison_options=as_dict)
        _, from_object = plot().draw(datasets=['nominal', 'run2'], comparison_options=BenchmarkComparisonOptions(
            components=[BenchmarkComparisonComponent(reference='nominal', target='run2',
                                                     compare_keys=['expected', '1sigma'])],
            mode='difference', ylabel='run2 - nominal', ylim=(-1, 1)))
        assert from_object.get_ylabel() == from_dict.get_ylabel() == 'run2 - nominal'
        assert from_object.get_ylim() == from_dict.get_ylim() == (-1, 1)
        assert [np.asarray(line.get_ydata()).tolist() for line in from_object.lines] == \
               [np.asarray(line.get_ydata()).tolist() for line in from_dict.lines]
        assert len(from_object.collections) == len(from_dict.collections)

    def test_compare_keys_selects_per_band_in_difference_mode(self):
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        _, ax_ratio = plot.draw(
            datasets=['nominal', 'run2'],
            comparison_options={'components': [
                {'reference': 'nominal', 'target': 'run2',
                 'mode': 'difference', 'compare_keys': ['expected', '1sigma']}]})
        assert ax_ratio.collections   # the 1sigma band drew

    def test_a_component_mode_decorates_the_panel_left_unset(self):
        """A panel whose components all set one mode takes its label and
        reference line from that mode."""
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        _, ax_ratio = plot.draw(
            datasets=['nominal', 'run2'],
            comparison_options={'components': [
                {'reference': 'nominal', 'target': 'run2', 'mode': 'difference'}]})
        assert ax_ratio.get_ylabel() == 'Difference'
        assert [float(line.get_ydata()[0]) for line in ax_ratio.lines
                if len(line.get_xdata()) == 2 and len(set(np.asarray(line.get_ydata()).tolist())) == 1] == [0.0]

    def test_every_drawn_dataset_reaches_the_legend(self):
        """Each dataset registers its handles under its own key, so the
        default legend names every drawn dataset."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _data(), 'run2': _data(1.3)},
            label_map={'run2.*.expected': 'Run 2 expected'})
        ax = plot.draw(datasets=['nominal', 'run2'],
                       data_keys={'run2': ['observed', 'expected']})
        assert 'run2.expected' in plot.legend_order
        assert 'run2.observed' in plot.legend_order
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert 'Run 2 expected' in labels

    def test_a_single_band_is_addressable(self, plot):
        """Each band is its own key, so one can be drawn without the other."""
        ax = plot.draw(data_keys=['1sigma'])
        assert plot.legend_order == ['1sigma']
        bands = [c for c in ax.collections if isinstance(c, PolyCollection)]
        assert len(bands) == len(_data().index)

    def test_the_order_names_theory_only_when_drawn(self):
        """theory is registered once, by draw_theory, not per dataset."""
        data = _data().assign(kl=[1.0, 2.0, 1.0])
        plot = UpperLimitBenchmarkPlot(data, theory_func=lambda kl: np.full(len(kl), 8.0),
                                       theory_columns='kl')

        plot.draw(draw_theory=False)
        assert 'theory' not in plot.legend_order

        plot.draw(draw_theory=True)
        assert plot.legend_order[-1] == 'theory'

    def test_legend_keys_domain_qualified(self):
        """Every dataset's legend handles register under '<dataset>.<element>',
        the same key convention as color_map / styles_map."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _data(), 'run2': _data(1.3)},
            label_map={'run2.*.expected': 'Run 2 expected'})
        plot.draw(datasets=['nominal', 'run2'])
        keys = list(plot.legend_data.domains)
        assert 'run2.expected' in keys
        assert 'run2.2sigma' in keys
        assert 'expected_run2' not in keys
        # addressable with the same key a user would put in color_map / styles_map
        handles, labels = plot.get_legend_handles_labels(
            targets=['nominal.expected', 'run2.expected'])
        assert labels == ['Expected limit (95% CL)', 'Run 2 expected']


class TestMapGrammar:
    """Broad to narrow, '<dataset>.<benchmark>.<key>': a bare '<key>' is the
    shared default, '<dataset>.*.<key>' fans out over a dataset's benchmarks,
    and '<dataset>.<benchmark>.<key>' pins a single row."""

    @pytest.fixture
    def plot(self):
        return UpperLimitBenchmarkPlot(
            {'nominal': _data(), 'run2': _data(1.5)},
            color_map={'expected': 'teal', 'run2.*.expected': 'purple',
                       'run2.BM1.expected': 'lime', 'run2.*.observed': 'navy'},
            label_map={'run2.*.expected': 'Run 2 expected'},
            styles_map={'run2.*.expected': {'plot': {'marker': 's'}},
                        'run2.BM2.expected': {'plot': {'marker': 'X'}}},
        )

    @pytest.mark.parametrize('getter, key, domains, expected', [
        pytest.param('get_target_color', 'expected', ['nominal.BM1'], 'teal',
                     id='bare-key-is-the-shared-default'),
        pytest.param('get_target_color', 'expected', ['run2.BM2'], 'purple',
                     id='wildcard-fans-out'),
        pytest.param('get_target_color', 'observed', ['run2.BM1', 'run2.BM2'], 'navy',
                     id='wildcard-reaches-every-benchmark'),
        pytest.param('get_target_color', 'expected', ['run2.BM1'], 'lime',
                     id='benchmark-scope-beats-the-wildcard'),
        pytest.param('get_target_label', 'expected', ['run2.BM1'], 'Run 2 expected',
                     id='label-follows-the-wildcard'),
    ])
    def test_a_lookup_resolves_broad_to_narrow(self, plot, getter, key, domains, expected):
        """A domain resolves the most specific entry that addresses it."""
        resolve = getattr(plot, getter)
        assert [resolve(key, domain) for domain in domains] == [expected] * len(domains)

    @pytest.mark.parametrize('target, options', [
        pytest.param('run2.BM1.expected', {'marker': 's'}, id='wildcard-style'),
        pytest.param('run2.BM2.expected', {'marker': 'X'}, id='benchmark-style'),
        pytest.param('run2.BM1.expected', {'markersize': 8, 'linestyle': 'none'},
                     id='base-option-survives'),
        pytest.param('run2.BM1.observed', {'marker': 'o'}, id='an-unoverridden-element'),
    ])
    def test_a_style_override_replaces_only_the_domain_diff(self, plot, target, options):
        """A scoped styles entry replaces the options it names; the rest of the
        base styles reach the target unchanged."""
        styles = plot.get_target_styles('plot', target=target)
        assert {option: styles[option] for option in options} == options

    def test_the_resolved_maps_draw(self, plot):
        """The resolved maps carry a render, not only the getters."""
        plot.draw(datasets=['nominal', 'run2'])


class TestTickLabels:

    NAMES = ['first long benchmark name', 'second long benchmark name',
             'third long benchmark name']
    ROTATED = {'xticklabel': {'rotation': 90}}

    @staticmethod
    def _lowest_label_edge(ax):
        ax.figure.canvas.draw()
        return min(label.get_window_extent().y0 for label in ax.get_xticklabels())

    def test_rotated_labels_stay_inside_the_figure(self):
        ax = UpperLimitBenchmarkPlot(_frame(self.NAMES), styles=self.ROTATED).draw()
        assert self._lowest_label_edge(ax) >= 0

    def test_the_comparison_panel_carries_the_label_styles(self):
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _frame(self.NAMES), 'run2': _frame(self.NAMES, 1.3)},
            styles=self.ROTATED)
        _, ax_ratio = plot.draw(
            datasets=['nominal', 'run2'],
            comparison_options={'components': [
                {'reference': 'nominal', 'target': 'run2'}]})
        assert [label.get_rotation() for label in ax_ratio.get_xticklabels()] == [90.0] * 3
        assert self._lowest_label_edge(ax_ratio) >= 0


class TestComparisonOptionErrors:
    """A malformed comparison_options is refused with a message naming what is
    missing or wrong, not a bare KeyError."""

    @pytest.mark.parametrize('options, match', [
        pytest.param({}, "'components'", id='no-components'),
        pytest.param({'components': [{'reference': 'nominal'}]}, "'target'",
                     id='no-target'),
        pytest.param({'components': [{'target': 'run2'}]}, "'reference'",
                     id='no-reference'),
        pytest.param({'components': [{'reference': 'nominal', 'target': 'run2',
                                      'styles': {'color': 'red'}}]},
                     r"unknown comparison component option\(s\) \['styles'\]",
                     id='unknown-component-key'),
        pytest.param({'components': [{'reference': 'nominal', 'target': 'run2'}],
                     'plot_format': 'hist'},
                     r"unknown comparison option\(s\) \['plot_format'\]",
                     id='unknown-panel-key'),
        pytest.param({'components': [{'reference': 'nominal', 'target': 'run9'}]},
                     'not a drawn dataset', id='undrawn-dataset'),
        pytest.param({'components': [{'reference': 'nominal', 'target': 'run2',
                                      'compare_keys': ['expected', '2sigma']}]},
                     r"error band\(s\) \['2sigma'\]", id='band-in-ratio-mode'),
        pytest.param({'components': [{'reference': 'nominal', 'target': 'run2',
                                      'compare_keys': ['bogus']}]},
                     'unknown data key', id='unknown-compare-key'),
    ])
    def test_a_bad_comparison_option_raises(self, options, match):
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        with pytest.raises(ValueError, match=match):
            plot.draw(datasets=['nominal', 'run2'], comparison_options=options)


class TestComparisonMaths:
    """The component's mode chooses the arithmetic the comparison panel shows,
    and ignore_index chooses whether its rows are matched by name or by
    position."""

    @staticmethod
    def _pair():
        return {'nominal': _frame(['BM1', 'BM2', 'BM3']),
                'run2': _frame(['BM1', 'BM2', 'BM3']) * 1.3}

    @staticmethod
    def _point_ys(ax):
        return sorted(round(float(line.get_ydata()[0]), 4)
                      for line in ax.lines if len(line.get_xdata()) == 1)

    @pytest.mark.parametrize('mode, ys', [
        pytest.param('ratio', [1.3] * 6, id='ratio-divides'),
        pytest.param('difference', [3.0, 3.3, 4.5, 4.95, 6.0, 6.6],
                     id='difference-subtracts'),
    ])
    def test_the_mode_sets_the_comparison_maths(self, mode, ys):
        """'ratio' divides the target by the reference, 'difference' subtracts."""
        plot = UpperLimitBenchmarkPlot(self._pair())
        _, ax_ratio = plot.draw(
            datasets=['nominal', 'run2'], data_keys=['expected'],
            comparison_options={'components': [
                {'reference': 'nominal', 'target': 'run2', 'mode': mode}]})
        assert self._point_ys(ax_ratio) == pytest.approx(ys)

    def test_ignore_index_compares_row_by_row(self):
        """ignore_index compares the two datasets by row position, which is what
        differently-named benchmark rows need."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _frame(['A1', 'A2', 'A3']),
             'run2': _frame(['B1', 'B2', 'B3']) * 2.0})
        _, ax_ratio = plot.draw(
            datasets=['nominal', 'run2'], data_keys=['expected'],
            comparison_options={'components': [
                {'reference': 'nominal', 'target': 'run2', 'ignore_index': True}]})
        ys = [float(line.get_ydata()[0]) for line in ax_ratio.lines
              if len(line.get_xdata()) == 1]
        assert ys and ys == pytest.approx([2.0] * len(ys))

    @staticmethod
    def _comparison_points(reference, target):
        """The (x, y) of every point the comparison panel draws."""
        plot = UpperLimitBenchmarkPlot({'nominal': reference, 'run2': target})
        _, ax_ratio = plot.draw(
            datasets=['nominal', 'run2'], data_keys=['expected'],
            comparison_options={'components': [
                {'reference': 'nominal', 'target': 'run2'}]})
        return [(float(line.get_xdata()[0]), float(line.get_ydata()[0]))
                for line in ax_ratio.lines if len(line.get_xdata()) == 1]

    def test_rows_the_reference_lacks_warn_and_are_not_drawn(self, capsys):
        """Matched by name, a target row the reference does not carry compares
        against nothing: it is named in a warning and left out, rather than
        drawn as an invisible NaN point."""
        points = self._comparison_points(_frame(['A1', 'A2', 'A3']),
                                         _frame(['B1', 'B2', 'B3']) * 2.0)
        assert "['B1', 'B2', 'B3']" in capsys.readouterr().out
        assert points == []

    def test_the_rows_the_reference_carries_still_compare(self, capsys):
        """Only the unmatched row is dropped; the shared one still compares, in
        its own slot on the BM1/BM2/BM9 axis."""
        points = self._comparison_points(_frame(['BM1', 'BM2']),
                                         _frame(['BM2', 'BM9']) * 2.0)
        assert "['BM9']" in capsys.readouterr().out
        assert [x for x, _ in points] == [1.0, 1.0]
        assert [y for _, y in points] == pytest.approx([4 / 3, 4 / 3])


class TestDataKeys:
    """What is drawn is a set of keys: the legend follows LEGEND_ORDER whatever
    order, and whatever container, the keys were asked for in."""

    @pytest.fixture
    def plot(self):
        return UpperLimitBenchmarkPlot(_data())

    @pytest.mark.parametrize('data_keys, order', [
        pytest.param(None, list(UpperLimitBenchmarkPlot.LEGEND_ORDER), id='default'),
        pytest.param(['observed', '2sigma'], ['observed', '2sigma'], id='list-in-order'),
        pytest.param(['2sigma', 'observed'], ['observed', '2sigma'],
                     id='list-out-of-order'),
        pytest.param(('2sigma', 'observed'), ['observed', '2sigma'], id='tuple'),
        pytest.param({'2sigma', 'observed'}, ['observed', '2sigma'], id='set'),
        pytest.param('expected', ['expected'], id='bare-string-is-one-key'),
    ])
    def test_the_selection_is_a_set_and_the_legend_follows_the_standard_order(
            self, plot, data_keys, order):
        plot.draw(**({} if data_keys is None else {'data_keys': data_keys}))
        assert plot.legend_order == order

    def test_a_narrower_redraw_re_derives_the_order(self, plot):
        """Each draw derives the order from the keys it draws, so a narrower
        redraw of the same plot drops the keys the first draw named."""
        plot.draw(data_keys=['expected', '1sigma', '2sigma'])
        assert plot.legend_order == ['expected', '1sigma', '2sigma']
        plot.draw(data_keys=['observed', 'expected'])
        assert plot.legend_order == ['observed', 'expected']


class TestPerDatasetDataKeys:
    """A per-dataset data_keys dict narrows the dataset it names; one it does
    not name draws every key."""

    @pytest.mark.parametrize('data_keys, order', [
        pytest.param({'run2': ['expected']},
                     ['nominal.observed', 'nominal.expected', 'nominal.1sigma',
                      'nominal.2sigma', 'run2.expected'], id='one-key'),
        pytest.param({'run2': ['observed', 'expected']},
                     ['nominal.observed', 'nominal.expected', 'nominal.1sigma',
                      'nominal.2sigma', 'run2.observed', 'run2.expected'],
                     id='two-keys'),
    ])
    def test_a_dict_narrows_only_the_dataset_it_names(self, data_keys, order):
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        plot.draw(datasets=['nominal', 'run2'], data_keys=data_keys)
        assert plot.legend_order == order


class TestDrawArgumentErrors:
    """A draw keyword naming something the plot does not hold is refused, and
    the message names it."""

    @pytest.mark.parametrize('build, kwargs, match', [
        pytest.param(lambda: UpperLimitBenchmarkPlot(_data()),
                     {'data_keys': ['expcted']}, 'unknown data key',
                     id='unknown-data-key'),
        pytest.param(lambda: UpperLimitBenchmarkPlot(_frame(['BM1', 'BM2'])),
                     {'benchmarks': ['BM1', 'ZZ']}, 'unknown benchmark',
                     id='unknown-benchmark'),
        pytest.param(lambda: UpperLimitBenchmarkPlot(_frame(['BM1', 'BM2'])),
                     {'benchmarks': ['BM1', 'BM1']}, 'must not contain duplicates',
                     id='duplicate-benchmarks'),
        pytest.param(lambda: UpperLimitBenchmarkPlot(_frame([1, 2, 3])),
                     {'benchmarks': [9]}, 'unknown benchmark',
                     id='unknown-integer-benchmark'),
        pytest.param(lambda: UpperLimitBenchmarkPlot(_frame(['BM1', 'BM2'])),
                     {'shaded_benchmarks': ['ZZ']}, 'unknown benchmark',
                     id='shading-an-undrawn-benchmark'),
        pytest.param(lambda: UpperLimitBenchmarkPlot(_frame(['SM1', 'SM2', 'SM3'])),
                     {'xticklabels': ['only', 'two']}, 'number of xtick labels',
                     id='wrong-length-xticklabels'),
        pytest.param(lambda: UpperLimitBenchmarkPlot(
                         {'nominal': _frame(['BM1', 'BM2']),
                          'run2': _frame(['BM1', 'BM2']) * 1.3}),
                     {'datasets': ['nominal', 'run2'],
                      'data_keys': {'run9': ['expected']}}, 'dataset.*not drawn',
                     id='per-dataset-option-names-an-undrawn-dataset'),
        pytest.param(lambda: UpperLimitBenchmarkPlot(_frame(['BM1', 'BM2'])),
                     {'data_keys': {'nominal': ['expected']}}, 'dict-form data only',
                     id='per-dataset-dict-with-single-frame-data'),
    ])
    def test_a_bad_draw_argument_raises(self, build, kwargs, match):
        with pytest.raises(ValueError, match=match):
            build().draw(**kwargs)


_RENAMED_COLUMNS = {'expected': 'exp_med', 'observed': 'obs_run2',
                    '1sigma': ('lo1', 'hi1'), '2sigma': ('lo2', 'hi2')}


def _renamed_frame():
    """Limit data whose value columns carry the caller's own names."""
    exp = np.array([10.0, 20.0, 15.0])
    return pd.DataFrame(
        {'exp_med': exp, 'lo2': exp * 0.5, 'lo1': exp * 0.75,
         'hi1': exp * 1.25, 'hi2': exp * 1.5, 'obs_run2': exp * 1.1},
        index=['BM1', 'BM2', 'BM3'],
    )


class TestRenamedColumnsDraw:
    """The columns are a mapping the caller can rename, not literals: every
    surface that reads a value column reads it through the map."""

    @pytest.mark.parametrize('build, options', [
        pytest.param(
            lambda: UpperLimitBenchmarkPlot(_renamed_frame(),
                                            column_map=_RENAMED_COLUMNS),
            {}, id='markers-and-bands'),
        pytest.param(
            lambda: UpperLimitBenchmarkPlot(_renamed_frame(),
                                            column_map=_RENAMED_COLUMNS),
            {'shaded_benchmarks': ['BM3']}, id='the-shade-spans-the-widest-band'),
        pytest.param(
            lambda: UpperLimitBenchmarkPlot(
                {'nominal': _renamed_frame(), 'run2': _renamed_frame() * 1.3},
                column_map=_RENAMED_COLUMNS),
            {'datasets': ['nominal', 'run2'],
             'comparison_options': {'components': [
                 {'reference': 'nominal', 'target': 'run2'}]}},
            id='the-comparison-panel'),
        pytest.param(
            lambda: UpperLimitBenchmarkPlot(
                _renamed_frame().assign(kl=[1.0, 2.0, 1.0]),
                column_map=_RENAMED_COLUMNS,
                theory_func=lambda kl: np.full(len(kl), 8.0), theory_columns='kl'),
            {'scale_theory': True, 'draw_theory': True}, id='the-theory-scaling'),
    ])
    def test_a_renamed_frame_draws_through_every_surface(self, build, options):
        drawn = build().draw(**options)
        ax = drawn[0] if isinstance(drawn, tuple) else drawn
        assert ax.collections


class TestTheoryColumns:
    """The theory function's parameters are data, read from named columns."""

    @staticmethod
    def _data_with_params():
        return _data().assign(kl=[1.0, 2.0, 1.0], kt=[1.0, 1.0, 1.5])

    def test_a_flat_index_scales_to_theory(self):
        """The index names the benchmark; the parameters are columns. Reading the
        parameters off the index made a flat index unusable."""
        received = {}

        def theory(kl, kt):
            received['kl'] = list(kl)
            received['kt'] = list(kt)
            return np.full(len(kl), 8.0)

        plot = UpperLimitBenchmarkPlot(self._data_with_params(), theory_func=theory,
                                       theory_columns=('kl', 'kt'))
        plot.draw(scale_theory=True, draw_theory=True)
        assert received['kl'] == [1.0, 2.0, 1.0]
        assert received['kt'] == [1.0, 1.0, 1.5]

    def test_the_columns_are_passed_in_the_order_given(self):
        order = []
        plot = UpperLimitBenchmarkPlot(
            self._data_with_params(),
            theory_func=lambda first, second: order.extend([list(first)[0], list(second)[0]])
            or np.full(3, 8.0),
            theory_columns=('kt', 'kl'),
        )
        plot.draw(scale_theory=True)
        assert order == [1.0, 1.0]  # kt first, then kl

    def test_a_theory_function_needs_its_columns(self):
        with pytest.raises(ValueError, match='columns holding them must be named'):
            UpperLimitBenchmarkPlot(self._data_with_params(),
                                    theory_func=lambda kl: np.full(3, 8.0))

    def test_a_bare_string_is_one_column(self):
        plot = UpperLimitBenchmarkPlot(self._data_with_params(),
                                       theory_func=lambda kl: np.full(len(kl), 8.0),
                                       theory_columns='kl')
        assert plot.theory_columns == ('kl',)
        plot.draw(scale_theory=True)

    def test_a_missing_column_is_named(self):
        plot = UpperLimitBenchmarkPlot(self._data_with_params(),
                                       theory_func=lambda kl: np.full(len(kl), 8.0),
                                       theory_columns='kappa_lambda')
        with pytest.raises(ValueError, match='kappa_lambda'):
            plot.draw(scale_theory=True)

    def test_clearing_the_function_clears_the_columns(self):
        plot = UpperLimitBenchmarkPlot(self._data_with_params(),
                                       theory_func=lambda kl: np.full(len(kl), 8.0),
                                       theory_columns='kl')
        plot.set_theory_function(None)
        assert plot.theory_func is None
        assert plot.theory_columns == ()

    def test_the_prediction_is_asked_for_once(self):
        """It was called once per returned value, three times over, with the same
        arguments; a theory prediction can be expensive."""
        calls = []

        def theory(kl):
            calls.append(1)
            return np.full(len(kl), 8.0)

        plot = UpperLimitBenchmarkPlot(self._data_with_params(), theory_func=theory,
                                       theory_columns='kl')
        plot.get_theory_scale()
        assert len(calls) == 1

    def test_no_theory_function_is_unaffected(self):
        plot = UpperLimitBenchmarkPlot(_data())
        assert plot.theory_columns == ()
        plot.draw()


class TestScaleTheory:
    """scale_theory scales the limits to each row's theory prediction."""

    def test_scale_theory_true_scales_every_drawn_dataset(self):
        """A plain True scales every dataset the draw selects."""
        data = _frame(['BM1', 'BM2']).assign(kl=[1.0, 2.0])
        plot = UpperLimitBenchmarkPlot(
            {'nominal': data, 'run2': data.copy()},
            theory_func=lambda kl: np.full(len(kl), 8.0), theory_columns='kl')
        ax = plot.draw(data_keys=['expected'], datasets=['nominal', 'run2'],
                       scale_theory=True)
        ys = sorted(round(float(line.get_ydata()[0]), 4)
                    for line in ax.lines if len(line.get_xdata()) == 1)
        assert ys == [80.0, 80.0, 120.0, 120.0]   # 10 and 15, times the theory 8


class TestTheoryStyles:
    """draw_theory_points resolves its base styles from the theory domain in
    both branches, so explicit styles layer on top of the STYLES_MAP defaults
    instead of replacing them."""

    @staticmethod
    def _plot(theory_func=None):
        theory_func = theory_func or (lambda kl: np.full(len(kl), 8.0))
        return UpperLimitBenchmarkPlot(
            _data().assign(kl=[1.0, 2.0, 1.0]),
            theory_func=theory_func, theory_columns='kl')

    def test_explicit_styles_keep_the_domain_resolution(self):
        plot = self._plot()
        _, ax = plt.subplots()
        plot.draw_theory_points(ax, styles={'markersize': 11})
        line = ax.lines[-1]
        assert line.get_marker() == 'P'          # STYLES_MAP['theory']
        assert line.get_markersize() == 11       # the explicit override

    def test_explicit_unc_styles_keep_the_domain_resolution(self):
        def theory(kl):
            scale = np.full(len(kl), 8.0)
            return kl, scale, scale * 0.9, scale * 1.1

        plot = self._plot(theory)
        _, ax = plt.subplots()
        plot.draw_theory_points(ax, unc_styles={'zorder': 5})
        band = ax.collections[0]
        assert band.get_alpha() == 1             # STYLES_MAP['theory_unc']
        assert band.get_zorder() == 5            # the explicit override

    def test_the_default_theory_color_is_the_mapped_one(self):
        plot = self._plot()
        _, ax = plt.subplots()
        plot.draw_theory_points(ax)
        line = ax.lines[-1]
        assert to_rgba(line.get_color()) == to_rgba('darkred')
        # unstyled markers follow the line color
        assert to_rgba(line.get_markeredgecolor()) == to_rgba('darkred')

    def test_a_styles_color_overrides_the_resolved_one(self):
        # the styles dict is the override channel; there is no color argument
        plot = self._plot()
        _, ax = plt.subplots()
        plot.draw_theory_points(ax, styles={'color': 'red'})
        assert to_rgba(ax.lines[-1].get_color()) == to_rgba('red')

    def test_the_default_label_is_the_mapped_one(self):
        plot = self._plot()
        _, ax = plt.subplots()
        plot.draw_theory_points(ax)
        assert ax.lines[-1].get_label() == 'Theory prediction'


class TestNameGrammar:
    """A dataset key and a benchmark row both scope a domain, so both are
    declared and validated: an atom carries no separator and no wildcard, and
    neither may spell one of the standard keys."""

    @pytest.mark.parametrize('role, name, match', [
        pytest.param('dataset', 'has.dot', "dataset name 'has.dot' contains",
                     id='dotted-dataset'),
        pytest.param('dataset', 'expected', 'is reserved', id='dataset-expected'),
        pytest.param('dataset', 'observed', 'is reserved', id='dataset-observed'),
        pytest.param('dataset', 'theory', 'is reserved', id='dataset-theory'),
        pytest.param('benchmark', 'expected', 'is reserved', id='benchmark-expected'),
        pytest.param('benchmark', 'observed', 'is reserved', id='benchmark-observed'),
        pytest.param('benchmark', '1sigma', 'is reserved', id='benchmark-1sigma'),
        pytest.param('benchmark', '2sigma', 'is reserved', id='benchmark-2sigma'),
        pytest.param('benchmark', 'theory', 'is reserved', id='benchmark-theory'),
        pytest.param('benchmark', '125.09', "benchmark name '125.09' contains",
                     id='dotted-benchmark'),
        pytest.param('benchmark', 'SM*', r"benchmark name 'SM\*' contains",
                     id='wildcard-benchmark'),
    ])
    def test_a_name_failing_the_grammar_is_refused(self, role, name, match):
        if role == 'dataset':
            with pytest.raises(ValueError, match=match):
                UpperLimitBenchmarkPlot({name: _frame(['SM', 'BM1'])})
        else:
            plot = UpperLimitBenchmarkPlot(_frame([name, 'BM1']))
            with pytest.raises(ValueError, match=match):
                plot.draw()


class TestNameRegistration:
    """A dataset and a benchmark both scope a domain, so both are declared and
    validated: a name carries one role, and an atom carries no separator."""

    _named = staticmethod(_frame)

    def test_a_benchmark_named_after_a_dataset_is_refused(self):
        """A name carries one role: a benchmark may not reuse a dataset key."""
        plot = UpperLimitBenchmarkPlot(
            {'run2': self._named(['run2', 'BM1']),
             'nominal': self._named(['run2', 'BM1'])})
        with pytest.raises(ValueError, match='both as a dataset and as a benchmark'):
            plot.draw(datasets=['nominal', 'run2'])

    def test_a_refused_dataset_leaves_nothing_behind(self):
        """Names are registered with rollback, so a refusal is all-or-nothing."""
        plot = UpperLimitBenchmarkPlot({'ok': self._named(['fine', 'BM1'])})
        with pytest.raises(ValueError):
            plot.load_data({'fine': self._named(['SM', 'BM1']),
                            'has.dot': self._named(['SM', 'BM1'])})
        assert list(plot.data) == ['ok']
        # the refusal claimed no name, so 'fine' is still free to be a benchmark
        ax = plot.draw(datasets=['ok'])
        assert [t.get_text() for t in ax.get_xticklabels()] == ['fine', 'BM1']

    def test_the_benchmarks_are_transient(self):
        """A draw binds the benchmark names and releases them, so a dataset may
        take the name a benchmark carried."""
        plot = UpperLimitBenchmarkPlot(self._named(['SM', 'BM1']))
        ax = plot.draw()
        assert [t.get_text() for t in ax.get_xticklabels()] == ['SM', 'BM1']
        plot.reset_metadata()
        plot.load_data({'SM': self._named(['BM1', 'BM2'])})
        ax = plot.draw(datasets=['SM'])
        assert [t.get_text() for t in ax.get_xticklabels()] == ['BM1', 'BM2']

    def test_the_dataset_survives_a_redraw(self):
        """A dataset name is declared with the data, not bound by a draw, so a
        benchmark may not reuse it however many draws have gone before."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': self._named(['SM', 'BM1']),
             'run2': self._named(['run2', 'BM1'])})
        plot.draw(datasets=['nominal'])
        plot.draw(datasets=['nominal'])
        with pytest.raises(ValueError,
                           match='both as a dataset and as a benchmark'):
            plot.draw(datasets=['run2'])

    def test_an_integer_benchmark_is_accepted(self):
        """str(1) carries no separator, so an integer row is a benchmark atom
        and scopes a domain like any other."""
        plot = UpperLimitBenchmarkPlot(self._named([1, 2]),
                                       color_map={'1.expected': 'lime'})
        ax = plot.draw(data_keys=['expected'])
        assert [t.get_text() for t in ax.get_xticklabels()] == ['1', '2']
        marker = _points_at(ax, 0)[0]
        assert to_rgba(marker.get_color()) == to_rgba('lime')
        with pytest.raises(ValueError,
                           match='both as a benchmark and as a dataset'):
            plot.load_data({'1': self._named(['BM1', 'BM2'])})


class TestExpectedObservedAsMarkers:
    """expected/observed are plain ax.plot markers, one per benchmark, so they
    carry a benchmark component like the bands, no error bar, and no line."""

    @staticmethod
    def _markers(ax):
        from matplotlib.lines import Line2D
        return [line for line in ax.lines if isinstance(line, Line2D)
                and line.get_marker() not in ('', 'None')]

    def test_not_drawn_as_errorbars(self):
        from matplotlib.container import ErrorbarContainer
        plot = UpperLimitBenchmarkPlot(_frame(['SM', 'BM1']))
        ax = plot.draw(data_keys=['expected', 'observed'])
        assert [c for c in ax.containers if isinstance(c, ErrorbarContainer)] == []

    def test_one_marker_per_benchmark(self):
        plot = UpperLimitBenchmarkPlot(_frame(['SM', 'BM1', 'BM2']))
        ax = plot.draw(data_keys=['expected'])
        markers = [line for line in self._markers(ax) if len(line.get_xdata()) == 1]
        assert len(markers) == 3

    def test_the_legend_swatch_is_a_marker_with_no_line(self):
        # a pure marker draws a marker-only legend swatch: no error bar, no
        # connecting line
        plot = UpperLimitBenchmarkPlot(_frame(['SM', 'BM1']))
        ax = plot.draw(data_keys=['expected', 'observed'])
        for handle in ax.get_legend().legend_handles:
            assert handle.get_linestyle() in ('None', 'none')
            assert handle.get_marker() == 'o'

    def test_each_benchmark_registers_the_marker_under_its_domain(self):
        plot = UpperLimitBenchmarkPlot(_frame(['SM', 'BM1']))
        plot.draw(data_keys=['expected', 'observed'])
        keys = set(plot.legend_data.domains)
        assert {'SM.expected', 'BM1.expected', 'SM.observed', 'BM1.observed'} <= keys

    def test_no_line_is_drawn_between_benchmarks(self):
        # a user linestyle no longer connects the markers into a curve, because
        # each benchmark is its own single-point artist
        plot = UpperLimitBenchmarkPlot(_frame(['SM', 'BM1', 'BM2']),
                                       styles={'plot': {'linestyle': '-'}})
        ax = plot.draw(data_keys=['expected'])
        spanning = [line for line in self._markers(ax)
                    if len(line.get_xdata()) > 1
                    and line.get_linestyle() not in ('None', 'none')]
        assert spanning == []

    def test_a_shaded_benchmark_draws_no_marker(self):
        plot = UpperLimitBenchmarkPlot(_frame(['SM', 'BM1', 'BM2']))
        ax = plot.draw(data_keys=['expected'], shaded_benchmarks=['BM1'])
        markers = [line for line in self._markers(ax) if len(line.get_xdata()) == 1]
        assert len(markers) == 2   # the shaded benchmark is skipped


class TestPerBenchmarkGrammar:
    """Broad to narrow, '<dataset>.<benchmark>.<key>': the primary dataset drops
    the dataset level, so '<benchmark>.<key>' styles, colors and labels a single
    primary benchmark while everything not overridden cascades to the base."""

    _points_at = staticmethod(_points_at)

    @staticmethod
    def _band_at(ax, index):
        """The bands whose horizontal extent is centered on a benchmark."""
        bands = []
        for coll in ax.collections:
            if not isinstance(coll, PolyCollection):
                continue
            xs = [v[0] for path in coll.get_paths() for v in path.vertices]
            if xs and abs((min(xs) + max(xs)) / 2 - index) < 0.1:
                bands.append(coll)
        return bands

    def test_a_benchmark_style_override_addresses_one_row(self):
        plot = UpperLimitBenchmarkPlot(
            _frame(['BM1', 'BM2', 'BM3']),
            styles_map={'BM1.expected': {'plot': {'marker': 'D'}}})
        ax = plot.draw(data_keys=['expected'])
        assert self._points_at(ax, 0)[0].get_marker() == 'D'   # BM1
        assert self._points_at(ax, 1)[0].get_marker() == 'o'   # BM2 unchanged
        assert self._points_at(ax, 2)[0].get_marker() == 'o'   # BM3 unchanged

    def test_a_benchmark_color_override_addresses_one_row(self):
        import matplotlib.colors as mcolors
        plot = UpperLimitBenchmarkPlot(
            _frame(['BM1', 'BM2', 'BM3']),
            color_map={'BM1.expected': 'lime'})
        ax = plot.draw(data_keys=['expected'])
        assert mcolors.to_hex(self._points_at(ax, 0)[0].get_color()) == mcolors.to_hex('lime')
        assert mcolors.to_hex(self._points_at(ax, 1)[0].get_color()) == mcolors.to_hex('k')

    def test_a_benchmark_band_color_override_addresses_one_row(self):
        import matplotlib.colors as mcolors
        plot = UpperLimitBenchmarkPlot(
            _frame(['BM1', 'BM2', 'BM3']),
            color_map={'BM2.1sigma': 'red'})
        ax = plot.draw(data_keys=['1sigma'])
        assert mcolors.to_hex(self._band_at(ax, 1)[0].get_facecolor()[0]) == mcolors.to_hex('red')
        assert mcolors.to_hex(self._band_at(ax, 0)[0].get_facecolor()[0]) != mcolors.to_hex('red')

    def test_a_benchmark_label_override_names_its_entry(self):
        plot = UpperLimitBenchmarkPlot(
            _frame(['BM1', 'BM2']),
            label_map={'BM1.expected': 'BM1 special'})
        plot.draw(data_keys=['expected'])
        _, labels = plot.get_legend_handles_labels(targets=['BM1.expected'])
        assert labels == ['BM1 special']

    def test_the_full_grammar_addresses_a_benchmark_within_a_dataset(self):
        """Broad to narrow: 'run2.*.expected' defaults every run2 benchmark,
        and the more specific 'run2.BM1.expected' pins a single one,
        overriding it."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _frame(['BM1', 'BM2']),
             'run2': _frame(['BM1', 'BM2']) * 1.3},
            styles_map={'run2.*.expected': {'plot': {'marker': '^'}},
                        'run2.BM1.expected': {'plot': {'marker': 'P'}}})
        ax = plot.draw(datasets=['nominal', 'run2'],
                       data_keys={'run2': ['expected']})
        markers_bm1 = {line.get_marker() for line in self._points_at(ax, 0)}
        markers_bm2 = {line.get_marker() for line in self._points_at(ax, 1)}
        assert 'P' in markers_bm1        # BM1's run2 expected is pinned
        assert 'P' not in markers_bm2    # BM2's keeps the dataset default
        assert '^' in markers_bm2        # ... the 'run2.*.expected' marker

    def test_a_benchmark_override_does_not_reach_the_base(self):
        """A per-benchmark entry addresses only its row, not the '<key>'
        default the other benchmarks resolve."""
        plot = UpperLimitBenchmarkPlot(
            _frame(['BM1', 'BM2', 'BM3']),
            styles_map={'BM2.expected': {'plot': {'marker': 's'}}})
        ax = plot.draw(data_keys=['expected'])
        markers = {i: self._points_at(ax, i)[0].get_marker() for i in range(3)}
        assert markers == {0: 'o', 1: 's', 2: 'o'}

    def test_the_default_entry_is_the_first_valid_row(self):
        """The default '<key>' entry the legend reads is the first valid (drawn)
        row's handle; a later benchmark's override leaves it alone."""
        import matplotlib.colors as mcolors
        plot = UpperLimitBenchmarkPlot(
            _frame(['BM1', 'BM2', 'BM3']),
            styles_map={'BM3.expected': {'plot': {'marker': 'D'}}},
            color_map={'BM3.expected': 'lime'})
        plot.draw(data_keys=['expected'])
        entry = plot.legend_data.get('expected')
        assert entry.handle.get_marker() == 'o'                       # BM1, unstyled
        assert mcolors.to_hex(entry.handle.get_color()) == mcolors.to_hex('k')

    def test_styling_the_first_row_moves_the_default_entry(self):
        """The reference is the first valid row, so its styling is what the shared
        entry shows. To pin a specific benchmark, name it in legend_order."""
        plot = UpperLimitBenchmarkPlot(
            _frame(['BM1', 'BM2']),
            styles_map={'BM1.expected': {'plot': {'marker': 'D'}}})
        plot.draw(data_keys=['expected'])
        assert plot.legend_data.get('expected').handle.get_marker() == 'D'

    def test_a_shaded_first_row_is_skipped_for_the_default(self):
        """'First valid row' skips a shaded, hidden row: the default entry comes
        from the first row actually drawn."""
        plot = UpperLimitBenchmarkPlot(
            _frame(['BM1', 'BM2', 'BM3']),
            styles_map={'BM2.expected': {'plot': {'marker': 'D'}}})
        # with BM1 shaded and hidden, BM2 is the first valid row
        ax = plot.draw(data_keys=['expected'], shaded_benchmarks=['BM1'])
        assert plot.legend_data.get('expected').handle.get_marker() == 'D'   # BM2's
        assert self._points_at(ax, 0) == []                                  # BM1 not drawn


class TestLegendOrder:
    """Single-frame data registers bare keys; dict-form data scopes every
    dataset by its key. legend_order names specific handles verbatim, no
    wildcards."""

    def test_single_frame_data_stays_bare(self):
        """Single-frame data registers bare, as '<key>' and
        '<benchmark>.<key>': the simple single-dataset case."""
        plot = UpperLimitBenchmarkPlot(_frame(['SM1', 'SM2']))
        plot.draw(data_keys=['expected'])
        keys = set(plot.legend_data.domains)
        assert 'expected' in keys                 # default entry, bare
        assert {'SM1.expected', 'SM2.expected'} <= keys
        assert plot.legend_order == ['expected']

    def test_every_mapping_dataset_is_scoped_by_its_key(self):
        """Dict-form data scopes each dataset by its key, so any two can be
        told apart and named."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _frame(['SM1', 'SM2']),
             'run2': _frame(['SM1', 'SM2']) * 1.3})
        plot.draw(data_keys=['expected'], datasets=['nominal', 'run2'])
        keys = set(plot.legend_data.domains)
        assert {'nominal.expected', 'nominal.SM1.expected', 'run2.expected',
                'run2.SM1.expected'} <= keys
        assert plot.legend_order == ['nominal.expected', 'run2.expected']

    def test_legend_order_selects_specific_benchmark_handles(self):
        """A caller names one benchmark of one dataset each, and the legend shows
        exactly those, in order."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _frame(['SM1', 'SM2']),
             'run2': _frame(['SM1', 'SM2']) * 1.3},
            label_map={'run2.*.1sigma': r'Run 2 $\pm 1\sigma$'})
        ax = plot.draw(
            datasets=['nominal', 'run2'],
            legend_order=['nominal.SM1.expected', 'run2.SM2.1sigma'])
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert labels == ['Expected limit (95% CL)', r'Run 2 $\pm 1\sigma$']

    def test_legend_order_rejects_a_wildcard(self):
        plot = UpperLimitBenchmarkPlot(_frame(['SM1', 'SM2']))
        with pytest.raises(ValueError, match='not wildcards'):
            plot.draw(legend_order=['nominal.*.expected'])


class TestBenchmarkSelection:
    """Datasets are matched by benchmark NAME, not position: the axis is the
    first-seen union, a dataset may cover any subset, and a name-based
    benchmarks= selects and orders it."""

    _points_at = staticmethod(_points_at)

    def test_ragged_datasets_match_by_name(self):
        """Different benchmark sets (and counts) no longer raise: the axis is
        their union and each dataset lands where its names are."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _frame(['BM1', 'BM2', 'BM3']),
             'run2': _frame(['BM2', 'BM3', 'BM4'])})
        ax = plot.draw(data_keys=['expected'], datasets=['nominal', 'run2'])
        assert ax.get_xlim()[1] == pytest.approx(4 - 1 + 0.3 + 0.3)   # union of 4
        # x0 BM1 (nominal only), x1/x2 shared, x3 BM4 (run2 only)
        assert len(self._points_at(ax, 0)) == 1
        assert len(self._points_at(ax, 1)) == 2
        assert len(self._points_at(ax, 2)) == 2
        assert len(self._points_at(ax, 3)) == 1

    def test_a_dataset_covering_none_warns(self, monkeypatch):
        """A dataset with none of the selected benchmarks is warned about, not
        fatal; it simply draws nothing."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _frame(['BM1', 'BM2']),
             'run2': _frame(['BM3', 'BM4'])})
        warnings = []
        monkeypatch.setattr(plot.stdout, 'warning',
                            lambda msg, *a, **k: warnings.append(msg))
        ax = plot.draw(benchmarks=['BM1', 'BM2'], data_keys=['expected'],
                       datasets=['nominal', 'run2'])
        assert any('run2' in message for message in warnings)
        # only the two nominal markers are drawn; run2 contributes none
        assert len(self._points_at(ax, 0)) + len(self._points_at(ax, 1)) == 2

    def test_a_dataset_missing_some_draws_sparse(self):
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _frame(['BM1', 'BM2', 'BM3']),
             'run2': _frame(['BM1', 'BM3'])})
        ax = plot.draw(data_keys=['expected'], datasets=['nominal', 'run2'])
        assert len(self._points_at(ax, 0)) == 2   # BM1: nominal + run2
        assert len(self._points_at(ax, 1)) == 1   # BM2: nominal only
        assert len(self._points_at(ax, 2)) == 2   # BM3: nominal + run2

    def test_benchmarks_selects_and_orders_by_name(self):
        plot = UpperLimitBenchmarkPlot(_frame(['BM1', 'BM2', 'BM3']))
        ax = plot.draw(benchmarks=['BM3', 'BM1'], data_keys=['expected'])
        assert list(ax.get_xticks()) == [0, 1]
        assert self._points_at(ax, 0)[0].get_ydata()[0] == 20.0   # BM3 at x=0
        assert self._points_at(ax, 1)[0].get_ydata()[0] == 10.0   # BM1 at x=1
        assert self._points_at(ax, 2) == []                       # BM2 not drawn

    def test_an_integer_index_is_selectable_by_int_or_str(self):
        """A benchmark name is the string form of an index value, so a numbered
        index (the common layout) is named as the integer or its string
        alike; the two select the same rows in the same order."""
        plot = UpperLimitBenchmarkPlot(_frame([1, 2, 3, 4]))
        ax_int = plot.draw(benchmarks=[3, 1], data_keys=['expected'],
                           shaded_benchmarks=[3])
        ys_int = [line.get_ydata()[0] for x in (0, 1) for line in self._points_at(ax_int, x)]
        plt.close('all')
        ax_str = plot.draw(benchmarks=['3', '1'], data_keys=['expected'],
                           shaded_benchmarks=['3'])
        ys_str = [line.get_ydata()[0] for x in (0, 1) for line in self._points_at(ax_str, x)]
        assert ys_int == ys_str            # same rows drawn, same order
        assert self._points_at(ax_str, 0) == []   # benchmark 3 shaded/hidden at x=0
        assert len(self._points_at(ax_str, 1)) == 1   # benchmark 1 at x=1

    def test_shaded_benchmarks_shades_by_name(self):
        """Shading names the benchmark, so it follows the row wherever it lands
        on the (possibly reordered) axis."""
        plot = UpperLimitBenchmarkPlot(_frame(['BM1', 'BM2', 'BM3']))
        # BM3 is reordered to resolved position 0; shading it by name hides it there
        ax = plot.draw(benchmarks=['BM3', 'BM2', 'BM1'], data_keys=['expected'],
                       shaded_benchmarks=['BM3'])
        assert self._points_at(ax, 0) == []                       # BM3 shaded/hidden
        assert len(self._points_at(ax, 1)) == 1                   # BM2
        assert len(self._points_at(ax, 2)) == 1                   # BM1

    def test_theory_points_follow_the_named_axis(self):
        data = _frame(['BM1', 'BM2', 'BM3']).assign(kl=[1.0, 2.0, 3.0])
        plot = UpperLimitBenchmarkPlot(
            data, theory_func=lambda kl: np.full(len(kl), 8.0), theory_columns='kl')
        ax = plot.draw(benchmarks=['BM3', 'BM1'], draw_theory=True,
                       data_keys=['expected'])
        theory = [line for line in ax.lines if line.get_label() == 'Theory prediction']
        assert len(theory) == 1
        # theory drawn only at the two selected benchmarks' resolved positions
        assert sorted(theory[0].get_xdata()) == [0.0, 1.0]


class TestBenchmarkTickLabels:
    """The x-tick label of each benchmark resolves through label_map by name
    (as ForestPlot's row labels do), falling back to the benchmark name; an
    explicit xticklabels= overrides the whole axis."""

    @staticmethod
    def _ticks(ax):
        return [t.get_text() for t in ax.get_xticklabels()]

    def test_default_tick_labels_are_the_benchmark_names(self):
        """The default is the benchmark name, not its position."""
        plot = UpperLimitBenchmarkPlot(_frame(['SM1', 'SM2', 'SM3']))
        ax = plot.draw(data_keys=['expected'])
        assert self._ticks(ax) == ['SM1', 'SM2', 'SM3']

    def test_an_integer_index_labels_as_its_string(self):
        plot = UpperLimitBenchmarkPlot(_frame([1, 2, 3]))
        ax = plot.draw(data_keys=['expected'])
        assert self._ticks(ax) == ['1', '2', '3']

    def test_label_map_sets_a_single_benchmark_label(self):
        """A bare '<benchmark>' key labels that row; the rest fall back."""
        plot = UpperLimitBenchmarkPlot(_frame(['SM1', 'SM2', 'SM3']),
                                       label_map={'SM2': 'Standard Model'})
        ax = plot.draw(data_keys=['expected'])
        assert self._ticks(ax) == ['SM1', 'Standard Model', 'SM3']

    def test_the_labels_follow_a_reordered_axis(self):
        """Resolved by name, so a label tracks its benchmark wherever it lands."""
        plot = UpperLimitBenchmarkPlot(_frame(['SM1', 'SM2', 'SM3']),
                                       label_map={'SM3': 'third'})
        ax = plot.draw(data_keys=['expected'], benchmarks=['SM3', 'SM1'])
        assert self._ticks(ax) == ['third', 'SM1']

    def test_explicit_xticklabels_override_label_map(self):
        plot = UpperLimitBenchmarkPlot(_frame(['SM1', 'SM2', 'SM3']),
                                       label_map={'SM2': 'ignored'})
        ax = plot.draw(data_keys=['expected'], xticklabels=['a', 'b', 'c'])
        assert self._ticks(ax) == ['a', 'b', 'c']


class TestFrameworkArtists:
    """Reference lines and other extra artists are offloaded to the framework
    registry (AbstractPlot.add_hline / add_<artist>), not a bespoke store; a
    draw renders them via draw_artists and lists them in the legend."""

    def test_add_hline_is_the_framework_method(self):
        """The bespoke override is gone: add_hline resolves to AbstractPlot's."""
        from quickstats.plots.abstract_plot import AbstractPlot
        assert UpperLimitBenchmarkPlot.add_hline is AbstractPlot.add_hline
        assert not hasattr(UpperLimitBenchmarkPlot, 'draw_hlines')
        assert 'hline_data' not in UpperLimitBenchmarkPlot(_frame(['SM1'])).__dict__

    def test_a_registered_hline_is_drawn_and_legended(self):
        plot = UpperLimitBenchmarkPlot(_frame(['SM1', 'SM2', 'SM3']))
        plot.add_hline(y=18.0, label='SM expectation', name='sm_line',
                       color='red', linestyle='--')
        ax = plot.draw(data_keys=['expected'])
        drawn = [line for line in ax.lines
                 if len(line.get_ydata())
                 and np.allclose(line.get_ydata(), 18.0)]
        assert len(drawn) == 1                                   # drawn once
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert 'SM expectation' in labels                        # and legended

    def test_the_ratio_panel_carries_no_legend(self):
        """A single legend on the main panel, none duplicated on the ratio."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _frame(['SM1', 'SM2', 'SM3']),
             'run2': _frame(['SM1', 'SM2', 'SM3']) * 1.3})
        ax, ax_ratio = plot.draw(
            datasets=['nominal', 'run2'], data_keys=['expected'],
            comparison_options={'components': [{'reference': 'nominal', 'target': 'run2'}]})
        assert ax.get_legend() is not None
        assert ax_ratio.get_legend() is None

    def test_an_hline_targets_the_ratio_panel_by_axis_index(self):
        """A registered artist draws on the axis it names, not only the main
        one: a ratio=1 reference line on the comparison panel is common."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _frame(['SM1', 'SM2', 'SM3']),
             'run2': _frame(['SM1', 'SM2', 'SM3']) * 1.3})
        plot.add_hline(2.5, name='refline', axis_index=1, color='magenta')
        ax, ax_ratio = plot.draw(
            datasets=['nominal', 'run2'], data_keys=['expected'],
            comparison_options={'components': [{'reference': 'nominal', 'target': 'run2'}]})
        on_ratio = any(len(line.get_ydata()) and np.allclose(line.get_ydata(), 2.5)
                       for line in ax_ratio.lines)
        on_main = any(len(line.get_ydata()) and np.allclose(line.get_ydata(), 2.5)
                      for line in ax.lines)
        assert on_ratio and not on_main            # drawn on the named panel only


class TestFrameworkArtistInLegendOrder:
    """A registered artist takes an ordinary handle name, so legend_order can
    place it among the standard keys."""

    @staticmethod
    def _plot():
        plot = UpperLimitBenchmarkPlot(_frame(['SM1', 'SM2', 'SM3']))
        plot.add_hline(y=18.0, label='SM expectation', name='sm_line')
        return plot

    def test_a_registered_artist_is_nameable_in_legend_order(self):
        ax = self._plot().draw(data_keys=['expected'],
                               legend_order=['sm_line', 'expected'])
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            'SM expectation', 'Expected limit (95% CL)']

    def test_by_default_it_trails_the_standard_keys(self):
        plot = self._plot()
        plot.draw(data_keys=['expected'])
        assert plot.legend_order == ['expected', 'sm_line']


class TestDatasetSelection:
    """Dict-form data selects its datasets by name through datasets=; a
    per-dataset option (data_keys, scale_theory) is a plain value for every
    dataset or, for dict-form data, a dict keyed by dataset name."""

    _frame = staticmethod(_frame)

    def _plot(self, **kwargs):
        return UpperLimitBenchmarkPlot(
            {'nominal': self._frame(['BM1', 'BM2']),
             'run2': self._frame(['BM1', 'BM2'], 1.3)}, **kwargs)

    def test_the_selection_orders_the_draw(self):
        plot = self._plot()
        plot.draw(data_keys=['expected'], datasets=['nominal', 'run2'])
        assert plot.legend_order == ['nominal.expected', 'run2.expected']

    def test_datasets_selects_only_the_named_ones(self):
        """datasets=['run2'] draws only that dataset; nothing is auto-drawn."""
        plot = self._plot()
        plot.draw(data_keys=['expected'], datasets=['run2'])
        assert plot.legend_order == ['run2.expected']

    def test_a_per_dataset_scale_theory_dict(self):
        """scale_theory as a dict scales only the named dataset."""
        received = []
        data = self._frame(['BM1', 'BM2']).assign(kl=[1.0, 2.0])

        def theory(kl):
            received.append(list(kl))
            return np.full(len(kl), 8.0)

        plot = UpperLimitBenchmarkPlot(
            {'nominal': data, 'run2': data.copy()},
            theory_func=theory, theory_columns='kl')
        # only run2 is scaled, so the theory function is called for its scaling
        plot.draw(data_keys=['expected'], datasets=['nominal', 'run2'],
                  scale_theory={'run2': True})
        assert received   # theory evaluated for the scaled (run2) dataset


class TestDatasetOffset:
    """The datasets of a comparison fan out horizontally within each
    benchmark slot, in drawing order, so their bands sit beside one
    another instead of painting over each other."""

    @staticmethod
    def _pair(**kwargs):
        return UpperLimitBenchmarkPlot(
            {'nominal': _data(), 'run2': _data(scale=1.3)}, **kwargs)

    @staticmethod
    def _marker_xs(ax):
        return sorted(float(line.get_xdata()[0]) for line in ax.lines
                      if len(line.get_xdata()) == 1)

    def test_a_lone_dataset_sits_at_the_slot_center(self):
        plot = UpperLimitBenchmarkPlot(_data())
        ax = plot.draw(data_keys=['expected'])
        assert self._marker_xs(ax) == [0.0, 1.0, 2.0]

    def test_two_datasets_fan_out_around_the_center(self):
        plot = self._pair()
        step = 1.0 / 3.0
        ax = plot.draw(data_keys=['expected'], datasets=['nominal', 'run2'])
        xs = self._marker_xs(ax)
        assert xs == pytest.approx(sorted(
            [index + sign * step / 2 for index in range(3)
             for sign in (-1, 1)]))

    def test_the_first_dataset_is_leftmost(self):
        plot = self._pair(color_map={'run2.*.expected': 'red'})
        ax = plot.draw(data_keys=['expected'], datasets=['nominal', 'run2'])
        left_of_slot0 = [line for line in ax.lines
                         if len(line.get_xdata()) == 1
                         and float(line.get_xdata()[0]) < 0]
        assert left_of_slot0[0].get_color() != 'red'   # nominal, drawn first

    def test_an_explicit_offset_is_used_verbatim(self):
        plot = self._pair(config={'dataset_offset': 0.5})
        ax = plot.draw(data_keys=['expected'], datasets=['nominal', 'run2'])
        assert self._marker_xs(ax) == pytest.approx(sorted(
            [index + sign * 0.25 for index in range(3) for sign in (-1, 1)]))

    def test_the_bands_follow_their_dataset(self):
        plot = self._pair()
        ax = plot.draw(datasets=['nominal', 'run2'])
        centers = sorted(
            round(float(np.mean(np.unique(band.get_paths()[0].vertices[:, 0]))), 6)
            for band in ax.collections)
        step = 1.0 / 3.0
        expected = sorted(round(index + sign * step / 2, 6)
                          for index in range(3) for sign in (-1, 1)
                          for _ in range(2))          # 2 bands per dataset
        assert centers == pytest.approx(expected)


class TestBandGeometryConfig:
    """The band width and the axis margin are configuration: a benchmark's band
    is sigma_width wide, centered on its slot, and xmargin pads the axis outside
    the half-band at each end."""

    @staticmethod
    def _spans(ax):
        return sorted((round(min(v[0] for p in c.get_paths() for v in p.vertices), 4),
                       round(max(v[0] for p in c.get_paths() for v in p.vertices), 4))
                      for c in ax.collections if isinstance(c, PolyCollection))

    @pytest.mark.parametrize('sigma_width, spans, xlim', [
        pytest.param(0.6, [(-0.3, 0.3), (0.7, 1.3), (1.7, 2.3)], (-0.6, 2.6),
                     id='default'),
        pytest.param(0.2, [(-0.1, 0.1), (0.9, 1.1), (1.9, 2.1)], (-0.4, 2.4),
                     id='narrow'),
    ])
    def test_sigma_width_sets_the_band_width(self, sigma_width, spans, xlim):
        ax = UpperLimitBenchmarkPlot(
            _data(), config={'sigma_width': sigma_width}).draw(data_keys=['1sigma'])
        assert self._spans(ax) == spans
        assert tuple(round(v, 4) for v in ax.get_xlim()) == xlim

    def test_xmargin_pads_the_axis_beyond_the_bands(self):
        ax = UpperLimitBenchmarkPlot(
            _data(), config={'xmargin': 1.0}).draw(data_keys=['expected'])
        assert tuple(round(v, 4) for v in ax.get_xlim()) == (-1.3, 3.3)


class TestShadingConfig:
    """A shaded benchmark hides its data and paints its slot; each half of that
    is a config option."""

    @pytest.mark.parametrize('hide_shaded_data, drawn', [
        pytest.param(True, 0, id='hidden'),
        pytest.param(False, 1, id='kept'),
    ])
    def test_hide_shaded_data_decides_whether_the_shaded_row_draws(
            self, hide_shaded_data, drawn):
        ax = UpperLimitBenchmarkPlot(
            _frame(['BM1', 'BM2', 'BM3']),
            config={'hide_shaded_data': hide_shaded_data}).draw(
                data_keys=['expected'], shaded_benchmarks=['BM1'])
        assert len(_points_at(ax, 0)) == drawn
        assert len(_points_at(ax, 1)) == 1

    @pytest.mark.parametrize('shade_main_panel, shades', [
        pytest.param(True, 1, id='shaded'),
        pytest.param(False, 0, id='unshaded'),
    ])
    def test_shade_main_panel_decides_the_main_panel_shade(
            self, shade_main_panel, shades):
        ax = UpperLimitBenchmarkPlot(
            _frame(['BM1', 'BM2', 'BM3']),
            config={'shade_main_panel': shade_main_panel}).draw(
                data_keys=['expected'], shaded_benchmarks=['BM1'])
        assert len(ax.collections) == shades

    @pytest.mark.parametrize('shade_comparison_panel, shades', [
        pytest.param(False, 0, id='unshaded'),
        pytest.param(True, 1, id='shaded'),
    ])
    def test_shade_comparison_panel_decides_the_ratio_panel_shade(
            self, shade_comparison_panel, shades):
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _frame(['BM1', 'BM2', 'BM3']),
             'run2': _frame(['BM1', 'BM2', 'BM3']) * 1.3},
            config={'shade_comparison_panel': shade_comparison_panel})
        _, ax_ratio = plot.draw(
            datasets=['nominal', 'run2'], data_keys=['expected'],
            shaded_benchmarks=['BM1'],
            comparison_options={'components': [
                {'reference': 'nominal', 'target': 'run2'}]})
        assert len(ax_ratio.collections) == shades


class TestAxisArguments:
    """The axis arguments of the draw reach the main panel."""

    def test_the_axis_arguments_reach_the_axes(self):
        ax = UpperLimitBenchmarkPlot(_data()).draw(
            xlabel='Benchmark', ylabel=r'$\sigma$ [fb]', ylim=(1.0, 100.0), logy=True)
        assert ax.get_xlabel() == 'Benchmark'
        assert ax.get_ylabel() == r'$\sigma$ [fb]'
        assert ax.get_ylim() == (1.0, 100.0)
        assert ax.get_yscale() == 'log'

    def test_the_defaults_label_nothing_and_stay_linear(self):
        ax = UpperLimitBenchmarkPlot(_data()).draw()
        assert (ax.get_xlabel(), ax.get_ylabel()) == ('', '')
        assert ax.get_yscale() == 'linear'
