import copy

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba

from quickstats.plots import UpperLimitBenchmarkPlot
from quickstats.plots.limit_schema import DEFAULT_LIMIT_COLUMN_MAP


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


class TestUpperLimitBenchmarkPlot:
    """Basic tests for UpperLimitBenchmarkPlot's styling interface."""

    @pytest.fixture
    def plot(self):
        return UpperLimitBenchmarkPlot(_data())

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_draw_default(self, plot):
        """Single-frame data draws without overrides."""
        ax = plot.draw()
        assert len(ax.lines) > 0          # the markers
        assert len(ax.collections) > 0    # the bands
        assert ax.get_legend() is not None

    def test_mapping_data_draws(self):
        """Dict-form data draws its selected datasets, each under its key."""
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        ax = plot.draw(datasets=['nominal', 'run2'])
        assert len(ax.lines) > 0
        assert len(ax.collections) > 0
        assert ax.get_legend() is not None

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

    def test_dataset_wide_maps(self):
        """A dataset-wide override uses the wildcard benchmark
        '<dataset>.*.<key>' and reaches every benchmark of that dataset."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _data(), 'run2': _data(1.5)},
            color_map={'run2.*.expected': 'purple'},
            label_map={'run2.*.expected': 'Run 2 expected'},
            styles_map={'run2.*.expected': {'plot': {'marker': 's'}}},
        )
        assert plot.get_target_color('expected', 'run2.BM1') == 'purple'
        assert plot.get_target_color('expected', 'run2.BM2') == 'purple'
        assert plot.get_target_label('expected', 'run2.BM1') == 'Run 2 expected'
        styles = plot.get_target_styles('plot', target='run2.BM1.expected')
        assert styles['marker'] == 's'
        # the override replaces only the domain diff: base plot options survive
        assert styles['markersize'] == 8
        assert styles['linestyle'] == 'none'
        # an element without a run2 style override falls back to the base marker
        assert plot.get_target_styles('plot', target='run2.BM1.observed')['marker'] == 'o'
        # the other dataset keeps the defaults
        assert plot.get_target_color('expected', 'nominal.BM1') == 'k'
        plot.draw(datasets=['nominal', 'run2'])

    def test_a_benchmark_scoped_map_addresses_one_row(self):
        """A '<dataset>.<benchmark>.<key>' key pins one row and, being more
        specific, overrides the dataset-wide wildcard."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _data(), 'run2': _data(1.5)},
            color_map={'run2.BM1.expected': 'lime', 'run2.*.observed': 'navy'},
            styles_map={'run2.BM2.expected': {'plot': {'marker': 'X'}}},
        )
        # the benchmark-scoped key reaches only its row
        assert plot.get_target_color('expected', 'run2.BM1') == 'lime'
        assert plot.get_target_color('expected', 'run2.BM2') != 'lime'
        # the wildcard key fans out to every benchmark
        assert plot.get_target_color('observed', 'run2.BM1') == 'navy'
        assert plot.get_target_color('observed', 'run2.BM2') == 'navy'
        # the benchmark-scoped style lands on its row and no other
        assert plot.get_target_styles('plot', target='run2.BM2.expected')['marker'] == 'X'
        assert plot.get_target_styles('plot', target='run2.BM1.expected')['marker'] != 'X'

    def test_bare_keys_are_the_shared_defaults(self):
        """A bare '<key>' entry is the null-domain default: every dataset
        without a scoped override resolves it."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _data(), 'run2': _data(1.5)},
            color_map={'expected': 'teal', 'run2.*.expected': 'purple'},
        )
        assert plot.get_target_color('expected', 'nominal.BM1') == 'teal'
        assert plot.get_target_color('expected', 'run2.BM1') == 'purple'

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

    def test_compare_keys_selects_per_band_in_difference_mode(self):
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        _, ax_ratio = plot.draw(
            datasets=['nominal', 'run2'],
            comparison_options={'components': [
                {'reference': 'nominal', 'target': 'run2',
                 'mode': 'difference', 'compare_keys': ['expected', '1sigma']}]})
        assert ax_ratio.collections   # the 1sigma band drew

    def test_compare_keys_band_in_ratio_mode_raises(self):
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        with pytest.raises(ValueError, match=r"error band\(s\) \['2sigma'\]"):
            plot.draw(datasets=['nominal', 'run2'],
                      comparison_options={'components': [
                          {'reference': 'nominal', 'target': 'run2',
                           'compare_keys': ['expected', '2sigma']}]})

    def test_compare_keys_unknown_key_raises(self):
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        with pytest.raises(ValueError, match='unknown data key'):
            plot.draw(datasets=['nominal', 'run2'],
                      comparison_options={'components': [
                          {'reference': 'nominal', 'target': 'run2',
                           'compare_keys': ['bogus']}]})

    def test_comparison_options_missing_keys_raise(self):
        """An incomplete comparison_options raises a descriptive ValueError,
        not a bare KeyError."""
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        draw = ['nominal', 'run2']
        with pytest.raises(ValueError, match="'components'"):
            plot.draw(datasets=draw, comparison_options={})
        with pytest.raises(ValueError, match='"target"'):
            plot.draw(datasets=draw, comparison_options={
                'components': [{'reference': 'nominal'}]})
        with pytest.raises(ValueError, match='"reference"'):
            plot.draw(datasets=draw, comparison_options={
                'components': [{'target': 'run2'}]})

    def test_a_comparison_component_must_name_a_drawn_dataset(self):
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        with pytest.raises(ValueError, match='not a drawn dataset'):
            plot.draw(datasets=['nominal', 'run2'], comparison_options={
                'components': [{'reference': 'nominal', 'target': 'run9'}]})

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

    def test_the_order_names_only_the_datasets_drawn(self):
        """A dataset the draw did not select must not be named."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': _data(), 'run2': _data(1.3), 'run3': _data(1.6)})
        plot.draw(datasets=['nominal', 'run2'])
        assert any(key.startswith('run2.') for key in plot.legend_order)
        assert not any(key.startswith('run3.') for key in plot.legend_order)

    def test_the_order_names_only_the_keys_drawn(self, plot):
        """A key the draw did not ask for has no handle to name."""
        plot.draw(data_keys=['expected', '1sigma', '2sigma'])
        assert 'observed' not in plot.legend_order
        assert 'expected' in plot.legend_order

        plot.draw(data_keys=['observed', 'expected'])
        assert '1sigma' not in plot.legend_order
        assert '2sigma' not in plot.legend_order

    @pytest.mark.parametrize(
        'requested',
        [['2sigma', 'observed'], ['observed', '2sigma'], ('2sigma', 'observed'),
         {'2sigma', 'observed'}],
    )
    def test_the_request_order_carries_no_meaning(self, plot, requested):
        """What is drawn is a set; the legend follows LEGEND_ORDER whatever order,
        and whatever container, the keys were asked for in."""
        plot.draw(data_keys=requested)
        assert plot.legend_order == ['observed', '2sigma']

    def test_data_keys_defaults_to_every_standard_key(self, plot):
        """Omitting the option draws the lot, in LEGEND_ORDER order."""
        plot.draw()
        assert plot.legend_order == list(UpperLimitBenchmarkPlot.LEGEND_ORDER)

    def test_a_single_band_is_addressable(self, plot):
        """Each band is its own key, so one can be drawn without the other."""
        ax = plot.draw(data_keys=['1sigma'])
        assert plot.legend_order == ['1sigma']
        bands = [c for c in ax.collections if isinstance(c, PolyCollection)]
        assert len(bands) == len(_data().index)

    def test_a_bare_string_is_one_key(self, plot):
        """A string is a sequence of characters, so it is taken as a single key
        rather than iterated into unknown ones."""
        plot.draw(data_keys='expected')
        assert plot.legend_order == ['expected']

    def test_an_unknown_data_key_raises(self, plot):
        """A mistyped key is refused rather than silently drawing nothing."""
        with pytest.raises(ValueError, match='unknown data key'):
            plot.draw(data_keys=['expcted'])

    def test_per_dataset_data_keys(self):
        """A dataset narrows its own keys without touching the others'."""
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        plot.draw(datasets=['nominal', 'run2'], data_keys={'run2': ['expected']})
        assert plot.legend_order == [
            'nominal.observed', 'nominal.expected', 'nominal.1sigma',
            'nominal.2sigma', 'run2.expected'
        ]

    def test_the_order_names_theory_only_when_drawn(self):
        """theory is registered once, by draw_theory, not per dataset."""
        data = _data().assign(kl=[1.0, 2.0, 1.0])
        plot = UpperLimitBenchmarkPlot(data, theory_func=lambda kl: np.full(len(kl), 8.0),
                                       theory_columns='kl')

        plot.draw(draw_theory=False)
        assert 'theory' not in plot.legend_order

        plot.draw(draw_theory=True)
        assert plot.legend_order[-1] == 'theory'

    def test_a_per_dataset_draw_option_narrows_only_that_dataset(self):
        """One dataset's keys are unaffected by another's options."""
        plot = UpperLimitBenchmarkPlot({'nominal': _data(), 'run2': _data(1.3)})
        plot.draw(datasets=['nominal', 'run2'],
                  data_keys={'run2': ['observed', 'expected']})
        assert 'nominal.1sigma' in plot.legend_order
        assert 'run2.1sigma' not in plot.legend_order
        assert 'run2.expected' in plot.legend_order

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


class TestColumnMap:
    """The columns are a mapping the caller can rename, not literals."""

    @staticmethod
    def _renamed(**names):
        exp = np.array([10.0, 20.0, 15.0])
        return pd.DataFrame(
            {names['0']: exp, names['-2']: exp * 0.5, names['-1']: exp * 0.75,
             names['1']: exp * 1.25, names['2']: exp * 1.5, names['obs']: exp * 1.1},
            index=['BM1', 'BM2', 'BM3'],
        )

    RENAMES = {'0': 'exp_med', '-2': 'lo2', '-1': 'lo1',
               '1': 'hi1', '2': 'hi2', 'obs': 'obs_run2'}
    MAP = {'expected': 'exp_med', 'observed': 'obs_run2',
           '1sigma': ('lo1', 'hi1'), '2sigma': ('lo2', 'hi2')}

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_the_default_is_the_shared_declaration(self):
        """One producer, one schema: the class does not restate it."""
        assert UpperLimitBenchmarkPlot.COLUMN_MAP is DEFAULT_LIMIT_COLUMN_MAP

    def test_a_renamed_frame_draws(self):
        plot = UpperLimitBenchmarkPlot(self._renamed(**self.RENAMES),
                                       column_map=self.MAP)
        ax = plot.draw()
        assert len(ax.collections) > 0

    def test_a_partial_override_keeps_the_rest(self):
        names = {k: k for k in ('0', '-2', '-1', '1', '2')}
        names['obs'] = 'obs_run2'
        plot = UpperLimitBenchmarkPlot(self._renamed(**names),
                                       column_map={'observed': 'obs_run2'})
        assert dict(plot.column_map) == {
            'observed': 'obs_run2', 'expected': '0',
            '1sigma': ('-1', '1'), '2sigma': ('-2', '2'),
        }
        plot.draw()

    def test_the_shade_reads_the_mapped_band(self):
        """The shade spans the widest band, so it has to follow a rename too."""
        plot = UpperLimitBenchmarkPlot(self._renamed(**self.RENAMES),
                                       column_map=self.MAP)
        plot.draw(shaded_benchmarks=['BM3'])  # would KeyError on a literal '-2'

    def test_the_comparison_panel_reads_the_mapped_columns(self):
        """Its ratio maths and its ylim both name every value column."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': self._renamed(**self.RENAMES),
             'run2': self._renamed(**self.RENAMES) * 1.3},
            column_map=self.MAP)
        plot.draw(datasets=['nominal', 'run2'],
                  comparison_options={'components': [{'reference': 'nominal', 'target': 'run2'}]})

    def test_theory_scaling_reads_the_mapped_columns(self):
        data = self._renamed(**self.RENAMES).assign(kl=[1.0, 2.0, 1.0])
        plot = UpperLimitBenchmarkPlot(data, column_map=self.MAP,
                                       theory_func=lambda kl: np.full(len(kl), 8.0),
                                       theory_columns='kl')
        plot.draw(scale_theory=True, draw_theory=True)

    def test_the_shared_declaration_is_not_mutated(self):
        before = dict(DEFAULT_LIMIT_COLUMN_MAP)
        UpperLimitBenchmarkPlot(self._renamed(**self.RENAMES), column_map=self.MAP).draw()
        assert DEFAULT_LIMIT_COLUMN_MAP == before


class TestTheoryColumns:
    """The theory function's parameters are data, read from named columns."""

    @staticmethod
    def _data_with_params():
        return _data().assign(kl=[1.0, 2.0, 1.0], kt=[1.0, 1.0, 1.5])

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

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


class TestTheoryStyles:
    """draw_theory_points resolves its base styles from the theory domain in
    both branches, so explicit styles layer on top of the STYLES_MAP defaults
    instead of replacing them."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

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


class TestNameRegistration:
    """A dataset and a benchmark both scope a domain, so both are declared and
    validated: a name carries one role, and an atom carries no separator."""

    @staticmethod
    def _named(index):
        exp = np.array([10.0 + 5 * i for i in range(len(index))])
        return pd.DataFrame(
            {'0': exp, '-2': exp * 0.5, '-1': exp * 0.75,
             '1': exp * 1.25, '2': exp * 1.5, 'obs': exp * 1.1},
            index=index,
        )

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_a_benchmark_named_after_a_dataset_is_refused(self):
        """A name carries one role: a benchmark may not reuse a dataset key."""
        plot = UpperLimitBenchmarkPlot(
            {'run2': self._named(['run2', 'BM1']),
             'nominal': self._named(['run2', 'BM1'])})
        with pytest.raises(ValueError, match='both as a dataset and as a benchmark'):
            plot.draw(datasets=['nominal', 'run2'])

    def test_a_dotted_dataset_name_is_refused(self):
        with pytest.raises(ValueError, match="dataset name 'has.dot' contains"):
            UpperLimitBenchmarkPlot({'has.dot': self._named(['SM', 'BM1'])})

    def test_a_refused_dataset_leaves_nothing_behind(self):
        """Names are registered with rollback, so a refusal is all-or-nothing."""
        plot = UpperLimitBenchmarkPlot({'ok': self._named(['SM', 'BM1'])})
        with pytest.raises(ValueError):
            plot.load_data({'fine': self._named(['SM', 'BM1']),
                            'has.dot': self._named(['SM', 'BM1'])})
        assert 'has.dot' not in plot._name_roles
        assert 'fine' not in plot._name_roles
        assert plot._name_roles['ok'].role == 'dataset'

    @pytest.mark.parametrize('reserved', ['expected', 'observed', 'theory'])
    def test_a_dataset_named_after_a_standard_key_is_refused(self, reserved):
        """Dataset keys scope the standard keys, so one may not BE one."""
        with pytest.raises(ValueError, match='is reserved'):
            UpperLimitBenchmarkPlot({reserved: self._named(['SM', 'BM1'])})

    @pytest.mark.parametrize('reserved', ['expected', 'observed', '1sigma', '2sigma', 'theory'])
    def test_a_benchmark_named_after_a_standard_key_is_reserved(self, reserved):
        """A benchmark's bare name doubles as its x-tick-label key, which shares
        the slot the standard limit objects label from; naming a benchmark one
        of them would silently steal that legend prose, so it is refused."""
        plot = UpperLimitBenchmarkPlot(self._named([reserved, 'BM1']))
        with pytest.raises(ValueError, match='is reserved'):
            plot.draw()

    def test_a_dotted_benchmark_is_refused(self):
        """A benchmark scopes its row's handles, so it is split and matched."""
        plot = UpperLimitBenchmarkPlot(self._named(['125.09', '250']))
        with pytest.raises(ValueError, match="benchmark name '125.09' contains"):
            plot.draw()

    def test_a_wildcard_benchmark_is_refused(self):
        plot = UpperLimitBenchmarkPlot(self._named(['SM*', 'BM1']))
        with pytest.raises(ValueError, match=r"benchmark name 'SM\*' contains"):
            plot.draw()

    def test_the_benchmarks_are_transient(self):
        """They come from the index and are re-derived every draw, so a redraw
        rebinds them rather than clashing with the last draw's."""
        plot = UpperLimitBenchmarkPlot(self._named(['SM', 'BM1']))
        plot.draw()
        plot.draw()
        assert plot._name_roles['SM'] == ('benchmark', True)

    def test_the_dataset_survives_a_redraw(self):
        """It is declared with the data, not bound by a draw."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': self._named(['SM', 'BM1']),
             'run2': self._named(['SM', 'BM1'])})
        plot.draw(datasets=['nominal', 'run2'])
        plot.draw(datasets=['nominal', 'run2'])
        assert plot._name_roles['run2'] == ('dataset', False)

    def test_an_integer_benchmark_is_accepted(self):
        """str(1) carries no separator; only the float form would."""
        plot = UpperLimitBenchmarkPlot(self._named([1, 2]))
        plot.draw()
        assert plot._name_roles['1'].role == 'benchmark'


class TestExpectedObservedAsMarkers:
    """expected/observed are plain ax.plot markers, one per benchmark, so they
    carry a benchmark component like the bands, no error bar, and no line."""

    @staticmethod
    def _frame(index):
        exp = np.array([10.0 + 5 * i for i in range(len(index))])
        return pd.DataFrame(
            {'0': exp, '-2': exp * 0.5, '-1': exp * 0.75,
             '1': exp * 1.25, '2': exp * 1.5, 'obs': exp * 1.1},
            index=index,
        )

    @staticmethod
    def _markers(ax):
        from matplotlib.lines import Line2D
        return [line for line in ax.lines if isinstance(line, Line2D)
                and line.get_marker() not in ('', 'None')]

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_not_drawn_as_errorbars(self):
        from matplotlib.container import ErrorbarContainer
        plot = UpperLimitBenchmarkPlot(self._frame(['SM', 'BM1']))
        ax = plot.draw(data_keys=['expected', 'observed'])
        assert [c for c in ax.containers if isinstance(c, ErrorbarContainer)] == []

    def test_one_marker_per_benchmark(self):
        plot = UpperLimitBenchmarkPlot(self._frame(['SM', 'BM1', 'BM2']))
        ax = plot.draw(data_keys=['expected'])
        markers = [line for line in self._markers(ax) if len(line.get_xdata()) == 1]
        assert len(markers) == 3

    def test_the_legend_swatch_is_a_marker_with_no_line(self):
        # a pure marker draws a marker-only legend swatch: no error bar, no
        # connecting line
        plot = UpperLimitBenchmarkPlot(self._frame(['SM', 'BM1']))
        ax = plot.draw(data_keys=['expected', 'observed'])
        for handle in ax.get_legend().legend_handles:
            assert handle.get_linestyle() in ('None', 'none')
            assert handle.get_marker() == 'o'

    def test_each_benchmark_registers_the_marker_under_its_domain(self):
        plot = UpperLimitBenchmarkPlot(self._frame(['SM', 'BM1']))
        plot.draw(data_keys=['expected', 'observed'])
        keys = set(plot.legend_data.domains)
        assert {'SM.expected', 'BM1.expected', 'SM.observed', 'BM1.observed'} <= keys

    def test_no_line_is_drawn_between_benchmarks(self):
        # a user linestyle no longer connects the markers into a curve, because
        # each benchmark is its own single-point artist
        plot = UpperLimitBenchmarkPlot(self._frame(['SM', 'BM1', 'BM2']),
                                       styles={'plot': {'linestyle': '-'}})
        ax = plot.draw(data_keys=['expected'])
        spanning = [line for line in self._markers(ax)
                    if len(line.get_xdata()) > 1
                    and line.get_linestyle() not in ('None', 'none')]
        assert spanning == []

    def test_a_shaded_benchmark_draws_no_marker(self):
        plot = UpperLimitBenchmarkPlot(self._frame(['SM', 'BM1', 'BM2']))
        ax = plot.draw(data_keys=['expected'], shaded_benchmarks=['BM1'])
        markers = [line for line in self._markers(ax) if len(line.get_xdata()) == 1]
        assert len(markers) == 2   # the shaded benchmark is skipped


class TestPerBenchmarkGrammar:
    """Broad to narrow, '<dataset>.<benchmark>.<key>': the primary dataset drops
    the dataset level, so '<benchmark>.<key>' styles, colors and labels a single
    primary benchmark while everything not overridden cascades to the base."""

    @staticmethod
    def _frame(index):
        exp = np.array([10.0 + 5 * i for i in range(len(index))])
        return pd.DataFrame(
            {'0': exp, '-2': exp * 0.5, '-1': exp * 0.75,
             '1': exp * 1.25, '2': exp * 1.5, 'obs': exp * 1.1},
            index=index,
        )

    @staticmethod
    def _points_at(ax, index):
        """The single-point markers drawn in a benchmark's slot (datasets
        of a comparison fan out around the slot center)."""
        from matplotlib.lines import Line2D
        return [line for line in ax.lines if isinstance(line, Line2D)
                and len(line.get_xdata()) == 1
                and abs(float(line.get_xdata()[0]) - index) < 0.5]

    @staticmethod
    def _band_at(ax, index):
        """The bands whose horizontal extent is centerd on a benchmark."""
        bands = []
        for coll in ax.collections:
            if not isinstance(coll, PolyCollection):
                continue
            xs = [v[0] for path in coll.get_paths() for v in path.vertices]
            if xs and abs((min(xs) + max(xs)) / 2 - index) < 0.1:
                bands.append(coll)
        return bands

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_a_benchmark_style_override_addresses_one_row(self):
        plot = UpperLimitBenchmarkPlot(
            self._frame(['BM1', 'BM2', 'BM3']),
            styles_map={'BM1.expected': {'plot': {'marker': 'D'}}})
        ax = plot.draw(data_keys=['expected'])
        assert self._points_at(ax, 0)[0].get_marker() == 'D'   # BM1
        assert self._points_at(ax, 1)[0].get_marker() == 'o'   # BM2 unchanged
        assert self._points_at(ax, 2)[0].get_marker() == 'o'   # BM3 unchanged

    def test_a_benchmark_color_override_addresses_one_row(self):
        import matplotlib.colors as mcolors
        plot = UpperLimitBenchmarkPlot(
            self._frame(['BM1', 'BM2', 'BM3']),
            color_map={'BM1.expected': 'lime'})
        ax = plot.draw(data_keys=['expected'])
        assert mcolors.to_hex(self._points_at(ax, 0)[0].get_color()) == mcolors.to_hex('lime')
        assert mcolors.to_hex(self._points_at(ax, 1)[0].get_color()) == mcolors.to_hex('k')

    def test_a_benchmark_band_color_override_addresses_one_row(self):
        import matplotlib.colors as mcolors
        plot = UpperLimitBenchmarkPlot(
            self._frame(['BM1', 'BM2', 'BM3']),
            color_map={'BM2.1sigma': 'red'})
        ax = plot.draw(data_keys=['1sigma'])
        assert mcolors.to_hex(self._band_at(ax, 1)[0].get_facecolor()[0]) == mcolors.to_hex('red')
        assert mcolors.to_hex(self._band_at(ax, 0)[0].get_facecolor()[0]) != mcolors.to_hex('red')

    def test_a_benchmark_label_override_names_its_entry(self):
        plot = UpperLimitBenchmarkPlot(
            self._frame(['BM1', 'BM2']),
            label_map={'BM1.expected': 'BM1 special'})
        plot.draw(data_keys=['expected'])
        _, labels = plot.get_legend_handles_labels(targets=['BM1.expected'])
        assert labels == ['BM1 special']

    def test_the_full_grammar_addresses_a_benchmark_within_a_dataset(self):
        """Broad to narrow: 'run2.*.expected' defaults every run2 benchmark,
        and the more specific 'run2.BM1.expected' pins a single one,
        overriding it."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': self._frame(['BM1', 'BM2']),
             'run2': self._frame(['BM1', 'BM2']) * 1.3},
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
            self._frame(['BM1', 'BM2', 'BM3']),
            styles_map={'BM2.expected': {'plot': {'marker': 's'}}})
        ax = plot.draw(data_keys=['expected'])
        markers = {i: self._points_at(ax, i)[0].get_marker() for i in range(3)}
        assert markers == {0: 'o', 1: 's', 2: 'o'}

    def test_the_default_entry_is_the_first_valid_row(self):
        """The default '<key>' entry the legend reads is the first valid (drawn)
        row's handle; a later benchmark's override leaves it alone."""
        import matplotlib.colors as mcolors
        plot = UpperLimitBenchmarkPlot(
            self._frame(['BM1', 'BM2', 'BM3']),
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
            self._frame(['BM1', 'BM2']),
            styles_map={'BM1.expected': {'plot': {'marker': 'D'}}})
        plot.draw(data_keys=['expected'])
        assert plot.legend_data.get('expected').handle.get_marker() == 'D'

    def test_a_shaded_first_row_is_skipped_for_the_default(self):
        """'First valid row' skips a shaded, hidden row: the default entry comes
        from the first row actually drawn."""
        plot = UpperLimitBenchmarkPlot(
            self._frame(['BM1', 'BM2', 'BM3']),
            styles_map={'BM2.expected': {'plot': {'marker': 'D'}}})
        # with BM1 shaded and hidden, BM2 is the first valid row
        ax = plot.draw(data_keys=['expected'], shaded_benchmarks=['BM1'])
        assert plot.legend_data.get('expected').handle.get_marker() == 'D'   # BM2's
        assert self._points_at(ax, 0) == []                                  # BM1 not drawn


class TestLegendOrder:
    """Single-frame data registers bare keys; dict-form data scopes every
    dataset by its key. legend_order names specific handles verbatim, no
    wildcards."""

    @staticmethod
    def _frame(index):
        exp = np.array([10.0 + 5 * i for i in range(len(index))])
        return pd.DataFrame(
            {'0': exp, '-2': exp * 0.5, '-1': exp * 0.75,
             '1': exp * 1.25, '2': exp * 1.5, 'obs': exp * 1.1},
            index=index,
        )

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_single_frame_data_stays_bare(self):
        """Single-frame data registers bare, as '<key>' and
        '<benchmark>.<key>': the simple single-dataset case."""
        plot = UpperLimitBenchmarkPlot(self._frame(['SM1', 'SM2']))
        plot.draw(data_keys=['expected'])
        keys = set(plot.legend_data.domains)
        assert 'expected' in keys                 # default entry, bare
        assert {'SM1.expected', 'SM2.expected'} <= keys
        assert plot.legend_order == ['expected']

    def test_every_mapping_dataset_is_scoped_by_its_key(self):
        """Dict-form data scopes each dataset by its key, so any two can be
        told apart and named."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': self._frame(['SM1', 'SM2']),
             'run2': self._frame(['SM1', 'SM2']) * 1.3})
        plot.draw(data_keys=['expected'], datasets=['nominal', 'run2'])
        keys = set(plot.legend_data.domains)
        assert {'nominal.expected', 'nominal.SM1.expected', 'run2.expected',
                'run2.SM1.expected'} <= keys
        assert plot.legend_order == ['nominal.expected', 'run2.expected']

    def test_legend_order_is_taken_verbatim(self):
        plot = UpperLimitBenchmarkPlot(self._frame(['SM1', 'SM2']))
        order = ['1sigma', 'expected', 'observed']
        plot.draw(legend_order=order)
        assert plot.legend_order == order

    def test_legend_order_selects_specific_benchmark_handles(self):
        """A caller names one benchmark of one dataset each, and the legend shows
        exactly those, in order."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': self._frame(['SM1', 'SM2']),
             'run2': self._frame(['SM1', 'SM2']) * 1.3},
            label_map={'run2.*.1sigma': r'Run 2 $\pm 1\sigma$'})
        ax = plot.draw(
            datasets=['nominal', 'run2'],
            legend_order=['nominal.SM1.expected', 'run2.SM2.1sigma'])
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert labels == ['Expected limit (95% CL)', r'Run 2 $\pm 1\sigma$']

    def test_legend_order_rejects_a_wildcard(self):
        plot = UpperLimitBenchmarkPlot(self._frame(['SM1', 'SM2']))
        with pytest.raises(ValueError, match='not wildcards'):
            plot.draw(legend_order=['nominal.*.expected'])


class TestBenchmarkSelection:
    """Datasets are matched by benchmark NAME, not position: the axis is the
    first-seen union, a dataset may cover any subset, and a name-based
    benchmarks= selects and orders it."""

    @staticmethod
    def _frame(index):
        exp = np.array([10.0 + 5 * i for i in range(len(index))])
        return pd.DataFrame(
            {'0': exp, '-2': exp * 0.5, '-1': exp * 0.75,
             '1': exp * 1.25, '2': exp * 1.5, 'obs': exp * 1.1},
            index=index,
        )

    @staticmethod
    def _points_at(ax, index):
        """The single-point markers drawn in a benchmark's slot (datasets
        of a comparison fan out around the slot center)."""
        from matplotlib.lines import Line2D
        return [line for line in ax.lines if isinstance(line, Line2D)
                and len(line.get_xdata()) == 1
                and abs(float(line.get_xdata()[0]) - index) < 0.5]

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_ragged_datasets_match_by_name(self):
        """Different benchmark sets (and counts) no longer raise: the axis is
        their union and each dataset lands where its names are."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': self._frame(['BM1', 'BM2', 'BM3']),
             'run2': self._frame(['BM2', 'BM3', 'BM4'])})
        ax = plot.draw(data_keys=['expected'], datasets=['nominal', 'run2'])
        assert ax.get_xlim()[1] == pytest.approx(4 - 1 + 0.3 + 0.3)   # union of 4
        # x0 BM1 (nominal only), x1/x2 shared, x3 BM4 (run2 only)
        assert len(self._points_at(ax, 0)) == 1
        assert len(self._points_at(ax, 1)) == 2
        assert len(self._points_at(ax, 2)) == 2
        assert len(self._points_at(ax, 3)) == 1

    def test_a_requested_benchmark_in_no_dataset_raises(self):
        plot = UpperLimitBenchmarkPlot(self._frame(['BM1', 'BM2']))
        with pytest.raises(ValueError, match='unknown benchmark'):
            plot.draw(benchmarks=['BM1', 'ZZ'])

    def test_duplicate_requested_benchmarks_raise(self):
        plot = UpperLimitBenchmarkPlot(self._frame(['BM1', 'BM2']))
        with pytest.raises(ValueError, match='must not contain duplicates'):
            plot.draw(benchmarks=['BM1', 'BM1'])

    def test_a_dataset_covering_none_warns(self, monkeypatch):
        """A dataset with none of the selected benchmarks is warned about, not
        fatal; it simply draws nothing."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': self._frame(['BM1', 'BM2']),
             'run2': self._frame(['BM3', 'BM4'])})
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
            {'nominal': self._frame(['BM1', 'BM2', 'BM3']),
             'run2': self._frame(['BM1', 'BM3'])})
        ax = plot.draw(data_keys=['expected'], datasets=['nominal', 'run2'])
        assert len(self._points_at(ax, 0)) == 2   # BM1: nominal + run2
        assert len(self._points_at(ax, 1)) == 1   # BM2: nominal only
        assert len(self._points_at(ax, 2)) == 2   # BM3: nominal + run2

    def test_benchmarks_selects_and_orders_by_name(self):
        plot = UpperLimitBenchmarkPlot(self._frame(['BM1', 'BM2', 'BM3']))
        ax = plot.draw(benchmarks=['BM3', 'BM1'], data_keys=['expected'])
        assert list(ax.get_xticks()) == [0, 1]
        assert self._points_at(ax, 0)[0].get_ydata()[0] == 20.0   # BM3 at x=0
        assert self._points_at(ax, 1)[0].get_ydata()[0] == 10.0   # BM1 at x=1
        assert self._points_at(ax, 2) == []                       # BM2 not drawn

    def test_an_integer_index_is_selectable_by_int_or_str(self):
        """A benchmark name is the string form of an index value, so a numbered
        index (the common layout) is named as the integer or its string
        alike; the two select the same rows in the same order."""
        plot = UpperLimitBenchmarkPlot(self._frame([1, 2, 3, 4]))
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

    def test_selecting_an_unknown_integer_benchmark_raises(self):
        plot = UpperLimitBenchmarkPlot(self._frame([1, 2, 3]))
        with pytest.raises(ValueError, match='unknown benchmark'):
            plot.draw(benchmarks=[9])

    def test_shaded_benchmarks_shades_by_name(self):
        """Shading names the benchmark, so it follows the row wherever it lands
        on the (possibly reordered) axis."""
        plot = UpperLimitBenchmarkPlot(self._frame(['BM1', 'BM2', 'BM3']))
        # BM3 is reordered to resolved position 0; shading it by name hides it there
        ax = plot.draw(benchmarks=['BM3', 'BM2', 'BM1'], data_keys=['expected'],
                       shaded_benchmarks=['BM3'])
        assert self._points_at(ax, 0) == []                       # BM3 shaded/hidden
        assert len(self._points_at(ax, 1)) == 1                   # BM2
        assert len(self._points_at(ax, 2)) == 1                   # BM1

    def test_shading_an_undrawn_benchmark_raises(self):
        plot = UpperLimitBenchmarkPlot(self._frame(['BM1', 'BM2']))
        with pytest.raises(ValueError, match='unknown benchmark'):
            plot.draw(shaded_benchmarks=['ZZ'])

    def test_theory_points_follow_the_named_axis(self):
        data = self._frame(['BM1', 'BM2', 'BM3']).assign(kl=[1.0, 2.0, 3.0])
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
    def _frame(index):
        exp = np.array([10.0 + 5 * i for i in range(len(index))])
        return pd.DataFrame(
            {'0': exp, '-2': exp * 0.5, '-1': exp * 0.75,
             '1': exp * 1.25, '2': exp * 1.5, 'obs': exp * 1.1},
            index=index,
        )

    @staticmethod
    def _ticks(ax):
        return [t.get_text() for t in ax.get_xticklabels()]

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_default_tick_labels_are_the_benchmark_names(self):
        """The default is the benchmark name, not its position."""
        plot = UpperLimitBenchmarkPlot(self._frame(['SM1', 'SM2', 'SM3']))
        ax = plot.draw(data_keys=['expected'])
        assert self._ticks(ax) == ['SM1', 'SM2', 'SM3']

    def test_an_integer_index_labels_as_its_string(self):
        plot = UpperLimitBenchmarkPlot(self._frame([1, 2, 3]))
        ax = plot.draw(data_keys=['expected'])
        assert self._ticks(ax) == ['1', '2', '3']

    def test_label_map_sets_a_single_benchmark_label(self):
        """A bare '<benchmark>' key labels that row; the rest fall back."""
        plot = UpperLimitBenchmarkPlot(self._frame(['SM1', 'SM2', 'SM3']),
                                       label_map={'SM2': 'Standard Model'})
        ax = plot.draw(data_keys=['expected'])
        assert self._ticks(ax) == ['SM1', 'Standard Model', 'SM3']

    def test_the_labels_follow_a_reordered_axis(self):
        """Resolved by name, so a label tracks its benchmark wherever it lands."""
        plot = UpperLimitBenchmarkPlot(self._frame(['SM1', 'SM2', 'SM3']),
                                       label_map={'SM3': 'third'})
        ax = plot.draw(data_keys=['expected'], benchmarks=['SM3', 'SM1'])
        assert self._ticks(ax) == ['third', 'SM1']

    def test_explicit_xticklabels_override_label_map(self):
        plot = UpperLimitBenchmarkPlot(self._frame(['SM1', 'SM2', 'SM3']),
                                       label_map={'SM2': 'ignored'})
        ax = plot.draw(data_keys=['expected'], xticklabels=['a', 'b', 'c'])
        assert self._ticks(ax) == ['a', 'b', 'c']

    def test_a_wrong_length_xticklabels_raises(self):
        plot = UpperLimitBenchmarkPlot(self._frame(['SM1', 'SM2', 'SM3']))
        with pytest.raises(ValueError, match='number of xtick labels'):
            plot.draw(xticklabels=['only', 'two'])


class TestFrameworkArtists:
    """Reference lines and other extra artists are offloaded to the framework
    registry (AbstractPlot.add_hline / add_<artist>), not a bespoke store; a
    draw renders them via draw_artists and lists them in the legend."""

    @staticmethod
    def _frame(index):
        exp = np.array([10.0 + 5 * i for i in range(len(index))])
        return pd.DataFrame(
            {'0': exp, '-2': exp * 0.5, '-1': exp * 0.75,
             '1': exp * 1.25, '2': exp * 1.5, 'obs': exp * 1.1},
            index=index,
        )

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_add_hline_is_the_framework_method(self):
        """The bespoke override is gone: add_hline resolves to AbstractPlot's."""
        from quickstats.plots.abstract_plot import AbstractPlot
        assert UpperLimitBenchmarkPlot.add_hline is AbstractPlot.add_hline
        assert not hasattr(UpperLimitBenchmarkPlot, 'draw_hlines')
        assert 'hline_data' not in UpperLimitBenchmarkPlot(self._frame(['SM1'])).__dict__

    def test_a_registered_hline_is_drawn_and_legended(self):
        plot = UpperLimitBenchmarkPlot(self._frame(['SM1', 'SM2', 'SM3']))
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
            {'nominal': self._frame(['SM1', 'SM2', 'SM3']),
             'run2': self._frame(['SM1', 'SM2', 'SM3']) * 1.3})
        ax, ax_ratio = plot.draw(
            datasets=['nominal', 'run2'], data_keys=['expected'],
            comparison_options={'components': [{'reference': 'nominal', 'target': 'run2'}]})
        assert ax.get_legend() is not None
        assert ax_ratio.get_legend() is None

    def test_an_hline_targets_the_ratio_panel_by_axis_index(self):
        """A registered artist draws on the axis it names, not only the main
        one: a ratio=1 reference line on the comparison panel is common."""
        plot = UpperLimitBenchmarkPlot(
            {'nominal': self._frame(['SM1', 'SM2', 'SM3']),
             'run2': self._frame(['SM1', 'SM2', 'SM3']) * 1.3})
        plot.add_hline(2.5, name='refline', axis_index=1, color='magenta')
        ax, ax_ratio = plot.draw(
            datasets=['nominal', 'run2'], data_keys=['expected'],
            comparison_options={'components': [{'reference': 'nominal', 'target': 'run2'}]})
        on_ratio = any(len(line.get_ydata()) and np.allclose(line.get_ydata(), 2.5)
                       for line in ax_ratio.lines)
        on_main = any(len(line.get_ydata()) and np.allclose(line.get_ydata(), 2.5)
                      for line in ax.lines)
        assert on_ratio and not on_main            # drawn on the named panel only


class TestDatasetSelection:
    """Dict-form data selects its datasets by name through datasets=; a
    per-dataset option (data_keys, scale_theory) is a plain value for every
    dataset or, for dict-form data, a dict keyed by dataset name."""

    @staticmethod
    def _frame(index, scale=1.0):
        exp = np.array([10.0 + 5 * i for i in range(len(index))]) * scale
        return pd.DataFrame(
            {'0': exp, '-2': exp * 0.5, '-1': exp * 0.75,
             '1': exp * 1.25, '2': exp * 1.5, 'obs': exp * 1.1},
            index=index,
        )

    def _plot(self, **kwargs):
        return UpperLimitBenchmarkPlot(
            {'nominal': self._frame(['BM1', 'BM2']),
             'run2': self._frame(['BM1', 'BM2'], 1.3)}, **kwargs)

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_the_selection_orders_the_draw(self):
        plot = self._plot()
        plot.draw(data_keys=['expected'], datasets=['nominal', 'run2'])
        assert plot.legend_order == ['nominal.expected', 'run2.expected']

    def test_datasets_selects_only_the_named_ones(self):
        """datasets=['run2'] draws only that dataset; nothing is auto-drawn."""
        plot = self._plot()
        plot.draw(data_keys=['expected'], datasets=['run2'])
        assert plot.legend_order == ['run2.expected']

    def test_an_unknown_dataset_name_raises(self):
        plot = self._plot()
        with pytest.raises(ValueError, match='unknown dataset'):
            plot.draw(datasets=['nominal', 'nope'])

    def test_a_uniform_data_keys_applies_to_every_dataset(self):
        plot = self._plot()
        plot.draw(data_keys=['expected'], datasets=['nominal', 'run2'])
        # only 'expected' for both datasets: no sigma bands in the order
        assert plot.legend_order == ['nominal.expected', 'run2.expected']

    def test_a_per_dataset_data_keys_dict_narrows_one_dataset(self):
        """A dict narrows only the named dataset; one it does not name draws all."""
        plot = self._plot()
        plot.draw(datasets=['nominal', 'run2'], data_keys={'run2': ['expected']})
        # nominal (not named) draws every key; run2 draws only expected
        assert plot.legend_order == [
            'nominal.observed', 'nominal.expected', 'nominal.1sigma',
            'nominal.2sigma', 'run2.expected',
        ]

    def test_a_per_dataset_option_naming_an_undrawn_dataset_raises(self):
        plot = self._plot()
        with pytest.raises(ValueError, match='dataset.*not drawn'):
            plot.draw(datasets=['nominal', 'run2'],
                      data_keys={'run9': ['expected']})

    def test_a_per_dataset_dict_is_refused_for_single_frame_data(self):
        """Single-frame data has no dataset name to key on."""
        plot = UpperLimitBenchmarkPlot(self._frame(['BM1', 'BM2']))
        with pytest.raises(ValueError, match='dict-form data only'):
            plot.draw(data_keys={'nominal': ['expected']})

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


class TestConstructorSurface:

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_standard_options_accepted(self):
        plot = UpperLimitBenchmarkPlot(
            _data(), template={'label_map': {'from_template': 'Templated'}},
            figure_index=None, verbosity='WARNING')
        assert plot.label_map['from_template'] == 'Templated'
        ax = plot.draw()
        assert ax.lines


class TestDatasetOffset:
    """The datasets of a comparison fan out horizontally within each
    benchmark slot, in drawing order, so their bands sit beside one
    another instead of painting over each other."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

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
        assert plot._dataset_offsets(1) == [0.0]
        ax = plot.draw(data_keys=['expected'])
        assert self._marker_xs(ax) == [0.0, 1.0, 2.0]

    def test_two_datasets_fan_out_around_the_center(self):
        plot = self._pair()
        step = 1.0 / 3.0
        assert plot._dataset_offsets(2) == pytest.approx([-step / 2, step / 2])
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
        assert plot._dataset_offsets(2) == pytest.approx([-0.25, 0.25])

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
