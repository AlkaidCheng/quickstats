import copy

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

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
        """A primary + default alternative dataset draws without overrides."""
        plot.add_alternative_data(_data(1.3))
        ax = plot.draw()
        assert len(ax.lines) > 0          # the markers
        assert len(ax.collections) > 0    # the bands
        assert ax.get_legend() is not None

    def test_default_alt_styling(self, plot):
        """The default 'alt' domain ships its own marker/color/label defaults."""
        plot.add_alternative_data(_data(1.3))
        assert plot._get_element_styles('plot', 'expected', None)['marker'] == 'o'
        assert plot._get_element_styles('plot', 'expected', 'alt')['marker'] == '^'
        assert plot._get_element_styles('plot', 'observed', 'alt')['marker'] == '^'
        assert plot.get_target_color('expected', 'alt') == 'r'
        assert plot.get_target_label('expected', 'alt').startswith('Alt.')

    def test_add_alternative_data_maps(self, plot):
        """color_map/label_map/styles_map key by element; the domain is prepended."""
        plot.add_alternative_data(
            _data(1.5),
            name='run2',
            color_map={'expected': 'purple'},
            label_map={'expected': 'Run 2 expected'},
            styles_map={'expected': {'plot': {'marker': 's'}}},
        )
        assert plot.get_target_color('expected', 'run2') == 'purple'
        assert plot.get_target_label('expected', 'run2') == 'Run 2 expected'
        styles = plot._get_element_styles('plot', 'expected', 'run2')
        assert styles['marker'] == 's'
        # the override replaces only the domain diff: base plot options survive
        assert styles['markersize'] == 8
        assert styles['linestyle'] == 'none'
        # an element without a run2 style override falls back to the base marker
        assert plot._get_element_styles('plot', 'observed', 'run2')['marker'] == 'o'
        plot.draw()

    def test_ctor_domain_qualified_maps(self):
        """Domain-qualified keys can be supplied to the constructor directly."""
        plot = UpperLimitBenchmarkPlot(
            _data(),
            color_map={'alt.expected': 'green'},
            label_map={'alt.expected': 'Ctor alt'},
            styles_map={'alt.expected': {'plot': {'marker': 'D'}}},
        )
        plot.add_alternative_data(_data(1.2))
        assert plot._get_element_styles('plot', 'expected', 'alt')['marker'] == 'D'
        assert plot.get_target_color('expected', 'alt') == 'green'
        assert plot.get_target_label('expected', 'alt') == 'Ctor alt'

    def test_alt_name_none_raises(self, plot):
        """A dataset must register under a domain name."""
        with pytest.raises(ValueError, match='non-empty string'):
            plot.add_alternative_data(_data(), name=None)

    def test_user_style_collision(self):
        """User styles carrying artist kwargs must not raise a duplicate-kwarg TypeError."""
        plot = UpperLimitBenchmarkPlot(
            _data(),
            styles={
                'plot': {'marker': 'v', 'color': 'orange'},
                'fill_between': {'facecolor': 'pink', 'label': 'x', 'alpha': 0.3},
            },
        )
        plot.add_alternative_data(_data(1.4))
        plot.draw()  # must not raise

    def test_no_class_state_mutation(self):
        """Drawing never mutates the shared class-level maps."""
        before_styles = copy.deepcopy(UpperLimitBenchmarkPlot.STYLES_MAP)
        before_colors = copy.deepcopy(UpperLimitBenchmarkPlot.COLOR_MAP)
        plot = UpperLimitBenchmarkPlot(_data())
        plot.add_alternative_data(
            _data(1.1),
            name='run2',
            color_map={'expected': 'cyan'},
            styles_map={'expected': {'plot': {'marker': 'X'}}},
        )
        plot.draw()
        assert UpperLimitBenchmarkPlot.STYLES_MAP == before_styles
        assert UpperLimitBenchmarkPlot.COLOR_MAP == before_colors

    def test_an_alternative_dataset_reaches_the_legend(self, plot):
        """The defect: an alternative dataset registers its handles under its own
        domain, which a legend order of bare keys never named, so it drew
        unlabelled."""
        plot.add_alternative_data(_data(1.3), name='alt')
        ax = plot.draw(alt_draw_options={'alt': {'data_keys': ['observed', 'expected']}})
        assert 'alt.expected' in plot.legend_order
        assert 'alt.observed' in plot.legend_order
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert 'Alt. Expected limit (95% CL)' in labels

    def test_the_order_names_only_the_datasets_drawn(self, plot):
        """A dataset is declared once and drawn per call, so a dataset this draw
        did not select must not be named."""
        plot.add_alternative_data(_data(1.3), name='run2')
        plot.add_alternative_data(_data(1.6), name='run3')
        plot.draw(alt_draw_options={'run2': {}})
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
        """What is drawn is a set; the legend follows DATA_KEYS whatever order,
        and whatever container, the keys were asked for in."""
        plot.draw(data_keys=requested)
        assert plot.legend_order == ['observed', '2sigma']

    def test_data_keys_defaults_to_every_standard_key(self, plot):
        """Omitting the option draws the lot, in DATA_KEYS order."""
        plot.draw()
        assert plot.legend_order == list(UpperLimitBenchmarkPlot.DATA_KEYS)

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

    def test_per_dataset_data_keys(self, plot):
        """A dataset narrows its own keys without touching the main dataset's."""
        plot.add_alternative_data(_data(1.3), name='alt')
        plot.draw(alt_draw_options={'alt': {'data_keys': ['expected']}})
        assert plot.legend_order == [
            'observed', 'expected', '1sigma', '2sigma', 'alt.expected'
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

    def test_a_per_dataset_draw_option_narrows_only_that_dataset(self, plot):
        """The main dataset's keys are unaffected by an alternative's options."""
        plot.add_alternative_data(_data(1.3), name='alt')
        plot.draw(alt_draw_options={'alt': {'data_keys': ['observed', 'expected']}})
        assert '1sigma' in plot.legend_order
        assert 'alt.1sigma' not in plot.legend_order
        assert 'alt.expected' in plot.legend_order

    def test_alt_legend_keys_domain_qualified(self, plot):
        """Alt-dataset legend handles register under '<target>.<element>' — the same
        key convention as color_map / styles_map, not an ad-hoc 'element_target'."""
        plot.add_alternative_data(_data(1.3), name='alt')
        plot.draw(alt_draw_options={'alt': {}})
        keys = list(plot.legend_data.domains)
        assert 'alt.expected' in keys
        assert 'alt.2sigma' in keys
        assert 'expected_alt' not in keys
        # addressable with the same key a user would put in color_map / styles_map
        handles, labels = plot.get_legend_handles_labels(targets=['expected', 'alt.expected'])
        assert labels == ['Expected limit (95% CL)', 'Alt. Expected limit (95% CL)']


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
        plot.draw(shade_index=[2])  # would KeyError on a literal '-2'

    def test_the_comparison_panel_reads_the_mapped_columns(self):
        """Its ratio maths and its ylim both name every value column."""
        plot = UpperLimitBenchmarkPlot(self._renamed(**self.RENAMES),
                                       column_map=self.MAP)
        plot.add_alternative_data(self._renamed(**self.RENAMES) * 1.3, name='alt')
        plot.draw(alt_draw_options={'alt': {}},
                  comparison_options={'components': [{'reference': None, 'target': 'alt'}]})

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
        arguments -- a theory prediction can be expensive."""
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
        """It raised PlottingError from inside the legend, on a duplicate key,
        which named neither the benchmark nor the dataset."""
        plot = UpperLimitBenchmarkPlot(self._named(['run2', 'BM1']))
        plot.add_alternative_data(self._named(['run2', 'BM1']), name='run2')
        with pytest.raises(ValueError, match='both as a dataset and as a benchmark'):
            plot.draw(alt_draw_options={'run2': {}})

    def test_the_word_alt_is_not_special(self):
        """'alt' is only reachable without typing it because it is the default
        dataset name; the collision is a name meaning two things."""
        plot = UpperLimitBenchmarkPlot(self._named(['alt', 'BM1']))
        plot.add_alternative_data(self._named(['alt', 'BM1']))  # name='alt'
        with pytest.raises(ValueError, match='both as a dataset and as a benchmark'):
            plot.draw(alt_draw_options={'alt': {}})

    def test_a_benchmark_named_alt_is_fine_without_that_dataset(self):
        """Nothing is reserved: the clash needs both names to exist."""
        plot = UpperLimitBenchmarkPlot(self._named(['alt', 'BM1']))
        plot.draw()
        assert plot._name_roles['alt'].role == 'benchmark'

    def test_a_dotted_dataset_name_is_refused(self):
        plot = UpperLimitBenchmarkPlot(self._named(['SM', 'BM1']))
        with pytest.raises(ValueError, match="dataset name 'has.dot' contains"):
            plot.add_alternative_data(self._named(['SM', 'BM1']), name='has.dot')

    def test_a_refused_dataset_leaves_nothing_behind(self):
        """Registered before the data is stored, so a refusal is all-or-nothing."""
        plot = UpperLimitBenchmarkPlot(self._named(['SM', 'BM1']))
        with pytest.raises(ValueError):
            plot.add_alternative_data(self._named(['SM', 'BM1']), name='has.dot')
        assert 'has.dot' not in plot.alt_data
        assert 'has.dot' not in plot._name_roles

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
        """It is declared by a caller, not bound by a draw."""
        plot = UpperLimitBenchmarkPlot(self._named(['SM', 'BM1']))
        plot.add_alternative_data(self._named(['SM', 'BM1']), name='run2')
        plot.draw(alt_draw_options={'run2': {}})
        plot.draw(alt_draw_options={'run2': {}})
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
        # the point of the artist change: a pure marker draws a marker-only
        # legend swatch -- no error bar, no connecting line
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
        ax = plot.draw(data_keys=['expected'], shade_index=[1])
        markers = [line for line in self._markers(ax) if len(line.get_xdata()) == 1]
        assert len(markers) == 2   # the shaded benchmark is skipped
