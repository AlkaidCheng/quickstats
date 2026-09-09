"""Constructor-surface tests: the standard AbstractPlot options are accepted
and forwarded by every plot class, and rejected where nothing reads them."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.concepts import Histogram1D, HypoTestData, HypoTestPValues
from quickstats.plots import (
    BumpHunt1DPlot,
    CorrelationPlot,
    DataModelingPlot,
    ForestPlot,
    General1DPlot,
    General2DPlot,
    HistogramPlot,
    HypoTestInverterPlot,
    Likelihood1DPlot,
    Likelihood2DPlot,
    MultiPanel1DPlot,
    PdfDistributionPlot,
    ScoreDistributionPlot,
    StackedBarChart,
    TomographyPlot,
    TwoAxis1DPlot,
    TwoPanel1DPlot,
    UpperLimit1DPlot,
    UpperLimit2DPlot,
    UpperLimit3DPlot,
    UpperLimitBenchmarkPlot,
    VariableDistributionPlot,
)
# aliased so pytest does not try to collect the plot class itself
from quickstats.plots import TestStatisticDistributionPlot as TSDistributionPlot
from quickstats.plots.np_ranking_plot import NPRankingPlot


def _hypotest_record():
    ones = np.ones(4)
    pvalues = {'CLsplusb': 0.05, 'CLsplusbError': 0.01, 'CLb': 0.5,
               'CLbError': 0.01, 'CLs': 0.1, 'CLsError': 0.02}
    return HypoTestData(
        null_teststats=ones, null_weights=ones,
        alt_teststats=ones, alt_weights=ones,
        observed_teststat=1.0, observed_pvalues=HypoTestPValues(**pvalues),
        expected_teststats={0: 1.0}, expected_pvalues=HypoTestPValues(**pvalues))


def _frame():
    x = np.linspace(-2, 2, 11)
    return pd.DataFrame({'x': x, 'y': x ** 2, 'qmu': x ** 2})


def _band_frame():
    return pd.DataFrame({'x': [1.0, 2.0], 'y': [1.0, 4.0],
                         'up': [1.0, 4.0], 'dn': [0.5, 2.0]})


def _grid_frame():
    xg, yg = np.meshgrid(np.linspace(0.0, 4.0, 9), np.linspace(0.0, 4.0, 9))
    return pd.DataFrame({'x': xg.ravel(), 'y': yg.ravel(),
                         'z': 1.0 + xg.ravel() + 0.5 * yg.ravel()})


def _nll_frame():
    grid = np.linspace(-2, 2, 15)
    x, y = np.meshgrid(grid, grid)
    return pd.DataFrame({'mu': x.ravel(), 'k': y.ravel(),
                         'qmu': (x ** 2 + y ** 2).ravel()})


def _hist():
    return Histogram1D(np.array([1.0, 2.0]), np.array([0.0, 0.5, 1.0]))


def _limit_frame():
    exp = np.array([10.0, 20.0, 15.0])
    return pd.DataFrame(
        {'0': exp, '-2': exp * 0.5, '-1': exp * 0.75,
         '1': exp * 1.25, '2': exp * 1.5, 'obs': exp * 1.1},
        index=['BM1', 'BM2', 'BM3'])


def _numeric_limit_frame():
    return _limit_frame().set_index(pd.Index([1.0, 2.0, 3.0]))


def _score_data():
    rng = np.random.default_rng(0)
    return {
        'sig': pd.DataFrame({'score': rng.beta(2, 5, 50),
                             'weight': np.ones(50)}),
        'bkg': pd.DataFrame({'score': rng.beta(5, 2, 50),
                             'weight': np.ones(50)}),
    }


def _pdf_data():
    x = np.linspace(0, 10, 40)
    y = np.exp(-(x - 5) ** 2 / 2) + 0.5
    return {'A': {'x': x, 'y': y, 'yerr': 0.1 * y}}


def _pull_frame():
    return pd.DataFrame({
        'nuis_label': ['alpha_A', 'alpha_B'],
        'nuis_val': [0.10, -0.30],
        'nuis_up': [0.90, 0.80],
        'nuis_down': [0.95, 0.85],
        'nuis_prefit': [1.0, 1.0],
        'impact_postfit_up': [0.20, -0.15],
        'impact_postfit_down': [-0.18, 0.12],
        'impact_prefit_up': [0.25, -0.20],
        'impact_prefit_down': [-0.22, 0.16],
    })


TEMPLATE = {'label_map': {'from_template': 'Templated'}}


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


# (builder taking the standard options, colored target or None, config
# entry to check or None)
_STANDARD_OPTIONS_ROWS = [
    pytest.param(
        lambda **std: General1DPlot(
            {'A': _frame()}, color_map={'A': 'red'},
            color_cycle_map={'A': 'viridis'}, **std),
        'A', None, id='general_1d'),
    pytest.param(
        # the class draws columns of one frame, so its input is a single
        # dataset
        lambda **std: TwoAxis1DPlot(_frame(), **std),
        None, None, id='two_axis_1d'),
    pytest.param(
        lambda **std: MultiPanel1DPlot(
            {'A': _frame(), 'B': _frame()}, color_map={'A': 'red'}, **std),
        'A', None, id='multi_panel_1d'),
    pytest.param(
        lambda **std: Likelihood1DPlot(
            {'A': _frame()}, color_map={'A': 'red'},
            color_cycle_map={'A': 'viridis'}, config_map={'A': {}}, **std),
        'A', None, id='likelihood_1d'),
    pytest.param(
        lambda **std: CorrelationPlot(
            pd.DataFrame(np.eye(3), columns=list('abc'), index=list('abc')),
            **std),
        None, None, id='correlation'),
    pytest.param(
        lambda **std: HypoTestInverterPlot(
            None, config={'polygon_legend_border': False}, styles_map={},
            **std),
        None, ('polygon_legend_border', False), id='hypotest_inverter'),
    pytest.param(
        lambda **std: TSDistributionPlot(
            _hypotest_record(), config={}, styles_map={}, **std),
        None, None, id='teststat_distribution'),
    pytest.param(
        lambda **std: UpperLimit1DPlot(_limit_frame(), **std),
        None, None, id='upper_limit_1d'),
    pytest.param(
        lambda **std: UpperLimit2DPlot(_numeric_limit_frame(), **std),
        None, None, id='upper_limit_2d'),
    pytest.param(
        lambda **std: HistogramPlot({'a': _hist()}, **std),
        None, None, id='histogram'),
    pytest.param(
        lambda **std: VariableDistributionPlot({'a': _band_frame()}, **std),
        None, None, id='variable_distribution'),
    pytest.param(
        lambda **std: DataModelingPlot({'a': _hist(), 'b': _hist()}, **std),
        None, None, id='data_modeling'),
    pytest.param(
        lambda **std: ForestPlot(
            pd.DataFrame({'mu': [1.0], 'err': [0.1]}, index=['r']), **std),
        None, None, id='forest'),
    pytest.param(
        lambda **std: TwoPanel1DPlot(_band_frame(), **std),
        None, None, id='two_panel_1d'),
    pytest.param(
        lambda **std: BumpHunt1DPlot(_hist(), _hist(), **std),
        None, None, id='bump_hunt_1d'),
    pytest.param(
        lambda **std: TomographyPlot(
            pd.DataFrame({'a': [1.0], 'b': [2.0]}), **std),
        None, None, id='tomography'),
    pytest.param(
        lambda **std: StackedBarChart({'a': {'x': [1], 'y': [1]}}, **std),
        None, None, id='stacked_bar'),
    pytest.param(
        lambda **std: ScoreDistributionPlot(
            _score_data(),
            {'Signal': {'samples': ['sig']}, 'Background': {'samples': ['bkg']}},
            color_map={'Signal': 'red'}, label_map={'Background': 'Bkg'},
            styles_map={'Signal': {}}, **std),
        'Signal', None, id='score_distribution'),
    pytest.param(
        lambda **std: UpperLimit3DPlot(_numeric_limit_frame(), **std),
        None, None, id='upper_limit_3d'),
    pytest.param(
        lambda **std: General2DPlot(
            {'A': _grid_frame()}, color_map={'A': 'red'}, label_map={'A': 'A'},
            color_cycle_map={}, **std),
        'A', None, id='general_2d'),
    pytest.param(
        lambda **std: Likelihood2DPlot(
            {'ds': _nll_frame()}, color_cycle_map={}, **std),
        None, None, id='likelihood_2d'),
    pytest.param(
        lambda **std: PdfDistributionPlot(
            _pdf_data(), color_map={'A': 'red'}, styles_map={'A': {}}, **std),
        'A', None, id='pdf_distribution'),
    pytest.param(
        lambda **std: UpperLimitBenchmarkPlot(_limit_frame(), **std),
        None, None, id='upper_limit_benchmark'),
    pytest.param(
        # config_map is absent: the constructor refuses it outright
        lambda **std: NPRankingPlot(
            _pull_frame(), color_map={'pull': 'red'},
            config={'sigma_lines': False}, **std),
        'pull', ('sigma_lines', False), id='np_ranking'),
]


class TestConstructorSurface:
    """Every class accepts the standard options it consumes, and rejects the
    ones nothing in it reads."""

    @staticmethod
    def _matrix():
        return pd.DataFrame(np.eye(3), columns=list('abc'), index=list('abc'))

    @pytest.mark.parametrize('build, colored, config', _STANDARD_OPTIONS_ROWS)
    def test_standard_options_accepted(self, build, colored, config):
        plot = build(template=TEMPLATE, figure_index=None, verbosity='WARNING')
        assert plot.label_map['from_template'] == 'Templated'
        if colored is not None:
            assert plot.get_target_color(colored) == 'red'
        if config is not None:
            key, value = config
            assert plot.config[key] is value

    def test_default_render_still_draws(self):
        ax = CorrelationPlot(self._matrix()).draw()
        assert ax.images or ax.texts

    def test_correlation_maps_reach_registered_artists(self):
        plot = CorrelationPlot(
            pd.DataFrame(np.eye(2), columns=list('ab'), index=list('ab')),
            color_map={'ref': 'red'},
            styles_map={'ref': {'hline': {'linestyle': ':'}}})
        plot.add_hline(0.5, name='ref')
        ax = plot.draw()
        line = ax.lines[-1]
        assert line.get_color() == 'red'
        assert line.get_linestyle() == ':'

    # 'score' is absent: ScoreDistributionPlot draws through the variable
    # distribution family, whose per-target configuration it inherits
    @pytest.mark.parametrize('case', [
        'ul3d', 'bumphunt', 'tomography', 'stacked',
        'bidirectional', 'hypotest', 'teststat', 'ul2d', 'correlation', 'l2d',
        'g2d',
    ])
    def test_config_map_is_rejected_where_nothing_reads_it(self, case):
        from quickstats.plots import (
            UpperLimit3DPlot,
            BumpHunt1DPlot, TomographyPlot, StackedBarChart,
            BidirectionalBarChart, UpperLimit2DPlot, Likelihood2DPlot,
            General2DPlot)
        frame = pd.DataFrame({'x': [1.0], 'y': [1.0]})
        builders = {
            'ul3d': lambda: UpperLimit3DPlot(
                _limit_frame().set_index(pd.Index([1.0, 2.0, 3.0])), config_map={}),
            'bumphunt': lambda: BumpHunt1DPlot(frame, config_map={}),
            'tomography': lambda: TomographyPlot(pd.DataFrame({'a': [1.0], 'b': [2.0]}), config_map={}),
            'stacked': lambda: StackedBarChart({'a': {'x': [1], 'y': [1]}}, config_map={}),
            'bidirectional': lambda: BidirectionalBarChart(frame, frame, config_map={}),
            'hypotest': lambda: HypoTestInverterPlot(None, config_map={}),
            'teststat': lambda: TSDistributionPlot(
                _hypotest_record(),
                config_map={}),
            'ul2d': lambda: UpperLimit2DPlot(_limit_frame(), config_map={}),
            'correlation': lambda: CorrelationPlot(pd.DataFrame(np.eye(2)), config_map={}),
            'l2d': lambda: Likelihood2DPlot(frame.assign(z=[1.0]), config_map={}),
            'g2d': lambda: General2DPlot(frame.assign(z=[1.0]), config_map={}),
        }
        with pytest.raises(TypeError, match='config_map'):
            builders[case]()
