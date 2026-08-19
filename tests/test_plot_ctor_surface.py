"""Constructor-surface tests: the standard AbstractPlot options are accepted
and forwarded by classes that previously rejected them with TypeError."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots import (
    CorrelationPlot,
    General1DPlot,
    HypoTestInverterPlot,
    Likelihood1DPlot,
    MultiPanel1DPlot,
    TwoAxis1DPlot,
)
# aliased so pytest does not try to collect the plot class itself
from quickstats.concepts import HypoTestData, HypoTestPValues
from quickstats.plots import TestStatisticDistributionPlot as TSDistributionPlot


def _hypotest_record():
    ones = np.ones(4)
    pvalues = {'CLsplusb': 0.05, 'CLsplusbError': 0.01, 'CLb': 0.5,
               'CLbError': 0.01, 'CLs': 0.1, 'CLsError': 0.02}
    return HypoTestData(
        null_teststats=ones, null_weights=ones,
        alt_teststats=ones, alt_weights=ones,
        observed_teststat=1.0, observed_pvalues=HypoTestPValues(**pvalues),
        expected_teststats={0: 1.0}, expected_pvalues=HypoTestPValues(**pvalues))

TEMPLATE = {'label_map': {'from_template': 'Templated'}}


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


@pytest.fixture
def frame():
    x = np.linspace(-2, 2, 11)
    return pd.DataFrame({'x': x, 'y': x ** 2, 'qmu': x ** 2})


class TestGeneral1DPlot:
    """color_map, color_cycle_map and template are explicit parameters."""

    def test_standard_options_accepted(self, frame):
        plot = General1DPlot(
            {'A': frame}, color_map={'A': 'red'},
            color_cycle_map={'A': 'viridis'}, template=TEMPLATE)
        assert plot.get_target_color('A') == 'red'
        assert plot.label_map['from_template'] == 'Templated'


class TestTwoAxis1DPlot:
    """template flows through the MultiDataPlot chain."""

    def test_template_option_accepted(self, frame):
        plot = TwoAxis1DPlot({'A': frame, 'B': frame}, template=TEMPLATE)
        assert plot.label_map['from_template'] == 'Templated'


class TestMultiPanel1DPlot:

    def test_standard_options_accepted(self, frame):
        plot = MultiPanel1DPlot(
            {'A': frame, 'B': frame}, color_map={'A': 'red'},
            template=TEMPLATE, figure_index=None, verbosity='WARNING')
        assert plot.get_target_color('A') == 'red'
        assert plot.label_map['from_template'] == 'Templated'


class TestLikelihood1DPlot:

    def test_standard_options_accepted(self, frame):
        plot = Likelihood1DPlot(
            {'A': frame}, color_map={'A': 'red'},
            color_cycle_map={'A': 'viridis'}, config_map={'A': {}},
            template=TEMPLATE, figure_index=None, verbosity='WARNING')
        assert plot.get_target_color('A') == 'red'
        assert plot.label_map['from_template'] == 'Templated'


class TestCorrelationPlot:

    @staticmethod
    def _matrix():
        return pd.DataFrame(np.eye(3), columns=list('abc'), index=list('abc'))

    def test_standard_options_accepted(self):
        plot = CorrelationPlot(
            self._matrix(), template=TEMPLATE, figure_index=None,
            verbosity='WARNING')
        assert plot.label_map['from_template'] == 'Templated'

    def test_default_render_still_draws(self):
        ax = CorrelationPlot(self._matrix()).draw()
        assert ax.images or ax.texts


class TestHypoTestInverterPlot:

    def test_standard_options_accepted(self):
        plot = HypoTestInverterPlot(
            None, config={'polygon_legend_border': False},
            styles_map={}, template=TEMPLATE)
        assert plot.config['polygon_legend_border'] is False
        assert plot.label_map['from_template'] == 'Templated'


class TestTestStatisticDistributionPlot:

    def test_standard_options_accepted(self):
        plot = TSDistributionPlot(
            _hypotest_record(),
            config={}, styles_map={}, template=TEMPLATE)
        assert plot.label_map['from_template'] == 'Templated'


def _limit_frame():
    exp = np.array([10.0, 20.0, 15.0])
    return pd.DataFrame(
        {'0': exp, '-2': exp * 0.5, '-1': exp * 0.75,
         '1': exp * 1.25, '2': exp * 1.5, 'obs': exp * 1.1},
        index=['BM1', 'BM2', 'BM3'])


class TestModuleWideSurface:
    """Every class accepts the standard options it consumes, and rejects the
    ones nothing in it reads."""

    def test_upper_limit_1D_gains_the_framework_options(self):
        from quickstats.plots import UpperLimit1DPlot
        plot = UpperLimit1DPlot(_limit_frame(), template=TEMPLATE,
                                figure_index=None, verbosity='WARNING')
        assert plot.label_map['from_template'] == 'Templated'

    def test_hypotest_and_teststat_gain_figure_index_and_verbosity(self):
        HypoTestInverterPlot(None, figure_index=None, verbosity='WARNING')
        TSDistributionPlot(_hypotest_record(),
                           figure_index=None, verbosity='WARNING')

    def test_upper_limit_2D_gains_figure_index_and_verbosity(self):
        from quickstats.plots import UpperLimit2DPlot
        UpperLimit2DPlot(_limit_frame().set_index(pd.Index([1.0, 2.0, 3.0])),
                         figure_index=None, verbosity='WARNING')

    def test_template_reaches_the_new_adopters(self):
        from quickstats.concepts import Histogram1D
        from quickstats.plots import (DataModelingPlot, HistogramPlot,
                                      VariableDistributionPlot, ForestPlot,
                                      TwoPanel1DPlot)
        frame = pd.DataFrame({'x': [1.0, 2.0], 'y': [1.0, 4.0],
                              'up': [1.0, 4.0], 'dn': [0.5, 2.0]})
        hist = Histogram1D(np.array([1.0, 2.0]), np.array([0.0, 0.5, 1.0]))
        for plot in (
            HistogramPlot({'a': hist}, template=TEMPLATE),
            VariableDistributionPlot({'a': frame}, template=TEMPLATE),
            DataModelingPlot({'a': hist, 'b': hist}, template=TEMPLATE),
            ForestPlot(pd.DataFrame({'mu': [1.0], 'err': [0.1]}, index=['r']),
                       template=TEMPLATE, figure_index=None),
            TwoPanel1DPlot(frame, template=TEMPLATE, figure_index=None),
        ):
            assert plot.label_map['from_template'] == 'Templated'

    def test_figure_index_reaches_the_new_adopters(self):
        from quickstats.concepts import Histogram1D
        from quickstats.plots import (BumpHunt1DPlot, TomographyPlot,
                                      StackedBarChart, ScoreDistributionPlot,
                                      UpperLimit3DPlot)
        frame = pd.DataFrame({'score': [0.2, 0.8], 'weight': [1.0, 1.0]})
        hist = Histogram1D(np.array([1.0, 2.0]), np.array([0.0, 0.5, 1.0]))
        BumpHunt1DPlot(hist, hist, figure_index=None)
        TomographyPlot(pd.DataFrame({'a': [1.0], 'b': [2.0]}), figure_index=None)
        StackedBarChart({'a': {'x': [1], 'y': [1]}}, figure_index=None)
        ScoreDistributionPlot({'a': frame}, figure_index=None)
        UpperLimit3DPlot(_limit_frame().set_index(pd.Index([1.0, 2.0, 3.0])),
                         figure_index=None)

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

    @pytest.mark.parametrize('case', [
        'pdf', 'score', 'ul3d', 'bumphunt', 'tomography', 'stacked',
        'bidirectional', 'hypotest', 'teststat', 'ul2d', 'correlation', 'l2d',
        'g2d',
    ])
    def test_config_map_is_rejected_where_nothing_reads_it(self, case):
        from quickstats.plots import (
            PdfDistributionPlot, ScoreDistributionPlot, UpperLimit3DPlot,
            BumpHunt1DPlot, TomographyPlot, StackedBarChart,
            BidirectionalBarChart, UpperLimit2DPlot, Likelihood2DPlot,
            General2DPlot)
        frame = pd.DataFrame({'x': [1.0], 'y': [1.0]})
        score = pd.DataFrame({'score': [0.5], 'weight': [1.0]})
        builders = {
            'pdf': lambda: PdfDistributionPlot({'a': {'x': [1.0], 'y': [1.0]}}, config_map={}),
            'score': lambda: ScoreDistributionPlot({'a': score}, config_map={}),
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
