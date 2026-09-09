"""Every limit plot reads its value columns through the shared column map."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots import (
    UpperLimit1DPlot,
    UpperLimit2DPlot,
    UpperLimit3DPlot,
    UpperLimitBenchmarkPlot,
)
from quickstats.plots.limit_schema import DEFAULT_LIMIT_COLUMN_MAP


N = 30
_KL, _K2V = np.meshgrid(np.linspace(-2, 6, 11), np.linspace(-1, 3, 11))
_KLF, _K2VF = _KL.ravel(), _K2V.ravel()
_XG, _YG = UpperLimit3DPlot.get_grid((_KLF.min(), _KLF.max()),
                                     (_K2VF.min(), _K2VF.max()), N)
# a theory ramp crossing every band edge, so each contour level has a path
THEORY = 0.5 + 5.0 * (_XG - _XG.min()) / (_XG.max() - _XG.min())

#: the factor of the expected value each standard column holds
FACTORS = {'0': 1.0, '-1': 0.75, '1': 1.25, '-2': 0.5, '2': 1.5, 'obs': 1.1}
STANDARD_NAMES = {name: name for name in FACTORS}


def _row_frame(names):
    """A per-row limit table, indexed by benchmark name."""
    expected = np.array([10.0, 20.0, 15.0])
    return pd.DataFrame({names[column]: expected * factor
                         for column, factor in FACTORS.items()},
                        index=['BM1', 'BM2', 'BM3'])


def _scan_frame(names):
    """A limit-vs-scan-parameter table."""
    x = np.linspace(1, 5, 9)
    frame = pd.DataFrame({names[column]: x * factor
                          for column, factor in FACTORS.items()})
    frame['m'] = x
    return frame


def _grid_frame(names):
    """A two-parameter grid table."""
    data = {'klambda': _KLF, 'k2v': _K2VF}
    for column, factor in FACTORS.items():
        data[names[column]] = np.full(_KLF.shape, 2.5 * factor)
    return pd.DataFrame(data)


CASES = [
    pytest.param(UpperLimit1DPlot, _row_frame, {},
                 lambda plot: plot.draw(), id='upper_limit_1d'),
    pytest.param(UpperLimit2DPlot, _scan_frame, {},
                 lambda plot: plot.draw('m', draw_errorband=True),
                 id='upper_limit_2d'),
    pytest.param(UpperLimit3DPlot, _grid_frame, {'num_grid_points': N},
                 lambda plot: plot.draw(x='klambda', y='k2v',
                                        theory_grid=THEORY, draw_observed=True),
                 id='upper_limit_3d'),
    pytest.param(UpperLimitBenchmarkPlot, _row_frame, {},
                 lambda plot: plot.draw(), id='upper_limit_benchmark'),
]


class TestSharedColumnMap:
    """One producer, one schema: every limit plot's columns come from the
    shared declaration unless the caller renames them."""

    @pytest.mark.parametrize('plot_class, frame, options, draw', CASES)
    def test_the_class_declares_the_shared_map(self, plot_class, frame, options, draw):
        assert plot_class.COLUMN_MAP is DEFAULT_LIMIT_COLUMN_MAP

    @pytest.mark.parametrize('plot_class, frame, options, draw', CASES)
    def test_the_instance_map_is_the_shared_declaration(
            self, plot_class, frame, options, draw):
        plot = plot_class(frame(STANDARD_NAMES), **options)
        assert dict(plot.column_map) == dict(DEFAULT_LIMIT_COLUMN_MAP)

    @pytest.mark.parametrize('plot_class, frame, options, draw', CASES)
    def test_a_partial_override_keeps_the_rest(
            self, plot_class, frame, options, draw):
        """An override names the entries it changes; the rest stay the
        shared ones, and the renamed frame still renders."""
        renamed = dict(STANDARD_NAMES, obs='data')
        plot = plot_class(frame(renamed), column_map={'observed': 'data'},
                          **options)
        assert plot.column_map['observed'] == 'data'
        assert plot.column_map['expected'] == '0'
        assert plot.column_map['1sigma'] == ('-1', '1')
        assert plot.column_map['2sigma'] == ('-2', '2')
        draw(plot)

    @pytest.mark.parametrize('plot_class, frame, options, draw', CASES)
    def test_the_shared_declaration_is_not_mutated(
            self, plot_class, frame, options, draw):
        """Neither an override, a draw nor an instance edit reaches it."""
        before = dict(DEFAULT_LIMIT_COLUMN_MAP)
        renamed = dict(STANDARD_NAMES, obs='data')
        plot = plot_class(frame(renamed), column_map={'observed': 'data'},
                          **options)
        draw(plot)
        plot.column_map['expected'] = 'mutated'
        assert dict(DEFAULT_LIMIT_COLUMN_MAP) == before
