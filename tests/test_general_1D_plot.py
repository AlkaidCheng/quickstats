import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt

from quickstats.plots import General1DPlot
from quickstats.plots.stat_plot_config import AverageLineH


def _data(scale=1.0):
    x = np.linspace(0.0, 1.0, 20)
    return pd.DataFrame({'x': x, 'y': (1.0 + 0.1 * np.sin(8 * x)) * scale})


def _mean_line():
    return AverageLineH(linestyle='--')


class TestConfigureStats:
    """Statistical annotations are configured per target."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_each_target_holds_an_independent_copy(self):
        """One configure_stats call over several targets stores an
        independent list per target, not the caller's list shared by
        reference."""
        plot = General1DPlot({'a': _data(), 'b': _data(1.2)})
        configs = [_mean_line()]
        plot.configure_stats(configs, targets=['a', 'b'], extend=False)
        assert plot.stat_configs['a'] is not plot.stat_configs['b']
        assert plot.stat_configs['a'] is not configs

    def test_extending_one_target_leaves_siblings_and_caller_unchanged(self):
        plot = General1DPlot({'a': _data(), 'b': _data(1.2)})
        configs = [_mean_line()]
        plot.configure_stats(configs, targets=['a', 'b'], extend=False)
        plot.configure_stats([_mean_line()], targets=['a'], extend=True)
        assert len(plot.stat_configs['a']) == 2
        assert len(plot.stat_configs['b']) == 1
        assert len(configs) == 1

    def test_configured_stats_draw(self):
        plot = General1DPlot({'a': _data(), 'b': _data(1.2)})
        plot.configure_stats([_mean_line()], targets=['a', 'b'])
        ax = plot.draw('x', 'y')
        mean_lines = [line for line in ax.lines
                      if len(line.get_ydata()) == 2
                      and line.get_ydata()[0] == line.get_ydata()[1]]
        assert len(mean_lines) == 2
