"""Tests for ScoreDistributionPlot as the score specialization of
VariableDistributionPlot."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.ticker import AutoLocator, MaxNLocator

from quickstats.plots import ScoreDistributionPlot, VariableDistributionPlot
from tests.helpers import legend_texts


def _data(seed=0):
    rng = np.random.default_rng(seed)
    return {
        'sig': pd.DataFrame({'score': rng.beta(2, 5, 500),
                             'weight': rng.uniform(0.5, 1.5, 500)}),
        'bkg': pd.DataFrame({'score': rng.beta(5, 2, 500),
                             'weight': rng.uniform(0.5, 1.5, 500)}),
    }


@pytest.fixture
def data():
    return _data()


def _opts():
    return {
        'Signal': {'samples': ['sig']},
        'Background': {'samples': ['bkg']},
    }


def _errorbar_y(ax):
    if ax.containers:
        return np.asarray(ax.containers[0].lines[0].get_ydata())
    line = max(ax.lines, key=lambda ln: len(ln.get_ydata()))
    return np.asarray(line.get_ydata())


class TestConstructorSurface:

    def test_the_score_column_is_required(self, data):
        with pytest.raises(TypeError):
            ScoreDistributionPlot(data).draw()


class TestResolution:

    def test_color_map_colors_the_histogram(self, data):
        plot = ScoreDistributionPlot(data, _opts(),
                                     color_map={'Signal': 'green'})
        ax = plot.draw('score')
        edgecolors = {to_hex(p.get_edgecolor()) for p in ax.patches}
        assert to_hex('green') in edgecolors

    def test_label_map_labels_the_legend(self, data):
        plot = ScoreDistributionPlot(data, _opts(),
                                     label_map={'Background': 'Bkg'})
        ax = plot.draw('score')
        assert 'Bkg' in [t.get_text() for t in ax.get_legend().get_texts()]

    def test_the_score_axis_spans_the_unit_interval(self, data):
        ax = ScoreDistributionPlot(data).draw('score')
        assert ax.get_xlim() == (0.0, 1.0)

    def test_the_score_ticks_follow_the_class_tick_styles(self, data):
        """The class tick styles put both axes on a MaxNLocator, the score axis
        on a decimal grid, and prune the lowest y tick."""
        ax = ScoreDistributionPlot(data).draw('score')
        assert isinstance(ax.xaxis.get_major_locator(), MaxNLocator)
        assert isinstance(ax.yaxis.get_major_locator(), MaxNLocator)
        assert np.allclose(ax.get_xticks(), np.arange(0.0, 1.01, 0.1))
        unpruned = MaxNLocator(
            steps=ScoreDistributionPlot.STYLES['ytick']['steps'])
        bottom = ax.get_ylim()[0]
        assert bottom in unpruned.tick_values(*ax.get_ylim())
        assert bottom not in ax.get_yticks()

        import matplotlib.pyplot as plt
        plt.close('all')
        rng = np.random.default_rng(0)
        parent_ax = VariableDistributionPlot(
            {'A': pd.DataFrame({'x': rng.normal(0, 1, 200)})}).draw('x')
        assert isinstance(parent_ax.xaxis.get_major_locator(), AutoLocator)
        assert isinstance(parent_ax.yaxis.get_major_locator(), AutoLocator)

    def test_no_error_decoration_by_default(self, data):
        import hashlib
        import io
        import matplotlib.pyplot as plt

        def render(**kwargs):
            ScoreDistributionPlot(data).draw(
                'score', weight_attrib='weight', **kwargs)
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=80)
            plt.close('all')
            return hashlib.sha256(buf.getvalue()).hexdigest()

        default = render()
        assert default == render(show_error=False)
        assert default != render(show_error=True)


class TestWeights:

    def test_weighted_draw_differs_from_unweighted(self, data):
        opts = {'B': {'samples': ['bkg'], 'plot_format': 'errorbar'}}
        ax_w = ScoreDistributionPlot(data, opts).draw(
            'score', weight_attrib='weight')
        y_w = _errorbar_y(ax_w)
        import matplotlib.pyplot as plt
        plt.close('all')
        ax_u = ScoreDistributionPlot(data, opts).draw('score')
        y_u = _errorbar_y(ax_u)
        assert not np.allclose(y_w, y_u)


class TestNormalization:

    @pytest.mark.parametrize('draw_options, total, ylabel_prefix', [
        pytest.param({}, 1.0, 'Fraction of Events', id='normalized-by-default'),
        pytest.param({'normalize': False}, 500.0, 'Events', id='unnormalized'),
    ])
    def test_the_normalisation_and_its_ylabel(self, data, draw_options, total,
                                              ylabel_prefix):
        """Normalisation is on by default and sets the heights and the ylabel."""
        opts = {'B': {'samples': ['bkg'], 'plot_format': 'errorbar'}}
        ax = ScoreDistributionPlot(data, opts).draw('score', **draw_options)
        assert _errorbar_y(ax).sum() == pytest.approx(total)
        assert ax.get_ylabel().startswith(ylabel_prefix)

    def test_a_user_ylabel_wins(self, data):
        ax = ScoreDistributionPlot(data).draw('score', ylabel='Density')
        assert ax.get_ylabel() == 'Density'


class TestBoundariesAndState:

    def test_boundaries_draw_vertical_lines(self, data):
        plot = ScoreDistributionPlot(data, _opts())
        ax = plot.draw('score', boundaries=[0.3, 0.7])
        vlines = [ln for ln in ax.lines
                  if len(set(ln.get_xdata())) == 1]
        assert len(vlines) >= 2

    def test_boundary_style_override(self, data):
        plot = ScoreDistributionPlot(data, _opts(),
                                     styles={'boundary': {'color': 'red'}})
        ax = plot.draw('score', boundaries=[0.5])
        reds = [ln for ln in ax.lines
                if to_hex(ln.get_color()) == to_hex('red')
                and len(set(ln.get_xdata())) == 1]
        assert reds

    def test_class_state_not_mutated(self, data):
        import copy
        before = copy.deepcopy(ScoreDistributionPlot.STYLES)
        plot = ScoreDistributionPlot(data, _opts(),
                                     styles={'hist': {'linewidth': 3}})
        plot.draw('score')
        plot.draw('score')
        assert ScoreDistributionPlot.STYLES == before


class TestGroupValidation:

    def test_no_plot_options_makes_each_sample_a_group(self, data):
        ax = ScoreDistributionPlot(data).draw('score')
        texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert texts == ['sig', 'bkg']

    def test_ungrouped_samples_draw_as_their_own_groups(self, data):
        # plot_options entries configure their groups without hiding the
        # other samples; a datasets selection restricts what draws
        plot = ScoreDistributionPlot(data, {'sig': {}})
        ax = plot.draw('score')
        assert [t.get_text() for t in ax.get_legend().get_texts()] == \
            ['sig', 'bkg']

    def test_a_datasets_selection_restricts_the_draw(self, data):
        ax = ScoreDistributionPlot(data).draw('score', datasets=['sig'])
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ['sig']


class TestParentSurface:

    def test_a_comparison_panel_draws(self, data):
        plot = ScoreDistributionPlot(data)
        axes = plot.draw('score', comparison_options={
            'components': [{'reference': 'bkg', 'target': 'sig'}]})
        assert isinstance(axes, tuple) and len(axes) == 2

    def test_a_stacked_draw_registers_the_combined_stack(self, data):
        """A stacked draw adds the combined histogram and reverses the legend."""
        stacked = ScoreDistributionPlot(data)
        ax = stacked.draw('score', stacked=True)
        assert list(stacked.histograms) == ['sig', 'bkg', 'stacked_1']
        assert legend_texts(ax) == ['bkg', 'sig']

        import matplotlib.pyplot as plt
        plt.close('all')
        plain = ScoreDistributionPlot(data)
        ax = plain.draw('score')
        assert list(plain.histograms) == ['sig', 'bkg']
        assert legend_texts(ax) == ['sig', 'bkg']

    def test_logy_sets_the_log_scale(self, data):
        """logy=True puts the y axis on a log scale."""
        ax = ScoreDistributionPlot(data).draw('score', logy=True)
        assert ax.get_yscale() == 'log'
