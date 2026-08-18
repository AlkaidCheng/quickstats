"""Tests for ScoreDistributionPlot's modern resolution surfaces."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from quickstats.plots import ScoreDistributionPlot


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


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


def _opts(sig_type='hist', bkg_type='hist'):
    return {
        'Signal': {'samples': ['sig'], 'plot_format': sig_type,
                   'styles': {'histtype': 'step'}},
        'Background': {'samples': ['bkg'], 'plot_format': bkg_type,
                       'styles': {'histtype': 'step'}},
    }


class TestConstructorSurface:

    def test_standard_options_accepted(self, data):
        plot = ScoreDistributionPlot(
            data, _opts(), color_map={'Signal': 'red'},
            label_map={'Background': 'Bkg'}, styles_map={'Signal': {}},
            template=None, verbosity='WARNING')
        assert plot.draw() is not None


class TestResolution:

    def test_color_map_colors_the_histogram(self, data):
        plot = ScoreDistributionPlot(data, _opts(), color_map={'Signal': 'green'})
        ax = plot.draw()
        edgecolors = {to_hex(p.get_edgecolor()) for p in ax.patches}
        assert to_hex('green') in edgecolors

    def test_label_map_labels_the_legend(self, data):
        plot = ScoreDistributionPlot(data, _opts(), label_map={'Background': 'Bkg'})
        ax = plot.draw()
        assert 'Bkg' in [t.get_text() for t in ax.get_legend().get_texts()]

    def test_styles_map_reaches_the_histogram(self, data):
        plot = ScoreDistributionPlot(
            data, _opts(), styles_map={'Signal': {'hist': {'linewidth': 4}}})
        ax = plot.draw()
        widths = {round(p.get_linewidth(), 2) for p in ax.patches}
        assert 4.0 in widths

    def test_user_styles_with_data_key_does_not_collide(self, data):
        # a stray data-control key in the group styles must not crash the draw
        plot = ScoreDistributionPlot(
            data, {'S': {'samples': ['sig'], 'styles': {'range': (0, 2)}}})
        plot.draw()


class TestErrorbarWeights:

    def test_weighted_errorbar_differs_from_unweighted(self, data):
        opts = {'B': {'samples': ['bkg'], 'plot_format': 'errorbar'}}
        ax_w = ScoreDistributionPlot(data, opts).draw()
        y_w = ax_w.containers[0].lines[0].get_ydata()
        import matplotlib.pyplot as plt
        plt.close('all')
        ax_u = ScoreDistributionPlot(data, opts).draw(weight_name=None)
        y_u = ax_u.containers[0].lines[0].get_ydata()
        assert not np.allclose(y_w, y_u)

    def test_errorbar_is_normalized_to_unit_area(self, data):
        opts = {'B': {'samples': ['bkg'], 'plot_format': 'errorbar'}}
        ax = ScoreDistributionPlot(data, opts).draw()
        y = ax.containers[0].lines[0].get_ydata()
        assert y.sum() == pytest.approx(1.0)


class TestBoundariesAndState:

    def test_boundaries_draw_vertical_lines(self, data):
        plot = ScoreDistributionPlot(data, _opts())
        ax = plot.draw(boundaries=[0.3, 0.7])
        vlines = [ln for ln in ax.lines
                  if len(set(ln.get_xdata())) == 1]
        assert len(vlines) >= 2

    def test_boundary_style_override(self, data):
        plot = ScoreDistributionPlot(data, _opts(),
                                     styles={'boundary': {'color': 'red'}})
        ax = plot.draw(boundaries=[0.5])
        reds = [ln for ln in ax.lines
                if to_hex(ln.get_color()) == to_hex('red')
                and len(set(ln.get_xdata())) == 1]
        assert reds

    def test_class_state_not_mutated(self, data):
        import copy
        before = copy.deepcopy(ScoreDistributionPlot.STYLES)
        plot = ScoreDistributionPlot(data, _opts(),
                                     styles={'hist': {'linewidth': 3}})
        plot.draw()
        plot.draw()
        assert ScoreDistributionPlot.STYLES == before

    def test_unknown_plot_format_raises(self, data):
        plot = ScoreDistributionPlot(
            data, {'S': {'samples': ['sig'], 'plot_format': 'scatter'}})
        with pytest.raises(ValueError, match='scatter'):
            plot.draw()


class TestPlotOptionsResolution:
    """resolve_plot_options validates and standardizes the group options."""

    def test_no_plot_options_makes_each_sample_a_group(self, data):
        ax = ScoreDistributionPlot(data).draw()
        texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert texts == ['sig', 'bkg']

    def test_samples_default_to_the_group_name(self, data):
        ax = ScoreDistributionPlot(data, {'sig': {}}).draw()
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ['sig']

    def test_default_plot_format_comes_from_config(self, data):
        plot = ScoreDistributionPlot(data, {'B': {'samples': ['bkg']}},
                                     config={'plot_format': 'errorbar'})
        ax = plot.draw()
        assert ax.containers and not ax.patches

    def test_empty_samples_raise(self, data):
        with pytest.raises(ValueError, match='no samples'):
            ScoreDistributionPlot(data, {'S': {'samples': []}}).draw()

    def test_duplicated_samples_raise(self, data):
        with pytest.raises(ValueError, match='duplicated'):
            ScoreDistributionPlot(data, {'S': {'samples': ['sig', 'sig']}}).draw()

    def test_unknown_sample_raises(self, data):
        with pytest.raises(ValueError, match='absent from the data'):
            ScoreDistributionPlot(data, {'S': {'samples': ['nope']}}).draw()


class TestLabelDefaults:
    """A None xlabel draws nothing; a None ylabel resolves the configured
    default for the normalization state."""

    def test_a_none_xlabel_draws_nothing(self, data):
        plot = ScoreDistributionPlot(data, _opts())
        ax = plot.draw(xlabel=None)
        assert ax.get_xlabel() == ''
        assert ax.get_ylabel() == 'Fraction of Events / 0.04'

    def test_the_default_ylabel_fills_the_bin_width(self, data):
        plot = ScoreDistributionPlot(data, _opts())
        ax = plot.draw(nbins=20)
        assert ax.get_ylabel() == 'Fraction of Events / 0.05'

class TestNormalization:
    """The drawn distribution is normalized to unit area by default; the
    normalize option switches to raw counts and the default y-axis label
    follows the normalization state."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        import matplotlib.pyplot as plt
        plt.close('all')

    def _frame(self, weighted=False):
        rng = np.random.default_rng(7)
        data = {'score': rng.uniform(0, 1, 500)}
        if weighted:
            data['weight'] = rng.uniform(0, 2, 500)
        return pd.DataFrame(data)

    @staticmethod
    def _hist_total(ax):
        return sum(patch.get_height() for patch in ax.patches)

    def test_an_unweighted_histogram_is_normalized(self):
        ax = ScoreDistributionPlot({'s': self._frame()}).draw(weight_name=None)
        assert self._hist_total(ax) == pytest.approx(1.0)

    def test_a_weighted_histogram_is_normalized(self):
        ax = ScoreDistributionPlot({'s': self._frame(weighted=True)}).draw()
        assert self._hist_total(ax) == pytest.approx(1.0)

    def test_normalize_off_draws_raw_counts(self):
        ax = ScoreDistributionPlot({'s': self._frame()}).draw(
            weight_name=None, normalize=False, ymax=None)
        assert self._hist_total(ax) == pytest.approx(500)

    def test_the_default_ylabel_follows_the_normalization(self):
        ax = ScoreDistributionPlot({'s': self._frame()}).draw(weight_name=None)
        assert ax.get_ylabel() == 'Fraction of Events / 0.04'
        ax2 = ScoreDistributionPlot({'s': self._frame()}).draw(
            weight_name=None, normalize=False, ymax=None)
        assert ax2.get_ylabel() == 'Events / 0.04'

    def test_a_user_ylabel_wins_and_fills_the_bin_width(self):
        ax = ScoreDistributionPlot({'s': self._frame()}).draw(
            weight_name=None, ylabel='Custom / {bin_width:.3f}')
        assert ax.get_ylabel() == 'Custom / 0.040'

    def test_the_errorbar_format_honors_normalize(self):
        plot = ScoreDistributionPlot(
            {'s': self._frame()},
            plot_options={'s': {'plot_format': 'errorbar'}})
        ax = plot.draw(weight_name=None, normalize=False, ymax=None)
        assert sum(ax.lines[0].get_ydata()) == pytest.approx(500)

