"""Tests for ScoreDistributionPlot as the score specialization of
VariableDistributionPlot."""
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

    def test_standard_options_accepted(self, data):
        plot = ScoreDistributionPlot(
            data, _opts(), color_map={'Signal': 'red'},
            label_map={'Background': 'Bkg'}, styles_map={'Signal': {}},
            template=None, verbosity='WARNING')
        assert plot.draw('score') is not None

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

    def test_styles_map_reaches_the_histogram(self, data):
        plot = ScoreDistributionPlot(
            data, _opts(), styles_map={'Signal': {'hist': {'linewidth': 4}}})
        ax = plot.draw('score')
        widths = {round(p.get_linewidth(), 2) for p in ax.patches}
        assert 4.0 in widths

    def test_the_score_axis_spans_the_unit_interval(self, data):
        ax = ScoreDistributionPlot(data).draw('score')
        assert ax.get_xlim() == (0.0, 1.0)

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

    def test_unit_area_by_default(self, data):
        opts = {'B': {'samples': ['bkg'], 'plot_format': 'errorbar'}}
        ax = ScoreDistributionPlot(data, opts).draw('score')
        assert _errorbar_y(ax).sum() == pytest.approx(1.0)

    def test_normalize_off_draws_raw_counts(self, data):
        opts = {'B': {'samples': ['bkg'], 'plot_format': 'errorbar'}}
        ax = ScoreDistributionPlot(data, opts).draw('score',
                                                    normalize=False)
        assert _errorbar_y(ax).sum() == pytest.approx(500.0)

    def test_the_default_ylabel_follows_the_normalization(self, data):
        ax = ScoreDistributionPlot(data).draw('score')
        assert ax.get_ylabel().startswith('Fraction of Events')
        import matplotlib.pyplot as plt
        plt.close('all')
        ax = ScoreDistributionPlot(data).draw('score', normalize=False)
        assert ax.get_ylabel().startswith('Events')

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

    def test_an_unknown_sample_raises(self, data):
        with pytest.raises(Exception, match='nope'):
            ScoreDistributionPlot(
                data, {'S': {'samples': ['nope']}}).draw('score')

    def test_an_unknown_plot_format_raises(self, data):
        plot = ScoreDistributionPlot(
            data, {'S': {'samples': ['sig'], 'plot_format': 'scatter'}})
        with pytest.raises(Exception, match='scatter'):
            plot.draw('score')


class TestParentSurface:

    def test_a_comparison_panel_draws(self, data):
        plot = ScoreDistributionPlot(data)
        axes = plot.draw('score', comparison_options={
            'components': [{'reference': 'bkg', 'target': 'sig'}]})
        assert isinstance(axes, tuple) and len(axes) == 2
