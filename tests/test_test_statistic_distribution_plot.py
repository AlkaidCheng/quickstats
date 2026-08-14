"""Tests for TestStatisticDistributionPlot's quantile-line styling."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest
import matplotlib.pyplot as plt

from quickstats.plots import TestStatisticDistributionPlot as DistributionPlot


def make_data():
    rng = np.random.default_rng(1)
    null = np.abs(rng.normal(size=200))
    alt = np.abs(rng.normal(size=200))
    return {
        'null': {'teststat': null, 'weight': np.ones(200), 'size': 200},
        'alt': {'teststat': alt, 'weight': np.ones(200), 'size': 200},
        'observed': {'teststat': 1.0},
        'expected': {'teststat': [1.0, 1.5, 2.0, 0.25, 0.5]},
    }


@pytest.fixture
def data():
    return make_data()


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


class TestQuantileStyles:
    """The line extent derives from the ymax parameter via setdefault, so a
    user 'quantile' styles entry may carry ymin/ymax without colliding."""

    def test_a_user_ymax_does_not_collide_and_wins(self, data):
        plot = DistributionPlot(data, styles={'quantile': {'ymax': 0.5}})
        ax = plot.draw_frame()
        handles = plot.draw_quantiles(ax, data)
        assert handles
        for handle in handles.values():
            assert tuple(handle.get_ydata()) == (0, 0.5)

    def test_the_default_extent_is_unchanged(self, data):
        plot = DistributionPlot(data)
        ax = plot.draw_frame()
        handles = plot.draw_quantiles(ax, data)
        for key, handle in handles.items():
            assert tuple(handle.get_ydata()) == (0, 0.7)
            # only the m2sigma line escapes clipping
            assert handle.get_clip_on() is (key != 'm2sigma')


def make_plot(*args, **kwargs):
    # the default analysis label would otherwise occupy ax.texts[0]
    kwargs.setdefault('analysis_label_options', None)
    return DistributionPlot(*args, **kwargs)


def toy_data(seed=3, offset=0.0):
    rng = np.random.RandomState(seed)
    null = rng.chisquare(1, 200)
    alt = rng.chisquare(1, 200) * 1.5
    return {
        'null': {'data': null, 'weight': np.ones_like(null), 'size': len(null)},
        'alt': {'data': alt, 'weight': np.ones_like(alt), 'size': len(alt)},
        'observed': {'teststat': 2.3 + offset, 'CLsplusb': 0.05,
                     'CLsplusbError': 0.011, 'CLb': 0.5, 'CLbError': 0.012,
                     'CLs': 0.1, 'CLsError': 0.021},
        'expected': {'teststat': {0: 2.0 + offset, 1: 3.0 + offset,
                                  2: 4.0 + offset, -1: 1.5 + offset,
                                  -2: 1.0 + offset},
                     'CLsplusb': 0.06, 'CLsplusbError': 0.013, 'CLb': 0.5,
                     'CLbError': 0.014, 'CLs': 0.12, 'CLsError': 0.022},
    }


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def vline_at(ax, x):
    for line in ax.lines:
        xdata = np.asarray(line.get_xdata())
        if xdata.size == 2 and xdata[0] == xdata[1] and xdata[0] == x:
            return line
    raise AssertionError(f'no vertical line at x={x}')


class TestAxisLabels:

    def test_the_defaults_carry_the_filled_placeholders(self):
        ax = make_plot(toy_data()).draw(xmax=18, nbins=75)
        assert ax.get_xlabel() == r'$\~{q}_{\mu}$'
        assert ax.get_ylabel() == 'Normalized Entries / 0.240'

    def test_teststat_override_reaches_the_xlabel(self):
        plot = make_plot(
            toy_data(), label_map={'teststat': r'q_{\mu}'})
        assert plot.draw().get_xlabel() == r'$q_{\mu}$'

    def test_a_plain_user_label_passes_through(self):
        ax = make_plot(toy_data()).draw(xlabel='q', ylabel='Entries (50%)')
        assert ax.get_xlabel() == 'q'
        assert ax.get_ylabel() == 'Entries (50%)'

    def test_explicit_parameters_win(self):
        ax = make_plot(toy_data()).draw(
            xlabel='q', ylabel='N')
        assert ax.get_xlabel() == 'q'
        assert ax.get_ylabel() == 'N'


class TestStatsBox:

    def test_default_text_carries_the_source_tag(self):
        ax = make_plot(toy_data()).draw()
        text = ax.texts[0].get_text()
        assert r'$p_{\mu}^{obs}$(toys)    = 0.0500 $\pm$ 0.0110' in text
        assert '     # converged null : 200' in text

    def test_source_override_reaches_the_stats_box(self):
        plot = make_plot(
            toy_data(), label_map={'source': 'asimov'})
        text = plot.draw().texts[0].get_text()
        assert '(asimov)' in text
        assert '(toys)' not in text

    def test_stats_box_template_override(self):
        plot = make_plot(
            toy_data(), label_map={'stats_box': 'CLs = %(obs_CLs).2f'})
        ax = plot.draw()
        assert ax.texts[0].get_text() == 'CLs = 0.10'

    def test_secondary_box_resolves_its_own_source(self):
        plot = make_plot(
            toy_data(), sec_data=toy_data(7, offset=1.0),
            label_map={'secondary.source': 'asimov'})
        ax = plot.draw()
        assert '(toys)' in ax.texts[0].get_text()
        assert '(asimov)' in ax.texts[2].get_text()


class TestQuantileClipOn:

    def test_m2sigma_line_is_unclipped_by_default(self):
        ax = make_plot(toy_data()).draw()
        assert vline_at(ax, 1.0).get_clip_on() is False
        assert vline_at(ax, 2.0).get_clip_on() is True

    def test_the_styles_entry_overrides_it(self):
        plot = make_plot(
            toy_data(), styles={'m2sigma.quantile': {'clip_on': True}})
        assert vline_at(plot.draw(), 1.0).get_clip_on() is True

    def test_secondary_m2sigma_keeps_the_dashed_style_and_clip(self):
        plot = make_plot(
            toy_data(), sec_data=toy_data(7, offset=0.25))
        ax = plot.draw()
        line = vline_at(ax, 1.25)  # secondary -2 sigma quantile
        assert line.get_linestyle() == '--'
        assert line.get_clip_on() is False
