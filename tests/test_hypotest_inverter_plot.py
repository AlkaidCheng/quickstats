"""Tests for HypoTestInverterPlot's band styling and degenerate results."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

from quickstats.concepts import HypoTestInverterData
from quickstats.plots import HypoTestInverterPlot

MU_VALUES = [0.5, 1.0, 1.5, 2.0]


def _container(mu=None, cls=None, with_expected=True):
    """A scan container with prescribed values, the test's ground truth."""
    mu = list(MU_VALUES if mu is None else mu)
    n = len(mu)
    cls = [0.6 / (i + 1) for i in range(n)] if cls is None else list(cls)
    kwargs = dict(
        poi_values=mu, CLs=cls, CLb=[0.5] * n,
        CLsplusb=[value / 2 for value in cls],
        CLs_errors=[0.01] * n, CLb_errors=[0.01] * n,
        CLsplusb_errors=[0.01] * n,
    )
    if with_expected:
        medians = [0.5 / (i + 1) for i in range(n)]
        kwargs['expected_poi_values'] = mu
        kwargs['expected_CLs_quantiles'] = {
            -2: [m * 0.4 for m in medians], -1: [m * 0.7 for m in medians],
            0: medians, 1: [m * 1.4 for m in medians],
            2: [m * 1.9 for m in medians],
        }
    return HypoTestInverterData(**kwargs)


def _make_plot(**kwargs):
    return HypoTestInverterPlot(_container(), **kwargs)


def _bands(ax):
    """The sigma bands: the collections carrying a face, 2 sigma first."""
    return [c for c in ax.collections if len(c.get_facecolor())]


def _legend_texts(ax):
    legend = ax.get_legend()
    if legend is None:
        return []
    return [text.get_text() for text in legend.get_texts()]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


class TestSigmaBandStyles:
    """The band draw sites resolve against their targets, so the domain
    cascade and the color/label maps reach them."""

    def test_default_band_colors_and_labels(self):
        ax = _make_plot().draw()
        bands = _bands(ax)
        assert [to_hex(band.get_facecolor()[0]) for band in bands] == \
            ['#fdc536', '#4ad9d9']
        assert [band.get_label() for band in bands] == \
            [r'Expected CLs $\pm 2\sigma$', r'Expected CLs $\pm 1\sigma$']

    def test_domain_qualified_band_styles_resolve(self):
        plot = _make_plot(styles={'2sigma.fill_between': {'hatch': '//'},
                                  '1sigma.fill_between': {'alpha': 0.3}})
        bands = _bands(plot.draw())
        assert bands[0].get_hatch() == '//'
        assert bands[1].get_alpha() == 0.3
        # the sibling band keeps its own entry
        assert bands[1].get_hatch() is None
        assert bands[0].get_alpha() is None

    def test_band_color_map_still_resolves(self):
        plot = _make_plot(color_map={'2sigma': 'red'})
        bands = _bands(plot.draw())
        assert to_hex(bands[0].get_facecolor()[0]) == '#ff0000'
        assert to_hex(bands[1].get_facecolor()[0]) == '#4ad9d9'


class TestExpectedDistributionMissing:
    """A result whose scan points carry no expected p-value distribution
    (e.g. computed without stored toys) draws the observed curves alone."""

    def test_draw_skips_the_expected_bands(self):
        data = _container(mu=np.linspace(0, 2, 5),
                          cls=np.linspace(0.5, 0.01, 5),
                          with_expected=False)
        ax = HypoTestInverterPlot(data).draw()
        labels = _legend_texts(ax)
        assert 'Observed CLs' in labels
        assert not any('Expected' in label for label in labels)

    def test_draw_with_expected_registers_the_bands(self):
        data = _container(mu=np.linspace(0, 2, 5),
                          cls=np.linspace(0.5, 0.01, 5))
        ax = HypoTestInverterPlot(data).draw()
        labels = _legend_texts(ax)
        assert 'Expected CLs Median' in labels
        assert r'Expected CLs $\pm 2\sigma$' in labels


@pytest.fixture
def result():
    return _container(mu=np.linspace(0.5, 2.0, 4),
                      cls=np.linspace(0.5, 0.05, 4))


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def cl_line(ax):
    # the threshold line is the only horizontal two-point line on the axes
    for line in ax.lines:
        ydata = np.asarray(line.get_ydata())
        if ydata.size == 2 and ydata[0] == ydata[1]:
            return line
    raise AssertionError('no CL threshold line found')


class TestDeclaredDefaults:

    def test_axis_labels_default_from_the_signature(self, result):
        ax = HypoTestInverterPlot(result).draw()
        assert ax.get_xlabel() == r'$\mu$'
        assert ax.get_ylabel() == 'p value'

    def test_cl_line_defaults(self, result):
        line = cl_line(HypoTestInverterPlot(result).draw())
        assert line.get_ydata()[0] == pytest.approx(0.05)
        assert line.get_color() == 'r'
        assert line.get_linestyle() == '-'
        assert line.get_linewidth() == 1

    def test_axis_limits_default_to_the_scan_range(self, result):
        ax = HypoTestInverterPlot(result).draw()
        assert ax.get_xlim() == (0.5, 2.0)
        assert ax.get_ylim() == (-0.01, 0.55)


class TestOverrides:

    def test_draw_parameters_override_labels_and_limits(self, result):
        ax = HypoTestInverterPlot(result).draw(
            xlabel='mu', ylabel='pv', xmin=0.0, xmax=3.0, ymin=-0.05, ymax=1.0)
        assert ax.get_xlabel() == 'mu'
        assert ax.get_ylabel() == 'pv'
        assert ax.get_xlim() == (0.0, 3.0)
        assert ax.get_ylim() == (-0.05, 1.0)

    def test_cl_line_styles_come_from_the_styles_entry(self, result):
        plot = HypoTestInverterPlot(
            result, styles={'cl_line': {'color': 'blue', 'linewidth': 2}})
        line = cl_line(plot.draw())
        assert line.get_color() == 'blue'
        assert line.get_linewidth() == 2
        # unset keys keep the class defaults
        assert line.get_linestyle() == '-'

    def test_cl_threshold_comes_from_the_config(self, result):
        plot = HypoTestInverterPlot(result)
        plot.config['cl_threshold'] = 0.1
        line = cl_line(plot.draw())
        assert line.get_ydata()[0] == pytest.approx(0.1)
