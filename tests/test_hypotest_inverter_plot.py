"""Tests for HypoTestInverterPlot's sigma-band style resolution."""
import matplotlib
matplotlib.use('Agg')

import pytest
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

from quickstats.plots import HypoTestInverterPlot

MU_VALUES = [0.5, 1.0, 1.5, 2.0]


class StubResult:
    """A HypoTestInverterResult stand-in carrying the observed p-values."""

    def __init__(self, mu):
        self.mu = list(mu)

    def ArraySize(self):
        return len(self.mu)

    def GetXValue(self, i):
        return self.mu[i]

    def CLs(self, i):
        return 0.6 / (i + 1)

    def CLb(self, i):
        return 0.5

    def CLsplusb(self, i):
        return 0.3 / (i + 1)

    def CLsError(self, i):
        return 0.01

    def CLbError(self, i):
        return 0.01

    def CLsplusbError(self, i):
        return 0.01


def _expected_data():
    data = {}
    for i, mu in enumerate(MU_VALUES):
        median = 0.5 / (i + 1)
        data[mu] = {-2: median * 0.4, -1: median * 0.7, 0: median,
                    1: median * 1.4, 2: median * 1.9}
    return data


def _make_plot(**kwargs):
    plot = HypoTestInverterPlot(StubResult(MU_VALUES), **kwargs)
    plot.get_expected_CLs_data = _expected_data
    return plot


def _bands(ax):
    """The sigma bands: the collections carrying a face, 2 sigma first."""
    return [c for c in ax.collections if len(c.get_facecolor())]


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
