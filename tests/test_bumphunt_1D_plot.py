"""Tests for BumpHunt1DPlot -- the bump-hunt comparison plot.

The class had no test file; these cover the significance/comparison panel, whose
draw path read a domain-qualified 'comp.hist' styles key as a flat self.styles
literal, raising KeyError on every draw with a significance histogram.
"""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

from quickstats.concepts.histogram1d import Histogram1D
from quickstats.plots import BumpHunt1DPlot


EDGES = np.linspace(0.0, 10.0, 11)


def _hist(content):
    return Histogram1D(bin_content=np.asarray(content, dtype=float), bin_edges=EDGES)


@pytest.fixture
def hists():
    ref = np.full(10, 20.0)
    data = ref + np.array([0, 1, -1, 2, 5, 3, 0, -2, 1, 0], dtype=float)
    sig = (data - ref) / np.sqrt(ref)
    return _hist(data), _hist(ref), _hist(sig)


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


class TestSignificancePanel:
    """The significance panel styles its histogram through the domain-qualified
    'comp.hist' key, resolved via get_target_styles rather than a flat
    self.styles read."""

    def test_the_panel_draws_without_crashing(self, hists):
        data, ref, sig = hists
        result = BumpHunt1DPlot(data, ref, sig_hist=sig).draw(show_sig=True)
        assert isinstance(result, tuple) and len(result) == 2   # (ax, ax_ratio)

    def test_comp_hist_style_reaches_the_artist(self, hists):
        # the 'comp.hist' domain override is now resolvable and lands on the
        # significance histogram (impossible before -- the KeyError fired first)
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig,
                              styles={'comp.hist': {'alpha': 0.9}})
        _, ax_ratio = plot.draw(show_sig=True)
        assert any(patch.get_alpha() == 0.9 for patch in ax_ratio.patches)

    def test_sigline_style_override_does_not_collide(self, hists):
        # a user 'line' styles entry carrying xmin/xmax must not collide with a
        # splatted literal in the sig-line axhline
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig,
                              styles={'line': {'xmin': 0.1, 'xmax': 0.9}})
        plot.draw(show_sig=True)   # must not raise TypeError

    def test_class_styles_not_mutated(self, hists):
        data, ref, sig = hists
        before = dict(BumpHunt1DPlot.STYLES['comp.hist'])
        BumpHunt1DPlot(data, ref, sig_hist=sig).draw(show_sig=True)
        assert dict(BumpHunt1DPlot.STYLES['comp.hist']) == before
