"""Characterization tests for NPRankingPlot's rendered output.

NPRankingPlot has no other tests and its only consumer is the run_pulls CLI,
which writes files. These pin the structure of NPRankingPlot._plot(data) (the
static render that returns a Figure) so a later migration onto AbstractPlot can
be checked behaviour-preserving. The assertions are computed from the synthetic
input (pull positions, label text, colours from the style dict) rather than a
stored golden image, so they survive matplotlib version drift while still
catching a change in what is drawn.
"""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots.np_ranking_plot import NPRankingPlot


NP_LABELS = ['alpha_A', 'alpha_B', 'alpha_C']
PULL_VALUES = [0.10, -0.30, 0.05]


def _data():
    """Three nuisance parameters with known pulls and impacts, chosen so both
    the correlated and anticorrelated impact branches are exercised."""
    return pd.DataFrame({
        'nuis_label': NP_LABELS,
        'nuis_val':   PULL_VALUES,
        'nuis_up':    [0.90, 0.80, 1.05],
        'nuis_down':  [0.95, 0.85, 0.98],
        'nuis_prefit': [1.0, 1.0, 1.0],
        'impact_postfit_up':   [0.20, -0.15, 0.08],
        'impact_postfit_down': [-0.18, 0.12, -0.07],
        'impact_prefit_up':    [0.25, -0.20, 0.10],
        'impact_prefit_down':  [-0.22, 0.16, -0.09],
    })


def _float_xdata(line):
    try:
        return np.asarray(line.get_xdata(), dtype=float)
    except (TypeError, ValueError):
        return None


def _vertical_line_positions(ax):
    """x of every constant-x line on the axis (the sigma lines)."""
    positions = set()
    for line in ax.lines:
        x = _float_xdata(line)
        if x is not None and x.size >= 2 and np.allclose(x, x[0]):
            positions.add(round(float(x[0]), 6))
    return positions


def _impact_bar_count(ax):
    """Number of impact-bar patches (the BarContainers from ax.bar), which the
    row-shading Rectangles added by draw_hatches do not contribute to."""
    return sum(len(container) for container in ax.containers)


class TestNPRankingRender:
    """The structure of _plot(data)'s figure: pull axis, impact twin axis,
    sigma lines, NP labels, and the hand-drawn legend."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        import matplotlib.pyplot as plt
        yield
        plt.close('all')

    def test_returns_a_figure_with_a_pull_and_an_impact_axis(self):
        fig = NPRankingPlot._plot(_data())
        assert len(fig.get_axes()) == 2

    def test_pull_markers_sit_at_the_pull_values(self):
        fig = NPRankingPlot._plot(_data())
        markers = fig.get_axes()[0].containers[0][0]
        assert [float(v) for v in np.asarray(markers.get_xdata())] == PULL_VALUES
        assert markers.get_marker() == 'o'
        assert markers.get_color() == 'k'

    def test_nuisance_labels_are_the_impact_axis_ticklabels(self):
        fig = NPRankingPlot._plot(_data())
        labels = [t.get_text() for t in fig.get_axes()[1].get_yticklabels()
                  if t.get_text()]
        assert labels == NP_LABELS

    def test_impact_bars_are_drawn_on_the_twin_axis(self):
        fig = NPRankingPlot._plot(_data())
        assert _impact_bar_count(fig.get_axes()[1]) > 0

    def test_sigma_lines_at_minus_one_zero_and_one(self):
        fig = NPRankingPlot._plot(_data())
        assert {-1.0, 0.0, 1.0} <= _vertical_line_positions(fig.get_axes()[0])

    def test_x_range_follows_theta_max(self):
        fig = NPRankingPlot._plot(_data(), theta_max=3)
        assert fig.get_axes()[0].get_xlim() == (-3.0, 3.0)

    def test_legend_and_analysis_labels_present(self):
        fig = NPRankingPlot._plot(_data())
        texts = {t.get_text() for t in fig.get_axes()[0].texts}
        for expected in ('ATLAS', 'Nuis. Param. Pull', '1 standard deviation',
                         'Correlated', 'Anticorrelated'):
            assert expected in texts

    def test_show_sigma_false_drops_the_one_sigma_legend_entry(self):
        fig = NPRankingPlot._plot(_data(), show_sigma=False)
        texts = {t.get_text() for t in fig.get_axes()[0].texts}
        assert '1 standard deviation' not in texts

    def test_no_impact_hides_the_impact_axis_and_bars(self):
        fig = NPRankingPlot._plot(_data(), show_prefit=False, show_postfit=False)
        impact_ax = fig.get_axes()[1]
        assert impact_ax.get_xaxis().get_visible() is False
        assert _impact_bar_count(impact_ax) == 0
