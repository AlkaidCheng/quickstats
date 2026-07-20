"""Tests for Embedding2DPlot -- the 2D embedding scatter plot.

The class had no test file; these cover the label_map path, whose scatter call
passed 'label' both explicitly and inside the splatted resolved styles, raising a
duplicate-kwarg TypeError on any non-empty label_map.
"""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

from quickstats.plots import Embedding2DPlot


@pytest.fixture
def data_map():
    rng = np.random.default_rng(0)
    return {
        "signal": rng.normal(0.0, 1.0, size=(50, 2)),
        "background": rng.normal(2.0, 1.0, size=(60, 2)),
    }


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


def _legend_labels(ax):
    legend = ax.get_legend()
    return [text.get_text() for text in legend.get_texts()] if legend else []


class TestLabelMap:
    """A real label_map must not collide with the scatter label kwarg, and the
    sibling zorder / contour-levels splats must not collide either."""

    def test_draw_with_label_map_does_not_crash(self, data_map):
        ax = Embedding2DPlot(
            data_map,
            label_map={"signal": "Signal", "background": "Background"},
        ).draw()
        labels = _legend_labels(ax)
        assert "Signal" in labels
        assert "Background" in labels

    def test_default_draw_labels_are_the_class_names(self, data_map):
        ax = Embedding2DPlot(data_map).draw()
        assert _legend_labels(ax) == ["signal", "background"]

    def test_scatter_zorder_override_does_not_collide(self, data_map):
        # a user 'scatter' styles entry carrying zorder must not collide with the
        # per-class z-order previously passed as a literal
        Embedding2DPlot(data_map, styles={"scatter": {"zorder": 9}}).draw()

    def test_contour_levels_override_does_not_collide(self, data_map):
        # with density contours on, a user 'contour' 'levels' must not collide
        Embedding2DPlot(
            data_map,
            config={"draw_density_contours": True},
            styles={"contour": {"levels": 3}},
        ).draw()
