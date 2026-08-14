"""Tests for Likelihood1DPlot's level line and interval style resolution."""
import re

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from matplotlib.transforms import IdentityTransform

from quickstats.plots import Likelihood1DPlot


@pytest.fixture
def scan():
    x = np.linspace(-2, 2, 81)
    return pd.DataFrame({'mu': x, 'qmu': x ** 2})


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


class TestLevelLineCollisions:
    """User keys that the draw site also derives must land on the copy
    instead of colliding as duplicate kwargs."""

    def test_a_user_zorder_does_not_collide_and_wins(self, scan):
        plot = Likelihood1DPlot(scan, styles={'level_line': {'zorder': 5}})
        ax = plot.draw('mu')
        assert any(c.get_zorder() == 5 for c in ax.collections)

    def test_a_user_transform_does_not_collide(self, scan):
        plot = Likelihood1DPlot(
            scan, styles={'level_text': {'transform': IdentityTransform()}})
        ax = plot.draw('mu')
        # the derived blended transform always wins over a user entry
        assert ax.texts
        assert all(not isinstance(t.get_transform(), IdentityTransform)
                   for t in ax.texts)

    def test_the_default_level_lines_keep_zorder_zero(self, scan):
        ax = Likelihood1DPlot(scan).draw('mu')
        assert any(c.get_zorder() == 0 for c in ax.collections)


def _interval_texts(ax):
    return [t.get_text() for t in ax.texts if r'\in' in t.get_text()]


def _decimal_places(texts):
    """The decimal-place counts of every interval bound in the texts."""
    return {len(match) for text in texts
            for match in re.findall(r'\d+\.(\d+)', text)}


class TestLevelIntervalStyles:
    """The per-domain 'level_interval' entry resolves through the framework
    cascade, so wildcard and suffix scopes reach the annotations."""

    def test_wildcard_scope_resolves(self, scan):
        plot = Likelihood1DPlot(
            {'A': scan}, styles={'*.level_interval': {'decimal_place': 4}})
        ax = plot.draw('mu', xlabel=r'$\mu$', draw_level_intervals=True)
        texts = _interval_texts(ax)
        assert texts and _decimal_places(texts) == {4}

    def test_exact_domain_scope_resolves(self, scan):
        plot = Likelihood1DPlot(
            {'A': scan},
            styles_map={'A': {'level_interval': {'decimal_place': 3}}})
        ax = plot.draw('mu', xlabel=r'$\mu$', draw_level_intervals=True)
        texts = _interval_texts(ax)
        assert texts and _decimal_places(texts) == {3}

    def test_default_precision(self, scan):
        ax = Likelihood1DPlot({'A': scan}).draw(
            'mu', xlabel=r'$\mu$', draw_level_intervals=True)
        texts = _interval_texts(ax)
        assert texts and _decimal_places(texts) == {2}


class TestLevelLineStyles:
    """The level lines and texts merge their level entries over the base
    'line' / 'text' entries through the styles getter."""

    def test_base_line_entry_reaches_the_level_lines(self, scan):
        plot = Likelihood1DPlot(scan, styles={'line': {'linewidth': 4.5}})
        ax = plot.draw('mu')
        level_lines = [c for c in ax.collections if len(c.get_linewidth())]
        assert level_lines
        assert all(c.get_linewidth()[0] == 4.5 for c in level_lines)

    def test_level_entry_overrides_the_base(self, scan):
        plot = Likelihood1DPlot(
            scan, styles={'line': {'color': 'blue'},
                          'level_line': {'color': 'red'}})
        ax = plot.draw('mu')
        level_lines = [c for c in ax.collections if len(c.get_color())]
        assert level_lines
        assert all(tuple(c.get_color()[0]) == (1.0, 0.0, 0.0, 1.0)
                   for c in level_lines)

    def test_level_text_entry_resolves(self, scan):
        plot = Likelihood1DPlot(scan, styles={'level_text': {'color': 'red'}})
        ax = plot.draw('mu')
        level_texts = [t for t in ax.texts if r'\sigma' in t.get_text()]
        assert level_texts
        assert all(t.get_color() == 'red' for t in level_texts)
