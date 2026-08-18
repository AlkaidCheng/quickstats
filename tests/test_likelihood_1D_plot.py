"""Tests for Likelihood1DPlot's level line, interval and state handling."""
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


@pytest.fixture
def nll():
    x = np.linspace(-3, 3, 61)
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


def _scan(shift=0.0, curvature=1.0):
    """A parabolic likelihood scan: qmu = (curvature * (mu - shift))^2."""
    mu = np.linspace(-3.0, 3.0, 301)
    return pd.DataFrame({'mu': mu, 'qmu': (curvature * (mu - shift)) ** 2})


class TestLevelIntervals:
    """Confidence/sigma intervals stored per dataset."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_multi_dataset_draw_retains_every_datasets_intervals(self):
        plot = Likelihood1DPlot({'A': _scan(), 'B': _scan(shift=0.5, curvature=1.4)})
        plot.draw('mu', datasets=['A', 'B'], draw_level_intervals=True, xlabel='mu')
        assert sorted(plot.intervals_map) == ['A', 'B']
        interval_a = np.asarray(plot.intervals_map['A']['1_sigma'])
        interval_b = np.asarray(plot.intervals_map['B']['1_sigma'])
        # A: qmu = mu^2 crosses 1 at +-1; B is shifted and narrower
        assert np.allclose(interval_a, [[-1.0, 1.0]], atol=0.05)
        assert not np.allclose(interval_a, interval_b)

    def test_plain_accessor_keeps_the_single_dataset_reading(self):
        plot = Likelihood1DPlot({'A': _scan()})
        plot.draw('mu', draw_level_intervals=True, xlabel='mu')
        assert np.allclose(np.asarray(plot.intervals['1_sigma']),
                           [[-1.0, 1.0]], atol=0.05)

    def test_redraw_resets_the_stored_intervals(self):
        plot = Likelihood1DPlot({'A': _scan(), 'B': _scan(shift=0.5)})
        plot.draw('mu', datasets=['A', 'B'], draw_level_intervals=True, xlabel='mu')
        plot.draw('mu', datasets=['A'], draw_level_intervals=True, xlabel='mu')
        assert sorted(plot.intervals_map) == ['A']


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


class TestYLabel:

    def test_the_default_is_the_signature_default(self, scan):
        ax = Likelihood1DPlot(scan).draw('mu')
        assert ax.get_ylabel() == r'$-2\Delta ln(L)$'

    def test_explicit_parameter_wins(self, scan):
        assert Likelihood1DPlot(scan).draw('mu', ylabel='Y').get_ylabel() == 'Y'


class TestLevelLabel:

    def test_default_labels_unchanged(self, scan):
        plot = Likelihood1DPlot(scan)
        assert plot.get_level_label(1, use_sigma=True) == r'1 $\sigma$'
        assert plot.get_level_label(0.95) == '95% CL'

    def test_label_map_override_applies(self, scan):
        plot = Likelihood1DPlot(scan, label_map={'sigma_level': '%(level).0g sig'})
        assert plot.get_level_label(2, use_sigma=True) == '2 sig'

    def test_suppressed_entry_yields_an_empty_label(self, scan):
        # an explicit None in the label map suppresses the label rather
        # than crashing the level formatting
        plot = Likelihood1DPlot(scan, label_map={'confidence_level': None})
        assert plot.get_level_label(0.95) == ''


def interval_texts(ax):
    return [t.get_text() for t in ax.texts if r'\in' in t.get_text()]


class TestLevelIntervalAnnotations:
    """The annotation text and its number formatting live in the label map
    ('interval_text' and the 'level_interval' components); the block
    placement in the 'level_interval' config entry; the artist options in
    the 'annotate' styles entry."""

    def test_the_default_annotations_are_unchanged(self, nll):
        ax = Likelihood1DPlot(nll).draw('mu', 'qmu', xlabel=r'$\mu$',
                                        draw_level_intervals=True)
        assert interval_texts(ax) == [
            '1 $\\sigma$: $\\mu$$\\in [-1.00, 1.00]$',
            '2 $\\sigma$: $\\mu$$\\in [-2.00, 2.00]$',
        ]

    def test_no_xlabel_leaves_no_literal_none(self, nll):
        ax = Likelihood1DPlot(nll).draw('mu', 'qmu',
                                        draw_level_intervals=True)
        texts = interval_texts(ax)
        assert texts and all('None' not in text for text in texts)

    def test_the_entry_moved_from_styles_to_config(self):
        assert 'level_interval' in Likelihood1DPlot.CONFIG
        assert 'level_interval' not in Likelihood1DPlot.STYLES
        # the number formatting is part of the interval label template
        assert 'decimal_place' not in Likelihood1DPlot.CONFIG['level_interval']

    def test_the_decimal_precision_lives_in_the_interval_template(self, nll):
        plot = Likelihood1DPlot(
            nll, label_map={'level_interval.interval': '[%(lo).3f, %(hi).3f]'})
        ax = plot.draw('mu', 'qmu', xlabel=r'$\mu$',
                       draw_level_intervals=True)
        assert interval_texts(ax)[0] == \
            '1 $\\sigma$: $\\mu$$\\in [-1.000, 1.000]$'

    def test_a_domain_scoped_interval_template(self, nll):
        plot = Likelihood1DPlot(
            {'A': nll},
            label_map={'A.level_interval.interval': '[%(lo).4f, %(hi).4f]'})
        ax = plot.draw('mu', 'qmu', xlabel=r'$\mu$',
                       draw_level_intervals=True)
        assert interval_texts(ax)[0] == \
            '1 $\\sigma$: $\\mu$$\\in [-1.0000, 1.0000]$'

    def test_the_separator_is_a_label_entry(self):
        # a W-shaped scan: qmu <= 1 on [-2, -1] and [1, 2], two ranges
        x = np.linspace(-3, 3, 241)
        wshape = pd.DataFrame({'mu': x, 'qmu': 4 * (np.abs(x) - 1.5) ** 2})
        plot = Likelihood1DPlot(
            wshape, label_map={'level_interval.separator': ' or '})
        ax = plot.draw('mu', 'qmu', xlabel=r'$\mu$',
                       draw_level_intervals=True)
        text = interval_texts(ax)[0]
        assert ' or ' in text and r'\cup' not in text

    def test_a_partial_config_override_keeps_the_rest(self, nll):
        plot = Likelihood1DPlot(nll, config={'level_interval': {'dy': 0.1}})
        ax = plot.draw('mu', 'qmu', xlabel=r'$\mu$',
                       draw_level_intervals=True)
        annotations = [t for t in ax.texts if r'\in' in t.get_text()]
        # the default loc (0.2, 0.4) still applies; the overridden dy
        # spaces the first line one step below it
        assert tuple(annotations[0].xy) == pytest.approx((0.2, 0.3))

    def test_a_domain_scoped_config_merges_over_the_global(self, nll):
        # a dotted config key is config_map shorthand: it scopes the option
        # to one dataset and merges over the global entry
        plot = Likelihood1DPlot(
            {'A': nll}, config={'A.level_interval': {'loc': (0.5, 0.8)}})
        ax = plot.draw('mu', 'qmu', xlabel=r'$\mu$',
                       draw_level_intervals=True)
        annotations = [t for t in ax.texts if r'\in' in t.get_text()]
        # the scoped loc applies; the default dy (0.05) is retained
        assert tuple(annotations[0].xy) == pytest.approx((0.5, 0.75))
