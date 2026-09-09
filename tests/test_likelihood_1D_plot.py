"""Tests for Likelihood1DPlot's level line, interval and state handling."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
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


class TestLevelLines:
    """The level lines and texts merge their level entries over the base
    'line' / 'text' entries through the styles getter; a user key that the
    draw site also derives lands on the copy instead of colliding as a
    duplicate kwarg."""

    @pytest.mark.parametrize('styles, expected_zorder', [
        pytest.param({}, 0, id='default'),
        pytest.param({'level_line': {'zorder': 5}}, 5, id='user-entry-wins'),
    ])
    def test_the_level_line_zorder(self, scan, styles, expected_zorder):
        """A level_line zorder entry replaces the derived default."""
        ax = Likelihood1DPlot(scan, styles=styles).draw('mu')
        assert any(c.get_zorder() == expected_zorder for c in ax.collections)

    def test_a_user_transform_does_not_collide(self, scan):
        plot = Likelihood1DPlot(
            scan, styles={'level_text': {'transform': IdentityTransform()}})
        ax = plot.draw('mu')
        # the derived blended transform always wins over a user entry
        assert ax.texts
        assert all(not isinstance(t.get_transform(), IdentityTransform)
                   for t in ax.texts)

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

    @pytest.mark.parametrize('draw_kwargs, thresholds, labels', [
        pytest.param({}, [1.0, 4.0], [r'1 $\sigma$', r'2 $\sigma$'],
                     id='default-sigma-levels'),
        pytest.param({'sigma_levels': (1,)}, [1.0], [r'1 $\sigma$'],
                     id='one-sigma-level'),
        pytest.param({'sigma_levels': None, 'confidence_levels': (0.95,)},
                     [3.8414588206941236], ['95% CL'], id='confidence-levels'),
        pytest.param({'sigma_levels': None}, [], [], id='no-levels'),
        pytest.param({'draw_level_lines': False}, [], [], id='lines-off'),
    ])
    def test_the_drawn_levels(self, scan, draw_kwargs, thresholds, labels):
        """sigma_levels and confidence_levels select the drawn thresholds and
        their texts; either may be dropped, as may the lines themselves."""
        ax = Likelihood1DPlot(scan).draw('mu', **draw_kwargs)
        level_lines = [c for c in ax.collections if len(c.get_linewidth())]
        drawn = sorted(c.get_segments()[0][0][1] for c in level_lines)
        assert drawn == pytest.approx(thresholds)
        assert [t.get_text() for t in ax.texts] == labels


def _scan(shift=0.0, curvature=1.0):
    """A parabolic likelihood scan: qmu = (curvature * (mu - shift))^2."""
    mu = np.linspace(-3.0, 3.0, 301)
    return pd.DataFrame({'mu': mu, 'qmu': (curvature * (mu - shift)) ** 2})


class TestLevelIntervals:
    """Confidence/sigma intervals stored per dataset."""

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

    def test_a_scan_never_crossing_a_level_stores_no_range(self):
        """A scan that stays below a level records the dataset with an empty
        range list rather than no entry at all."""
        flat = pd.DataFrame({'mu': np.linspace(-3.0, 3.0, 101),
                             'qmu': np.zeros(101)})
        plot = Likelihood1DPlot({'A': flat})
        plot.draw('mu', draw_level_intervals=True, xlabel='mu')
        assert list(plot.intervals_map) == ['A']
        assert len(np.asarray(plot.intervals_map['A']['1_sigma'])) == 0

    def test_get_bestfit_returns_the_scan_minimum(self):
        """get_bestfit reads the minimum of the scan it is handed."""
        plot = Likelihood1DPlot(_scan(shift=0.5))
        data = _scan(shift=0.5)
        x, y = plot.get_bestfit(data['mu'].values, data['qmu'].values)
        assert x == pytest.approx(0.5, abs=0.02)
        assert y == pytest.approx(0.0, abs=1e-3)


class TestYLabel:

    @pytest.mark.parametrize('draw_kwargs, expected', [
        pytest.param({}, r'$-2\Delta ln(L)$', id='signature-default'),
        pytest.param({'ylabel': 'Y'}, 'Y', id='explicit-parameter'),
    ])
    def test_the_ylabel(self, scan, draw_kwargs, expected):
        """draw() labels the y axis from its own signature default unless the
        call names one."""
        ax = Likelihood1DPlot(scan).draw('mu', **draw_kwargs)
        assert ax.get_ylabel() == expected


class TestLevelKeysAndLabels:

    @pytest.mark.parametrize('level, use_sigma, key, label', [
        pytest.param(1, True, '1_sigma', r'1 $\sigma$', id='one-sigma'),
        pytest.param(0.95, False, '0p95_CL', '95% CL', id='95-percent'),
    ])
    def test_the_default_key_and_label(self, scan, level, use_sigma, key,
                                       label):
        """A level takes its key from the level_key config templates and its
        label from the matching label map entry."""
        plot = Likelihood1DPlot(scan)
        assert plot.get_level_key(level, use_sigma=use_sigma) == key
        assert plot.get_level_label(level, use_sigma=use_sigma) == label

    def test_a_level_key_template_override_applies(self, scan):
        """A level_key config template renames the level keys."""
        plot = Likelihood1DPlot(
            scan, config={'level_key': {'sigma_level': 'sigma_{level_str}'}})
        assert plot.get_level_key(2, use_sigma=True) == 'sigma_2'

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

    @pytest.mark.parametrize('build, expected', [
        pytest.param(
            lambda nll: Likelihood1DPlot(
                nll,
                label_map={'level_interval.interval':
                           '[%(lo).3f, %(hi).3f]'}),
            '1 $\\sigma$: $\\mu$$\\in [-1.000, 1.000]$', id='global-template'),
        pytest.param(
            lambda nll: Likelihood1DPlot(
                {'A': nll},
                label_map={'A.level_interval.interval':
                           '[%(lo).4f, %(hi).4f]'}),
            '1 $\\sigma$: $\\mu$$\\in [-1.0000, 1.0000]$',
            id='dataset-scoped-template'),
    ])
    def test_the_interval_template_sets_the_precision(self, nll, build,
                                                      expected):
        """The number formatting is part of the interval label template, and a
        dotted key scopes that template to one dataset."""
        ax = build(nll).draw('mu', 'qmu', xlabel=r'$\mu$',
                             draw_level_intervals=True)
        assert interval_texts(ax)[0] == expected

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

    @pytest.mark.parametrize('build, expected_xy', [
        # the default loc (0.2, 0.4) still applies; the overridden dy spaces
        # the first line one step below it
        pytest.param(
            lambda nll: Likelihood1DPlot(
                nll, config={'level_interval': {'dy': 0.1}}),
            (0.2, 0.3), id='partial-global-override'),
        # a dotted config key is config_map shorthand: it scopes the option to
        # one dataset and merges over the global entry, so the default dy of
        # 0.05 is retained
        pytest.param(
            lambda nll: Likelihood1DPlot(
                {'A': nll}, config={'A.level_interval': {'loc': (0.5, 0.8)}}),
            (0.5, 0.75), id='dataset-scoped-override'),
    ])
    def test_the_block_placement_merges_over_the_defaults(self, nll, build,
                                                          expected_xy):
        """A partial or dataset-scoped level_interval config merges over the
        default placement rather than replacing it."""
        ax = build(nll).draw('mu', 'qmu', xlabel=r'$\mu$',
                             draw_level_intervals=True)
        annotations = [t for t in ax.texts if r'\in' in t.get_text()]
        assert tuple(annotations[0].xy) == pytest.approx(expected_xy)
