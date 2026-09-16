"""Tests for UpperLimit2DPlot's dataset-scoped band styling."""
import copy
import re

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.text import Annotation

from quickstats.plots import UpperLimit2DPlot
from tests.helpers import legend_texts


def make_limits(n=9, offset=0.0):
    x = np.linspace(1, 5, n)
    return pd.DataFrame({'m': x, '-2': x - 2 + offset, '-1': x - 1 + offset,
                         '0': x + offset, '1': x + 1 + offset,
                         '2': x + 2 + offset, 'obs': x + 0.5 + offset})


def make_named_limits(count):
    """A mapping of `count` offset limit tables, keyed 'd1' upwards."""
    return {f'd{i}': make_limits(offset=0.5 * i) for i in range(1, count + 1)}


def make_crossing_limits():
    """Limit curves crossing the mu=1 theory line between grid samples."""
    x = np.linspace(0.5, 5, 10)
    return pd.DataFrame({'m': x, '0': 2.03 / x, '-1': 1.6 / x, '1': 2.4 / x,
                         '-2': 1.2 / x, '2': 2.8 / x, 'obs': 2.13 / x})


def make_bounded_limits():
    """Limit curves dipping under the mu=1 theory line between two crossings,
    so the allowed range is bounded at both ends."""
    x = np.linspace(1, 5, 17)
    expected = 0.5 + 0.5 * (x - 3.0) ** 2
    return pd.DataFrame({'m': x, '0': expected, '-1': expected * 0.9,
                         '1': expected * 1.1, '-2': expected * 0.8,
                         '2': expected * 1.2, 'obs': expected * 1.02})


@pytest.fixture
def limits():
    return make_limits()


def band_by_label(plot, label):
    for collection in plot.axes[0].collections:
        if collection.get_label() == label:
            return collection
    raise AssertionError(f'no band labeled {label!r}')


ONE_SIGMA = r'Expected limit $\pm 1\sigma$'
TWO_SIGMA = r'Expected limit $\pm 2\sigma$'


class TestSingleDataset:

    def test_bands_take_no_hatch(self, limits):
        plot = UpperLimit2DPlot(limits)
        plot.draw('m')
        assert band_by_label(plot, ONE_SIGMA).get_hatch() is None

    def test_band_key_styles_the_band(self, limits):
        # the un-scoped key reaches the band of a lone dataset
        plot = UpperLimit2DPlot(
            limits, styles={'1sigma.fill_between': {'hatch': 'oo'}})
        plot.draw('m')
        assert band_by_label(plot, ONE_SIGMA).get_hatch() == 'oo'
        assert band_by_label(plot, TWO_SIGMA).get_hatch() is None

    def test_base_entry_styles_every_band(self, limits):
        plot = UpperLimit2DPlot(limits, styles={'fill_between': {'hatch': 'xx'}})
        plot.draw('m')
        assert band_by_label(plot, ONE_SIGMA).get_hatch() == 'xx'
        assert band_by_label(plot, TWO_SIGMA).get_hatch() == 'xx'

    def test_color_map_sets_the_facecolor(self, limits):
        plot = UpperLimit2DPlot(limits, color_map={'2sigma': 'red'})
        plot.draw('m')
        facecolor = band_by_label(plot, TWO_SIGMA).get_facecolor()[0]
        assert tuple(facecolor[:3]) == (1.0, 0.0, 0.0)

    def test_styles_map_option_reaches_the_band(self, limits):
        plot = UpperLimit2DPlot(
            limits, styles_map={'1sigma': {'fill_between': {'hatch': 'oo'}}})
        plot.draw('m')
        assert band_by_label(plot, ONE_SIGMA).get_hatch() == 'oo'


class TestDatasetMapping:
    """Dict-form data maps dataset names to frames: each key is its
    dataset's styling domain and draw(datasets=...) selects and orders."""

    @pytest.fixture
    def plot(self, limits):
        return UpperLimit2DPlot({'nominal': limits,
                                 'run2': make_limits(offset=1.5)})

    def test_legend_keys_are_dataset_scoped(self, plot):
        plot.draw('m', datasets=['nominal', 'run2'])
        assert 'nominal.expected' in plot.handles
        assert 'run2.expected' in plot.handles

    def test_a_subset_draws_only_named_datasets(self, plot):
        plot.draw('m', datasets=['run2'])
        assert 'run2.expected' in plot.handles
        assert 'nominal.expected' not in plot.handles

    def test_dataset_scoped_key_styles_one_band(self, plot):
        plot.styles['run2.1sigma.fill_between'] = {'hatch': 'oo'}
        plot.draw('m', datasets=['nominal', 'run2'], draw_errorband=True)
        hatches = [c.get_hatch() for c in plot.axes[0].collections]
        assert hatches.count('oo') == 1

    def test_band_key_reaches_every_dataset(self, limits):
        # a bare '<key>' entry addresses that band under every dataset
        # scope: the cascade visits it as the suffix of '<dataset>.<key>'
        plot = UpperLimit2DPlot(
            {'a': limits, 'b': make_limits(offset=1.5)},
            styles={'1sigma.fill_between': {'alpha': 0.3}})
        plot.draw('m', datasets=['a', 'b'], draw_errorband=True)
        alphas = [c.get_alpha() for c in plot.axes[0].collections
                  if c.get_label() == ONE_SIGMA]
        assert alphas == [0.3, 0.3]

    def test_a_position_outranks_a_bare_entry_for_what_it_sets(self, limits):
        # the tiers are: bare key, then the drawing position, then the
        # dataset by name. A bare entry setting an option a position also
        # sets reaches the first dataset only — the later positions are
        # what tells the datasets apart, so they keep it
        plot = UpperLimit2DPlot(
            {'a': limits, 'b': make_limits(offset=1.5)},
            styles={'1sigma.fill_between': {'linewidth': 3}})
        plot.draw('m', datasets=['a', 'b'], draw_errorband=True)
        widths = [c.get_linewidth()[0] for c in plot.axes[0].collections
                  if c.get_label() == ONE_SIGMA]
        assert widths == [3.0, 0.8]
        # naming the dataset is what takes it back
        plot = UpperLimit2DPlot(
            {'a': limits, 'b': make_limits(offset=1.5)},
            styles={'1sigma.fill_between': {'linewidth': 3},
                    'b.1sigma.fill_between': {'linewidth': 3}})
        plot.draw('m', datasets=['a', 'b'], draw_errorband=True)
        widths = [c.get_linewidth()[0] for c in plot.axes[0].collections
                  if c.get_label() == ONE_SIGMA]
        assert widths == [3.0, 3.0]

    def test_scoped_color_overrides_the_standard_one(self, plot):
        plot.color_map['run2.2sigma'] = 'purple'
        plot.draw('m', datasets=['nominal', 'run2'], draw_errorband=True)
        facecolors = [to_hex(c.get_facecolor()[0])
                      for c in plot.axes[0].collections
                      if c.get_label() == TWO_SIGMA]
        # the scoped entry, not merely the positional default, is what the
        # second band takes
        assert facecolors == [to_hex('#FDC536'), to_hex('purple')]

    def test_a_standard_key_override_reaches_the_first_dataset(self, limits):
        # the first position is left to the standard keys, so overriding one
        # still reaches the dataset drawn there
        plot = UpperLimit2DPlot(
            {'a': limits, 'b': make_limits(offset=1.5)},
            color_map={'observed': 'red', 'expected': 'red',
                       '2sigma': '#FFFF00', '1sigma': '#00FF00'})
        plot.draw('m', datasets=['a', 'b'], draw_errorband=True)
        ax = plot.axes[0]
        assert [to_hex(line.get_color()) for line in ax.lines[:2]] == \
            [to_hex('red')] * 2
        assert [to_hex(c.get_facecolor()[0]) for c in ax.collections[:2]] == \
            [to_hex('#FFFF00'), to_hex('#00FF00')]
        # while the second dataset still takes the colors of its position
        assert to_hex(ax.lines[2].get_color()) == to_hex('#5790FC')

    def test_a_bare_style_entry_reaches_the_first_dataset(self, limits):
        plot = UpperLimit2DPlot(
            {'a': limits, 'b': make_limits(offset=1.5)},
            styles={'observed.plot': {'marker': 'v'}})
        plot.draw('m', datasets=['a', 'b'])
        assert plot.axes[0].lines[0].get_marker() == 'v'

    @pytest.mark.parametrize('color', ['k', 'black', '#000000'])
    def test_a_dataset_entry_asking_for_the_standard_value_is_kept(
            self, limits, color):
        # the position steps aside for an entry that names the dataset,
        # whatever value that entry asks for — including the one the
        # standard key already carries
        plot = UpperLimit2DPlot({'a': limits, 'b': make_limits(offset=1.5)},
                                color_map={'b.observed': color})
        plot.draw('m', datasets=['a', 'b'])
        assert to_hex(plot.axes[0].lines[2].get_color()) == to_hex('k')

    def test_a_dataset_style_asking_for_the_standard_value_is_kept(self, limits):
        plot = UpperLimit2DPlot({'a': limits, 'b': make_limits(offset=1.5)},
                                styles={'b.observed.plot': {'marker': 'o'}})
        plot.draw('m', datasets=['a', 'b'])
        assert plot.axes[0].lines[2].get_marker() == 'o'

    def test_the_first_position_is_addressable(self, limits):
        plot = UpperLimit2DPlot({'a': limits, 'b': make_limits(offset=1.5)},
                                color_map={'dataset_1.observed': 'orange'})
        plot.draw('m', datasets=['a', 'b'])
        assert to_hex(plot.axes[0].lines[0].get_color()) == to_hex('orange')

    def test_datasets_take_distinct_colors_by_position(self, plot):
        # the second dataset drawn takes the 'dataset_2' colors, so an
        # overlay is readable without any user configuration
        plot.draw('m', datasets=['nominal', 'run2'])
        colors = [to_hex(line.get_color()) for line in plot.axes[0].lines]
        assert colors[:2] == [to_hex('k')] * 2
        assert colors[2:] == [to_hex('#5790FC')] * 2

    def test_positions_differ_by_more_than_color(self, plot):
        # the marker and dash pattern carry the same distinction, so it
        # survives in greyscale and for a colorblind reader
        plot.draw('m', datasets=['nominal', 'run2'])
        observed = [plot.axes[0].lines[0], plot.axes[0].lines[2]]
        assert [line.get_marker() for line in observed] == ['o', 's']

    def test_bands_belong_to_the_first_dataset(self, plot):
        # stacked pale fills stop being told apart, so a comparison draws
        # the bands of its first dataset only
        plot.draw('m', datasets=['nominal', 'run2'])
        assert len(plot.axes[0].collections) == 2

    def test_bands_are_drawn_for_every_dataset_when_asked(self, plot):
        plot.draw('m', datasets=['nominal', 'run2'], draw_errorband=True)
        collections = plot.axes[0].collections
        assert len(collections) == 4
        # the bands that would otherwise be indistinguishable come out
        # outlined and hatched, beneath the first dataset's
        assert collections[2].get_hatch() == '///'
        assert collections[2].get_zorder() < collections[0].get_zorder()
        assert to_hex(collections[2].get_edgecolor()[0]) == to_hex('#5790FC')

    def test_draw_single_data_takes_a_position_on_its_own(self, limits):
        # the public method carries the position too, so it must not depend
        # on state that only draw sets up
        plot = UpperLimit2DPlot(limits)
        ax = plot.draw_frame()
        plot.draw_single_data(ax, limits, column='m', index=3)
        assert ax.lines

    def test_three_datasets_take_three_identities(self, limits):
        plot = UpperLimit2DPlot({'a': limits, 'b': make_limits(offset=1.5),
                                 'c': make_limits(offset=2.0)})
        plot.draw('m', datasets=['a', 'b', 'c'])
        lines = plot.axes[0].lines
        assert [to_hex(line.get_color()) for line in lines] == \
            [to_hex('k')] * 2 + [to_hex('#5790FC')] * 2 + [to_hex('#7A21DD')] * 2
        assert [lines[i].get_marker() for i in (0, 2, 4)] == ['o', 's', '^']
        assert lines[5].get_linestyle() == '-.'

    def test_a_lone_dataset_keeps_its_bands(self, limits):
        plot = UpperLimit2DPlot(limits)
        plot.draw('m')
        assert len(plot.axes[0].collections) == 2

    def test_a_positional_entry_recolors_that_position(self, plot):
        plot.color_map['dataset_2.2sigma'] = '#00FF00'
        plot.draw('m', datasets=['nominal', 'run2'], draw_errorband=True)
        facecolors = [to_hex(c.get_facecolor()[0]) for c in
                      plot.axes[0].collections if c.get_label() == TWO_SIGMA]
        assert to_hex('#00FF00') in facecolors

    def test_a_positional_style_entry_restyles_that_position(self, limits):
        plot = UpperLimit2DPlot(
            {'a': limits, 'b': make_limits(offset=1.5)},
            styles={'dataset_2.observed.plot': {'marker': 'X'}})
        plot.draw('m', datasets=['a', 'b'])
        assert plot.axes[0].lines[2].get_marker() == 'X'

    def test_a_dataset_name_wins_over_its_positional_entry(self, plot):
        plot.color_map['dataset_2.2sigma'] = '#00FF00'
        plot.color_map['run2.2sigma'] = '#0000FF'
        plot.draw('m', datasets=['nominal', 'run2'], draw_errorband=True)
        facecolors = [to_hex(c.get_facecolor()[0]) for c in
                      plot.axes[0].collections if c.get_label() == TWO_SIGMA]
        assert to_hex('#0000FF') in facecolors
        assert to_hex('#00FF00') not in facecolors

    def test_a_dataset_style_wins_over_its_positional_entry(self, limits):
        plot = UpperLimit2DPlot(
            {'a': limits, 'b': make_limits(offset=1.5)},
            styles={'b.observed.plot': {'marker': 'D'}})
        plot.draw('m', datasets=['a', 'b'])
        line = plot.axes[0].lines[2]
        assert line.get_marker() == 'D'
        # the colors of the position it does not name still apply
        assert to_hex(line.get_color()) == to_hex('#5790FC')

    def test_a_dataset_named_like_a_position_is_refused(self, limits):
        with pytest.raises(ValueError, match='is reserved by the name shape'):
            UpperLimit2DPlot({'dataset_2': limits,
                              'other': make_limits(offset=1.5)})

    def test_the_default_legend_shows_each_entry_once(self, plot):
        # the first drawn dataset provides the global handles, so a
        # comparison's default legend carries no duplicate entries
        plot.draw('m', datasets=['nominal', 'run2'])
        _, labels = plot.get_legend_handles_labels()
        assert labels == ['Observed limit (95% CL)',
                          'Expected limit (95% CL)',
                          r'Expected limit $\pm 1\sigma$',
                          r'Expected limit $\pm 2\sigma$']

    def test_a_scoped_label_names_one_dataset(self, plot):
        # the per-dataset entries appear through an explicit legend order
        plot.label_map['run2.expected'] = 'Run 2 expected'
        plot.draw('m', datasets=['nominal', 'run2'],
                  legend_order=['expected', 'run2.expected'])
        _, labels = plot.get_legend_handles_labels()
        assert labels == ['Expected limit (95% CL)', 'Run 2 expected']

    @pytest.mark.parametrize('order', [['nominal', 'run2'],
                                       ['run2', 'nominal']])
    def test_selection_order_sets_registration_order(self, limits, order):
        plot = UpperLimit2DPlot({'nominal': limits,
                                 'run2': make_limits(offset=1.5)})
        plot.draw('m', datasets=order)
        # the dataset-scoped handle keys group by dataset, in the
        # selection order; the interleaved bare keys are the global
        # handles the first dataset provides
        grouping = []
        for key in plot.handles:
            if '.' not in key:
                continue
            dataset = key.split('.')[0]
            if not grouping or grouping[-1] != dataset:
                grouping.append(dataset)
        assert grouping == order

    def test_legend_order_takes_dataset_scoped_names(self, plot):
        plot.label_map['nominal.expected'] = 'Nominal expected'
        plot.label_map['run2.expected'] = 'Run 2 expected'
        plot.draw('m', datasets=['nominal', 'run2'],
                  legend_order=['run2.expected', 'nominal.expected'])
        _, labels = plot.get_legend_handles_labels()
        assert labels == ['Run 2 expected', 'Nominal expected']

    def test_a_single_entry_dict_stays_dataset_scoped(self, limits):
        # a lone named dataset is still a named dataset: its keys carry
        # the dataset scope, and the bare key is the global handle it
        # provides as the first (only) dataset drawn
        plot = UpperLimit2DPlot({'a': limits})
        plot.draw('m', datasets=['a'])
        assert 'a.expected' in plot.handles
        assert plot.get_handle('expected') is plot.get_handle('a.expected')


class TestPositionOverflow:
    """The class colors positions two and three; a dataset drawn past them
    would take the first dataset's colors, which is what the positions
    exist to prevent."""

    REPEATED = 'repeat the colors of the first'

    @pytest.mark.parametrize('build, datasets, warned, mentions', [
        pytest.param(lambda: make_named_limits(4), ['d1', 'd2', 'd3', 'd4'],
                     True, 'dataset_4.expected', id='past-the-last-position'),
        pytest.param(lambda: make_named_limits(3), ['d1', 'd2', 'd3'],
                     False, None, id='within-the-colored-positions'),
        pytest.param(make_limits, None, False, None, id='lone-dataset'),
    ])
    def test_only_an_uncolored_overflow_position_warns(
            self, capsys, build, datasets, warned, mentions):
        """A dataset drawn past the colored positions warns, naming the key
        whose color it repeats; anything within them is silent."""
        plot = UpperLimit2DPlot(build())
        options = {} if datasets is None else {'datasets': datasets}
        plot.draw('m', **options)
        printed = capsys.readouterr().out
        assert (self.REPEATED in printed) is warned
        if mentions is not None:
            assert mentions in printed

    @pytest.mark.parametrize('keys', [
        pytest.param(('d4.expected', 'd4.observed'), id='colored-by-name'),
        pytest.param(('dataset_4.expected', 'dataset_4.observed'),
                     id='colored-by-position'),
    ])
    def test_coloring_the_overflow_position_silences_it(self, capsys, keys):
        """The caller told the overflow dataset apart, by name or by position,
        so there is nothing left to say."""
        data = make_named_limits(4)
        plot = UpperLimit2DPlot(data)
        for key in keys:
            plot.color_map[key] = 'green'
        plot.draw('m', datasets=list(data))
        assert self.REPEATED not in capsys.readouterr().out


class TestScanValueResolution:
    """The scan values come from the column named per draw: cast to float
    and drawn sorted along it."""

    def test_an_unknown_column_raises_naming_the_known_ones(self, limits):
        plot = UpperLimit2DPlot(limits)
        with pytest.raises(ValueError, match="'nope' not found"):
            plot.draw('nope')

    def test_unsorted_input_draws_sorted_curves(self, limits):
        shuffled = limits.sample(frac=1.0, random_state=1)
        plot = UpperLimit2DPlot(shuffled)
        ax = plot.draw('m')
        xdata = np.asarray(ax.lines[0].get_xdata(), dtype=float)
        assert (np.diff(xdata) > 0).all()


class TestScanValueTypes:

    def test_numeric_strings_are_read_as_scan_values(self, limits):
        """A scan column of numeric strings is cast to float, so it draws the
        curve the numeric column draws."""
        frame = limits.copy()
        frame['m'] = [str(value) for value in frame['m']]
        ax = UpperLimit2DPlot(frame).draw('m')
        xdata = np.asarray(ax.lines[0].get_xdata(), dtype=float)
        assert xdata.tolist() == limits['m'].tolist()

    def test_a_non_numeric_scan_value_names_the_column_and_the_value(self, limits):
        """A scan column that cannot be cast raises naming the column and the
        offending values, not the bare cast failure."""
        frame = limits.copy()
        frame['m'] = ['a'] * len(frame)
        with pytest.raises(
                ValueError,
                match=r"scan-parameter column 'm' must hold numbers") as excinfo:
            UpperLimit2DPlot(frame).draw('m')
        assert "'a'" in str(excinfo.value)


class TestTheoryCurveSpan:
    """The auto-added theory curve spans the drawn datasets' scan range."""

    @staticmethod
    def _frame(x):
        return pd.DataFrame({'m': x, '0': 2.0 / x, '-1': 1.6 / x,
                             '1': 2.4 / x, '-2': 1.2 / x, '2': 2.8 / x,
                             'obs': 2.1 / x})

    @pytest.fixture
    def plot(self):
        return UpperLimit2DPlot(
            {'a': self._frame(np.linspace(1, 3, 5)),
             'b': self._frame(np.linspace(2, 8, 5))},
            theory_func=lambda v: v * 2)

    def test_the_span_is_the_union_of_the_drawn_ranges(self, plot):
        plot.draw('m', datasets=['a', 'b'], draw_theory_curve=True)
        curve = plot._artists['curve']
        assert min(curve.graph.x) == pytest.approx(1.0)
        assert max(curve.graph.x) == pytest.approx(8.0)

    def test_the_span_follows_a_subset_selection(self, plot):
        plot.draw('m', datasets=['a'], draw_theory_curve=True)
        curve = plot._artists['curve']
        assert min(curve.graph.x) == pytest.approx(1.0)
        assert max(curve.graph.x) == pytest.approx(3.0)


class TestTheoryCurve:
    """The theory curve is sampled as the configuration asks, and is drawn
    only while a theory function is set."""

    @pytest.mark.parametrize('granularity, points', [(1000, 1001), (25, 26)])
    def test_theory_granularity_sets_the_curve_sampling(
            self, limits, granularity, points):
        """config['theory_granularity'] is the number of intervals the curve
        is sampled over."""
        plot = UpperLimit2DPlot(limits, theory_func=lambda v: v * 2,
                                config={'theory_granularity': granularity})
        plot.draw('m', draw_theory_curve=True)
        assert plot._artists['curve'].graph.size == points

    def test_clearing_the_theory_function_draws_no_curve(self, limits):
        """set_theory_function(None) leaves draw_theory_curve=True with
        nothing to draw, rather than raising."""
        plot = UpperLimit2DPlot(limits, theory_func=lambda v: v * 2)
        plot.set_theory_function(None)
        assert plot.theory_func is None
        ax = plot.draw('m', draw_theory_curve=True)
        assert 'curve' not in plot._artists
        assert 'Theory prediction' not in [text.get_text() for text
                                           in ax.get_legend().get_texts()]


class TestDatasetSelection:
    """What the dataset selection and the per-dataset draw flags accept, and
    what they refuse before anything is drawn."""

    @pytest.mark.parametrize('build, draw_options, exception, match', [
        pytest.param(lambda: UpperLimit2DPlot({'a': make_limits()}),
                     {'datasets': ['a'], 'draw_observed': {'b': False}},
                     ValueError, 'not drawn', id='flag-names-an-undrawn-dataset'),
        pytest.param(lambda: UpperLimit2DPlot(make_limits()),
                     {'draw_observed': {'a': False}}, ValueError, 'plain value',
                     id='dict-flag-with-single-frame'),
        pytest.param(lambda: UpperLimit2DPlot({'a': make_limits()}),
                     {'datasets': []}, ValueError, 'at least one dataset',
                     id='empty-selection'),
        pytest.param(lambda: UpperLimit2DPlot({'a': make_limits()}),
                     {'datasets': 'a'}, TypeError, 'wrap the name',
                     id='bare-string-selection'),
    ])
    def test_a_bad_selection_raises(self, build, draw_options, exception, match):
        """A selection or a per-dataset flag naming what cannot be drawn is
        refused, with a message that says which."""
        with pytest.raises(exception, match=match):
            build().draw('m', **draw_options)

    def test_per_dataset_flags_resolve(self, limits):
        plot = UpperLimit2DPlot({'a': limits, 'b': make_limits(offset=1.5)})
        plot.draw('m', datasets=['a', 'b'], draw_observed={'b': False})
        assert 'a.observed' in plot.handles
        assert 'b.observed' not in plot.handles

    def test_a_refused_draw_opens_no_figure(self, limits):
        import matplotlib.pyplot as plt
        open_before = set(plt.get_fignums())
        with pytest.raises(ValueError):
            UpperLimit2DPlot({'a': limits}).draw('m')
        assert set(plt.get_fignums()) == open_before

    def test_a_redraw_with_a_new_selection_drops_the_old_datasets(self, limits):
        plot = UpperLimit2DPlot({'a': limits, 'b': make_limits(offset=1.5)})
        plot.draw('m', datasets=['a', 'b'])
        plot.draw('m', datasets=['b'])
        assert 'b.expected' in plot.handles
        assert not any(key.startswith('a.') for key in plot.handles)

    def test_scale_theory_dict_form_scales_one_dataset(self, limits):
        plot = UpperLimit2DPlot({'a': limits, 'b': limits},
                                theory_func=lambda v: np.full_like(v, 5.0))
        ax = plot.draw('m', datasets=['a', 'b'], scale_theory={'b': True},
                       draw_observed=False, draw_errorband=False)
        tops = sorted(max(line.get_ydata()) for line in ax.lines)
        assert tops[1] == pytest.approx(5 * tops[0])


class TestDrawFlags:

    def test_draw_expected_false_leaves_the_expected_curve_out(self, limits):
        """draw_expected=False drops the expected curve and its handle,
        keeping the observed limit and the bands."""
        plot = UpperLimit2DPlot(limits)
        ax = plot.draw('m', draw_expected=False)
        assert list(plot.handles) == ['observed', '1sigma', '2sigma']
        assert len(ax.lines) == 1


class TestAxisScales:

    @pytest.mark.parametrize('draw_options, xscale, yscale', [
        pytest.param({}, 'linear', 'linear', id='default'),
        pytest.param({'logx': True}, 'log', 'linear', id='logx'),
        pytest.param({'logy': True}, 'linear', 'log', id='logy'),
        pytest.param({'logx': True, 'logy': True}, 'log', 'log', id='both'),
    ])
    def test_the_log_flags_set_the_axis_scales(self, limits, draw_options,
                                               xscale, yscale):
        """logx and logy each set the scale of the axis it names."""
        ax = UpperLimit2DPlot(limits).draw('m', **draw_options)
        assert (ax.get_xscale(), ax.get_yscale()) == (xscale, yscale)


class TestDatasetNames:
    """Dataset keys and artist names share one namespace, and a refused
    intake leaves the loaded data as it was."""

    def test_a_dataset_and_curve_may_not_share_a_name(self, limits):
        plot = UpperLimit2DPlot({'run2': limits}, theory_func=lambda v: v * 2)
        x = np.linspace(1, 5, 5)
        with pytest.raises(ValueError, match='both as a'):
            plot.add_curve(x, x * 2, name='run2')

    def test_a_reload_clashing_with_a_curve_name_rolls_back(self, limits):
        plot = UpperLimit2DPlot({'a': limits}, theory_func=lambda v: v * 2)
        x = np.linspace(1, 5, 5)
        plot.add_curve(x, x * 2, name='run2')
        with pytest.raises(ValueError, match='both as a'):
            plot.load_data({'run2': limits})
        assert list(plot.data) == ['a']


class TestReservedNames:
    """The standard keys are the class's own vocabulary: neither a dataset
    key nor an added artist may spell one."""

    X = np.linspace(1, 5, 5)

    @pytest.mark.parametrize('name, match', [
        pytest.param('expected', 'is reserved', id='dataset-expected'),
        pytest.param('a.b', 'scope separator', id='dataset-dotted'),
    ])
    def test_a_dataset_key_failing_the_grammar_is_refused(self, limits, name,
                                                          match):
        """A dataset key is refused on intake if it spells a standard key or
        carries the scope separator."""
        with pytest.raises(ValueError, match=match):
            UpperLimit2DPlot({name: limits})

    @pytest.mark.parametrize('name', ['expected', 'observed', '1sigma', '2sigma'])
    @pytest.mark.parametrize('add', ['curve', 'highlight'])
    def test_an_artist_named_after_the_vocabulary_is_refused(self, limits, add,
                                                             name):
        """An added curve or highlight may not take a standard key's name."""
        plot = UpperLimit2DPlot(limits, theory_func=lambda v: v * 2)
        with pytest.raises(ValueError, match='is reserved'):
            if add == 'curve':
                plot.add_curve(self.X, self.X * 2, name=name)
            else:
                plot.add_highlight(2.0, 3.0, name=name)


class TestReservedVocabulary:
    """A curve's or highlight's name becomes its own styles domain, so the
    names left available are the ones no standard key spells."""

    @pytest.fixture
    def plot(self, limits):
        return UpperLimit2DPlot(limits, theory_func=lambda v: v * 2)

    X = np.linspace(1, 5, 5)

    def test_an_ordinary_name_is_accepted(self, plot):
        plot.add_curve(self.X, self.X * 2, name='run2')
        assert 'run2' in plot._artists

    def test_the_class_defaults_are_not_reserved(self, plot):
        # 'curve' and 'highlight' are each an artist kind AND the default name
        # of that artist, so reserving either would reject the class's own call
        plot.add_curve(self.X, self.X * 2)
        plot.add_highlight(2.0, 3.0)
        assert list(plot._artists) == ['curve', 'highlight']


class TestHighlight:
    """add_highlight marks one point and gives it a legend entry."""

    def test_a_highlight_draws_a_marked_point_with_its_label(self, limits):
        plot = UpperLimit2DPlot(limits)
        plot.add_highlight(2.0, 3.0)
        ax = plot.draw('m')
        stars = [line for line in ax.lines if line.get_marker() == '*']
        assert len(stars) == 1
        assert (list(stars[0].get_xdata()),
                list(stars[0].get_ydata())) == ([2.0], [3.0])
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert labels[-1] == 'SM prediction'

    def test_a_named_highlight_takes_its_own_label(self, limits):
        plot = UpperLimit2DPlot(limits)
        plot.add_highlight(2.0, 3.0, label='My SM', name='sm')
        ax = plot.draw('m')
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert 'My SM' in labels


class TestOffsetErrorBands:
    """add_curve and the theory 4-tuple accept offsets from the curve as an
    alternative to the default absolute band-edge positions."""

    X = np.linspace(1, 5, 5)
    FILL = {'facecolor': '#123456'}

    @staticmethod
    def _band_y(plot):
        import matplotlib.colors as mcolors
        for collection in plot.axes[0].collections:
            facecolors = collection.get_facecolor()
            if len(facecolors) and mcolors.to_hex(facecolors[0]) == '#123456':
                return collection.get_paths()[0].vertices[:, 1]
        raise AssertionError('no curve band with the probe facecolor')

    @pytest.mark.parametrize('source, styles, draw_options, low, high', [
        pytest.param('add_curve-absolute', {}, {}, 0.0, 6.0,
                     id='add_curve-absolute'),
        pytest.param('add_curve-offset', {}, {}, 0.75, 5.5,
                     id='add_curve-offset'),
        pytest.param('theory-offset', {'curve.fill_between': dict(FILL)},
                     {'draw_theory_curve': True}, 0.75, 5.5, id='theory-offset'),
    ])
    def test_the_band_edges_follow_the_offset_mode(self, limits, source, styles,
                                                   draw_options, low, high):
        """yerrlo and yerrhi are absolute edge positions unless offset_error
        says they are distances from the curve."""
        plot = UpperLimit2DPlot(limits, styles=styles)
        if source == 'add_curve-absolute':
            plot.add_curve(self.X, self.X, yerrlo=self.X - 1.0,
                           yerrhi=self.X + 1.0, fill_styles=self.FILL)
        elif source == 'add_curve-offset':
            plot.add_curve(self.X, self.X, yerrlo=np.full(5, 0.25),
                           yerrhi=np.full(5, 0.5), offset_error=True,
                           fill_styles=self.FILL)
        else:
            plot.set_theory_function(
                lambda x: (x, x, np.full_like(x, 0.25), np.full_like(x, 0.5)),
                offset_error=True,
            )
        plot.draw('m', **draw_options)
        ys = self._band_y(plot)
        assert ys.min() == pytest.approx(low)
        assert ys.max() == pytest.approx(high)


class TestTheDefectsTheRejectionCloses:

    @pytest.fixture
    def plot(self, limits):
        return UpperLimit2DPlot(limits, theory_func=lambda v: v * 2)

    X = np.linspace(1, 5, 5)

    def test_a_curve_named_after_a_limit_line_took_its_styles(self, plot):
        # the curve resolved 'observed.plot' (black, solid, lw 1) and the
        # observed limit's label, instead of its own darkpink band color
        styles = plot.get_target_styles('plot', 'observed')
        assert styles['label'] == 'Observed limit (95% CL)'
        assert styles['color'] == 'k'
        neutral = plot.get_target_styles('plot', 'run2')
        assert 'label' not in neutral and 'color' not in neutral


class TestNoMutation:

    @pytest.mark.parametrize('build, draw_options, attribute', [
        pytest.param(lambda limits: UpperLimit2DPlot(
                         {'a': limits, 'b': make_limits(offset=1.5)}),
                     {'datasets': ['a', 'b']}, 'STYLES', id='styles'),
        pytest.param(lambda limits: UpperLimit2DPlot(
                         {'a': limits, 'b': make_limits(offset=1.5)},
                         color_map={'b.2sigma': 'purple'}),
                     {'datasets': ['a', 'b']}, 'COLOR_MAP', id='color-map'),
        pytest.param(lambda limits: UpperLimit2DPlot(
                         make_crossing_limits(),
                         config={'interval_options': {'dy': 0.08}}),
                     {'xlabel': 'm', 'draw_interval': True, 'draw_length': True},
                     'CONFIG', id='config'),
    ])
    def test_a_draw_leaves_the_class_dicts_untouched(
            self, limits, build, draw_options, attribute):
        """A user option reaches the instance store; it never writes back into
        the class dictionary the next plot starts from."""
        before = copy.deepcopy(getattr(UpperLimit2DPlot, attribute))
        plot = build(limits)
        plot.draw('m', **draw_options)
        plot.draw('m', **draw_options)
        assert getattr(UpperLimit2DPlot, attribute) == before


class TestStyleCollisions:

    @pytest.mark.parametrize('key', ['hatch', 'alpha', 'facecolor', 'label'])
    def test_a_derived_key_in_user_styles_does_not_collide(self, limits, key):
        value = {'hatch': 'oo', 'alpha': 0.4, 'facecolor': 'red',
                 'label': 'mine'}[key]
        plot = UpperLimit2DPlot({'a': limits, 'b': make_limits(offset=1.5)},
                                styles={'fill_between': {key: value}})
        plot.draw('m', datasets=['a', 'b'])

    def test_a_user_annotate_xycoords_does_not_collide_and_wins(self, limits):
        plot = UpperLimit2DPlot(limits,
                                styles={'annotate': {'xycoords': 'data'}})
        ax = plot.draw('m', xlabel='x', draw_interval=True)
        annotations = [t for t in ax.texts if isinstance(t, Annotation)]
        assert annotations
        assert all(a.xycoords == 'data' for a in annotations)

    def test_the_constraint_defaults_to_axes_fraction(self, limits):
        plot = UpperLimit2DPlot(limits)
        ax = plot.draw('m', xlabel='x', draw_interval=True)
        annotations = [t for t in ax.texts if isinstance(t, Annotation)]
        assert annotations
        assert all(a.xycoords == 'axes fraction' for a in annotations)


class TestColumnMap:
    """The value columns are read through column_map, so a renamed frame
    draws what the default-named one draws."""

    # every column renamed, and the map that names them back
    RENAMES = {'-2': 'lo95', '-1': 'lo68', '0': 'med',
               '1': 'hi68', '2': 'hi95', 'obs': 'data'}
    COLUMN_MAP = {'expected': 'med', 'observed': 'data',
                  '1sigma': ('lo68', 'hi68'), '2sigma': ('lo95', 'hi95')}

    @staticmethod
    def _line_ys(ax):
        return sorted(tuple(np.round(line.get_ydata(), 9)) for line in ax.lines)

    def test_a_renamed_frame_draws_identically(self, limits):
        """The mapped columns are read: a fully renamed frame renders the same
        limit lines as the default-named one. The y-values are captured off
        each returned axes before the next draw, since a later draw resets the
        shared figure state."""
        default_ax = UpperLimit2DPlot(limits).draw('m',
            draw_errorband=True, draw_observed=True, draw_expected=True)
        default_ys = self._line_ys(default_ax)
        renamed_ax = UpperLimit2DPlot(
            limits.rename(columns=self.RENAMES), column_map=self.COLUMN_MAP).draw('m',
            draw_errorband=True, draw_observed=True, draw_expected=True)
        assert self._line_ys(renamed_ax) == default_ys

    def test_the_band_reads_the_mapped_columns(self, limits):
        """A renamed 1sigma band spans the mapped lower/upper columns."""
        renamed = UpperLimit2DPlot(limits.rename(columns=self.RENAMES),
                                   column_map=self.COLUMN_MAP)
        renamed.draw('m', draw_errorband=True)
        band_ys = band_by_label(renamed, ONE_SIGMA).get_paths()[0].vertices[:, 1]
        assert np.isclose(band_ys.min(), limits['-1'].min())
        assert np.isclose(band_ys.max(), limits['1'].max())


class TestIntervalAnnotation:
    """The allowed-interval annotation survives a limit curve crossing the
    theory line exactly at a sampled point of the interpolation grid."""

    @staticmethod
    def _draw(offset):
        x = np.linspace(0.5, 5, 9)
        frame = pd.DataFrame(
            {'m': x, '-2': x - 0.2 + offset, '-1': x - 0.1 + offset,
             '0': x + offset, '1': x + 0.1 + offset, '2': x + 0.2 + offset,
             'obs': x + 0.037 + offset})
        plot = UpperLimit2DPlot(frame)
        return plot.draw('m', draw_interval=True)

    def test_an_exact_grid_crossing_draws(self):
        # the expected curve y = x meets the unit theory line at x = 1.0,
        # a node of the interpolation grid
        ax = self._draw(offset=0.0)
        texts = [text.get_text() for text in ax.texts]
        assert any('Expected' in text and '1.00' in text for text in texts)

    def test_an_off_grid_crossing_still_draws(self):
        ax = self._draw(offset=0.037)
        assert any('Expected' in text.get_text() for text in ax.texts)


class TestIntervalOptions:
    """The interval annotation options merge over the class defaults, so a
    partial override keeps the remaining options."""

    def test_the_default_annotation_is_unchanged(self):
        plot = UpperLimit2DPlot(make_crossing_limits())
        ax = plot.draw('m', xlabel='m', draw_interval=True)
        texts = [t.get_text() for t in ax.texts]
        assert 'Expected: m$\\in [N.A., 2.04]$' in texts
        assert 'Observed: m$\\in [N.A., 2.15]$' in texts

    def test_the_decimal_precision_lives_in_the_template(self):
        # the bounds are raw floats: a label-map template sets the precision
        plot = UpperLimit2DPlot(
            make_crossing_limits(),
            label_map={'expected_interval':
                       r'Expected: %(xlabel)s$\in '
                       r'[%(lower_interval).3f, %(upper_interval).3f]$'})
        ax = plot.draw('m', xlabel='m', draw_interval=True)
        texts = [t.get_text() for t in ax.texts]
        assert any(re.search(r'Expected: m\$\\in \[N\.A\., 2\.\d{3}\]\$', t)
                   for t in texts)
        # the untouched observed template keeps the default 2 decimals
        assert any(re.search(r'Observed: m\$\\in \[N\.A\., 2\.\d{2}\]\$', t)
                   for t in texts)

    def test_a_partial_config_override_keeps_the_rest(self):
        plot = UpperLimit2DPlot(
            make_crossing_limits(),
            config={'interval_options': {'loc': (0.5, 0.8)}})
        ax = plot.draw('m', xlabel='m', draw_interval=True)
        annotations = [t for t in ax.texts
                       if t.get_text().startswith('Expected')]
        # the overridden loc places the block; the untouched dy still
        # spaces the lines from it
        assert (0.5, 0.8) in [tuple(t.xy) for t in annotations]

    def test_a_partial_option_argument_keeps_the_rest(self):
        plot = UpperLimit2DPlot(make_crossing_limits())
        ax = plot.draw('m', xlabel='m')
        plot.draw_intervals(ax, plot.data, 'm', xlabel='m',
                            option={'loc': (0.5, 0.5)})
        annotations = [t for t in ax.texts if t.get_text().startswith('Expected')]
        assert (0.5, 0.5) in [tuple(t.xy) for t in annotations]


class TestLengthAnnotation:
    """draw_length annotates the width of the allowed range, which needs both
    of its edges."""

    def test_draw_length_annotates_the_allowed_range(self):
        ax = UpperLimit2DPlot(make_bounded_limits()).draw(
            'm', xlabel='m', draw_length=True)
        assert [text.get_text() for text in ax.texts] == [
            'Allowed range: 2.00', 'Allowed range: 1.96']

    def test_an_unbounded_range_annotates_no_length(self):
        """A range open at one end has no width to annotate."""
        ax = UpperLimit2DPlot(make_crossing_limits()).draw(
            'm', xlabel='m', draw_length=True)
        assert list(ax.texts) == []


class TestDrawSingleDataSurface:
    """draw_single_data styles its artists through the styles surface and
    takes no per-dataset config."""

    def test_draw_single_data_takes_no_config(self, limits):
        plot = UpperLimit2DPlot(limits)
        ax = plot.draw('m')
        with pytest.raises(TypeError):
            plot.draw_single_data(ax, plot.data, config={'anything': 1})


class TestConstraintStacking:
    """A multi-dataset draw stacks every dataset's annotation lines in one
    block instead of overprinting, and a per-dataset text is an ordinary
    dataset-scoped label-map entry."""

    def test_interval_lines_stack_across_datasets(self):
        plot = UpperLimit2DPlot(
            {'a': make_crossing_limits(), 'b': make_crossing_limits()})
        ax = plot.draw('m', datasets=['a', 'b'], xlabel='m', draw_interval=True)
        annotations = [t for t in ax.texts
                       if t.get_text().startswith(('Expected', 'Observed'))]
        heights = [tuple(t.xy) for t in annotations]
        assert len(heights) == 4
        assert len(set(heights)) == 4

    def test_a_dataset_scoped_interval_label(self):
        plot = UpperLimit2DPlot(
            {'a': make_crossing_limits(), 'b': make_crossing_limits()},
            label_map={'b.expected_interval': r'B only: %(upper_interval).2f'})
        ax = plot.draw('m', datasets=['a', 'b'], xlabel='m', draw_interval=True,
                       draw_observed=False)
        texts = [t.get_text() for t in ax.texts]
        assert any(t.startswith('B only:') for t in texts)
        assert any(t.startswith('Expected:') for t in texts)


class TestRegisteredArtists:
    """The draw finalizes the artist registry: an artist added to the plot
    is drawn on the axes and reaches the legend under its name, on a redraw
    as well."""

    def test_an_added_artist_is_drawn_and_reaches_the_legend(self, limits):
        plot = UpperLimit2DPlot(limits)
        plot.add_point(3.0, 3.0, label='Best fit', name='bestfit')
        ax = plot.draw('m')
        assert 'bestfit' in plot.handles
        assert 'Best fit' in legend_texts(ax)
        assert [line for line in ax.lines if line.get_label() == 'Best fit']

    def test_a_redraw_keeps_one_legend_entry_per_artist(self, limits):
        plot = UpperLimit2DPlot(limits)
        plot.add_point(3.0, 3.0, label='Best fit', name='bestfit')
        plot.draw('m')
        ax = plot.draw('m')
        assert legend_texts(ax).count('Best fit') == 1
