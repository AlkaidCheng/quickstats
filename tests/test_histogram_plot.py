"""Tests for HistogramPlot's input forms, draw options and colour resolution,
and for the histogram maths its bin-width division goes through."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest
import matplotlib.pyplot as plt

from matplotlib.collections import PolyCollection
from matplotlib.colors import to_hex
from matplotlib.patches import Polygon

from quickstats.concepts import Histogram1D, StackedHistogram
from quickstats.maths.histograms import HistComparisonMode, histogram2d
from quickstats.plots import HistogramPlot, DistributionComparisonComponent, DistributionComparisonOptions
from quickstats.plots.core import ErrorDisplayFormat, PlotFormat
from tests.helpers import legend_texts, visible_patch_colors


EDGES = np.linspace(0.0, 10.0, 11)


def _hist(content):
    return Histogram1D(bin_content=np.asarray(content, dtype=float), bin_edges=EDGES)


def poisson_hist():
    """Return a twenty-bin histogram of constant content with poisson errors."""
    edges = np.linspace(0, 10, 21)
    return Histogram1D(bin_content=np.full(20, 50.0), bin_edges=edges,
                       error_mode='poisson')


def _comparison_axes(component, **plot_kwargs):
    """Draw two identical histograms with one comparison component and return both axes."""
    plot = HistogramPlot({'A': poisson_hist(), 'B': poisson_hist()}, **plot_kwargs)
    return plot.draw(show_error=True, comparison_options={'components': [component]})


def _error_colours(ax):
    """Return the hex facecolours of the filled artists drawn on `ax`."""
    return visible_patch_colors(ax) | {to_hex(collection.get_facecolor()[0])
                                       for collection in ax.collections
                                       if len(collection.get_facecolor())}


class TestInputForms:
    """A stacked histogram draws one colour per component, a user styles key
    named after the class's own stacked handling does not collide with it, and
    a dataset may not take the name of a legend suffix or the panel scope."""

    @pytest.mark.parametrize('name', ['error', 'masked', 'comparison'])
    def test_a_suffix_or_scope_is_not_a_dataset_name(self, name):
        """A dataset named after the error or masked legend suffix or the
        comparison scope would take their labels, styles and config."""
        with pytest.raises(ValueError, match=f"dataset name '{name}' is reserved"):
            HistogramPlot({name: poisson_hist()})
        assert list(HistogramPlot({'comparison_A_B': poisson_hist()}).data) == ['comparison_A_B']

    def test_stacked_histogram_draws_with_per_component_colors(self):
        stack = StackedHistogram({'s1': _hist(np.full(10, 3.0)),
                                  's2': _hist(np.full(10, 2.0))})
        ax = HistogramPlot({'stk': stack}).draw()
        facecolors = {patch.get_facecolor() for patch in ax.patches}
        assert len(facecolors) >= 2

    def test_a_user_stacked_key_does_not_collide(self):
        stack = StackedHistogram({'s1': _hist(np.full(10, 3.0)),
                                  's2': _hist(np.full(10, 2.0))})
        plot = HistogramPlot({'stk': stack},
                             styles={'hist': {'stacked': False}})
        ax = plot.draw()
        assert len(ax.patches) > 0


class TestHistogramDraw:
    """The draw arguments that reshape the histograms and their axis labels."""

    def test_the_unit_reaches_both_axis_labels(self):
        """The unit annotates the x label and the bin width of the y label."""
        ax = HistogramPlot(_hist(np.full(10, 5.0))).draw(xlabel='x', unit='GeV')
        assert ax.get_xlabel() == 'x [GeV]'
        assert ax.get_ylabel() == 'Events / 1 GeV'
        assert len(ax.patches) > 0

    def test_normalize_scales_every_histogram_to_unit_sum(self):
        """normalize=True scales each drawn histogram to unit sum."""
        plot = HistogramPlot({'a': _hist(np.arange(1.0, 11.0)),
                              'b': _hist(np.full(10, 3.0))})
        ax = plot.draw(normalize=True)
        assert plot.histograms['a'].bin_content.sum() == pytest.approx(1.0)
        assert plot.histograms['b'].bin_content.sum() == pytest.approx(1.0)
        assert ax.get_ylabel() == 'Fraction of Events / 1'
        assert legend_texts(ax) == ['a', 'b']

    def test_divide_bin_width_gives_a_density(self):
        """divide_bin_width=True turns a normalized histogram into a density."""
        edges = np.linspace(0.0, 10.0, 6)
        plot = HistogramPlot({'a': Histogram1D(bin_content=np.arange(1.0, 6.0),
                                               bin_edges=edges)})
        plot.draw(normalize=True, divide_bin_width=True, ylabel='dN/dx')
        content = plot.histograms['a'].bin_content
        assert content == pytest.approx(np.arange(1.0, 6.0) / 30.0)
        assert (content * np.diff(edges)).sum() == pytest.approx(1.0)

    def test_divide_bin_width_labels_the_unit(self):
        """The default label of a density carries the unit in place of a bin
        width, or a bare one when no unit is given."""
        edges = np.linspace(0.0, 10.0, 6)

        def plot():
            return HistogramPlot({'a': Histogram1D(bin_content=np.arange(1.0, 6.0),
                                                   bin_edges=edges)})

        density = plot()
        ax = density.draw(normalize=True, divide_bin_width=True)
        assert ax.get_ylabel() == 'Fraction of Events / 1'
        assert density.histograms['a'].bin_content == pytest.approx(
            np.arange(1.0, 6.0) / 30.0)

        assert plot().draw(normalize=True, divide_bin_width=True,
                           unit='GeV').get_ylabel() == 'Fraction of Events / GeV'
        assert plot().draw(divide_bin_width=True).get_ylabel() == 'Events / 1'

    def test_mask_condition_zeroes_the_matching_bins(self):
        """A masked bin keeps its place with zero content, by range or by predicate."""
        plot = HistogramPlot({'a': _hist(np.full(10, 5.0)),
                              'b': _hist(np.full(10, 5.0))})
        plot.draw(mask_condition=(3.0, 6.0))
        for name in ('a', 'b'):
            assert plot.histograms[name].bin_content == pytest.approx(
                [5, 5, 5, 0, 0, 0, 5, 5, 5, 5])

        plot = HistogramPlot({'a': _hist(np.full(10, 5.0)),
                              'b': _hist(np.full(10, 5.0))})
        plot.draw(mask_condition=lambda x, y: x > 5)
        for name in ('a', 'b'):
            assert plot.histograms[name].bin_content == pytest.approx(
                [5, 5, 5, 5, 5, 0, 0, 0, 0, 0])

    @staticmethod
    def _masked_stack_plot(**options):
        """A two-member stack, masked over (3, 6) when drawn."""
        stack = StackedHistogram({'s1': _hist(np.full(10, 3.0)),
                                  's2': _hist(np.full(10, 2.0))})
        return HistogramPlot({'stk': stack}, **options)

    def test_a_masked_stack_draws_each_member_with_zero_masked_bins(self):
        """A stacked histogram masks its members alike: drawn as a step
        histogram, each member's masked bins have zero height, and no
        masked part is registered."""
        plot = self._masked_stack_plot()
        plot.draw(mask_condition=(3.0, 6.0))
        stack = plot.histograms['stk']
        assert stack.bin_mask.tolist() == [False] * 3 + [True] * 3 + [False] * 4
        assert stack.bin_content == pytest.approx([5, 5, 5, 0, 0, 0, 5, 5, 5, 5])
        # a step polygon traces the bin tops through its odd vertices:
        # (e0, bottom), (e0, top0), (e1, top0), (e1, top1), ...
        for name, tops in (('s1', [3, 3, 3, 0, 0, 0, 3, 3, 3, 3]),
                           ('s2', [5, 5, 5, 0, 0, 0, 5, 5, 5, 5])):
            polygon = plot.get_handle(f'stk.{name}')[0]
            assert polygon.get_xy()[1:20:2, 1] == pytest.approx(tops)
        assert plot.get_handle('stk.masked') is None

    def test_a_masked_stack_draws_each_member_masked_part_in_the_stack_styles(self):
        """Drawn as points, each member leaves the masked bins out of its
        visible points and draws them once in the stack's masked.errorbar
        entry, registered under the stack's masked legend entry."""
        plot = self._masked_stack_plot(
            config={'plot_format': 'errorbar', 'error_format': 'errorbar'},
            styles={'stk.masked.errorbar': {'color': 'red', 'marker': 'x'}})
        ax = plot.draw(mask_condition=(3.0, 6.0))
        visible_x = [0.5, 1.5, 2.5, 6.5, 7.5, 8.5, 9.5]
        for name, y in (('s1', 3.0), ('s2', 5.0)):
            line = plot.get_handle(f'stk.{name}')[0]
            assert line.get_xdata() == pytest.approx(visible_x)
            assert line.get_ydata() == pytest.approx([y] * 7)
        masked = plot.get_handle('stk.masked')[0]
        assert masked.get_xdata() == pytest.approx([3.5, 4.5, 5.5])
        assert masked.get_marker() == 'x'
        assert to_hex(masked.get_color()) == to_hex('red')
        masked_lines = [line for line in ax.lines
                        if line.get_marker() == 'x' and to_hex(line.get_color()) == to_hex('red')]
        assert len(masked_lines) == 2
        assert legend_texts(ax)[-1] == 'stk (masked)'

    @pytest.mark.parametrize('errorbar_styles, masked_styles, drawn', [
        ({'linestyle': '-', 'marker': 'none'}, {'linestyle': '--'}, 'line'),
        ({'linestyle': '-', 'marker': 'o'}, {'linestyle': '--'}, 'line'),
        ({'linestyle': '-'}, None, 'line-gap'),
        ({'marker': 'o'}, {'alpha': 0.5}, 'points'),
        ({'linestyle': '-', 'linewidth': 0}, {'alpha': 0.5}, 'points'),
        ({'marker': 'o'}, None, 'points-gap'),
    ], ids=['line', 'line-with-markers', 'line-no-masked-styles', 'markers-only',
            'zero-linewidth', 'markers-no-masked-styles'])
    def test_a_masked_errorbar_draw_changes_over_at_the_bin_edges(self, errorbar_styles, masked_styles, drawn):
        """A masked errorbar plot draws as the unmasked one would, with the
        masked bins in the masked styles or left out. A drawn line changes
        over at the bin edges around the masked bins, markers or not; markers
        without a line (the default linestyle of none, or a zero line width)
        draw the visible and the masked points as one artist each."""
        # the masked styles are read from the dataset's own scope
        styles = {'errorbar': errorbar_styles}
        if masked_styles is not None:
            styles['a.masked.errorbar'] = masked_styles
        plot = HistogramPlot({'a': _hist(np.arange(1.0, 11.0))},
                             config={'plot_format': 'errorbar', 'error_format': 'errorbar'},
                             styles=styles)
        ax = plot.draw(mask_condition=(3.0, 6.0))
        containers = ax.containers
        if drawn == 'line':
            assert len(containers) == 3
            # the visible runs draw first, then the masked run
            visible_lo, visible_hi, masked = containers
            assert masked[0].get_linestyle() == '--'
            assert masked[0].get_xdata() == pytest.approx([3.0, 3.5, 4.5, 5.5, 6.0])
            assert visible_lo[0].get_xdata() == pytest.approx([0.5, 1.5, 2.5, 3.0])
            assert visible_lo[0].get_markevery() == [0, 1, 2]
            assert masked[0].get_color() == visible_lo[0].get_color()
        elif drawn == 'line-gap':
            assert len(containers) == 2
            assert containers[0][0].get_xdata() == pytest.approx([0.5, 1.5, 2.5, 3.0])
            assert containers[1][0].get_xdata() == pytest.approx([6.0, 6.5, 7.5, 8.5, 9.5])
        elif drawn == 'points':
            assert len(containers) == 2
            visible, masked = containers
            assert visible[0].get_xdata() == pytest.approx([0.5, 1.5, 2.5, 6.5, 7.5, 8.5, 9.5])
            assert masked[0].get_xdata() == pytest.approx([3.5, 4.5, 5.5])
            assert masked[0].get_alpha() == 0.5
        else:
            assert len(containers) == 1
            assert containers[0][0].get_xdata() == pytest.approx([0.5, 1.5, 2.5, 6.5, 7.5, 8.5, 9.5])

    def test_a_fully_masked_errorbar_line_is_refused(self):
        plot = HistogramPlot({'a': _hist(np.full(10, 5.0))},
                             config={'plot_format': 'errorbar', 'error_format': 'errorbar'},
                             styles={'errorbar': {'linestyle': '-'}, 'a.masked.errorbar': {'linestyle': '--'}})
        with pytest.raises(RuntimeError, match='fully masked'):
            plot.draw(mask_condition=(-1.0, 11.0))

    def test_a_histogram_without_errors_draws_no_band_and_warns(self, capsys):
        histogram = Histogram1D(bin_content=np.arange(1.0, 11.0), bin_edges=EDGES, bin_errors=None)
        assert not histogram.has_errors()
        plot = HistogramPlot({'a': histogram},
                             config={'plot_format': 'errorbar', 'error_format': 'fill'})
        ax = plot.draw()
        assert 'no errors' in capsys.readouterr().out
        assert not [c for c in ax.collections if isinstance(c, PolyCollection)]
        assert legend_texts(ax) == ['a']

    def test_a_masked_error_band_covers_the_visible_runs(self):
        """The fill band is one collection per visible run, cut at the edge
        of the masked bins, in one color."""
        plot = HistogramPlot({'a': _hist(np.arange(1.0, 11.0))},
                             config={'plot_format': 'errorbar', 'error_format': 'fill'},
                             styles={'errorbar': {'marker': 'none'}})
        ax = plot.draw(show_error=True, mask_condition=(3.0, 6.0))
        bands = [c for c in ax.collections if isinstance(c, PolyCollection)]
        assert len(bands) == 2
        xs = [b.get_paths()[0].vertices[:, 0] for b in bands]
        # from the outer bin centers, as unmasked, to the edges of the masked bins
        assert (xs[0].min(), xs[0].max()) == pytest.approx((0.5, 3.0))
        assert (xs[1].min(), xs[1].max()) == pytest.approx((6.0, 9.5))
        assert bands[0].get_facecolor()[0] == pytest.approx(bands[1].get_facecolor()[0])

    def test_primary_target_picks_the_binning_for_the_ylabel(self, capsys):
        """The bin width of the y label comes from the primary target; mixed
        binnings without one leave the label empty and warn."""
        def datasets():
            return {'a': _hist(np.full(10, 5.0)),
                    'b': Histogram1D(bin_content=np.full(5, 5.0),
                                     bin_edges=np.linspace(0.0, 10.0, 6))}

        assert HistogramPlot(datasets()).draw(primary_target='b').get_ylabel() == 'Events / 2'
        assert HistogramPlot(datasets()).draw(primary_target='a').get_ylabel() == 'Events / 1'
        capsys.readouterr()
        assert HistogramPlot(datasets()).draw().get_ylabel() == ''
        assert 'primary_target' in capsys.readouterr().out

    def test_show_xerr_adds_the_horizontal_error(self):
        """show_xerr adds the horizontal error to an errorbar plot."""
        config = {'plot_format': 'errorbar', 'error_format': 'errorbar'}
        container, = HistogramPlot({'a': poisson_hist()}, config=config).draw(show_error=True).containers
        assert (container.has_xerr, container.has_yerr) == (False, True)

        container, = HistogramPlot({'a': poisson_hist()},
                                   config={**config, 'show_xerr': True}).draw(show_error=True).containers
        assert (container.has_xerr, container.has_yerr) == (True, True)

    def test_error_on_top_orders_the_error_over_the_plot(self):
        """error_on_top draws the error above the plot and leads the legend handle with it."""
        plot = HistogramPlot({'a': poisson_hist()}, config={'error_on_top': True})
        ax = plot.draw()
        assert {(type(patch).__name__, patch.get_zorder()) for patch in ax.patches} == {
            ('Polygon', 2), ('Rectangle', 2.1)}
        assert [type(handle).__name__ for handle in plot.legend_data['a'].handle] == [
            'Polygon', 'BarContainer']

        plot = HistogramPlot({'a': poisson_hist()}, config={'error_on_top': False})
        ax = plot.draw()
        assert {(type(patch).__name__, patch.get_zorder()) for patch in ax.patches} == {
            ('Polygon', 2), ('Rectangle', 1)}
        assert [type(handle).__name__ for handle in plot.legend_data['a'].handle] == [
            'BarContainer', 'Polygon']

    def test_an_error_artist_name_is_not_a_plot_format(self):
        """The artist name of an error format is not a plot format."""
        plot = HistogramPlot({'a': poisson_hist()}, config={'plot_format': 'bar'})
        with pytest.raises(ValueError,
                           match='Invalid option "bar" for enum class "PlotFormat"'):
            plot.draw()

    @pytest.mark.parametrize('mode', ['difference', 'diff'])
    def test_a_difference_comparison_subtracts(self, mode):
        """A difference comparison, by name or by its 'diff' alias, subtracts
        its reference where the default divides."""
        def datasets():
            return {'A': _hist(np.full(10, 10.0)), 'B': _hist(np.full(10, 12.0))}

        component = {'reference': 'A', 'target': 'B'}
        plot = HistogramPlot(datasets())
        _, ax_ratio = plot.draw(comparison_options={'mode': mode,
                                                    'components': [component]})
        assert plot.histograms['comparison_A_B'].bin_content == pytest.approx([2.0] * 10)
        assert ax_ratio.get_ylabel() == 'Difference'
        assert any(np.all(np.asarray(line.get_ydata()) == 0.0) for line in ax_ratio.lines)

        plot = HistogramPlot(datasets())
        _, ax_ratio = plot.draw(comparison_options={'components': [component]})
        assert plot.histograms['comparison_A_B'].bin_content == pytest.approx([1.2] * 10)
        assert ax_ratio.get_ylabel() == 'Ratio'
        assert any(np.all(np.asarray(line.get_ydata()) == 1.0) for line in ax_ratio.lines)

    def test_logy_puts_only_the_main_panel_on_a_log_scale(self):
        """logy with a comparison panel scales the main axes; the comparison
        panel stays linear around its reference value."""
        plot = HistogramPlot({'A': poisson_hist(), 'B': poisson_hist()})
        ax, ax_ratio = plot.draw(
            logy=True, comparison_options={'components': [{'reference': 'A', 'target': 'B'}]})
        assert (ax.get_yscale(), ax_ratio.get_yscale()) == ('log', 'linear')


class TestDatasetErrorOptions:
    """A dataset reads error_on_top, isolate_error_legend and
    combine_stacked_error from its own '<dataset>.<option>' config entry
    ahead of the plain option."""

    @pytest.mark.parametrize('config, entries', [
        pytest.param({'A.isolate_error_legend': True}, ['A', 'A.error', 'B'], id='isolated'),
        pytest.param({'isolate_error_legend': True, 'A.isolate_error_legend': False},
                     ['A', 'B', 'B.error'], id='shared'),
    ])
    def test_a_dataset_gives_its_error_its_own_entry_or_not(self, config, entries):
        ax = HistogramPlot({'A': poisson_hist(), 'B': poisson_hist()}, config=config).draw()
        assert legend_texts(ax) == entries

    def test_a_dataset_draws_its_error_underneath(self):
        plot = HistogramPlot({'A': poisson_hist(), 'B': poisson_hist()},
                             config={'A.error_on_top': False})
        ax = plot.draw()
        assert {(type(patch).__name__, patch.get_zorder()) for patch in ax.patches} == {
            ('Polygon', 2), ('Rectangle', 1), ('Rectangle', 2.1)}
        assert [type(handle).__name__ for handle in plot.legend_data['A'].handle] == [
            'BarContainer', 'Polygon']
        assert [type(handle).__name__ for handle in plot.legend_data['B'].handle] == [
            'Polygon', 'BarContainer']

    def test_a_stack_combines_its_errors(self):
        stack = StackedHistogram({'s1': poisson_hist(), 's2': poisson_hist()})
        ax = HistogramPlot({'stk': stack, 'B': poisson_hist()},
                           config={'stk.combine_stacked_error': True}).draw(show_error=True)
        assert legend_texts(ax) == ['s2', 's1', 'stk', 'B']

    def test_a_comparison_takes_the_plot_color_of_a_target_drawn_over_its_error(self):
        _, ax_ratio = _comparison_axes(
            {'reference': 'A', 'target': 'B', 'error_format': 'shade'},
            styles={'B.hist': {'color': 'red'}, 'B.bar': {'color': 'blue'}},
            config={'B.error_on_top': False})
        colors = visible_patch_colors(ax_ratio)
        assert to_hex('red') in colors
        assert to_hex('blue') not in colors


class TestStackMemberLabels:
    """The members of a stacked dataset are legend entries of their own,
    keyed '<dataset>.<member>' and labeled by their names unless a label_map
    entry addresses the member, and so are their isolated error entries,
    keyed '<dataset>.<member>.error'; the dataset's own label fills its
    masked entry's template and labels its combined error band."""

    @staticmethod
    def _plot(**options):
        stack = StackedHistogram({'s1': _hist(np.full(10, 3.0)),
                                  's2': _hist(np.full(10, 2.0))})
        return HistogramPlot({'stk': stack}, **options)

    @staticmethod
    def _entries(plot):
        return {key: entry.label for key, entry in plot.legend_data.to_flat_dict().items()}

    def test_the_members_are_labeled_by_their_names(self):
        """Without a label_map entry each member reads its own name, not
        the dataset's, in the legend and on its registered entry."""
        plot = self._plot()
        assert legend_texts(plot.draw()) == ['s2', 's1']
        assert self._entries(plot) == {'stk.s2': 's2', 'stk.s1': 's1'}

    @pytest.mark.parametrize('label_map, expected', [
        ({'stk.s1': 'Signal'}, ['s2', 'Signal']),
        ({'s1': 'Signal'}, ['s2', 'Signal']),
        ({'*.s2': 'Background'}, ['Background', 's1']),
        ({'stk': 'Stack'}, ['s2', 's1']),
    ], ids=['member', 'bare', 'wildcard', 'dataset'])
    def test_a_member_entry_relabels_that_member(self, label_map, expected):
        """A '<dataset>.<member>' entry, a bare member entry or a wildcard
        relabels the member it addresses; the dataset's own entry labels
        no member."""
        assert legend_texts(self._plot(label_map=label_map).draw()) == expected

    def test_the_dataset_label_fills_the_masked_and_combined_entries(self):
        """The dataset's own label, not a member's, fills the masked template
        and labels the combined error band, while the members keep their names."""
        plot = self._plot(label_map={'stk': 'Stack'},
                          config={'plot_format': 'errorbar'},
                          styles={'masked.errorbar': {'alpha': 0.5}})
        assert legend_texts(plot.draw(show_error=True, mask_condition=(3.0, 6.0))) == \
               ['s2', 's1', 'Stack (masked)']
        plot = self._plot(label_map={'stk': 'Stack'},
                          config={'combine_stacked_error': True})
        assert legend_texts(plot.draw(show_error=True)) == ['s2', 's1', 'Stack']
        assert self._entries(plot)['stk.error'] == 'Stack'

    def test_the_member_error_entries_are_labeled_by_their_keys(self):
        """With isolate_error_legend each member's error decoration is a
        legend entry of its own, keyed and labeled '<dataset>.<member>.error'
        rather than all reading the dataset's '<dataset>.error'."""
        plot = self._plot(config={'isolate_error_legend': True})
        assert legend_texts(plot.draw()) == ['s2', 'stk.s2.error', 's1', 'stk.s1.error']
        assert self._entries(plot) == {'stk.s2': 's2', 'stk.s2.error': 'stk.s2.error',
                                       'stk.s1': 's1', 'stk.s1.error': 'stk.s1.error'}

    @pytest.mark.parametrize('label_map, expected', [
        ({'stk.s1.error': 'Signal stat.'}, ['s2', 'stk.s2.error', 's1', 'Signal stat.']),
        ({'s1.error': 'Signal stat.'}, ['s2', 'stk.s2.error', 's1', 'Signal stat.']),
        ({'stk.*.error': 'MC stat.'}, ['s2', 'MC stat.', 's1', 'MC stat.']),
        ({'stk.error': 'Stack stat.'}, ['s2', 'stk.s2.error', 's1', 'stk.s1.error']),
    ], ids=['member', 'bare', 'wildcard', 'dataset'])
    def test_a_member_error_entry_relabels_that_member_error(self, label_map, expected):
        """A '<dataset>.<member>.error' entry, a bare '<member>.error' entry
        or a wildcard relabels the error entry it addresses; the dataset's
        own '<dataset>.error' entry labels no member's entry."""
        plot = self._plot(label_map=label_map, config={'isolate_error_legend': True})
        assert legend_texts(plot.draw()) == expected

    def test_the_combined_error_entry_keeps_the_dataset_key(self):
        """With combine_stacked_error the one combined band is labeled by the
        dataset's '<dataset>.error' entry, else reads that key; a member's
        error entry does not reach it."""
        config = {'isolate_error_legend': True, 'combine_stacked_error': True}
        plot = self._plot(config=config, label_map={'stk.s1.error': 'Signal stat.'})
        assert legend_texts(plot.draw(show_error=True)) == ['s2', 's1', 'stk.error']
        assert self._entries(plot) == {'stk.s2': 's2', 'stk.s1': 's1', 'stk.error': 'stk.error'}
        plot = self._plot(config=config, label_map={'stk.error': 'Stack stat.'})
        assert legend_texts(plot.draw(show_error=True)) == ['s2', 's1', 'Stack stat.']


class TestStackMemberColors:
    """The members of a stacked dataset are coloured one by one: by a
    '<dataset>.<member>' or bare member entry of color_map, else from the
    cycle; the dataset's own colour colours no member."""

    @staticmethod
    def _member_colors(**options):
        stack = StackedHistogram({'s1': _hist(np.full(10, 3.0)),
                                  's2': _hist(np.full(10, 2.0))})
        ax = HistogramPlot({'stk': stack}, **options).draw()
        return {patch.get_label(): to_hex(patch.get_edgecolor())
                for patch in ax.patches if isinstance(patch, Polygon)}

    @pytest.mark.parametrize('color_map', [
        {'stk.s1': 'red'},
        {'s1': 'red'},
        {'*.s1': 'red'},
    ], ids=['member', 'bare', 'wildcard'])
    def test_a_member_entry_colors_that_member(self, color_map):
        colors = self._member_colors(color_map=color_map)
        assert colors['s1'] == to_hex('red')
        assert colors['s2'] != to_hex('red')

    def test_the_dataset_color_colors_no_member(self):
        """A colour on the dataset itself leaves the members on the cycle
        rather than reaching the stacked draw as one colour."""
        colors = self._member_colors(color_map={'stk': 'red'})
        assert to_hex('red') not in colors.values()
        assert len(set(colors.values())) == 2

    def test_a_mapped_member_keeps_its_cycle_slot_free(self):
        """A mapped member takes its map colour without consuming a cycle
        colour, so the next member gets the first cycle colour."""
        mapped = self._member_colors(color_map={'stk.s1': 'red'})
        unmapped = self._member_colors()
        assert mapped['s2'] == unmapped['s1']


class TestStackMemberErrorColors:
    """The error decoration of each member of a stacked dataset takes the
    drawn color of that member and draws above it under error_on_top, as a
    single histogram's does; an explicit error color stands and
    inherit_color off leaves the color of the error styles entry."""

    @staticmethod
    def _members(**options):
        """Per member: its drawn color, and the facecolor and z-order of
        its own error decoration relative to the member's."""
        stack = StackedHistogram({'s1': _hist(np.full(10, 3.0)),
                                  's2': _hist(np.full(10, 2.0))})
        config = {'isolate_error_legend': True, **options.pop('config', {})}
        plot = HistogramPlot({'stk': stack}, config=config, **options)
        plot.draw(show_error=True)
        entries = plot.legend_data.to_flat_dict()
        members = {}
        for name in ('s1', 's2'):
            key = plot.legend_data.format('stk', name)
            error = entries[plot.legend_data.format(key, 'error')].handle
            if isinstance(error, PolyCollection):
                error_color, error_zorder = to_hex(error.get_facecolor()[0]), error.get_zorder()
            else:
                error_color = to_hex(error.patches[0].get_facecolor())
                error_zorder = error.patches[0].get_zorder()
            members[name] = (to_hex(plot.get_drawn_plot_color(key)), error_color,
                             error_zorder > entries[key].handle.get_zorder())
        return members

    @pytest.mark.parametrize('error_format', ['shade', 'fill'])
    def test_the_member_errors_take_their_members_colors(self, error_format):
        members = self._members(config={'error_format': error_format})
        assert all(error == plot for plot, error, _ in members.values())
        assert len({plot for plot, _, _ in members.values()}) == 2

    @pytest.mark.parametrize('error_on_top, above', [(True, True), (False, False)],
                             ids=['on-top', 'below'])
    def test_the_member_errors_follow_error_on_top(self, error_on_top, above):
        members = self._members(config={'error_on_top': error_on_top})
        assert all(drawn_above is above for _, _, drawn_above in members.values())

    @pytest.mark.parametrize('color, expected', [
        ('red', {'red', 'red'}),
        (['red', 'blue'], {'red', 'blue'}),
    ], ids=['one', 'per-member'])
    def test_an_explicit_error_color_stands(self, color, expected):
        members = self._members(styles={'stk.bar': {'color': color}})
        assert {error for _, error, _ in members.values()} == {to_hex(c) for c in expected}

    @pytest.mark.parametrize('options, expected', [
        ({'config_map': {'stk': {'inherit_color': False}}}, {'s1': False, 's2': False}),
        ({'config_map': {'stk.s1': {'inherit_color': False}}}, {'s1': False, 's2': True}),
        ({'config_map': {'s1': {'inherit_color': False}}}, {'s1': False, 's2': True}),
        ({'config_map': {'stk.*': {'inherit_color': False}}}, {'s1': False, 's2': False}),
        ({'config_map': {'stk': {'inherit_color': False}, 'stk.s1': {'inherit_color': True}}},
         {'s1': True, 's2': False}),
        ({'config': {'inherit_color': False}, 'config_map': {'s1': {'inherit_color': True}}},
         {'s1': True, 's2': False}),
    ], ids=['dataset', 'qualified', 'bare', 'wildcard', 'member-over-dataset', 'member-over-plot'])
    def test_a_member_reads_inherit_color_for_itself_else_the_dataset(self, options, expected):
        """A member's own inherit_color entry, '<dataset>.<member>', a wildcard
        form or its bare name, decides for that member; without one the
        dataset's entry, else the plot's, decides."""
        members = self._members(**options)
        assert {name: plot == error for name, (plot, error, _) in members.items()} == expected

    def test_inherit_color_off_leaves_the_styles_color(self):
        members = self._members(config={'inherit_color': False})
        assert {error for _, error, _ in members.values()} == {to_hex('gray')}


class TestErrorLabelResolution:
    """The isolated error legend entry resolves through get_target_label, so
    templates fill, wildcards match, and an exact entry replaces the target's
    own label."""

    @staticmethod
    def _errhist():
        return Histogram1D(bin_content=np.full(10, 20.0), bin_edges=EDGES,
                           bin_errors=np.full(10, 2.0))

    @pytest.mark.parametrize('label_map, expected', [
        ({'a.error': 'Stat %(x_label)s', 'x_label': 'unc'}, {'Stat unc'}),
        ({'*.error': 'MC stat'}, {'MC stat'}),
        ({'a': 'Data', 'a.error': 'Stat only'}, {'Data', 'Stat only'}),
    ], ids=['template', 'wildcard', 'isolated'])
    def test_the_error_label_resolves_by_its_spelling(self, label_map, expected):
        """The spelling of the label_map entry naming the error decides its legend text."""
        plot = HistogramPlot({'a': self._errhist()}, label_map=label_map,
                             config={'isolate_error_legend': True})
        assert expected <= set(legend_texts(plot.draw(show_error=True)))


class TestErrorFirstLegendLabels:
    """A dataset's legend entry reads the dataset's label whichever of its
    plot and error artists is drawn first (the error_on_top config option);
    the '<name>.error' label appears only when the error decoration has an
    entry of its own (isolate_error_legend)."""

    @staticmethod
    def _plot(**options):
        stack = StackedHistogram({'s1': poisson_hist(), 's2': poisson_hist()})
        return HistogramPlot({'A': poisson_hist(), 'stk': stack}, **options)

    @pytest.mark.parametrize('error_on_top', [True, False],
                             ids=['error-on-top', 'error-first'])
    def test_the_entry_reads_the_dataset_label(self, error_on_top):
        """The dataset label, mapped or not, labels the shared entry of a
        separate dataset and of each stack member."""
        plot = self._plot(config={'error_on_top': error_on_top},
                          label_map={'A': 'Signal'})
        ax = plot.draw()
        assert legend_texts(ax) == ['Signal', 's2', 's1']
        assert {container.get_label() for container in ax.containers} == \
               {'Signal', 's1', 's2'}

    @pytest.mark.parametrize('error_on_top', [True, False],
                             ids=['error-on-top', 'error-first'])
    def test_an_isolated_error_keeps_its_own_entry(self, error_on_top):
        """With isolate_error_legend the error decoration is a '<name>.error'
        entry of its own, whichever artist is drawn first."""
        plot = self._plot(config={'error_on_top': error_on_top,
                                  'isolate_error_legend': True})
        assert legend_texts(plot.draw(datasets=['A'])) == ['A', 'A.error']


class TestInheritColor:
    """An error component inherits the realized color of the drawn artist it
    decorates, and the inheritance is gated by the per-target inherit_color
    config."""

    _hist = staticmethod(poisson_hist)
    _visible_patch_colors = staticmethod(visible_patch_colors)

    def test_inheritance_reads_the_realized_color(self):
        # the marker edge is the visible identity of an errorbar plot; the
        # error inherits it rather than the resolved 'color'
        plot = HistogramPlot(
            {'A': self._hist()},
            config={'plot_format': 'errorbar', 'error_format': 'shade'},
            styles={'A.errorbar': {'markeredgecolor': 'red', 'color': 'blue'}})
        ax = plot.draw(show_error=True)
        assert to_hex('red') in self._visible_patch_colors(ax)

    def test_inherit_color_scopes_per_target(self):
        plot = HistogramPlot({'A': self._hist(), 'B': self._hist()},
                             config_map={'B': {'inherit_color': False}})
        ax = plot.draw(show_error=True)
        colors = self._visible_patch_colors(ax)
        # B's shade stays gray while A's inherits its plot color
        assert to_hex('gray') in colors and len(colors) == 2


class TestErrorColour:
    """An explicit colour on the error decoration outranks the inherited one and
    inherit_color=False leaves it at the base default, for a main-panel target
    and for a comparison component alike."""

    @pytest.mark.parametrize('axes', [
        lambda: HistogramPlot({'A': poisson_hist()},
                              styles={'A.fill_between': {'facecolor': 'purple'}},
                              config={'error_format': 'fill'}).draw(show_error=True),
        lambda: _comparison_axes({'reference': 'A', 'target': 'B',
                                  'error_format': 'shade',
                                  'error_styles': {'color': 'purple'}})[1],
    ], ids=['target', 'comparison'])
    def test_an_explicit_error_colour_wins(self, axes):
        """An error decoration given its own colour keeps it."""
        assert to_hex('purple') in _error_colours(axes())

    @pytest.mark.parametrize('axes', [
        lambda: HistogramPlot({'A': poisson_hist()},
                              config={'inherit_color': False}).draw(show_error=True),
        lambda: _comparison_axes({'reference': 'A', 'target': 'B',
                                  'error_format': 'shade'},
                                 config={'inherit_color': False})[1],
    ], ids=['target', 'comparison'])
    def test_inherit_colour_off_leaves_the_base_default(self, axes):
        """With inherit_color off the error decoration keeps its base default colour."""
        assert _error_colours(axes()) == {to_hex('gray')}


class TestMaskedStyles:
    """The masked part of a masked errorbar histogram takes the errorbar entry
    of the masked domain: the bare masked.errorbar entry applies to every
    dataset, and a dataset's own <name>.masked.errorbar entry layers over it."""

    MASKED_X = [3.0, 3.5, 4.5, 5.5, 6.0]

    @staticmethod
    def _masked_plot(color_map=None, label_map=None, **styles):
        """Two line histograms, masked over (3, 6) when drawn."""
        return HistogramPlot({'A': _hist(np.arange(1.0, 11.0)),
                              'B': _hist(np.arange(1.0, 11.0))},
                             color_map=color_map, label_map=label_map,
                             config={'plot_format': 'errorbar', 'error_format': 'errorbar'},
                             styles={'errorbar': {'marker': 'none', 'linestyle': '-'}, **styles})

    @classmethod
    def _masked_lines(cls, color_map=None, label_map=None, **styles):
        """Draw the two masked line histograms and return the (visible, masked)
        line of each dataset, the masked one None when it is not drawn."""
        plot = cls._masked_plot(color_map=color_map, label_map=label_map, **styles)
        plot.draw(mask_condition=(3.0, 6.0))
        lines = {}
        for name in ('A', 'B'):
            masked = plot.get_handle(f'{name}.masked')
            lines[name] = (plot.get_handle(name)[0], None if masked is None else masked[0])
        return lines

    def test_the_base_entry_applies_to_every_dataset(self):
        """A bare masked.errorbar entry draws the masked part of every dataset."""
        lines = self._masked_lines(**{'masked.errorbar': {'color': 'red', 'linestyle': '--'}})
        for visible, masked in lines.values():
            assert masked is not None
            assert to_hex(masked.get_color()) == to_hex('red')
            assert masked.get_linestyle() == '--'
            assert masked.get_xdata() == pytest.approx(self.MASKED_X)
            assert to_hex(visible.get_color()) != to_hex('red')

    def test_a_dataset_entry_layers_over_the_base_entry(self):
        """A dataset's own entry adds to the base one; the masked part naming
        no colour takes the colour of the visible part."""
        lines = self._masked_lines(**{'masked.errorbar': {'linestyle': '--'},
                                      'B.masked.errorbar': {'color': 'red'}})
        visible_a, masked_a = lines['A']
        visible_b, masked_b = lines['B']
        assert masked_a.get_linestyle() == masked_b.get_linestyle() == '--'
        assert to_hex(masked_a.get_color()) == to_hex(visible_a.get_color())
        assert to_hex(masked_b.get_color()) == to_hex('red')
        assert to_hex(visible_b.get_color()) != to_hex('red')

    def test_without_an_entry_the_masked_part_is_left_out(self):
        """No masked.errorbar entry at any scope leaves the masked bins out,
        a mapped colour or label of the dataset notwithstanding."""
        lines = self._masked_lines()
        assert all(masked is None for _, masked in lines.values())
        lines = self._masked_lines(color_map={'A': 'blue'}, label_map={'A': 'Data'})
        assert all(masked is None for _, masked in lines.values())

    def test_the_masked_part_is_labeled_after_the_dataset(self):
        """The masked entry reads '<label> (masked)' by default, the dataset's
        own '<name>.masked' label when given."""
        plot = self._masked_plot(**{'masked.errorbar': {'linestyle': '--'}},
                                 label_map={'A': 'Data', 'B.masked': 'Blinded'})
        assert legend_texts(plot.draw(mask_condition=(3.0, 6.0))) == \
               ['Data', 'Data (masked)', 'B', 'Blinded']

    def test_a_none_masked_label_leaves_out_the_legend_entry(self):
        plot = self._masked_plot(**{'masked.errorbar': {'linestyle': '--'}},
                                 label_map={'masked': None})
        assert legend_texts(plot.draw(mask_condition=(3.0, 6.0))) == ['A', 'B']

    def test_masked_styles_without_a_label_leave_the_masked_part_unlabeled(self):
        histogram = _hist(np.arange(1.0, 11.0))
        histogram.mask((3.0, 6.0))
        plot = HistogramPlot({'A': histogram})
        visible, masked = plot.draw_errorbar(plt.subplots()[1], histogram, styles={'label': 'A'},
                                             masked_styles={'color': 'red'})
        assert visible.get_label() == 'A'
        assert masked.get_label().startswith('_')

    @pytest.mark.parametrize('entry', ['masked.hist', 'A.masked.hist', 'masked.errorbar'])
    def test_a_hist_draw_resolves_no_masked_styles(self, entry):
        """A histogram draw leaves its masked bins out, so its draw options
        carry no masked styles whatever entry names the masked domain; the
        same entry resolves for an errorbar draw."""
        styles = {entry: {'alpha': 0.5}}
        plot = HistogramPlot({'A': _hist(np.arange(1.0, 11.0))}, styles=styles)
        assert plot.resolve_draw_options()['A']['masked_styles'] is None
        plot = HistogramPlot({'A': _hist(np.arange(1.0, 11.0))}, styles=styles,
                             config={'plot_format': 'errorbar'})
        resolved = plot.resolve_draw_options()['A']['masked_styles']
        if entry == 'masked.errorbar':
            assert resolved == {'alpha': 0.5, 'label': 'A (masked)'}
        else:
            assert resolved is None


class TestComparisonPanelStyles:

    def test_comparison_scoped_styles_reach_the_panel_ylabel(self):
        import matplotlib.pyplot as plt
        edges = np.linspace(0, 10, 21)
        h = Histogram1D(bin_content=np.full(20, 50.0), bin_edges=edges,
                        error_mode='poisson')
        plot = HistogramPlot({'A': h, 'B': h},
                             styles={'comparison.ylabel': {'fontsize': 23}})
        _, ax_ratio = plot.draw(
            comparison_options={'components': [
                {'reference': 'A', 'target': 'B'}]})
        assert ax_ratio.yaxis.label.get_size() == 23
        plt.close('all')


class TestComparisonInheritColor:
    """A comparison component inherits the color of its target's drawn artist
    and its error follows the component, under a gate that is read per
    comparison domain."""

    _visible_patch_colors = staticmethod(visible_patch_colors)

    def _draw(self, component, **plot_kwargs):
        return _comparison_axes(component, **plot_kwargs)

    def test_the_comparison_error_matches_its_target(self):
        _, ax_ratio = self._draw(
            {'reference': 'A', 'target': 'B', 'error_format': 'shade'},
            styles={'B.hist': {'color': 'red'}})
        assert to_hex('red') in self._visible_patch_colors(ax_ratio)

    def test_the_gate_scopes_to_the_comparison_domain(self):
        _, ax_ratio = self._draw(
            {'reference': 'A', 'target': 'B', 'error_format': 'shade'},
            styles={'B.hist': {'color': 'red'}},
            config_map={'comparison_A_B': {'inherit_color': False}})
        colors = self._visible_patch_colors(ax_ratio)
        assert to_hex('red') not in colors
        assert to_hex('gray') in colors


class TestComparisonOptionsObject:
    """The panel is read through DistributionComparisonOptions: the object draws what
    the dict draws, the class defaults fill what the panel left unset,
    and a malformed panel is refused before drawing."""

    def teardown_method(self):
        plt.close('all')

    @staticmethod
    def _plot(**kwargs):
        return HistogramPlot({'A': _hist(np.full(10, 10.0)), 'B': _hist(np.full(10, 12.0))}, **kwargs)

    def test_the_options_object_draws_the_dict_panel(self):
        as_dict = {'components': [{'reference': 'A', 'target': 'B'}],
                   'mode': 'difference', 'ylabel': 'B - A', 'ylim': (-3, 3)}
        _, from_dict = self._plot().draw(comparison_options=as_dict)
        _, from_object = self._plot().draw(comparison_options=DistributionComparisonOptions(
            components=[DistributionComparisonComponent(reference='A', target='B')],
            mode='difference', ylabel='B - A', ylim=(-3, 3)))
        assert from_object.get_ylabel() == from_dict.get_ylabel() == 'B - A'
        assert from_object.get_ylim() == from_dict.get_ylim() == (-3, 3)
        assert [np.asarray(line.get_ydata()).tolist() for line in from_object.lines] == \
               [np.asarray(line.get_ydata()).tolist() for line in from_dict.lines]

    def test_the_class_defaults_fill_the_panel(self):
        plot = self._plot(config={'comparison_mode': 'difference'},
                          config_map={'comparison': {'plot_format': 'hist', 'error_format': 'fill'}})
        options = DistributionComparisonOptions.parse({
            'components': [{'reference': 'A', 'target': 'B'},
                           {'reference': 'A', 'target': 'B', 'mode': 'ratio', 'error_format': 'shade'}],
            'plot_format': 'errorbar'})
        resolved = DistributionComparisonOptions.parse(options, defaults=plot.get_comparison_defaults())
        assert resolved is options
        assert (resolved.mode, resolved.plot_format, resolved.error_format) == \
               (HistComparisonMode.DIFFERENCE, PlotFormat.ERRORBAR, ErrorDisplayFormat.FILL)
        first, second = resolved.components
        assert [resolved.resolve(first, option) for option in ('mode', 'plot_format', 'error_format')] == \
               [HistComparisonMode.DIFFERENCE, PlotFormat.ERRORBAR, ErrorDisplayFormat.FILL]
        assert [resolved.resolve(second, option) for option in ('mode', 'plot_format', 'error_format')] == \
               [HistComparisonMode.RATIO, PlotFormat.ERRORBAR, ErrorDisplayFormat.SHADE]

    def test_the_panel_padding(self):
        component = [{'reference': 'A', 'target': 'B'}]
        _, default = self._plot().draw(comparison_options=component)
        _, padded = self._plot().draw(comparison_options={'components': component, 'ypad': 0.5})
        low, high = default.get_ylim()
        wide_low, wide_high = padded.get_ylim()
        assert wide_low < low < 1 < high < wide_high

    def test_a_component_without_errors(self):
        component = {'reference': 'A', 'target': 'B', 'plot_format': 'errorbar', 'error_format': 'errorbar'}
        _, with_errors = self._plot().draw(show_error=True, comparison_options=[component])
        _, without = self._plot().draw(show_error=True, comparison_options=[dict(component, show_error=False)])
        assert len(with_errors.collections) > len(without.collections)

    def test_an_unknown_key_is_refused_before_drawing(self):
        plot = self._plot()
        plt.close('all')
        with pytest.raises(ValueError, match=r"unknown comparison component option\(s\) \['style'\]"):
            plot.draw(comparison_options=[{'reference': 'A', 'target': 'B', 'style': {}}])
        assert plt.get_fignums() == []


class TestComparisonPanelDecoration:
    """The panel's reference line, centring and default label follow the
    mode it is decorated with: the top-level mode, else the mode every
    component sets when they agree, else the class default. A callable mode
    puts the line at the value it gives for the reference compared with
    itself, when that is a constant, and sets no default label."""

    def teardown_method(self):
        plt.close('all')

    @staticmethod
    def _panel(comparison_options, **plot_kwargs):
        plot = HistogramPlot({'A': _hist(np.arange(10.0) + 10.0),
                              'B': _hist(np.arange(10.0) + 12.0)}, **plot_kwargs)
        _, ax_ratio = plot.draw(comparison_options=comparison_options)
        return ax_ratio

    @staticmethod
    def _reference_lines(ax):
        return [float(line.get_ydata()[0]) for line in ax.lines
                if len(line.get_xdata()) == 2 and len(set(np.asarray(line.get_ydata()).tolist())) == 1]

    @pytest.mark.parametrize('mode, level', [
        pytest.param(lambda t, r: t / r, 1.0, id='ratio'),
        pytest.param(lambda t, r: (t - r) / r, 0.0, id='relative-difference'),
        pytest.param(lambda t, r: 100 * t / r, 100.0, id='percent'),
    ])
    def test_a_top_level_callable_is_decorated_at_its_reference_value(self, mode, level):
        ax_ratio = self._panel({'components': [{'reference': 'A', 'target': 'B'}], 'mode': mode})
        assert self._reference_lines(ax_ratio) == [level]
        low, high = ax_ratio.get_ylim()
        assert low < level < high and (level - low) == pytest.approx(high - level)
        assert ax_ratio.get_ylabel() == ''

    def test_a_callable_without_a_constant_draws_no_reference_line(self):
        ax_ratio = self._panel({'components': [{'reference': 'A', 'target': 'B'}],
                                'mode': lambda t, r: t - 0.5 * r})
        assert self._reference_lines(ax_ratio) == []
        assert ax_ratio.get_ylabel() == ''

    def test_a_component_callable_decorates_the_panel_left_unset(self):
        ax_ratio = self._panel({'components': [
            {'reference': 'A', 'target': 'B', 'mode': lambda t, r: (t - r) / r}]})
        assert self._reference_lines(ax_ratio) == [0.0]
        low, high = ax_ratio.get_ylim()
        assert low < 0.0 < high and -low == pytest.approx(high)
        assert ax_ratio.get_ylabel() == ''

    @pytest.mark.parametrize('mode, label, level', [
        ('ratio', 'Ratio', 1.0), ('difference', 'Difference', 0.0)])
    def test_a_named_mode_keeps_its_label_and_line(self, mode, label, level):
        component = {'reference': 'A', 'target': 'B'}
        for options in ({'components': [component], 'mode': mode},
                        {'components': [dict(component, mode=mode)]}):
            ax_ratio = self._panel(options)
            assert self._reference_lines(ax_ratio) == [level]
            assert ax_ratio.get_ylabel() == label

    def test_disagreeing_components_keep_the_class_default(self):
        ax_ratio = self._panel({'components': [
            {'reference': 'A', 'target': 'B', 'mode': 'difference'},
            {'reference': 'B', 'target': 'A'}]})
        assert self._reference_lines(ax_ratio) == [1.0]
        assert ax_ratio.get_ylabel() == 'Ratio'
        ax_ratio = self._panel({'components': [
            {'reference': 'A', 'target': 'B', 'mode': 'ratio'},
            {'reference': 'B', 'target': 'A', 'mode': 'difference'}]},
            config={'comparison_mode': 'difference'})
        assert self._reference_lines(ax_ratio) == [0.0]
        assert ax_ratio.get_ylabel() == 'Difference'


def test_histogram2d_divides_by_bin_area():
    """A 2D histogram divided by bin area scales its contents and its errors by
    that area instead of failing on the per-bin norm factor."""
    x = np.array([0.5, 0.5, 2.5, 2.5, 2.5])
    y = np.array([0.5, 2.5, 0.5, 2.5, 2.5])
    options = {'bins': 2, 'bin_range': [[0, 4], [0, 4]], 'evaluate_error': True}
    counts, _, _, errors = histogram2d(x, y, **options)
    content, x_edges, y_edges, density_errors = histogram2d(
        x, y, divide_bin_width=True, **options)
    assert x_edges.tolist() == [0.0, 2.0, 4.0]
    assert y_edges.tolist() == [0.0, 2.0, 4.0]
    assert content == pytest.approx(counts / 4.0)
    assert density_errors[1] == pytest.approx(errors[1] / 4.0)
