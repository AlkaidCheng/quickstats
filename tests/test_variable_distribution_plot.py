"""Tests for VariableDistributionPlot's resolution and comparison fixes."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_hex
from matplotlib.container import ErrorbarContainer

from quickstats.plots import VariableDistributionPlot, DistributionComparisonComponent, DistributionComparisonOptions
from tests.helpers import legend_texts, visible_patch_colors


def _frame(loc=0.0, n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({'x': rng.normal(loc, 1.0, n),
                         'w': rng.uniform(0.5, 1.5, n)})


@pytest.fixture
def data():
    return {'A': _frame(0.0, seed=0), 'B': _frame(0.5, seed=1)}


class TestReservedNames:

    @pytest.mark.parametrize('name', ['error', 'masked', 'comparison'])
    def test_a_suffix_or_scope_is_not_a_sample_name(self, name):
        with pytest.raises(ValueError, match=f"dataset name '{name}' is reserved"):
            VariableDistributionPlot({name: _frame()})


class TestResolution:

    def test_styles_map_reaches_the_histogram(self, data):
        plot = VariableDistributionPlot(
            data, styles_map={'A': {'hist': {'linestyle': ':'}}})
        ax = plot.draw('x')
        # matplotlib normalizes ':' to a dotted dash tuple
        dotted = matplotlib.lines._get_dash_pattern(':')
        linestyles = {patch.get_linestyle() for patch in ax.patches}
        assert any(ls in (':', 'dotted', dotted) for ls in linestyles)

    def test_color_map_colors_the_histogram(self, data):
        plot = VariableDistributionPlot(data, color_map={'A': 'red'})
        ax = plot.draw('x')
        facecolors = {tuple(np.round(p.get_facecolor()[:3], 4)) for p in ax.patches}
        assert tuple(np.round(matplotlib.colors.to_rgb('red'), 4)) in facecolors


class TestDrawOptions:
    """Draw arguments shape the histogram the plot records."""

    @pytest.fixture
    def counts(self):
        return {'A': pd.DataFrame({'x': [0.5, 1.5, 2.5, 3.5, 4.5],
                                   'w': [1.0, 2.0, 3.0, 4.0, 5.0]})}

    @staticmethod
    def _histogram(counts, **options):
        plot = VariableDistributionPlot(counts)
        plot.draw('x', **{'bins': 4, 'bin_range': (0, 4),
                          'normalize': False, **options})
        return plot.histograms['A']

    @pytest.mark.parametrize('options, content, edges', [
        ({}, [1, 1, 1, 1], [0, 1, 2, 3, 4]),
        ({'weight_name': 'w'}, [1, 2, 3, 4], [0, 1, 2, 3, 4]),
        ({'selection': 'x > 2'}, [0, 0, 1, 1], [0, 1, 2, 3, 4]),
        ({'overflow': True}, [1, 1, 1, 2], [0, 1, 2, 3, 4]),
        ({'bin_range': (1, 5)}, [1, 1, 1, 1], [1, 2, 3, 4, 5]),
        ({'bin_range': (1, 5), 'underflow': True}, [2, 1, 1, 1], [1, 2, 3, 4, 5]),
        ({'variable_scale': 2.0, 'bin_range': (0, 8)}, [1, 1, 1, 1], [0, 2, 4, 6, 8]),
        ({'bins': [0, 1, 3, 4]}, [1, 2, 1], [0, 1, 3, 4]),
    ], ids=['baseline', 'weight', 'selection', 'overflow', 'shifted-range',
            'underflow', 'variable-scale', 'variable-bins'])
    def test_a_draw_option_shapes_the_histogram(self, counts, options,
                                                content, edges):
        """Each draw option moves the bin contents and edges it is meant to move."""
        histogram = self._histogram(counts, **options)
        assert histogram.bin_content.tolist() == content
        assert histogram.bin_edges.tolist() == edges

    def test_clip_weight_sets_the_normalisation_denominator(self, counts):
        """clip_weight decides whether out-of-range entries count in the norm."""
        clipped = self._histogram(counts, normalize=True, clip_weight=True)
        unclipped = self._histogram(counts, normalize=True, clip_weight=False)
        assert clipped.bin_content.tolist() == [0.25] * 4
        assert unclipped.bin_content.tolist() == [0.2] * 4

    def test_divide_bin_width_scales_the_contents_and_their_errors(self, counts):
        """divide_bin_width divides the contents and the errors by the bin
        width, under a default label carrying the unit alone."""
        plain = VariableDistributionPlot(counts)
        plain.draw('x', show_error=True, bins=2, bin_range=(0, 4))
        density = VariableDistributionPlot(counts)
        ax = density.draw('x', show_error=True, bins=2, bin_range=(0, 4), divide_bin_width=True)
        assert ax.get_ylabel() == 'Fraction of Events / 1'
        assert density.histograms['A'].bin_content == pytest.approx(
            plain.histograms['A'].bin_content / 2.0)
        assert density.histograms['A'].bin_errors[1] == pytest.approx(
            np.asarray(plain.histograms['A'].bin_errors[1]) / 2.0)

        labelled = VariableDistributionPlot(counts)
        ax = labelled.draw('x', show_error=True, bins=2, bin_range=(0, 4), divide_bin_width=True,
                           unit='GeV')
        assert ax.get_ylabel() == 'Fraction of Events / GeV'

    def test_show_error_off_leaves_the_error_artists_flat(self, counts):
        """show_error=False leaves the histogram without errors and its bands flat."""
        from matplotlib.patches import Rectangle
        shown = VariableDistributionPlot(counts)
        ax = shown.draw('x', bins=4, bin_range=(0, 4), normalize=False,
                        show_error=True)
        assert shown.histograms['A'].has_errors()
        heights = [patch.get_height() for patch in ax.patches
                   if isinstance(patch, Rectangle)]
        assert heights and all(height > 0 for height in heights)
        hidden = VariableDistributionPlot(counts)
        ax = hidden.draw('x', bins=4, bin_range=(0, 4), normalize=False,
                         show_error=False)
        assert not hidden.histograms['A'].has_errors()
        assert all(patch.get_height() == 0 for patch in ax.patches
                   if isinstance(patch, Rectangle))


class TestComparison:

    def test_per_component_mode_is_honored(self, data):
        """The component's mode draws the comparison and, with the panel
        mode unset, decorates the panel."""
        plot = VariableDistributionPlot(
            data, config_map={'comparison': {'plot_format': 'errorbar'}},
            figure_index=None)
        result = plot.draw('x', comparison_options={'components': [
            {'reference': 'A', 'target': 'B', 'mode': 'difference'}]})
        assert isinstance(result, tuple) and len(result) == 2
        assert result[1].get_ylabel() == 'Difference'
        assert any(np.all(np.asarray(line.get_ydata()) == 0.0) for line in result[1].lines)

    def test_a_callable_mode_is_decorated_at_its_reference_value(self, data):
        _, ax_ratio = VariableDistributionPlot(data, figure_index=None).draw(
            'x', comparison_options={'components': [{'reference': 'A', 'target': 'B'}],
                                     'mode': lambda t, r: 100 * t / r})
        assert ax_ratio.get_ylabel() == ''
        assert any(np.all(np.asarray(line.get_ydata()) == 100.0) for line in ax_ratio.lines)
        low, high = ax_ratio.get_ylim()
        assert low < 100.0 < high and (100.0 - low) == pytest.approx(high - 100.0)

    @pytest.mark.parametrize('component, match', [
        ({'reference': 'A'}, "'target'"),
        ({'target': 'B'}, "'reference'"),
    ], ids=['target', 'reference'])
    def test_a_component_missing_a_role_raises(self, data, component, match):
        """A comparison component names both a target and a reference."""
        with pytest.raises(ValueError, match=match):
            VariableDistributionPlot(data).draw(
                'x', comparison_options={'components': [component]})


class TestComparisonOptionsObject:
    """The panel is read through DistributionComparisonOptions: the object draws what
    the dict draws, a component takes its target's resolved color, and a
    malformed panel is refused before drawing."""

    def teardown_method(self):
        plt.close('all')

    @staticmethod
    def _comparison_errorbars(ax_ratio):
        return [c for c in ax_ratio.containers if isinstance(c, ErrorbarContainer)]

    def test_the_options_object_draws_the_dict_panel(self, data):
        as_dict = {'components': [{'reference': 'A', 'target': 'B'}],
                   'mode': 'difference', 'ylabel': 'B - A', 'ylim': (-3, 3)}
        _, from_dict = VariableDistributionPlot(data).draw('x', comparison_options=as_dict)
        _, from_object = VariableDistributionPlot(data).draw('x', comparison_options=DistributionComparisonOptions(
            components=[DistributionComparisonComponent(reference='A', target='B')],
            mode='difference', ylabel='B - A', ylim=(-3, 3)))
        assert from_object.get_ylabel() == from_dict.get_ylabel() == 'B - A'
        assert from_object.get_ylim() == from_dict.get_ylim() == (-3, 3)
        assert [np.asarray(line.get_ydata()).tolist() for line in from_object.lines] == \
               [np.asarray(line.get_ydata()).tolist() for line in from_dict.lines]

    @pytest.mark.parametrize('stacked', [False, True], ids=['separate', 'stacked'])
    def test_a_component_takes_its_target_color(self, data, stacked):
        """The comparison takes the target's resolved color, a stack
        member's included, unless it names its own."""
        _, ax_ratio = VariableDistributionPlot(data, color_map={'B': 'green'}).draw(
            'x', stacked=stacked, comparison_options=[{'reference': 'A', 'target': 'B'}])
        (container,) = self._comparison_errorbars(ax_ratio)
        assert to_hex(container.lines[0].get_color()) == to_hex('green')
        _, ax_ratio = VariableDistributionPlot(data, color_map={'B': 'green'}).draw(
            'x', stacked=stacked, comparison_options=[{'reference': 'A', 'target': 'B',
                                                        'styles': {'color': 'blue'}}])
        (container,) = self._comparison_errorbars(ax_ratio)
        assert to_hex(container.lines[0].get_color()) == to_hex('blue')

    @pytest.mark.parametrize('stacked', [False, True], ids=['separate', 'stacked'])
    @pytest.mark.parametrize('color', [(0.0, 0.5, 0.0), [0.0, 0.5, 0.0]],
                             ids=['tuple', 'list'])
    def test_a_component_takes_an_rgb_target_color(self, data, stacked, color):
        _, ax_ratio = VariableDistributionPlot(data, color_map={'B': color}).draw(
            'x', stacked=stacked, comparison_options=[{'reference': 'A', 'target': 'B'}])
        (container,) = self._comparison_errorbars(ax_ratio)
        assert to_hex(container.lines[0].get_color()) == to_hex(color)

    def test_a_stack_member_takes_its_cycle_color_from_a_colormap(self, data):
        """The cycle of a colormap gives RGB colors, which reach the
        comparison of a stack member like a named color."""
        plot = VariableDistributionPlot(data, color_cycle='viridis')
        _, ax_ratio = plot.draw(
            'x', stacked=True, comparison_options=[{'reference': 'A', 'target': 'B'}])
        (container,) = self._comparison_errorbars(ax_ratio)
        assert to_hex(container.lines[0].get_color()) == to_hex(plot.get_colors()[1])

    def test_the_panel_error_format_is_the_component_default(self, data):
        _, ax_ratio = VariableDistributionPlot(data).draw(
            'x', show_error=True, comparison_options={'components': [{'reference': 'A', 'target': 'B'}],
                                     'error_format': 'fill'})
        assert any(isinstance(c, PolyCollection) for c in ax_ratio.collections)

    def test_a_histogram_component_is_refused(self, data):
        plot = VariableDistributionPlot(data)
        plt.close('all')
        with pytest.raises(ValueError, match="plot_format must be 'errorbar', got 'hist'"):
            plot.draw('x', comparison_options={'components': [{'reference': 'A', 'target': 'B'}],
                                               'plot_format': 'hist'})

    def test_an_unknown_key_is_refused_before_drawing(self, data):
        plot = VariableDistributionPlot(data)
        plt.close('all')
        with pytest.raises(ValueError, match=r"unknown comparison component option\(s\) \['style'\]"):
            plot.draw('x', comparison_options=[{'reference': 'A', 'target': 'B', 'style': {}}])
        assert plt.get_fignums() == []


class TestDatasetSelection:
    """An explicit selection is validated against the dataset names and the
    sample-group keys before any drawing starts."""

    def test_an_unknown_selection_raises_up_front(self, data):
        import matplotlib.pyplot as plt
        plot = VariableDistributionPlot(
            data, plot_options={'sig': {'samples': ['A']}})
        before = plt.get_fignums()
        with pytest.raises(
                ValueError,
                match=r"unknown dataset or sample group name\(s\): 'nope'; "
                      r"known: \['A', 'B', 'sig'\]"):
            plot.draw('x', datasets=['nope'])
        # the selection fails before a frame is drawn: no figure is created
        assert plt.get_fignums() == before

    def test_a_sample_group_selection_draws(self, data):
        plot = VariableDistributionPlot(
            data, plot_options={'sig': {'samples': ['A', 'B']}})
        ax = plot.draw('x', datasets=['sig'])
        assert ax.patches
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ['sig']


class TestSampleGroupAtoms:
    """The sample-group keys of plot_options classify against the loaded
    samples: a key naming a sample holds per-sample options; any other key
    names a group, registered as a naming atom under the 'group' role."""

    @pytest.mark.parametrize('plot_options, match', [
        ({'sig.high': {'samples': ['A']}},
         r"group name 'sig\.high' contains '\.'.*label_map"),
        ({'sig*': {'samples': ['A']}},
         r"group name 'sig\*' contains '\*'.*wildcard"),
        ({'A': {'samples': ['A', 'B']}},
         r"'A' names a loaded sample.*may only be \['A'\], got \['A', 'B'\].*label_map"),
    ], ids=['dotted', 'wildcard', 'sample-name'])
    def test_an_invalid_group_key_is_refused(self, data, plot_options, match):
        """A key that cannot be a naming atom is refused, with the fix in the message."""
        with pytest.raises(ValueError, match=match):
            VariableDistributionPlot(data, plot_options=plot_options)

    def test_the_per_sample_options_idiom_draws(self, data):
        # a key naming a loaded sample holds that sample's own options:
        # no 'samples' entry needed, and the entries reach its artists
        plot = VariableDistributionPlot(
            data, plot_options={'A': {'styles': {'linestyle': '--'}}})
        ax = plot.draw('x')
        dashed = matplotlib.lines._get_dash_pattern('--')
        linestyles = {patch.get_linestyle() for patch in ax.patches}
        assert any(ls in ('--', 'dashed', dashed) for ls in linestyles)
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ['A', 'B']

    def test_a_valid_grouped_draw_renders(self, data):
        plot = VariableDistributionPlot(
            data, plot_options={'sig': {'samples': ['A']},
                                'bkg': {'samples': ['B']}})
        ax = plot.draw('x')
        assert ax.patches
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            'sig', 'bkg']

    def test_group_keys_are_styling_domains(self, data):
        plot = VariableDistributionPlot(
            data, plot_options={'sig': {'samples': ['A', 'B']}},
            color_map={'sig': 'red'})
        ax = plot.draw('x', datasets=['sig'])
        facecolors = {tuple(np.round(p.get_facecolor()[:3], 4))
                      for p in ax.patches}
        assert tuple(np.round(matplotlib.colors.to_rgb('red'), 4)) in facecolors

    def test_a_group_of_other_samples_stays_refused_on_reload(self, data):
        # replacing the data reclassifies every key: a group whose explicit
        # samples are not [key] may not take a new sample's name, and a
        # rejected load leaves the plot unchanged
        plot = VariableDistributionPlot(
            data, plot_options={'sig': {'samples': ['A']}})
        with pytest.raises(
                ValueError,
                match=r"'sig' names a loaded sample.*got \['A'\]"):
            plot.load_data({'sig': _frame(seed=2)})
        assert plot.dataset_names == ['A', 'B']

    def test_a_latent_group_flips_to_per_sample_options_on_reload(self, data):
        # a group with no 'samples' entry is latent until a sample of its
        # name arrives, at which point it holds that sample's options
        plot = VariableDistributionPlot(
            data, plot_options={'sig': {'styles': {'linestyle': '--'}}})
        plot.load_data({'sig': _frame(seed=2)})
        assert plot.dataset_names == ['sig']
        ax = plot.draw('x')
        dashed = matplotlib.lines._get_dash_pattern('--')
        linestyles = {patch.get_linestyle() for patch in ax.patches}
        assert any(ls in ('--', 'dashed', dashed) for ls in linestyles)
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ['sig']


class TestSampleGroupOptions:
    """The options of a sample group are validated when the group is drawn."""

    @pytest.mark.parametrize('plot_options, match', [
        ({'S': {'samples': ['nope']}}, 'nope'),
        ({'S': {'samples': ['A'], 'plot_format': 'scatter'}}, 'scatter'),
    ], ids=['unknown-sample', 'unknown-plot-format'])
    def test_an_invalid_group_option_is_refused(self, data, plot_options, match):
        """An unknown sample or plot format in a group's options raises."""
        with pytest.raises(Exception, match=match):
            VariableDistributionPlot(data, plot_options).draw('x')


class TestStacked:

    def test_stacked_draws(self, data):
        ax = VariableDistributionPlot(data).draw('x', stacked=True)
        assert ax.patches

    def test_the_stacks_are_numbered_from_one(self, data):
        """Samples with no stack_index share the stack 'stacked_1', so its
        members register as 'stacked_1.<sample>' and no 'stacked_0' exists."""
        plot = VariableDistributionPlot(data)
        plot.draw('x', stacked=True)
        assert list(plot.resolve_group_options(stacked=True)) == ['stacked_1']
        assert set(plot.legend_data.to_flat_dict()) == {'stacked_1.A', 'stacked_1.B'}

    @pytest.mark.parametrize('index', [0, 3])
    def test_an_explicit_stack_index_names_the_stack(self, data, index):
        """A stack_index given in plot_options names the stack, 0 included."""
        plot = VariableDistributionPlot(
            data, plot_options={'A': {'stack_index': index}, 'B': {'stack_index': index}})
        plot.draw('x', stacked=True)
        assert set(plot.legend_data.to_flat_dict()) == {f'stacked_{index}.A', f'stacked_{index}.B'}

    @pytest.mark.parametrize('config', [
        pytest.param({'combine_stacked_error': True}, id='plain'),
        pytest.param({'stacked_1.combine_stacked_error': True}, id='stack-scoped'),
    ])
    def test_the_combined_stacked_error_is_named_by_its_stack(self, data, config):
        # the band covers the whole stack, so it is its own object: named by
        # config['stacked_object_id'] and addressable under that name
        plot = VariableDistributionPlot(
            data, config=config,
            label_map={'stacked_1.error': 'Total uncertainty'})
        ax = plot.draw('x', stacked=True, show_error=True)
        texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert 'Total uncertainty' in texts

    @pytest.mark.parametrize('options, expected', [
        ({}, ['B', 'A']),
        ({'label_map': {'stacked_1.A': 'Signal'}}, ['B', 'Signal']),
        ({'label_map': {'A': 'Signal'}}, ['B', 'Signal']),
        ({'label_map': {'stacked_1': 'Stack'}}, ['B', 'A']),
        ({'label_map': {'stacked_1.A': 'Signal'},
          'plot_options': {'A': {'styles': {'label': 'Own label'}}}}, ['B', 'Own label']),
    ], ids=['default', 'member', 'bare', 'stack', 'plot-options'])
    def test_the_members_are_labeled_under_the_stack(self, data, options, expected):
        """The members of a stack are legend entries of their own: named by
        default, relabeled by a '<stack>.<sample>' or bare sample entry,
        untouched by the stack's own entry, and a label in the sample's
        plot_options styles takes priority as in a separate draw."""
        plot = VariableDistributionPlot(data, **options)
        ax = plot.draw('x', stacked=True)
        assert [t.get_text() for t in ax.get_legend().get_texts()] == expected
        assert set(plot.legend_data.to_flat_dict()) == {'stacked_1.A', 'stacked_1.B'}

    def test_class_state_not_mutated(self, data):
        import copy
        before = copy.deepcopy(VariableDistributionPlot.STYLES)
        plot = VariableDistributionPlot(data, styles={'hist': {'linewidth': 3}})
        plot.draw('x')
        plot.draw('x', stacked=True)
        assert VariableDistributionPlot.STYLES == before


class TestErrorFirstLegendLabels:
    """A target's legend entry reads the target's label whichever of its
    plot and error artists is drawn first (the error_on_top config option);
    the '<name>.error' label appears only when the error decoration has an
    entry of its own (isolate_error_legend)."""

    @pytest.mark.parametrize('error_on_top', [True, False],
                             ids=['error-on-top', 'error-first'])
    @pytest.mark.parametrize('stacked, expected', [
        (False, ['Signal', 'B']),
        (True, ['B', 'Signal']),
    ], ids=['separate', 'stacked'])
    def test_the_entry_reads_the_target_label(self, data, error_on_top,
                                              stacked, expected):
        """The target label, mapped or not, labels the shared entry of a
        separate target and of each stack member."""
        plot = VariableDistributionPlot(data, config={'error_on_top': error_on_top},
                                        label_map={'A': 'Signal'})
        ax = plot.draw('x', stacked=stacked)
        assert legend_texts(ax) == expected
        assert {container.get_label() for container in ax.containers} == \
               {'Signal', 'B'}

    @pytest.mark.parametrize('error_on_top', [True, False],
                             ids=['error-on-top', 'error-first'])
    @pytest.mark.parametrize('stacked, expected', [
        (False, ['A', 'A.error', 'B', 'B.error']),
        (True, ['B', 'B.error', 'A', 'A.error']),
    ], ids=['separate', 'stacked'])
    def test_an_isolated_error_keeps_its_own_entry(self, data, error_on_top,
                                                   stacked, expected):
        """With isolate_error_legend each error decoration is a
        '<name>.error' entry of its own, whichever artist is drawn first."""
        plot = VariableDistributionPlot(
            data, config={'error_on_top': error_on_top,
                          'isolate_error_legend': True})
        assert legend_texts(plot.draw('x', stacked=stacked)) == expected


def _handle_colors(plot):
    """The colors of the legend handles, in draw order."""
    import matplotlib.colors as mcolors
    legend = plot.axes[0].get_legend()
    return [mcolors.to_hex(handle.get_edgecolor()
                           if hasattr(handle, 'get_edgecolor')
                           else handle.get_color())
            for handle in legend.legend_handles]


class TestStackInheritColor:
    """A member of a stack reads inherit_color from its own entry, else the
    stack's, else the plot's; a member that inherits nothing draws its
    error decoration in the color of the error styles entry."""

    @staticmethod
    def _member_colors(data, **options):
        """Per member: the drawn color of its histogram and the facecolor
        of its error decoration, with the color of the error styles entry."""
        plot = VariableDistributionPlot(data, **options)
        plot.draw('x', show_error=True, stacked=True)
        entries = plot.legend_data.to_flat_dict()
        colors = {}
        for name in ('A', 'B'):
            key = plot.legend_data.format('stacked_1', name)
            _, error = entries[key].handle
            colors[name] = (to_hex(plot.get_drawn_plot_color(key)),
                            to_hex(error.patches[0].get_facecolor()))
        return colors, to_hex(plot.get_target_styles('bar')['color'])

    @classmethod
    def _member_inherits(cls, data, **options):
        colors, _ = cls._member_colors(data, **options)
        return {name: plot == error for name, (plot, error) in colors.items()}

    def test_inherit_color_off_draws_the_stack(self, data):
        """With inherit_color off the stack draws, and every member's error
        decoration takes the color of the error styles entry."""
        colors, entry_color = self._member_colors(data, config={'inherit_color': False})
        assert {error for _, error in colors.values()} == {entry_color}
        assert all(plot != entry_color for plot, _ in colors.values())

    @pytest.mark.parametrize('options, expected', [
        ({'config_map': {'stacked_1.A': {'inherit_color': False}}}, {'A': False, 'B': True}),
        ({'config_map': {'A': {'inherit_color': False}}}, {'A': False, 'B': True}),
        ({'config_map': {'stacked_1': {'inherit_color': False}}}, {'A': False, 'B': False}),
        ({'config_map': {'stacked_1': {'inherit_color': False}, 'A': {'inherit_color': True}}},
         {'A': True, 'B': False}),
        ({'config': {'inherit_color': False}, 'config_map': {'A': {'inherit_color': True}}},
         {'A': True, 'B': False}),
    ], ids=['qualified', 'bare', 'stack', 'member-over-stack', 'member-over-plot'])
    def test_a_member_reads_its_own_entry_else_the_stack(self, data, options, expected):
        """A member's own entry, 'stacked_1.A' or bare 'A', decides for that
        member; without one the stack's entry, else the plot's, decides."""
        assert self._member_inherits(data, **options) == expected

    def test_an_explicit_error_color_stands_without_inheritance(self, data):
        """An error color given in a sample's plot_options is drawn whether
        or not the sample inherits."""
        plot = VariableDistributionPlot(
            data, config={'inherit_color': False},
            plot_options={'A': {'error_styles': {'color': 'purple'}}})
        plot.draw('x', show_error=True, stacked=True)
        _, error = plot.legend_data.to_flat_dict()['stacked_1.A'].handle
        assert to_hex(error.patches[0].get_facecolor()) == to_hex('purple')


class TestColorCycleConsumption:
    """The cycle advances only for a target that takes a color from it."""

    @pytest.mark.parametrize('build_first', [
        lambda data: VariableDistributionPlot(
            data, plot_options={name: {'samples': [name]} for name in ('A', 'B')},
            color_map={'A': 'red'}),
        lambda data: VariableDistributionPlot(
            data, plot_options={'A': {'samples': ['A'], 'styles': {'color': 'red'}},
                                'B': {'samples': ['B']}}),
    ], ids=['mapped', 'styled'])
    def test_a_target_with_its_own_colour_does_not_consume_a_cycle_colour(
            self, data, build_first):
        """Giving the first target its own colour leaves the cycle for the second."""
        coloured = build_first(data)
        plain = VariableDistributionPlot(
            data, plot_options={name: {'samples': [name]} for name in ('A', 'B')})
        coloured.draw(column_name='x')
        plain.draw(column_name='x')
        # 'B' takes the first cycle color either way: giving 'A' a color of
        # its own must not shift what the next unmapped target draws
        assert _handle_colors(coloured)[1] == _handle_colors(plain)[0]


class TestCombinedStackedErrorColor:
    """A combined stacked error band without an explicit color inherits the
    realized color of the drawn stack."""

    def test_the_combined_band_inherits_the_stack_color(self):
        rng = np.random.default_rng(3)
        data = {'s1': pd.DataFrame({'v': rng.normal(5, 2, 300)}),
                's2': pd.DataFrame({'v': rng.normal(4, 2, 300)})}
        plot = VariableDistributionPlot(
            data,
            plot_options={'s1': {'stack_index': 0}, 's2': {'stack_index': 0}},
            config={'combine_stacked_error': True})
        ax = plot.draw('v', stacked=True)
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_hex
        shade = visible_patch_colors(ax)
        # the band takes a stack color, not the base gray default
        assert to_hex('gray') not in shade
        plt.close('all')


class TestStackColorEntry:
    """A stack draws its members one colour each, so a colour entry for the
    stack itself ('stacked_1') colors the stack's own artists: its combined
    error band and the masked parts of its members, never the members."""

    @staticmethod
    def _member_colors(plot):
        """The drawn colour of each member of the stack, by member name."""
        return {name: to_hex(plot.get_drawn_plot_color(plot.legend_data.format('stacked_1', name)))
                for name in ('A', 'B')}

    @pytest.mark.parametrize('options', [
        {'color_map': {'stacked_1': 'red'}},
        {'styles': {'stacked_1.hist': {'color': 'red'}}},
    ], ids=['color-map', 'styles'])
    def test_the_members_keep_their_own_colours(self, data, options):
        """A stack-level colour draws without error and reaches no member:
        the members take their own entries, else the cycle, as when the
        stack carries no colour."""
        plot = VariableDistributionPlot(data, **options)
        ax = plot.draw('x', stacked=True)
        plain = VariableDistributionPlot(data)
        plain.draw('x', stacked=True)
        assert self._member_colors(plot) == self._member_colors(plain)
        assert to_hex('red') not in visible_patch_colors(ax)

    def test_a_member_entry_colours_that_member_alone(self, data):
        """Next to a stack-level entry, a member's own entry colours that
        member, and the other members draw as without the stack's entry."""
        plot = VariableDistributionPlot(data, color_map={'stacked_1': 'red', 'A': 'green'})
        plot.draw('x', stacked=True)
        reference = VariableDistributionPlot(data, color_map={'A': 'green'})
        reference.draw('x', stacked=True)
        colors = self._member_colors(plot)
        assert colors['A'] == to_hex('green')
        assert colors == self._member_colors(reference)

    def test_the_stack_entry_colours_the_combined_error_band(self, data):
        """The combined band is the stack's own artist: it takes the stack's
        colour entry, while the members stay coloured one by one."""
        plot = VariableDistributionPlot(
            data, color_map={'stacked_1': 'red'},
            config={'combine_stacked_error': True})
        plot.draw('x', show_error=True, stacked=True)
        band = plot.get_handle('stacked_1.error')
        assert to_hex(band.patches[0].get_facecolor()) == to_hex('red')
        assert to_hex('red') not in self._member_colors(plot).values()

    def test_the_per_member_errors_follow_their_members(self, data):
        """Without a combined band, each member's error decoration takes its
        member's colour, not the stack's."""
        plot = VariableDistributionPlot(data, color_map={'stacked_1': 'red', 'A': 'green'})
        plot.draw('x', show_error=True, stacked=True)
        for name in ('A', 'B'):
            plot_handle, error_handle = plot.get_handle(plot.legend_data.format('stacked_1', name))
            assert (to_hex(error_handle.patches[0].get_facecolor())
                    == to_hex(plot_handle.get_edgecolor()))


class TestMaskedStyles:
    """A masked sample drawn as points takes its masked.errorbar styles: the
    sample's own entry over the base one, and the stack's entry for the
    members of a stack."""

    MASKED_X = [3.0, 3.5, 4.5, 5.5, 6.0]

    @pytest.fixture
    def counts(self):
        """Two samples with one to ten entries in the ten unit bins of (0, 10)."""
        x = np.repeat(np.arange(10) + 0.5, np.arange(1, 11))
        return {'A': pd.DataFrame({'x': x}), 'B': pd.DataFrame({'x': x})}

    @staticmethod
    def _draw(counts, stacked=False, styles=None, **options):
        """Draw both samples as lines with the bins in (3, 6) masked."""
        plot = VariableDistributionPlot(
            counts,
            plot_options={name: {'mask_condition': (3.0, 6.0)} for name in counts},
            config={'plot_format': 'errorbar'},
            styles={'errorbar': {'marker': 'none', 'linestyle': '-', 'linewidth': 2},
                    **(styles or {})},
            **options)
        plot.draw('x', bins=10, bin_range=(0.0, 10.0), normalize=False, stacked=stacked)
        return plot

    @staticmethod
    def _line(plot, domain):
        """The line of the handle registered under `domain`, None when there is none."""
        handle = plot.get_handle(domain)
        return None if handle is None else handle[0]

    def test_a_sample_entry_styles_its_masked_part(self, counts):
        """A styles_map entry for a sample draws its masked part in it, and
        a sample without an entry leaves its masked bins out."""
        plot = self._draw(counts,
                          styles_map={'A': {'masked.errorbar': {'color': 'red',
                                                                'linestyle': '--'}}})
        masked = self._line(plot, 'A.masked')
        assert masked is not None
        assert to_hex(masked.get_color()) == to_hex('red')
        assert masked.get_linestyle() == '--'
        assert masked.get_xdata() == pytest.approx(self.MASKED_X)
        assert to_hex(self._line(plot, 'A').get_color()) != to_hex('red')
        assert self._line(plot, 'B.masked') is None

    def test_the_base_entry_applies_to_every_sample(self, counts):
        """A bare masked.errorbar entry draws the masked part of every sample
        in the colour of its visible part."""
        plot = self._draw(counts, styles={'masked.errorbar': {'linestyle': '--'}})
        for name in ('A', 'B'):
            masked = self._line(plot, f'{name}.masked')
            assert masked is not None
            assert masked.get_linestyle() == '--'
            assert masked.get_xdata() == pytest.approx(self.MASKED_X)
            assert to_hex(masked.get_color()) == to_hex(self._line(plot, name).get_color())

    def test_a_stack_takes_the_entry_named_after_it(self, counts):
        """The masked parts of a stack's members draw in the stack's entry and
        share the stack's masked legend entry; a member's own entry does not
        reach the stack."""
        plot = self._draw(counts, stacked=True,
                          styles={'A.masked.errorbar': {'linestyle': '--'},
                                  'stacked_1.masked.errorbar': {'color': 'red',
                                                                'linestyle': ':'}},
                          label_map={'stacked_1.masked': 'blinded'})
        masked = self._line(plot, 'stacked_1.masked')
        assert masked is not None
        assert to_hex(masked.get_color()) == to_hex('red')
        assert masked.get_linestyle() == ':'
        assert 'blinded' in [t.get_text() for t in plot.axes[0].get_legend().get_texts()]
        lines = plot.axes[0].lines
        assert len([line for line in lines if line.get_linestyle() == ':']) == 2
        assert not [line for line in lines if line.get_linestyle() == '--']

    @pytest.mark.parametrize('options, expected', [
        ({}, 'red'),
        ({'styles': {'stacked_1.masked.errorbar': {'color': 'blue'}}}, 'blue'),
        ({'color_map': {'stacked_1.masked': 'blue'}}, 'blue'),
    ], ids=['stack', 'masked-styles', 'masked-entry'])
    def test_the_stack_colour_entry_reaches_the_masked_parts(self, counts, options, expected):
        """The stack's own colour entry colours the masked parts of its
        members when they name no colour of their own; the members keep
        their own colours."""
        color_map = {'stacked_1': 'red', 'A': 'green', **options.get('color_map', {})}
        styles = {'masked.errorbar': {'linestyle': '--'}, **options.get('styles', {})}
        plot = self._draw(counts, stacked=True, styles=styles, color_map=color_map)
        masked = self._line(plot, 'stacked_1.masked')
        assert to_hex(masked.get_color()) == to_hex(expected)
        assert to_hex(self._line(plot, 'stacked_1.A').get_color()) == to_hex('green')
        assert to_hex(self._line(plot, 'stacked_1.B').get_color()) not in {to_hex('red'), to_hex('green')}
        # every member's masked part draws in the stack's colour
        assert len([line for line in plot.axes[0].lines
                    if line.get_linestyle() == '--'
                    and to_hex(line.get_color()) == to_hex(expected)]) == 2

    @pytest.mark.parametrize('label_map, expected', [
        ({}, 'stacked_1 (masked)'),
        ({'stacked_1': 'Stack'}, 'Stack (masked)'),
    ], ids=['name', 'label'])
    def test_the_stack_masked_entry_is_labeled_after_the_stack(self, counts, label_map, expected):
        """The masked template fills with the stack's own label, its name
        without one, rather than with the labels of its members."""
        plot = self._draw(counts, stacked=True,
                          styles={'masked.errorbar': {'linestyle': '--'}},
                          label_map=label_map)
        texts = [t.get_text() for t in plot.axes[0].get_legend().get_texts()]
        assert texts == ['B', 'A', expected]

    @pytest.mark.parametrize('stacked', [False, True], ids=['single', 'stacked'])
    def test_a_hist_draw_resolves_no_masked_styles(self, counts, stacked):
        """A histogram draw leaves its masked bins out, so neither a sample
        nor a stack carries masked styles from a masked.hist entry."""
        plot = VariableDistributionPlot(counts, styles={'masked.hist': {'alpha': 0.5},
                                                        'stacked_1.masked.hist': {'alpha': 0.5}})
        options = plot.resolve_group_options(stacked=stacked)
        assert list(options) == (['stacked_1'] if stacked else ['A', 'B'])
        assert all(target['masked_styles'] is None for target in options.values())
