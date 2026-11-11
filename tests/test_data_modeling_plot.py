"""Tests for DataModelingPlot: mapping-only intake, kind aliases, per-target
format resolution, the standard constructor surface, the draw options and the
comparison panel."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest
from matplotlib.patches import Polygon, Rectangle

from quickstats.concepts import Histogram1D, StackedHistogram
from quickstats.plots import DataModelingPlot
from quickstats.plots.core import PlotFormat, ErrorDisplayFormat
from tests.helpers import legend_texts


@pytest.fixture
def hist():
    return Histogram1D(bin_content=np.array([1., 2., 3.]),
                       bin_edges=np.array([0., 1., 2., 3.]))


@pytest.fixture
def hist2():
    return Histogram1D(bin_content=np.array([2., 3., 2.]),
                       bin_edges=np.array([0., 1., 2., 3.]))


@pytest.fixture
def stack():
    """A two-member stack over the fixtures' binning."""
    edges = np.array([0., 1., 2., 3.])
    return StackedHistogram({
        's1': Histogram1D(bin_content=np.array([2., 3., 2.]), bin_edges=edges),
        's2': Histogram1D(bin_content=np.array([1., 1., 1.]), bin_edges=edges),
    })


@pytest.fixture
def plot(hist, hist2):
    return DataModelingPlot({'obs': hist, 'fit': hist2})


class TestMappingOnlyIntake:
    """Data is a mapping of at least two named datasets, and a draw names
    targets for both data and models."""

    def test_a_single_histogram_is_rejected(self, hist):
        with pytest.raises(TypeError, match='HistogramPlot'):
            DataModelingPlot(hist)

    def test_a_one_element_mapping_is_rejected(self, hist):
        with pytest.raises(ValueError, match='at least two named datasets'):
            DataModelingPlot({'obs': hist})

    def test_an_empty_mapping_is_rejected(self):
        with pytest.raises(ValueError, match='at least two named datasets'):
            DataModelingPlot({})

    @pytest.mark.parametrize(
        'data_targets, model_targets, match',
        [
            (None, 'fit', 'data_targets must name at least one dataset'),
            ('obs', None, 'model_targets must name at least one dataset'),
            ('obs', [], 'model_targets'),
        ],
        ids=['data', 'model', 'empty-list'],
    )
    def test_a_kind_naming_no_dataset_is_refused(
        self,
        plot,
        data_targets,
        model_targets,
        match,
    ):
        """A kind that names no dataset is refused."""
        with pytest.raises(ValueError, match=match):
            plot.draw(data_targets, model_targets)

    def test_a_none_target_is_an_unknown_name(self, plot):
        with pytest.raises(ValueError, match='unknown dataset'):
            plot.draw([None], 'fit')

    def test_an_unknown_target_is_rejected_up_front(self, plot):
        with pytest.raises(ValueError, match='unknown dataset'):
            plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['nope']})


class TestReservedKindNames:
    """Dataset and comparison kinds remain distinct from dataset names."""

    @pytest.mark.parametrize(
        'name, reserved',
        [
            ('DATA', True),
            ('MODEL', True),
            ('COMPARISON', True),
            ('masked', True),
            ('error', True),
            ('comparison', True),
            ('obs', False),
            ('pdf', False),
            ('data', False),
            ('model', False),
            ('BINNED', False),
            ('ANALYTIC', False),
        ],
        ids=['DATA', 'MODEL', 'COMPARISON', 'masked', 'error', 'comparison',
             'obs', 'pdf', 'data', 'model', 'BINNED', 'ANALYTIC'],
    )
    def test_a_dataset_name_is_accepted_unless_it_is_a_kind(
        self,
        hist,
        hist2,
        name,
        reserved,
    ):
        """A dataset name is refused when, and only when, it spells a kind
        or one of the histogram family's suffixes and scopes."""
        if reserved:
            with pytest.raises(ValueError, match='is reserved'):
                DataModelingPlot({name: hist, 'other': hist2})
        else:
            plot = DataModelingPlot({name: hist, 'other': hist2})
            assert list(plot.data) == [name, 'other']

    def test_the_kinds_join_the_family_reservations(self):
        assert DataModelingPlot.RESERVED_NAMES == frozenset(
            {'DATA', 'MODEL', 'COMPARISON', 'error', 'masked', 'comparison'})


class TestKindAliasStyling:
    """Kind aliases provide defaults below dataset-specific entries."""

    def test_a_kind_wide_user_override_applies(self, hist):
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist},
            styles_map={'MODEL': {'hist': {'linewidth': 4}}})
        options = plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['fit']})
        assert options['fit']['styles']['linewidth'] == 4
        assert 'linewidth' not in options['obs']['styles']

    def test_a_target_entry_beats_the_kind_default(self, hist):
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist},
            analytic_model=True,
            styles_map={
                'MODEL': {'errorbar': {
                    'linewidth': 4,
                    'linestyle': '--',
                }},
                'fit': {'errorbar': {'linestyle': ':'}},
            },
        )
        options = plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['fit']})
        assert options['fit']['styles']['linewidth'] == 4
        assert options['fit']['styles']['linestyle'] == ':'
        assert options['obs']['styles']['linestyle'] == 'none'

    def test_a_base_masked_entry_applies_under_the_kind_default(self, hist):
        """A bare masked.errorbar entry reaches every target drawn as points,
        below the MODEL kind default of the class."""
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist},
            analytic_model=True,
            styles={'masked.errorbar': {'color': 'red', 'linestyle': ':'}})
        options = plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['fit']})
        assert options['fit']['masked_styles']['color'] == 'red'
        assert options['fit']['masked_styles']['linestyle'] == '--'
        assert options['obs']['masked_styles']['color'] == 'red'
        assert options['obs']['masked_styles']['linestyle'] == ':'

    def test_a_mapped_color_reaches_the_target(self, hist):
        plot = DataModelingPlot({'obs': hist, 'fit': hist},
                                color_map={'fit': 'red'})
        options = plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['fit']})
        assert options['fit']['styles']['color'] == 'red'

    def test_a_kind_color_applies_below_a_target_color(self, hist):
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist, 'alt': hist},
            color_map={'MODEL': 'red', 'fit': 'blue'},
        )
        options = plot.resolve_plot_options({
            'DATA': ['obs'],
            'MODEL': ['fit', 'alt'],
        })
        assert options['fit']['styles']['color'] == 'blue'
        assert options['alt']['styles']['color'] == 'red'


class TestBinnedComparison:
    """The binned comparison panel draws with the class's declared histogram
    format instead of being rejected by the comparison validator."""

    def test_default_binned_comparison_draws(self, hist):
        plot = DataModelingPlot({'obs': hist, 'fit': hist})
        result = plot.draw(
            'obs', 'fit',
            comparison_options={'components': [{'reference': 'fit', 'target': 'obs'}]})
        assert isinstance(result, tuple) and len(result) == 2
        assert len(result[1].patches) > 0

    @pytest.mark.parametrize(
        'analytic_model, plot_format, error_format',
        [
            (False, PlotFormat.HIST, ErrorDisplayFormat.SHADE),
            (True, PlotFormat.ERRORBAR, ErrorDisplayFormat.ERRORBAR),
        ],
    )
    def test_comparison_defaults_follow_the_model_mode(
        self,
        hist,
        analytic_model,
        plot_format,
        error_format,
    ):
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist},
            analytic_model=analytic_model,
        )
        defaults = plot.get_comparison_defaults()
        assert defaults['plot_format'] == plot_format
        assert defaults['error_format'] == error_format

    def test_comparison_kind_entry_overrides_the_mode_default(self, hist):
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist},
            config_map={'COMPARISON': {
                'plot_format': 'errorbar',
                'error_format': 'errorbar',
            }},
        )
        defaults = plot.get_comparison_defaults()
        assert defaults['plot_format'] == PlotFormat.ERRORBAR
        assert defaults['error_format'] == ErrorDisplayFormat.ERRORBAR


class TestCtorSurface:
    """The ctor exposes the standard map surface of its bases."""

    def test_color_map_reaches_the_artist(self, hist, hist2):
        plot = DataModelingPlot({'obs': hist, 'fit': hist2},
                                analytic_model=True,
                                color_map={'obs': 'red'})
        ax = plot.draw('obs', 'fit')
        colors = {matplotlib.colors.to_hex(line.get_color())
                  for line in ax.lines}
        assert matplotlib.colors.to_hex('red') in colors

    def test_unmapped_targets_fall_back_to_the_cycle(self, hist, hist2):
        # a mapped target takes its map color without consuming a cycle
        # slot, so the first unmapped target gets the first cycle color
        with_map = DataModelingPlot({'obs': hist, 'fit': hist2},
                                    color_map={'obs': 'red'})
        without_map = DataModelingPlot({'obs': hist, 'fit': hist2})
        targets = {'DATA': ['obs'], 'MODEL': ['fit']}
        with_map_options = with_map.resolve_plot_options(targets)
        without_map_options = without_map.resolve_plot_options(targets)
        assert with_map_options['obs']['styles']['color'] == 'red'
        assert (with_map_options['fit']['styles']['color']
                == without_map_options['obs']['styles']['color'])

    def test_color_cycle_map_is_accepted(self, hist, hist2):
        plot = DataModelingPlot({'obs': hist, 'fit': hist2},
                                color_cycle_map={'obs': 'viridis'})
        assert plot.color_cycle_map.get('obs') is not None


class TestFormatResolution:
    """Formats resolve by dataset, then kind, then the global config."""

    def test_mode_defaults_resolve_by_kind(self, hist, hist2):
        targets = {'DATA': ['obs'], 'MODEL': ['fit']}
        binned = DataModelingPlot({'obs': hist, 'fit': hist2})
        options = binned.resolve_plot_options(targets)
        assert options['obs']['plot_format'] == PlotFormat.HIST
        assert options['obs']['error_format'] == ErrorDisplayFormat.SHADE
        analytic = DataModelingPlot({'obs': hist, 'fit': hist2},
                                    analytic_model=True)
        options = analytic.resolve_plot_options(targets)
        assert options['obs']['plot_format'] == PlotFormat.ERRORBAR
        assert options['obs']['error_format'] == ErrorDisplayFormat.ERRORBAR
        assert options['fit']['error_format'] == ErrorDisplayFormat.FILL

    def test_selected_mode_defaults_are_stored_by_kind(self, hist, hist2):
        binned = DataModelingPlot({'obs': hist, 'fit': hist2})
        assert binned.config['DATA.plot_format'] == 'hist'
        assert binned.config['MODEL.error_format'] == 'shade'
        assert binned.config['COMPARISON.plot_format'] == 'hist'

        analytic = DataModelingPlot(
            {'obs': hist, 'fit': hist2},
            analytic_model=True,
        )
        assert analytic.config['DATA.plot_format'] == 'errorbar'
        assert analytic.config['MODEL.error_format'] == 'fill'
        assert analytic.config['COMPARISON.plot_format'] == 'errorbar'

    def test_a_kind_entry_overrides_the_mode_default(self, hist, hist2):
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist2},
            config_map={'DATA': {
                'plot_format': 'errorbar',
                'error_format': 'errorbar',
            }},
        )
        options = plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['fit']})
        assert options['obs']['plot_format'] == PlotFormat.ERRORBAR
        assert options['obs']['error_format'] == ErrorDisplayFormat.ERRORBAR

    def test_exact_target_entry_overrides_the_kind_default(self, hist, hist2):
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist2},
            config_map={'obs': {'plot_format': 'errorbar',
                                'error_format': 'errorbar'}})
        options = plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['fit']})
        assert options['obs']['plot_format'] == PlotFormat.ERRORBAR
        assert options['obs']['error_format'] == ErrorDisplayFormat.ERRORBAR
        # the untouched target keeps the kind default
        assert options['fit']['plot_format'] == PlotFormat.HIST

    def test_wildcard_scope_reaches_a_target_option(self, hist, hist2):
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist2},
            config_map={'ob*': {'isolate_error_legend': True}})
        options = plot.resolve_plot_options({'DATA': ['obs'],
                                             'MODEL': ['fit']})
        assert options['obs']['error_styles']['label'] == 'obs.error'

    def test_a_target_cannot_be_both_data_and_a_model(self, plot):
        with pytest.raises(RuntimeError, match='overlap'):
            plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['obs']})


class TestStylesAndStability:
    """User styles land on the artists without collisions, and draws do not
    mutate shared state."""

    def test_kind_aliases_reach_the_drawn_model(self, hist, hist2):
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist2},
            analytic_model=True,
            styles={'MODEL.errorbar': {'linewidth': 4}},
            color_map={'MODEL': 'red'},
            label_map={'MODEL': 'Fitted model'},
        )
        ax = plot.draw('obs', 'fit')
        red = matplotlib.colors.to_hex('red')
        model_line = next(
            line for line in ax.lines
            if matplotlib.colors.to_hex(line.get_color()) == red
        )
        assert model_line.get_linewidth() == 4
        assert [text.get_text() for text in ax.get_legend().get_texts()] == [
            'obs',
            'Fitted model',
        ]

    def test_user_styles_survive_derived_overrides(self, hist, hist2):
        # keys the resolution derives (color, label) must not collide when
        # the user also sets them
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist2}, analytic_model=True,
            styles={'obs.errorbar': {'color': 'purple', 'label': 'Points'}})
        ax = plot.draw('obs', 'fit')
        purple = matplotlib.colors.to_hex('purple')
        assert purple in {matplotlib.colors.to_hex(line.get_color())
                          for line in ax.lines}
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert 'Points' in legend_texts

    def test_repeated_draws_are_stable_and_mutation_free(self, hist, hist2):
        class_styles = {
            kind: {artist: dict(entry) for artist, entry in entries.items()}
            for kind, entries in DataModelingPlot.STYLES_MAP.items()
        }
        mode_config_map = {
            mode: {
                kind: dict(entry)
                for kind, entry in kind_entries.items()
            }
            for mode, kind_entries in DataModelingPlot.MODE_CONFIG_MAP.items()
        }
        user_config_map = {'obs': {'plot_format': 'errorbar'}}
        plot = DataModelingPlot({'obs': hist, 'fit': hist2},
                                config_map=user_config_map)
        first = plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['fit']})
        plot.draw('obs', 'fit')
        second = plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['fit']})
        plot.draw('obs', 'fit')
        assert first['obs']['plot_format'] == second['obs']['plot_format']
        assert DataModelingPlot.STYLES_MAP == class_styles
        assert DataModelingPlot.MODE_CONFIG_MAP == mode_config_map
        assert user_config_map == {'obs': {'plot_format': 'errorbar'}}

    def test_masked_model_label_map_entry_reaches_the_legend(self, hist2):
        content = np.array([5., 8., 13., 8., 5., 3.])
        edges = np.linspace(0., 6., 7)
        data = Histogram1D(bin_content=content, bin_edges=edges)
        model = Histogram1D(bin_content=content + 1., bin_edges=edges)
        plot = DataModelingPlot({'obs': data, 'fit': model},
                                analytic_model=True,
                                label_map={'fit.masked': 'Masked fit'},
                                styles={'MODEL.masked.errorbar': {
                                    'linestyle': ':'
                                }})
        ax = plot.draw('obs', 'fit', mask_condition=(2.0, 4.0))
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert 'Masked fit' in legend_texts
        assert any(line.get_linestyle() == ':' for line in ax.lines)

    @pytest.mark.parametrize('label_map, label', [
        ({'MODEL.masked': 'Masked model'}, 'Masked model'),
        ({'MODEL.masked': 'Masked model', 'fit.masked': 'Masked fit'}, 'Masked fit'),
    ], ids=['kind', 'dataset-over-kind'])
    def test_a_kind_label_map_entry_labels_the_masked_part(self, label_map, label):
        content = np.array([5., 8., 13., 8., 5., 3.])
        edges = np.linspace(0., 6., 7)
        data = Histogram1D(bin_content=content, bin_edges=edges)
        model = Histogram1D(bin_content=content + 1., bin_edges=edges)
        plot = DataModelingPlot({'obs': data, 'fit': model},
                                analytic_model=True,
                                label_map=label_map,
                                styles={'MODEL.masked.errorbar': {
                                    'linestyle': ':'
                                }})
        ax = plot.draw('obs', 'fit', mask_condition=(2.0, 4.0))
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ['obs', 'fit', label]


def _step_colors(ax):
    """The hex colour of each step histogram on `ax`, by its label."""
    return {patch.get_label(): matplotlib.colors.to_hex(patch.get_edgecolor())
            for patch in ax.patches if isinstance(patch, Polygon)}


class TestErrorEntries:
    """A separate error entry reads the same keys as in HistogramPlot, the
    kind forms included, whatever the dataset's own label."""

    ISOLATED = {'isolate_error_legend': True}

    @staticmethod
    def _labels(plot):
        return {key: entry.label
                for key, entry in plot.legend_data.to_flat_dict().items()}

    @pytest.mark.parametrize('key', ['fit.error', 'MODEL.error'])
    def test_the_error_entry_of_a_labeled_dataset_reads_its_key(self, hist, hist2, key):
        plot = DataModelingPlot({'obs': hist, 'fit': hist2}, config=self.ISOLATED,
                                label_map={'fit': 'Fit', key: 'Fit uncertainty'})
        plot.draw('obs', 'fit')
        labels = self._labels(plot)
        assert labels['fit'] == 'Fit'
        assert labels['fit.error'] == 'Fit uncertainty'

    def test_a_labeled_dataset_without_an_error_entry_reads_the_key_name(self, hist, hist2):
        plot = DataModelingPlot({'obs': hist, 'fit': hist2}, config=self.ISOLATED,
                                label_map={'fit': 'Fit'})
        plot.draw('obs', 'fit')
        assert self._labels(plot)['fit.error'] == 'fit.error'

    @pytest.mark.parametrize('key', ['bkg.s1.error', 'MODEL.s1.error', 's1.error'])
    def test_each_stack_member_reads_its_own_error_entry(self, hist, stack, key):
        plot = DataModelingPlot({'obs': hist, 'bkg': stack}, config=self.ISOLATED,
                                label_map={key: 'First'})
        plot.draw('obs', 'bkg')
        labels = self._labels(plot)
        assert labels['bkg.s1.error'] == 'First'
        assert labels['bkg.s2.error'] == 'bkg.s2.error'

    def test_the_combined_band_reads_the_kind_entry(self, hist, stack):
        plot = DataModelingPlot(
            {'obs': hist, 'bkg': stack},
            config={**self.ISOLATED, 'combine_stacked_error': True},
            label_map={'MODEL.error': 'Total uncertainty'})
        plot.draw('obs', 'bkg')
        assert self._labels(plot)['bkg.error'] == 'Total uncertainty'


class TestKindEntriesOnStackMembers:
    """A ``'MODEL.<member>'`` entry addresses a member of every stacked
    model, below the entry of the dataset itself."""

    def test_a_kind_entry_labels_and_colors_the_member(self, hist, stack):
        plot = DataModelingPlot({'obs': hist, 'bkg': stack},
                                label_map={'MODEL.s1': 'First'},
                                color_map={'MODEL.s1': 'red'})
        ax = plot.draw('obs', 'bkg')
        assert _step_colors(ax)['First'] == matplotlib.colors.to_hex('red')

    def test_the_dataset_entry_takes_priority(self, hist, stack):
        plot = DataModelingPlot({'obs': hist, 'bkg': stack},
                                label_map={'MODEL.s1': 'Kind', 'bkg.s1': 'Dataset'})
        assert 'Dataset' in legend_texts(plot.draw('obs', 'bkg'))

    @pytest.mark.parametrize('dataset, inherits', [
        ('fit', False), ('bkg', False), ('obs', True),
    ])
    def test_a_kind_config_entry_reaches_the_error_decoration(
        self, hist, hist2, stack, dataset, inherits,
    ):
        """The ``'MODEL'`` config entry reaches a model's error decoration,
        each stack member's included, and leaves the data alone."""
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist2, 'bkg': stack},
            config={'isolate_error_legend': True},
            config_map={'MODEL': {'inherit_color': False}})
        plot.draw('obs', ['fit', 'bkg'])
        entries = plot.legend_data.to_flat_dict()
        key = plot.legend_data.format(dataset, 's1') if dataset == 'bkg' else dataset
        error = entries[plot.legend_data.format(key, 'error')].handle
        same_color = (matplotlib.colors.to_hex(error.patches[0].get_facecolor())
                      == matplotlib.colors.to_hex(plot.get_drawn_plot_color(key)))
        assert same_color is inherits


class TestStackedDataset:
    """A stacked dataset draws as its members, one colour and one legend
    entry each, whether it is drawn as a model or as data and in either
    model mode; a member's colour and label come from its own map entries,
    the dataset's own label fills its masked and combined-error entries."""

    def test_a_stacked_model_draws_one_colour_per_member(self, hist, stack):
        """A stacked model drawn as step histograms gets its members'
        colours and labels, not the dataset's one colour."""
        plot = DataModelingPlot({'obs': hist, 'bkg': stack})
        ax = plot.draw('obs', 'bkg')
        colors = _step_colors(ax)
        assert set(colors) == {'obs', 's1', 's2'}
        assert len(set(colors.values())) == 3
        assert legend_texts(ax) == ['obs', 's2', 's1']
        entries = {key: entry.label
                   for key, entry in plot.legend_data.to_flat_dict().items()}
        assert entries == {'obs': 'obs', 'bkg.s2': 's2', 'bkg.s1': 's1'}

    def test_the_member_errors_take_their_members_colors(self, hist, stack):
        """Each member's error decoration takes that member's drawn color,
        not the base default."""
        plot = DataModelingPlot({'obs': hist, 'bkg': stack},
                                config={'isolate_error_legend': True})
        plot.draw('obs', 'bkg')
        entries = plot.legend_data.to_flat_dict()
        for name in ('s1', 's2'):
            key = plot.legend_data.format('bkg', name)
            error = entries[plot.legend_data.format(key, 'error')].handle
            assert (matplotlib.colors.to_hex(error.patches[0].get_facecolor())
                    == matplotlib.colors.to_hex(plot.get_drawn_plot_color(key)))

    def test_a_stacked_dataset_draws_as_data(self, hist, stack):
        ax = DataModelingPlot({'obs': stack, 'fit': hist}).draw('obs', 'fit')
        colors = _step_colors(ax)
        assert set(colors) == {'s1', 's2', 'fit'}
        assert len(set(colors.values())) == 3
        assert legend_texts(ax) == ['s2', 's1', 'fit']

    def test_an_analytic_stacked_model_draws_each_member_as_a_line(
        self, hist, stack,
    ):
        """In the analytic mode each member draws as its own model line,
        in its own colour and under its own name."""
        plot = DataModelingPlot({'obs': hist, 'bkg': stack},
                                analytic_model=True)
        ax = plot.draw('obs', 'bkg')
        colors = {container.get_label():
                  matplotlib.colors.to_hex(container.lines[0].get_color())
                  for container in ax.containers}
        assert set(colors) == {'obs', 's1', 's2'}
        assert len(set(colors.values())) == 3
        assert legend_texts(ax) == ['obs', 's2', 's1']

    @pytest.mark.parametrize('color_map', [
        {'bkg.s1': 'red'},
        {'s1': 'red'},
        {'MODEL': 'blue', 'bkg.s1': 'red'},
    ], ids=['member', 'bare', 'under-kind'])
    def test_a_member_color_entry_colors_that_member(
        self, hist, stack, color_map,
    ):
        """A '<dataset>.<member>' or bare member entry colours the member
        it addresses; the other member takes a cycle colour, and a colour
        on the whole kind colours no member."""
        plot = DataModelingPlot({'obs': hist, 'bkg': stack},
                                color_map=color_map)
        colors = _step_colors(plot.draw('obs', 'bkg'))
        assert colors['s1'] == matplotlib.colors.to_hex('red')
        assert colors['s2'] not in {matplotlib.colors.to_hex('red'),
                                    matplotlib.colors.to_hex('blue')}

    def test_an_explicit_color_list_stands(self, hist, stack):
        plot = DataModelingPlot(
            {'obs': hist, 'bkg': stack},
            styles={'bkg.hist': {'color': ['green', 'orange']}})
        colors = _step_colors(plot.draw('obs', 'bkg'))
        assert colors['s1'] == matplotlib.colors.to_hex('green')
        assert colors['s2'] == matplotlib.colors.to_hex('orange')

    def test_a_member_label_entry_relabels_that_member(self, hist, stack):
        plot = DataModelingPlot({'obs': hist, 'bkg': stack},
                                label_map={'bkg.s1': 'ttbar', 's2': 'W+jets'})
        assert legend_texts(plot.draw('obs', 'bkg')) == \
               ['obs', 'W+jets', 'ttbar']

    def test_the_dataset_label_fills_the_masked_and_combined_entries(
        self, hist, stack,
    ):
        """The dataset's own label, not a member's, fills the masked
        template and labels the combined error band."""
        plot = DataModelingPlot({'obs': hist, 'bkg': stack},
                                analytic_model=True,
                                label_map={'bkg': 'Background'})
        ax = plot.draw('obs', 'bkg', mask_condition=(1.0, 2.0))
        assert legend_texts(ax) == ['obs', 's2', 's1', 'Background (masked)']
        plot = DataModelingPlot({'obs': hist, 'bkg': stack},
                                label_map={'bkg': 'Background'},
                                config={'combine_stacked_error': True})
        assert legend_texts(plot.draw('obs', 'bkg')) == \
               ['obs', 's2', 's1', 'Background']


class TestDrawSurface:
    """The draw arguments reach the axis labels, the histograms and the
    artists that carry them."""

    def test_the_unit_reaches_both_axis_labels(self, plot):
        """The unit annotates the x label and the per-bin y label."""
        ax = plot.draw('obs', 'fit', xlabel='m', unit='GeV')
        assert ax.get_xlabel() == 'm [GeV]'
        assert ax.get_ylabel() == 'Events / 1 GeV'

    @pytest.mark.parametrize(
        'primary_target, ylabel',
        [
            ('obs', 'Events / 1'),
            ('fit', 'Events / 1.5'),
        ],
        ids=['obs', 'fit'],
    )
    def test_primary_target_picks_the_binning_for_the_ylabel(
        self,
        hist,
        primary_target,
        ylabel,
    ):
        """The primary target's bin width is the one the y label quotes."""
        wide = Histogram1D(bin_content=np.array([2., 3.]),
                           bin_edges=np.array([0., 1.5, 3.]))
        plot = DataModelingPlot({'obs': hist, 'fit': wide})
        ax = plot.draw('obs', 'fit', primary_target=primary_target)
        assert ax.get_ylabel() == ylabel

    @pytest.mark.parametrize(
        'normalize, bin_content, ylabel',
        [
            (False, [1., 2., 3.], 'Events / 1'),
            (True, [1 / 6, 1 / 3, 1 / 2], 'Fraction of Events / 1'),
        ],
        ids=['counts', 'normalized'],
    )
    def test_normalize_scales_each_dataset(
        self,
        plot,
        normalize,
        bin_content,
        ylabel,
    ):
        """Normalizing scales every dataset to unit area and says so in the
        y label."""
        ax = plot.draw('obs', 'fit', normalize=normalize)
        assert plot.histograms['obs'].bin_content == pytest.approx(bin_content)
        assert ax.get_ylabel() == ylabel

    @pytest.mark.parametrize(
        'show_error, has_errors, heights',
        [
            (True, True, [7.054, 9.041, 11.033]),
            (False, False, [0.]),
        ],
        ids=['on', 'off'],
    )
    def test_show_error_off_leaves_the_error_artists_flat(
        self,
        show_error,
        has_errors,
        heights,
    ):
        """Suppressing the error strips the histogram errors and flattens the
        shade bars rather than removing them."""
        counts = np.array([9., 16., 25.])
        edges = np.array([0., 1., 2., 3.])
        data = Histogram1D(bin_content=counts, bin_edges=edges,
                           error_mode='poisson')
        model = Histogram1D(bin_content=counts, bin_edges=edges,
                            error_mode='poisson')
        plot = DataModelingPlot({'obs': data, 'fit': model})
        ax = plot.draw('obs', 'fit', show_error=show_error)
        assert plot.histograms['obs'].has_errors() == has_errors
        bars = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
        assert len(bars) == 6
        assert sorted({round(float(bar.get_height()), 3)
                       for bar in bars}) == heights

    @pytest.mark.parametrize(
        'legend_order, texts',
        [
            (None, ['obs', 'fit']),
            (['fit', 'obs'], ['fit', 'obs']),
        ],
        ids=['default', 'reordered'],
    )
    def test_legend_order_applies_verbatim(self, plot, legend_order, texts):
        """The legend follows the requested order, and the draw order without
        one."""
        ax = plot.draw('obs', 'fit', legend_order=legend_order)
        assert legend_texts(ax) == texts

    @pytest.mark.parametrize(
        'analytic_model, container, n_lines, n_patches, n_collections',
        [
            (False, 'BarContainer', 0, 8, 0),
            (True, 'ErrorbarContainer', 4, 0, 2),
        ],
        ids=['binned', 'analytic'],
    )
    def test_the_model_mode_picks_the_drawn_artists(
        self,
        hist,
        hist2,
        analytic_model,
        container,
        n_lines,
        n_patches,
        n_collections,
    ):
        """The binned mode draws stepped histograms with shade bars, the
        analytic mode error bars with a filled band."""
        plot = DataModelingPlot({'obs': hist, 'fit': hist2},
                                analytic_model=analytic_model)
        ax = plot.draw('obs', 'fit')
        assert [type(item).__name__ for item in ax.containers] == [container] * 2
        assert len(ax.lines) == n_lines
        assert len(ax.patches) == n_patches
        assert len(ax.collections) == n_collections
