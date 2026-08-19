"""Tests for DataModelingPlot: the mapping-only intake, reserved role
names, the per-target format cascade, the standard ctor surface and the
comparison panel."""
import typing

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

from quickstats.concepts import Histogram1D
from quickstats.plots import DataModelingPlot
from quickstats.plots.core import PlotFormat, ErrorDisplayFormat


@pytest.fixture
def hist():
    return Histogram1D(bin_content=np.array([1., 2., 3.]),
                       bin_edges=np.array([0., 1., 2., 3.]))


@pytest.fixture
def hist2():
    return Histogram1D(bin_content=np.array([2., 3., 2.]),
                       bin_edges=np.array([0., 1., 2., 3.]))


@pytest.fixture
def plot(hist, hist2):
    return DataModelingPlot({'obs': hist, 'fit': hist2})


class TestMappingOnlyIntake:
    """Data is a mapping of at least two named datasets, and a draw names
    targets for both roles."""

    def test_a_single_histogram_is_rejected(self, hist):
        with pytest.raises(TypeError, match='HistogramPlot'):
            DataModelingPlot(hist)

    def test_a_one_element_mapping_is_rejected(self, hist):
        with pytest.raises(ValueError, match='at least two named datasets'):
            DataModelingPlot({'obs': hist})

    def test_an_empty_mapping_is_rejected(self):
        with pytest.raises(ValueError, match='at least two named datasets'):
            DataModelingPlot({})

    def test_a_rejected_input_leaves_the_plot_unchanged(self, plot, hist):
        with pytest.raises(ValueError):
            plot.load_data({'other': hist})
        assert list(plot.data) == ['obs', 'fit']

    def test_missing_data_targets_is_refused(self, plot):
        with pytest.raises(
                ValueError,
                match='data_targets must name at least one dataset'):
            plot.draw(None, 'fit')

    def test_missing_model_targets_is_refused(self, plot):
        with pytest.raises(
                ValueError,
                match='model_targets must name at least one dataset'):
            plot.draw('obs', None)

    def test_an_empty_role_list_is_refused(self, plot):
        with pytest.raises(ValueError, match='model_targets'):
            plot.draw('obs', [])

    def test_a_none_target_is_an_unknown_name(self, plot):
        with pytest.raises(ValueError, match='unknown dataset'):
            plot.draw([None], 'fit')

    def test_an_unknown_target_is_rejected_up_front(self, plot):
        with pytest.raises(ValueError, match='unknown dataset'):
            plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['nope']})


class TestReservedRoleNames:
    """The class scopes its entries by the role a target plays and by the
    model it is drawn against, so each of those words is a domain component
    and a target may not take one."""

    @pytest.mark.parametrize(
        'name', ['DATA', 'MODEL', 'COMPARISON', 'BINNED', 'ANALYTIC'])
    def test_a_target_named_after_a_role_is_rejected(self, hist, hist2, name):
        with pytest.raises(ValueError, match='is reserved'):
            DataModelingPlot({name: hist, 'other': hist2})

    @pytest.mark.parametrize('name', ['obs', 'pdf', 'data', 'model'])
    def test_an_ordinary_target_is_accepted(self, hist, hist2, name):
        # the class's own vocabulary is refused, not its spelling
        plot = DataModelingPlot({name: hist, 'other': hist2})
        assert list(plot.data) == [name, 'other']

    def test_the_whole_vocabulary_is_reserved(self):
        # the scope words are reserved too, though no target can reach them
        # today: that is a property of the cascade rather than of the name
        assert DataModelingPlot.RESERVED_NAMES == frozenset(
            {'DATA', 'MODEL', 'COMPARISON', 'BINNED', 'ANALYTIC'})


class TestRoleScopedStyling:
    """Role defaults live under 'DATA.*' / 'MODEL.*' wildcard scopes and a
    target's own entries override them through the one cascade."""

    def test_a_role_wide_user_override_applies(self, hist):
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist},
            styles_map={'MODEL.*': {'hist': {'linewidth': 4}}})
        options = plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['fit']})
        assert options['fit']['styles']['linewidth'] == 4
        assert 'linewidth' not in options['obs']['styles']

    def test_a_target_entry_beats_the_role_default(self, hist):
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist},
            styles={'fit.hist': {'linestyle': ':'}})
        options = plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['fit']})
        assert options['fit']['styles']['linestyle'] == ':'
        assert options['obs']['styles'].get('linestyle') != ':'

    def test_a_mapped_color_reaches_the_target(self, hist):
        plot = DataModelingPlot({'obs': hist, 'fit': hist},
                                color_map={'fit': 'red'})
        options = plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['fit']})
        assert options['fit']['styles']['color'] == 'red'


class TestTheDefectsTheRejectionCloses:
    """Each reserved name is reserved because the class's own lookups reach it."""

    def test_a_role_named_target_would_take_the_role_config(self, plot):
        # the '<scope>.<role>' config keys resolve by suffix, so a target
        # named 'DATA' would inherit the 'BINNED.DATA' entry as its own
        clean = plot.get_target_config('plot_format', 'obs')
        spelt = plot.get_target_config('plot_format', 'DATA')
        assert clean == plot.config['plot_format']
        assert spelt == plot.config_map.get('BINNED.DATA')['plot_format']

    def test_a_comparison_config_entry_reaches_the_comparison_panel(self, plot):
        # the panel resolves get_target_config(option, f'{scope}.COMPARISON'),
        # whose cascade visits the bare 'COMPARISON'
        plot.config_map['COMPARISON'] = {'comparison_mode': 'HIJACKED'}
        assert plot.get_target_config(
            'comparison_mode', 'BINNED.COMPARISON') == 'HIJACKED'

    def test_a_scope_word_is_unreachable_from_the_key_it_leads(self, plot):
        # why the scope words are reserved against the future rather than
        # against a defect: the cascade is right-anchored, so a leading word
        # is a left prefix and is never visited. This pins the property the
        # reservation deliberately does not rely on.
        plot.config_map['BINNED'] = {'comparison_mode': 'HIJACKED'}
        assert plot.get_target_config(
            'comparison_mode', 'BINNED.COMPARISON') == 'ratio'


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

    def test_annotations_resolve(self):
        # the signature names must be importable for typing introspection
        typing.get_type_hints(DataModelingPlot.__init__)
        typing.get_type_hints(DataModelingPlot.draw)
        typing.get_type_hints(DataModelingPlot.resolve_plot_options)


class TestFormatResolution:
    """plot_format/error_format resolve per target through the config_map
    cascade, then the '<scope>.<role>' default, then the global config."""

    def test_role_defaults_by_scope(self, hist, hist2):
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

    def test_exact_target_entry_overrides_the_role_default(self, hist, hist2):
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist2},
            config_map={'obs': {'plot_format': 'errorbar',
                                'error_format': 'errorbar'}})
        options = plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['fit']})
        assert options['obs']['plot_format'] == PlotFormat.ERRORBAR
        assert options['obs']['error_format'] == ErrorDisplayFormat.ERRORBAR
        # the untouched target keeps the role default
        assert options['fit']['plot_format'] == PlotFormat.HIST

    def test_wildcard_scope_reaches_the_formats(self, hist, hist2):
        # the same entry must drive the formats and the other options alike
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist2},
            config_map={'ob*': {'plot_format': 'errorbar',
                                'isolate_error_legend': True}})
        options = plot.resolve_plot_options({'DATA': ['obs'],
                                             'MODEL': ['fit']})
        assert options['obs']['plot_format'] == PlotFormat.ERRORBAR
        assert options['obs']['error_styles']['label'] == 'obs.error'

    def test_a_target_in_both_roles_is_refused(self, plot):
        with pytest.raises(RuntimeError, match='overlap'):
            plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['obs']})


class TestStylesAndStability:
    """User styles land on the artists without collisions, and draws do not
    mutate shared state."""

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
            role: {artist: dict(entry) for artist, entry in entries.items()}
            for role, entries in DataModelingPlot.STYLES_MAP.items()
        }
        class_config_map = {
            scope: dict(entry)
            for scope, entry in DataModelingPlot.CONFIG_MAP.items()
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
        assert DataModelingPlot.CONFIG_MAP == class_config_map
        assert user_config_map == {'obs': {'plot_format': 'errorbar'}}

    def test_masked_model_label_map_entry_reaches_the_legend(self, hist2):
        content = np.array([5., 8., 13., 8., 5., 3.])
        edges = np.linspace(0., 6., 7)
        data = Histogram1D(bin_content=content, bin_edges=edges)
        model = Histogram1D(bin_content=content + 1., bin_edges=edges)
        plot = DataModelingPlot({'obs': data, 'fit': model},
                                analytic_model=True,
                                label_map={'fit.masked': 'Masked fit'})
        ax = plot.draw('obs', 'fit', mask_condition=(2.0, 4.0))
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert 'Masked fit' in legend_texts
