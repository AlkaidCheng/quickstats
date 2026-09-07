"""Tests for DataModelingPlot: mapping-only intake, kind aliases, per-target
format resolution, the standard constructor surface and the comparison
panel."""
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

    def test_an_empty_kind_list_is_refused(self, plot):
        with pytest.raises(ValueError, match='model_targets'):
            plot.draw('obs', [])

    def test_a_none_target_is_an_unknown_name(self, plot):
        with pytest.raises(ValueError, match='unknown dataset'):
            plot.draw([None], 'fit')

    def test_an_unknown_target_is_rejected_up_front(self, plot):
        with pytest.raises(ValueError, match='unknown dataset'):
            plot.resolve_plot_options({'DATA': ['obs'], 'MODEL': ['nope']})


class TestReservedKindNames:
    """Dataset and comparison kinds remain distinct from dataset names."""

    @pytest.mark.parametrize(
        'name', ['DATA', 'MODEL', 'COMPARISON'])
    def test_a_target_named_after_a_kind_is_rejected(self, hist, hist2, name):
        with pytest.raises(ValueError, match='is reserved'):
            DataModelingPlot({name: hist, 'other': hist2})

    @pytest.mark.parametrize(
        'name', ['obs', 'pdf', 'data', 'model', 'BINNED', 'ANALYTIC'])
    def test_an_ordinary_target_is_accepted(self, hist, hist2, name):
        plot = DataModelingPlot({name: hist, 'other': hist2})
        assert list(plot.data) == [name, 'other']

    def test_only_kind_names_are_reserved(self):
        assert DataModelingPlot.RESERVED_NAMES == frozenset(
            {'DATA', 'MODEL', 'COMPARISON'})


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
        options = plot.resolve_comparison_options({
            'components': {'reference': 'fit', 'target': 'obs'},
        })
        assert options['components'][0]['plot_format'] == plot_format
        assert options['components'][0]['error_format'] == error_format

    def test_comparison_kind_entry_overrides_the_mode_default(self, hist):
        plot = DataModelingPlot(
            {'obs': hist, 'fit': hist},
            config_map={'COMPARISON': {
                'plot_format': 'errorbar',
                'error_format': 'errorbar',
            }},
        )
        options = plot.resolve_comparison_options({
            'components': {'reference': 'fit', 'target': 'obs'},
        })
        assert options['components'][0]['plot_format'] == PlotFormat.ERRORBAR
        assert (
            options['components'][0]['error_format']
            == ErrorDisplayFormat.ERRORBAR
        )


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
                                styles={'MODEL.masked_errorbar': {
                                    'linestyle': ':'
                                }})
        ax = plot.draw('obs', 'fit', mask_condition=(2.0, 4.0))
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert 'Masked fit' in legend_texts
        assert any(line.get_linestyle() == ':' for line in ax.lines)
