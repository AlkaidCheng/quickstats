"""Tests for the comparison panel options of the distribution plots."""
from typing import Optional

import pytest

from quickstats.core.decorators import enhanced_dataclass

from quickstats.core.type_validation import ValidationError
from quickstats.maths.histograms import HistComparisonMode
from quickstats.plots import DistributionComparisonComponent, DistributionComparisonOptions, ErrorDisplayFormat, PlotFormat


class TestParsing:
    """A panel is read from a dict, a list of components, or the options
    themselves; names of modes and formats become their enum members."""

    def test_a_dict_is_read_with_its_components(self):
        options = DistributionComparisonOptions.parse({
            'components': [{'reference': 'data', 'target': 'fit'},
                           {'reference': 'data', 'target': 'alt', 'mode': 'difference'}],
            'ylabel': 'Fit / Data'})
        assert [component.target for component in options.components] == ['fit', 'alt']
        assert options.mode is None
        assert options.ylabel == 'Fit / Data'
        assert options.components[0].mode is None
        assert options.components[1].mode is HistComparisonMode.DIFFERENCE

    def test_a_single_component_needs_no_list(self):
        options = DistributionComparisonOptions.parse({'components': {'reference': 'data', 'target': 'fit'}})
        assert len(options.components) == 1

    def test_a_list_is_the_components(self):
        options = DistributionComparisonOptions.parse([{'reference': 'data', 'target': 'fit'}])
        assert options.components[0].reference == 'data'
        assert options.ylabel is None

    def test_the_options_pass_through(self):
        options = DistributionComparisonOptions(components=[DistributionComparisonComponent(reference='data', target='fit')])
        assert DistributionComparisonOptions.parse(options) is options

    def test_names_become_enum_members(self):
        component = DistributionComparisonComponent.parse(
            {'reference': 'data', 'target': 'fit', 'mode': 'diff',
             'plot_format': 'hist', 'error_format': 'fill'})
        assert component.mode is HistComparisonMode.DIFFERENCE
        assert component.plot_format is PlotFormat.HIST
        assert component.error_format is ErrorDisplayFormat.FILL
        options = DistributionComparisonOptions.parse({'components': [component], 'mode': 'ratio',
                                           'plot_format': 'errorbar', 'error_format': 'shade',
                                           'ylim': [0.5, 1.5]})
        assert options.mode is HistComparisonMode.RATIO
        assert options.plot_format is PlotFormat.ERRORBAR
        assert options.error_format is ErrorDisplayFormat.SHADE
        assert options.ylim == (0.5, 1.5)

    def test_a_callable_mode_is_kept(self):
        def relative(target, reference):
            return (target - reference) / reference
        options = DistributionComparisonOptions.parse({'components': {'reference': 'data', 'target': 'fit'},
                                           'mode': relative})
        assert options.mode is relative

    def test_everything_but_the_datasets_is_unset_by_default(self):
        component = DistributionComparisonComponent(reference='data', target='fit')
        assert all(getattr(component, option) is None for option in
                   ('mode', 'plot_format', 'error_format', 'styles', 'error_styles', 'show_error'))
        options = DistributionComparisonOptions(components=[component])
        assert all(getattr(options, option) is None for option in
                   ('mode', 'plot_format', 'error_format', 'ylabel', 'ylim'))
        assert options.ypad == 0.1

    def test_the_datasets_are_named_once_in_order(self):
        options = DistributionComparisonOptions.parse([{'reference': 'data', 'target': 'fit'},
                                           {'reference': 'data', 'target': 'alt'},
                                           {'reference': 'alt', 'target': 'fit'}])
        assert options.datasets == ['data', 'fit', 'alt']

    def test_a_subclass_reads_its_own_components(self):
        @enhanced_dataclass(kw_only=True, validate_on_set=False)
        class WideComponent(DistributionComparisonComponent):
            keys: Optional[list[str]] = None

        @enhanced_dataclass(kw_only=True, validate_on_set=False)
        class WideOptions(DistributionComparisonOptions):
            component_type = WideComponent

        options = WideOptions.parse([{'reference': 'data', 'target': 'fit', 'keys': ['expected']}])
        assert isinstance(options.components[0], WideComponent)
        assert options.components[0].keys == ['expected']
        with pytest.raises(ValueError, match="unknown comparison component option"):
            DistributionComparisonOptions.parse([{'reference': 'data', 'target': 'fit', 'keys': ['expected']}])


class TestDefaults:
    """parse fills the panel options left unset from the plot class's
    defaults, once, when the options are read; the components stay as
    given and fall back to the panel through resolve."""

    def test_the_panel_takes_the_defaults_it_did_not_set(self):
        options = DistributionComparisonOptions.parse({
            'components': [{'reference': 'data', 'target': 'fit'},
                           {'reference': 'data', 'target': 'alt', 'mode': 'ratio',
                            'error_format': 'fill'}],
            'mode': 'difference'},
            defaults={'mode': 'ratio', 'plot_format': 'hist', 'error_format': 'shade'})
        assert (options.mode, options.plot_format, options.error_format) == \
               (HistComparisonMode.DIFFERENCE, PlotFormat.HIST, ErrorDisplayFormat.SHADE)
        first, second = options.components
        assert first.mode is None and first.error_format is None
        assert [options.resolve(first, option) for option in ('mode', 'plot_format', 'error_format')] == \
               [HistComparisonMode.DIFFERENCE, PlotFormat.HIST, ErrorDisplayFormat.SHADE]
        assert [options.resolve(second, option) for option in ('mode', 'plot_format', 'error_format')] == \
               [HistComparisonMode.RATIO, PlotFormat.HIST, ErrorDisplayFormat.FILL]

    def test_an_object_is_filled_in_place(self):
        options = DistributionComparisonOptions(components=[DistributionComparisonComponent(reference='data', target='fit')],
                                    ylabel='Fit / Data')
        assert DistributionComparisonOptions.parse(options, defaults={'mode': 'ratio', 'ylabel': 'Ratio'}) is options
        assert options.mode is HistComparisonMode.RATIO
        assert options.ylabel == 'Fit / Data'

    def test_a_default_for_the_components_is_refused(self):
        with pytest.raises(ValueError, match=r"no default for \['components'\]"):
            DistributionComparisonOptions.parse([{'reference': 'data', 'target': 'fit'}],
                                    defaults={'components': []})

    def test_an_option_that_is_not_shared_does_not_resolve(self):
        options = DistributionComparisonOptions.parse([{'reference': 'data', 'target': 'fit'}])
        with pytest.raises(ValueError, match="'ylabel' is not a shared option"):
            options.resolve(options.components[0], 'ylabel')

    def test_an_unset_option_without_a_default_stays_unset(self):
        options = DistributionComparisonOptions.parse([{'reference': 'data', 'target': 'fit'}], defaults={'mode': 'ratio'})
        assert options.plot_format is None
        assert options.resolve(options.components[0], 'plot_format') is None

    def test_an_unset_mode_takes_the_one_the_components_share(self):
        def relative(target, reference):
            return (target - reference) / reference
        shared = DistributionComparisonOptions.parse(
            [{'reference': 'data', 'target': 'fit', 'mode': 'difference'},
             {'reference': 'data', 'target': 'alt', 'mode': 'diff'}], defaults={'mode': 'ratio'})
        assert shared.mode is HistComparisonMode.DIFFERENCE
        callable_shared = DistributionComparisonOptions.parse(
            [{'reference': 'data', 'target': 'fit', 'mode': relative}])
        assert callable_shared.mode is relative
        partial = DistributionComparisonOptions.parse(
            [{'reference': 'data', 'target': 'fit', 'mode': 'difference'},
             {'reference': 'data', 'target': 'alt'}], defaults={'mode': 'ratio'})
        assert partial.mode is HistComparisonMode.RATIO
        mixed = DistributionComparisonOptions.parse(
            [{'reference': 'data', 'target': 'fit', 'mode': 'difference'},
             {'reference': 'data', 'target': 'alt', 'mode': relative}])
        assert mixed.mode is None

class TestRefusals:
    """A malformed panel is refused when it is read, naming what is wrong."""

    def test_missing_components(self):
        with pytest.raises(ValueError, match="missing the 'components' key"):
            DistributionComparisonOptions.parse({'reference': 'data', 'target': 'fit'})

    def test_no_components(self):
        with pytest.raises(ValueError, match='at least one component'):
            DistributionComparisonOptions.parse({'components': []})

    def test_an_unknown_panel_key(self):
        with pytest.raises(ValueError, match=r"unknown comparison option\(s\) \['xlim'\]"):
            DistributionComparisonOptions.parse({'components': {'reference': 'data', 'target': 'fit'},
                                     'xlim': (0, 2)})

    def test_an_unknown_component_key(self):
        with pytest.raises(ValueError, match=r"unknown comparison component option\(s\) \['style'\]"):
            DistributionComparisonComponent.parse({'reference': 'data', 'target': 'fit', 'style': {}})

    @pytest.mark.parametrize('component, missing', [
        ({'reference': 'data'}, 'target'),
        ({'target': 'fit'}, 'reference'),
    ], ids=['target', 'reference'])
    def test_a_missing_dataset_name(self, component, missing):
        with pytest.raises(ValueError, match=f"missing the '{missing}' key"):
            DistributionComparisonComponent.parse(component)

    def test_a_misspelt_attribute_is_refused(self):
        options = DistributionComparisonOptions.parse([{'reference': 'data', 'target': 'fit'}])
        with pytest.raises(AttributeError):
            options.ylable = 'Ratio'
        with pytest.raises(AttributeError):
            options.components[0].style = {}

    def test_a_dataset_compared_with_itself(self):
        with pytest.raises(ValueError, match="cannot compare 'data' with itself"):
            DistributionComparisonComponent(reference='data', target='data')

    def test_a_wrong_value_type(self):
        with pytest.raises(ValidationError, match="field 'show_error'"):
            DistributionComparisonComponent(reference='data', target='fit', show_error=1)

    def test_an_unknown_mode_name(self):
        with pytest.raises(ValueError, match='Invalid option "nope"'):
            DistributionComparisonComponent(reference='data', target='fit', mode='nope')

    @pytest.mark.parametrize('options', ['text', 3])
    def test_a_non_mapping_panel(self, options):
        with pytest.raises(TypeError, match='comparison options must be'):
            DistributionComparisonOptions.parse(options)

    def test_a_non_mapping_component(self):
        with pytest.raises(TypeError, match='a comparison component must be'):
            DistributionComparisonOptions.parse({'components': ['fit']})

