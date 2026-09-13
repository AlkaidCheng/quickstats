"""The options of the comparison panel a plot draws below its main axes.

The plot classes with a comparison panel take it as the
``comparison_options`` argument of ``draw``: the class's options object, a
dict with its keys, or a list of its components. :class:`ComparisonOptions`
and :class:`ComparisonComponent` hold what every panel shares; the
distribution plots (``HistogramPlot``, ``VariableDistributionPlot``,
``DataModelingPlot`` and ``PdfDistributionPlot``) read
:class:`DistributionComparisonOptions`, and ``UpperLimitBenchmarkPlot``
its own pair. Which options each class honours is documented in
:doc:`/plotting/comparison-options`.
"""
from __future__ import annotations

from typing import Any, ClassVar, Optional, Union
from collections.abc import Callable, Sequence
from dataclasses import field, fields

from quickstats.core.decorators import enhanced_dataclass
from quickstats.maths.histograms import HistComparisonMode

from .core import ErrorDisplayFormat, PlotFormat

__all__ = ['ComparisonComponent', 'ComparisonOptions',
           'DistributionComparisonComponent', 'DistributionComparisonOptions']

# a comparison mode: a HistComparisonMode, or a callable f(target, reference)
# of two Histogram1D objects returning the comparison histogram
ComparisonMode = Union[HistComparisonMode, Callable]


def _refuse_unknown_keys(options: dict, cls: type, what: str) -> None:
    known = [f.name for f in fields(cls)]
    unknown = [key for key in options if key not in known]
    if unknown:
        raise ValueError(f'unknown {what} option(s) {unknown}; known: {known}')


@enhanced_dataclass(kw_only=True, slots=True, validate_on_set=False)
class ComparisonComponent:
    """What every comparison component names: the target dataset compared
    with the reference dataset, and the mode; a plot class's component
    adds its own options."""
    reference: str = field(metadata={'description': 'The dataset compared against.'})
    target: str = field(metadata={'description': 'The dataset compared with the reference; the component takes its styles and colors.'})
    mode: Optional[ComparisonMode] = field(
        default=None,
        metadata={'description': "'ratio' (target / reference) or 'difference' (target - reference); None follows the panel."})

    def __post_init__(self) -> None:
        if self.reference == self.target:
            raise ValueError(f'a comparison component cannot compare {self.target!r} with itself')
        if isinstance(self.mode, str):
            self.mode = HistComparisonMode.parse(self.mode)

    @classmethod
    def parse(cls, component: Union[ComparisonComponent, dict[str, Any]]) -> ComparisonComponent:
        """Read a component from a dict of its options, or return one as it is."""
        if isinstance(component, cls):
            return component
        if not isinstance(component, dict):
            raise TypeError(
                f'a comparison component must be a dict or a {cls.__name__}, '
                f'got {type(component).__name__}')
        _refuse_unknown_keys(component, cls, 'comparison component')
        for required in ('reference', 'target'):
            if required not in component:
                raise ValueError(f"a comparison component is missing the '{required}' key (a dataset name)")
        return cls(**component)


@enhanced_dataclass(kw_only=True, slots=True, validate_on_set=False)
class DistributionComparisonComponent(ComparisonComponent):
    """One comparison drawn on the panel of a distribution plot: the
    target dataset against the reference dataset, with how it is drawn.

    An option left at None follows the panel's, then the plot's default
    for the panel.

    Examples
    --------
    >>> component = DistributionComparisonComponent.parse(
    ...     {'reference': 'data', 'target': 'fit', 'mode': 'difference'})
    >>> component.target, component.mode
    ('fit', <HistComparisonMode.DIFFERENCE: 1>)
    >>> DistributionComparisonComponent(reference='data', target='fit').mode is None
    True
    """
    plot_format: Optional[PlotFormat] = field(
        default=None,
        metadata={'description': "How the component is drawn: 'errorbar' or 'hist'."})
    error_format: Optional[ErrorDisplayFormat] = field(
        default=None,
        metadata={'description': "How its errors are drawn: 'errorbar', 'fill' or 'shade'."})
    styles: Optional[dict[str, Any]] = field(
        default=None,
        metadata={'description': 'Artist options of the drawn component.'})
    error_styles: Optional[dict[str, Any]] = field(
        default=None,
        metadata={'description': 'Artist options of its error decoration.'})
    show_error: Optional[bool] = field(
        default=None,
        metadata={'description': 'Whether its errors are drawn; None follows the draw call.'})

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.plot_format, str):
            self.plot_format = PlotFormat.parse(self.plot_format)
        if isinstance(self.error_format, str):
            self.error_format = ErrorDisplayFormat.parse(self.error_format)


@enhanced_dataclass(kw_only=True, slots=True, validate_on_set=False)
class ComparisonOptions:
    """What every comparison panel holds: its components, the mode they
    default to, and the panel's label, range and padding; a plot class's
    options add the defaults its components share."""
    # the class the components are read into
    component_type: ClassVar[type[ComparisonComponent]] = ComparisonComponent
    # the options a component takes from the panel when it sets none
    shared_options: ClassVar[tuple[str, ...]] = ('mode',)

    components: list[ComparisonComponent] = field(
        metadata={'description': 'The comparisons drawn on the panel.'})
    mode: Optional[ComparisonMode] = field(
        default=None,
        metadata={'description': "The mode of the components that set none, and the one the panel is "
                                 "decorated with: 'ratio' or 'difference'; None takes the mode every "
                                 "component sets when they agree, else the plot's default."})
    ylabel: Optional[str] = field(
        default=None,
        metadata={'description': "The panel's y-axis label; None takes the label of the mode."})
    ylim: Optional[Sequence[float]] = field(
        default=None,
        metadata={'description': "The panel's y-axis range; None centres the axis on the reference value."})
    ypad: float = field(
        default=0.1,
        metadata={'description': 'The padding fraction the panel is centred on its reference value with.'})

    def __post_init__(self) -> None:
        if isinstance(self.components, (dict, ComparisonComponent)):
            self.components = [self.components]
        self.components = [self.component_type.parse(component) for component in self.components]
        if not self.components:
            raise ValueError('a comparison panel needs at least one component')
        if isinstance(self.mode, str):
            self.mode = HistComparisonMode.parse(self.mode)
        if self.mode is None:
            # the panel is decorated with the mode its components share
            modes = [component.mode for component in self.components]
            if None not in modes and all(mode == modes[0] for mode in modes):
                self.mode = modes[0]
        if self.ylim is not None:
            self.ylim = tuple(self.ylim)

    @classmethod
    def parse(
        cls,
        options: Union[ComparisonOptions, dict[str, Any], list[Union[ComparisonComponent, dict[str, Any]]]],
        defaults: Optional[dict[str, Any]] = None,
    ) -> ComparisonOptions:
        """Read the panel from a dict of its options, a list of its
        components (the panel with everything else unset), or the options
        themselves. `defaults` fills the panel options left unset (any
        field but the components), so a plot class supplies its own
        defaults in the same call; an object is filled in place.

        Examples
        --------
        >>> options = DistributionComparisonOptions.parse(
        ...     [{'reference': 'data', 'target': 'fit', 'error_format': 'fill'}],
        ...     defaults={'mode': 'ratio', 'error_format': 'shade'})
        >>> options.mode, options.error_format
        (<HistComparisonMode.RATIO: 0>, <ErrorDisplayFormat.SHADE: 2>)
        >>> options.components[0].error_format
        <ErrorDisplayFormat.FILL: 1>
        """
        if isinstance(options, list):
            options = {'components': options}
        if isinstance(options, dict):
            if 'components' not in options:
                raise ValueError(
                    "comparison options are missing the 'components' key: a "
                    "component is {'reference': <dataset>, 'target': <dataset>, ...}")
            _refuse_unknown_keys(options, cls, 'comparison')
            options = cls(**options)
        elif not isinstance(options, cls):
            raise TypeError(
                f'comparison options must be a dict, a list of components or a '
                f'{cls.__name__}, got {type(options).__name__}')
        if defaults:
            options._fill_unset(defaults)
        return options

    def _fill_unset(self, defaults: dict[str, Any]) -> None:
        panel = [f.name for f in fields(self) if f.name != 'components']
        unknown = [name for name in defaults if name not in panel]
        if unknown:
            raise ValueError(f'no default for {unknown}; the panel options are {panel}')
        for name, value in defaults.items():
            if getattr(self, name) is None:
                setattr(self, name, value)
        self.__post_init__()

    def resolve(self, component: ComparisonComponent, option: str) -> Any:
        """The value of a shared option a component is drawn with: its
        own, else the panel's."""
        if option not in self.shared_options:
            raise ValueError(
                f'{option!r} is not a shared option; the shared options are {list(self.shared_options)}')
        value = getattr(component, option)
        return getattr(self, option) if value is None else value

    @property
    def datasets(self) -> list[str]:
        """The datasets the components name, each once, in the order
        first named."""
        names = []
        for component in self.components:
            for name in (component.reference, component.target):
                if name not in names:
                    names.append(name)
        return names


@enhanced_dataclass(kw_only=True, slots=True, validate_on_set=False)
class DistributionComparisonOptions(ComparisonOptions):
    """The comparison panel of a distribution plot: its
    :class:`DistributionComparisonComponent` entries and the settings
    shared by them.

    The panel-level `mode`, `plot_format` and `error_format` are the
    defaults of the components that set none; an option left at None
    follows the plot's default for the panel.

    Examples
    --------
    >>> options = DistributionComparisonOptions.parse({
    ...     'components': [{'reference': 'data', 'target': 'fit'},
    ...                    {'reference': 'data', 'target': 'alt', 'mode': 'difference'}],
    ...     'ylabel': 'Fit / Data'})
    >>> [component.target for component in options.components]
    ['fit', 'alt']
    >>> DistributionComparisonOptions.parse([{'reference': 'data', 'target': 'fit'}]).ylabel is None
    True
    """
    component_type = DistributionComparisonComponent
    shared_options = ('mode', 'plot_format', 'error_format')

    plot_format: Optional[PlotFormat] = field(
        default=None,
        metadata={'description': "The plot format of the components that set none: 'errorbar' or 'hist'."})
    error_format: Optional[ErrorDisplayFormat] = field(
        default=None,
        metadata={'description': "The error format of the components that set none: 'errorbar', 'fill' or 'shade'."})

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.plot_format, str):
            self.plot_format = PlotFormat.parse(self.plot_format)
        if isinstance(self.error_format, str):
            self.error_format = ErrorDisplayFormat.parse(self.error_format)
