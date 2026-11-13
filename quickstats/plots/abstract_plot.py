"""
Plotting base utilities with customizable styles, colors, labels, and annotations.

This module provides the base class for plots, supporting single, ratio
and multirow frames.
"""

from __future__ import annotations

import os
import re
from copy import deepcopy

from typing import (
    Optional, Union, Any,
    cast, NamedTuple
)
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.legend import Legend
from matplotlib.transforms import Bbox

from quickstats import AbstractObject, NamedTreeNode, ScopeMap, ScopeMapView
from quickstats.concepts import Graph1D
from quickstats.core import mappings as mp
from quickstats.core.scopes import normalize_domains
from quickstats.core.typing import NOTSET, ArrayLike
from quickstats.utils.serialization_utils import load_data_file
from quickstats.utils.string_utils import unique_string, PartialPercentFormatter, wrap_text
from quickstats.maths.histograms import HistComparisonMode

from . import template_styles, template_analysis_label_options
from .core import DataFormat, FrameType
from .layout import AxesLayout
from .settings import AXES_DOMAIN_FMT
from .colors import (
    ColorType,
    ColormapType,
    get_color_cycle,
    get_color_iterator,
    get_cmap,
)
from .template import (
    single_frame,
    ratio_frame,
    multirow_frame,
    format_axis_ticks,
    centralize_axis,
    remake_handles,
    resolve_handle_label,
    get_axis_limits,
    get_data_limits,
    CUSTOM_HANDLER_MAP,
    PlottingError,
    ResultStatus,
    TransformType,
    CustomHandlerTuple,
)
from .artists import (
    LazyArtist,
    Point,
    VLine,
    HLine,
    FillBetween,
    ErrorBand,
    AnalysisLabel,
    Annotation,
    Text,
    Ellipse,
    get_artist_color_keys,
    is_field_artist
)

class _NameEntry(NamedTuple):
    """A naming atom's ledger entry: the role it carries, and whether it is
    transient (bound by one draw) rather than persistent."""
    role: str
    transient: bool


StyleSource = Union[dict[str, Any], str]


def _merge_mapping_values(current: Any, incoming: Any) -> Any:
    """Recursively merge mapping values and replace other values."""
    if isinstance(current, Mapping) and isinstance(incoming, Mapping):
        return mp.concat((current, incoming))
    return incoming


def _wrap_axis_label(label: str, limit: Optional[int]) -> str:
    """
    Wrap an axis label at word boundaries.

    Each authored line is wrapped independently to at most `limit`
    characters, without splitting words or hyphenated tokens. LaTeX math
    labels (two or more ``$``) and labels whose lines all fit within the
    limit are returned unchanged.

    Parameters
    ----------
    label : str
        The axis label text.
    limit : Optional[int]
        Maximum line width in characters, or None to disable wrapping.

    Returns
    -------
    str
        The wrapped label.
    """
    if limit is None or label.count('$') >= 2:
        return label
    lines = label.split('\n')
    if all(len(line) <= limit for line in lines):
        return label
    return '\n'.join(
        wrap_text(line, limit, break_word=False, retokenize=False)
        for line in lines
    )


@dataclass
class LegendEntry:
    """Data structure for legend entries."""
    handle: Any  # Could be Artist, tuple/list of Artists, Collection, etc.
    label: str
    axis_index: Optional[int]

    def has_valid_label(self) -> bool:
        """Check if entry has a valid label for legend."""
        return bool(self.label and not self.label.startswith('_'))


class PlotConfigMap(ScopeMap[Any]):
    """Store plot configuration parameters.

    Every key ends with a config option name. A plain key such as
    ``'draw_legend'`` applies to the whole plot. A dotted key such as
    ``'comparison.draw_reference_line'`` applies only when drawing the
    ``'comparison'`` target. The parts before the option name follow
    :class:`~quickstats.core.scopes.ScopeMap` matching rules.

    This class adds two rules to `ScopeMap`. The final option name must not
    contain ``'*'``. A target prefix may use ``'*'`` anywhere within one of
    its parts, such as ``'boot*.show_summary'``. When `scoped_options` is
    provided, only those options may have a target prefix; all other options
    must use a plain key. Each name in `scoped_options` must be nonempty and
    contain neither the separator nor a wildcard.

    :meth:`update` and :meth:`update_nested` replace existing option values.
    :meth:`merge` and :meth:`merge_nested` recursively combine mapping-valued
    options and replace other values.

    Parameters
    ----------
    initial : mapping or iterable of tuple[str, Any], optional
        Initial config options. Each key is either a plain option name or a
        target prefix followed by an option name.
    scoped_options : iterable of str, optional
        Option names that may have a target prefix. If omitted, every option
        may have one. An empty iterable permits only plain option keys.
    separator : str, default='.'
        Separator between key components.

    Raises
    ------
    TypeError
        If `scoped_options` is a string or contains a non-string value.
    ValueError
        If a scoped option name is empty or contains the separator or
        ``'*'``, an initial key ends with a wildcard option name, or a target
        prefix is used for an option not listed in `scoped_options`.

    Examples
    --------
    >>> config = PlotConfigMap(
    ...     {'show_summary': True, 'bootstrap.show_summary': False},
    ...     scoped_options={'show_summary'},
    ... )
    >>> config['bootstrap.show_summary']
    False
    """

    def __init__(
        self,
        initial: Mapping[str, Any] | Iterable[tuple[str, Any]] | None = None,
        *,
        scoped_options: Iterable[str] | None = None,
        separator: str = '.',
    ) -> None:
        super().__init__(
            separator=separator,
            merge_strategy=_merge_mapping_values,
        )
        if isinstance(scoped_options, str):
            raise TypeError('scoped_options must be an iterable of strings')
        if scoped_options is None:
            self._scoped_options: frozenset[str] | None = None
        else:
            options = tuple(scoped_options)
            for option in options:
                if not isinstance(option, str):
                    raise TypeError(
                        'scoped option names must be strings, got '
                        f'{type(option).__name__}'
                    )
                if not option or self.separator in option or '*' in option:
                    raise ValueError(
                        'scoped option names must be plain, non-empty names '
                        f"without {self.separator!r} or '*', got {option!r}"
                    )
            self._scoped_options = frozenset(options)
        if initial is not None:
            self.update(initial)

    @property
    def scoped_options(self) -> frozenset[str] | None:
        """Option names that may have a target prefix, or None for any."""
        return self._scoped_options

    def _validate_item(self, scope: str, _value: Any) -> None:
        scope_prefix, option = self.split(scope)
        if '*' in option:
            raise ValueError(
                'a config key must end with an option name without a '
                'wildcard, got '
                f'{scope!r}'
            )
        if self.scoped_options is None:
            return
        if scope_prefix is not None and option not in self.scoped_options:
            raise ValueError(
                f"config option {option!r} applies to the whole plot and "
                f"cannot use a target prefix (config[{scope!r}]); set "
                f"config[{option!r}] instead. The options that accept a "
                f"target prefix are {sorted(self.scoped_options)} "
                f"(target {scope_prefix!r})."
            )

    def __repr__(self) -> str:
        parameters = [repr(dict(self))]
        if self.scoped_options is not None:
            parameters.append(
                f'scoped_options={sorted(self.scoped_options)!r}'
            )
        parameters.append(f'separator={self.separator!r}')
        return f'{type(self).__name__}({", ".join(parameters)})'


class AbstractPlot(AbstractObject):
    """
    A base class for creating plots with customizable styles, colors, labels, and annotations.

    Supports both single and ratio plots, with styles, colors, labels, and
    annotations configurable through class defaults and per-instance maps.

    Parameters
    ----------
    data : Optional[Any], default None
        The plot's data, in whatever form the class accepts (see
        :meth:`load_data`). None loads nothing, for a plot whose data is
        loaded later or comes from another route.
    color_map : Optional[Dict[str, ColorType]], default None
        Mapping of labels to colors
    color_cycle : Optional[ColormapType], default None
        Color cycle for sequential coloring
    color_cycle_map : Optional[Dict[str, ColormapType]], default None
        Target-specific color cycles, overriding `color_cycle` for the
        targets they address
    label_map : Optional[Dict[str, str]], default None
        Mapping of internal labels to display labels
    styles : Optional[StyleSource], default None
        Artist options keyed by complete scope. A first-level key such as
        ``'plot'`` is a base entry; ``'expected.plot'`` is target-specific.
    config : Optional[Dict[str, Any]], default None
        Plot configuration parameters. A plain option name such as
        ``'draw_reference_line'`` applies to the whole plot. A prefixed name
        such as ``'comparison.draw_reference_line'`` applies only to the
        ``'comparison'`` target. A plot may limit which options accept a
        target prefix.
    styles_map : Optional[Dict[str, StyleSource]], default None
        Target-specific artist options in nested
        ``{scope: {artist: options}}`` form. Entries are stored in `styles`
        under complete ``'<scope>.<artist>'`` keys.
    config_map : Optional[Dict[str, Dict[str, Any]]], default None
        Target-specific plot settings in nested
        ``{target: {option: value}}`` form. For example,
        ``{'comparison': {'draw_reference_line': False}}`` is equivalent to
        ``config={'comparison.draw_reference_line': False}``.
    template : Optional[Union[str, Dict[str, Any]]], default None
        Template configuration merged beneath the explicit options: the
        name of a class template (see ``TEMPLATES``), the path to a
        configuration file (JSON, YAML or TOML), or a dict, the latter
        two holding override fragments keyed by ``styles``,
        ``styles_map``, ``color_map``, ``label_map`` and ``config``
    figure_index : Optional[int], default None
        Index for the figure
    verbosity : Union[int, str], default "INFO"
        Logging verbosity level

    Attributes
    ----------
    SCOPE_SEPARATOR : str
        Separator shared by the plot's scoped lookup stores and legend tree.
    DATA_FORMAT : DataFormat
        The form the input may take: one dataset, a mapping of named datasets,
        or either (the default)
    COLOR_MAP : Dict[str, ColorType]
        Default color mapping
    COLOR_CYCLE : str
        Default color cycle name
    LABEL_MAP : Dict[str, str]
        Default label mapping
    STYLES : Dict[str, Any]
        Default styles
    styles : ScopeMap[Dict[str, Any]]
        Complete map of base and target-specific artist options.
    base_styles : ScopeMapView[Dict[str, Any]]
        Live view of the first-level entries in `styles`.
    CONFIG : Dict[str, Any]
        Default configuration
    config : PlotConfigMap
        Plot configuration parameters, including global and target-specific
        values.
    base_config : ScopeMapView
        Live view of the first-level entries in `config`.
    TEMPLATES : Dict[str, Dict[str, Any]]
        Named template configurations (empty by default)
    LEGEND_ORDER : Tuple[str, ...]
        Canonical order of the standard legend objects (empty by default)

    Examples
    --------
    A plot of one labeled point with its legend::

        plot = AbstractPlot()
        plot.set_color_cycle('viridis')
        plot.add_point(1, 1, label='Point 1')
        ax = plot.draw_frame()
        plot.finalize()
        plot.draw_legends()

    A main panel above a ratio panel, on a larger figure::

        plot = AbstractPlot(styles={'figure': {'figsize': (10, 8)}})
        ax_main, ax_ratio = plot.draw_frame(frametype="ratio")
        plot.draw_axis_labels(ax_main, xlabel='X', ylabel='Y')
    """

    SCOPE_SEPARATOR: str = '.'
    # the form the input may take: one dataset, a mapping of named datasets,
    # or either. How one dataset is read is parse_dataset.
    DATA_FORMAT: DataFormat = DataFormat.ANY
    # whether draw's datasets= selection must be explicit for dict-form
    # data. False: the datasets are ordinary co-equal targets, and no
    # selection draws them all, in data order. True: the class's predominant
    # use is a single dataset — extra datasets are opt-in comparisons, so a
    # draw of dict-form data must name what it wants. See resolve_datasets.
    DATASETS_REQUIRED: bool = False
    COLOR_MAP: dict[str, Optional[ColorType]] = {}
    COLOR_CYCLE: str = "default"
    LABEL_MAP: dict[str, Optional[str]] = {
        # the masked part of a target; %(label)s is the target's label
        'masked': '%(label)s (masked)',
    }
    STYLES: dict[str, Any] = {
        "reference_line": {
            "color": "gray",
            "linestyle": "--",
            "zorder": 0,
        }
    }
    CONFIG: dict[str, Any] = {
        "xlabellinebreak": 50,
        "ylabellinebreak": 50,
        # whether the plot draws a legend, applied by draw
        'draw_legend': True,
        'draw_grid': False,
        'draw_reference_line': True,
        # whether a filled legend handle (a band or a bar) is drawn with a
        # border, added centrally by draw_legend
        'polygon_legend_border': False,
        # how an outline-only polygon legend handle renders: 'box' or 'line'
        'polygon_legend_handle': 'box',
        'clip_legend_patch': True,
        # grow the margins until the axis labels sit inside the figure
        # (applied by draw_axis_components, or an explicit fit_axis_labels)
        'autofit_labels': True,
        # extra clearance in inches between the fitted labels and the
        # figure edge, on top of the rendered tick length
        'margin_pad': 0.0,
    }
    STYLES_MAP = {}
    CONFIG_MAP = {}
    COLOR_CYCLE_MAP = {}
    # named template configurations a subclass ships (e.g. an experiment
    # look): override fragments keyed by styles / styles_map / color_map /
    # label_map / config, resolved by the `template` constructor option or
    # applied to a built instance with use_template
    TEMPLATES: dict[str, dict[str, Any]] = {}
    # the config options that may be scoped in config_map, each mapped to the
    # atom role its innermost (last) scope must name (see _register_name). A
    # plot declares the options a caller may scope; every other CONFIG option is
    # global and must be given unscoped, in `config`. Empty (the default) leaves
    # config_map unrestricted, so a class that has not adopted the standard is
    # unaffected. A class that declares it gains two checks: PlotConfigMap
    # rejects scoping an undeclared (global) option, and
    # _validate_config_scope_names (which the class runs once its atoms are
    # bound, at draw) rejects an innermost scope of the wrong role (e.g. a row
    # where a series is required).
    DOMAIN_SCOPED_CONFIG: dict[str, str] = {}
    # the canonical per-dataset order of a plot's standard objects, keyed by
    # their legend names (e.g. an upper-limit plot's 'observed', 'expected',
    # '1sigma', '2sigma'). A subclass whose drawable pieces have a fixed
    # standard naming declares it here and the framework uses it as the default
    # legend order: names not drawn are dropped and any further labeled
    # artists trail in registration order (see _default_legend_targets). Empty
    # means the default stays the registration order, unchanged. A plot with an
    # extra dimension (e.g. several datasets) feeds this in as the key-order
    # building block for its own composition rather than using it verbatim.
    LEGEND_ORDER: tuple[str, ...] = ()
    # the characters the dotted-domain grammar owns, mapped to what each one
    # means, and private because they belong to the grammar rather than to a
    # class: a naming atom (see _register_name) may not carry any of them
    _RESERVED_CHARS: dict[str, str] = {
        SCOPE_SEPARATOR: (
            "the scope separator. Use a separator-free name and put the "
            "display string (dots, LaTeX and all) in a label_map value, "
            "e.g. label_map={'mH': '$m_H = 125.09$'}."
        ),
        '*': ("the wildcard for characters within one component. The name "
              "would address scopes of unrelated targets (e.g. the "
              "styles key 'primary.*.fill_between')."),
    }
    # role words of the dotted-domain grammar; a naming atom (see
    # _register_name) may not use them. Each entry is matched as a regular
    # expression against the whole name, so a plain word reserves itself and
    # a class whose own keys are generated from a template reserves their
    # shape (r'dataset_\d+' for a positional domain). A subclass adds to the
    # words of its parents. 'masked' is the suffix of a target's masked part
    RESERVED_NAMES: frozenset[str] = frozenset({'masked'})

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls.RESERVED_NAMES = frozenset().union(
            *(getattr(base, 'RESERVED_NAMES', ()) for base in cls.__mro__))

    def __init__(
        self,
        data: Optional[Any] = None,
        color_map: Optional[dict[str, Optional[ColorType]]] = None,
        color_cycle: Optional[ColormapType] = None,
        color_cycle_map: Optional[dict[str, ColormapType]] = None,
        label_map: Optional[dict[str, Optional[str]]] = None,
        styles: Optional[StyleSource] = None,
        config: Optional[dict[str, Any]] = None,
        styles_map: Optional[dict[str, StyleSource]] = None,
        config_map: Optional[dict[str, dict[str, Any]]] = None,
        template: Optional[Union[str, dict[str, Any]]] = None,
        figure_index: Optional[int] = None,
        verbosity: Union[int, str] = "INFO",
    ) -> None:
        """Initialize the AbstractPlot with customization options."""
        super().__init__(verbosity=verbosity)
        self.data: Any = None

        if template is not None:
            fragment = self._resolve_template(template)
            if isinstance(styles, str):
                styles = template_styles.parse(styles)
            color_map = self._merge_under(fragment.get('color_map'), color_map)
            label_map = self._merge_under(fragment.get('label_map'), label_map)
            styles = self._merge_under(fragment.get('styles'), styles)
            styles_map = self._merge_under(fragment.get('styles_map'), styles_map)
            config = self._merge_under(fragment.get('config'), config)

        self._artists: dict[str, LazyArtist] = {}
        self._artist_axis_indices: dict[str, int] = {}
        self._name_roles: dict[str, _NameEntry] = {}
        self._figure: Optional[plt.Figure] = None

        # Initialize properties with validation
        self._color_index = 0
        self._init_color_map(color_map)
        self._init_color_cycle_map(color_cycle, color_cycle_map)
        self._init_label_map(label_map)
        self._init_styles(styles, styles_map)
        self._init_config(config, config_map)
        self.figure_index = figure_index

        self.reset()
        # last, so the intake sees a fully built plot: its name ledger, its
        # maps and anything a subclass prepared before calling up
        self.load_data(data)

    def load_data(self, data: Optional[Any] = None, **kwargs) -> None:
        """
        Load the plot's data, replacing whatever was loaded before.

        Every plot takes its data through this one method, from the
        constructor or from a later call. `data` of None loads nothing and
        leaves the plot as it is, which is how a plot is built before its
        data exists.

        A subclass says what it accepts in :meth:`parse_data`, which reads the
        input into what ``self.data`` holds, and which names the data
        introduces in :meth:`register_data_names`. A rejected input leaves the
        plot exactly as it was. A class whose input
        needs more than the data itself (the parameter a source is read for,
        say) takes it as a keyword here, forwarded to its :meth:`parse_data`.

        Parameters
        ----------
        data : Optional[Any], default None
            The input data, in whatever form the class accepts; None loads
            nothing.
        **kwargs
            Further options of the class's :meth:`parse_data`.
        """
        if data is None:
            return
        parsed = self.parse_data(data, **kwargs)
        name_roles = dict(self._name_roles)
        try:
            self.register_data_names(parsed)
        except Exception:
            self._name_roles = name_roles
            raise
        self.data = parsed

    def parse_data(self, data: Any) -> Any:
        """
        Read `data` into what ``self.data`` holds.

        The input is read in the class's declared form (``DATA_FORMAT``): one
        dataset, a mapping of named datasets, or either, with each dataset
        read by :meth:`parse_dataset`. The form follows the input's own type,
        so under ``DataFormat.ANY`` a dict names datasets and anything else is
        one dataset. A mapping must hold at least one dataset.

        A subclass overrides this for what it can only say about the input as
        a whole (that a lone dataset is stored under a null key, say),
        calling up first and working on what that returns; what it says about
        one dataset belongs in :meth:`parse_dataset`. An override may take
        further keyword options, which :meth:`load_data` forwards.

        Parameters
        ----------
        data : Any
            The input data, as the caller supplied it.

        Returns
        -------
        Any
            The value ``self.data`` takes.

        Raises
        ------
        TypeError
            If the input's form is not accepted, or a dataset cannot be read.
        ValueError
            If a mapping is empty or names a dataset by a ``None`` or
            non-string key; a dataset reader may raise either.
        """
        data_format = DataFormat.parse(self.DATA_FORMAT)
        if (data_format == DataFormat.SINGLE) or (
            (data_format == DataFormat.ANY) and not isinstance(data, dict)
        ):
            return self.parse_dataset(data)
        if not isinstance(data, dict):
            raise TypeError(
                f'data must be {self._data_form_text()}, '
                f'got {type(data).__name__}'
            )
        if not data:
            raise ValueError(
                'dict-form data must hold at least one dataset'
            )
        for name in data:
            if name is None:
                raise ValueError(
                    'a mapping names each dataset by a string key; for one '
                    'unnamed dataset pass it directly, not under a None key'
                )
            if not isinstance(name, str) or not name:
                raise ValueError(
                    f'dataset name {name!r} is not a non-empty string'
                )
        parsed = {}
        for name, dataset in data.items():
            try:
                parsed[name] = self.parse_dataset(dataset)
            except (TypeError, ValueError) as exc:
                # the reader sees one dataset, so the key it belongs to is
                # named here rather than passed down to every reader
                raise type(exc)(f"data['{name}']: {exc}") from exc
        return parsed

    @staticmethod
    def parse_dataset(data: Any) -> Any:
        """
        Read one dataset into the form the plot draws.

        The base plot draws whatever it is given. A class that draws one kind
        of object states how to read it, usually with a shared reader
        (:func:`~quickstats.plots.core.as_dataframe`,
        :func:`~quickstats.plots.core.as_array`,
        :func:`~quickstats.plots.core.as_instance_of`)::

            parse_dataset = staticmethod(as_dataframe)

        and writes it out when a dataset needs more than reading: a copy it
        will modify, an index it sorts, a check only it can make. The
        framework applies it to the lone dataset or to each dataset of a
        mapping, naming the key in any error it raises.

        Parameters
        ----------
        data : Any
            One dataset, as the caller supplied it.

        Returns
        -------
        Any
            The dataset in the form the plot draws.
        """
        return data

    @classmethod
    def _data_form_text(cls) -> str:
        """The accepted input, phrased for an error message."""
        if DataFormat.parse(cls.DATA_FORMAT) == DataFormat.MAPPING:
            return 'a dict of datasets'
        return 'a dataset or a dict of datasets'


    def register_data_names(self, data: Any) -> None:
        """
        Declare the naming atoms `data` introduces, replacing those of the
        data it succeeds.

        The keys of dict-form data are registered as 'dataset' atoms. A key
        carrying a reserved grammar character (see :attr:`_RESERVED_CHARS`)
        or already taken by another role is refused before the data is
        stored. Non-dict data names nothing; a
        plot with an additional naming scheme extends this hook (see
        :meth:`_register_name`).

        Parameters
        ----------
        data : Any
            The parsed data, as :meth:`parse_data` returned it.
        """
        self._unregister_names('dataset')
        if isinstance(data, dict):
            for name in data:
                self._register_name(name, 'dataset')

    def is_single_data(self) -> bool:
        """Whether the loaded data is one unnamed dataset (not a mapping)."""
        return not isinstance(self.data, dict)

    @property
    def dataset_names(self) -> list[str]:
        """The dataset names of dict-form data, in data order; single-frame
        data names nothing."""
        if not isinstance(self.data, dict):
            return []
        return list(self.data)

    def get_dataset(self, name: Optional[str] = None, copy: bool = True) -> Any:
        """
        One dataset of the loaded data.

        Parameters
        ----------
        name : str, optional
            ``None`` names single-frame data's one dataset; a dict key names
            one of dict-form data's.
        copy : bool, default True
            Return a top-level copy: an object with a ``copy`` method (a
            DataFrame, say) is shallow-copied, so nested objects inside
            builtin containers stay shared with the store; an object
            without one is deep-copied. ``False`` returns the stored
            object itself.
        """
        if self.data is None:
            raise RuntimeError('no data loaded')
        if name is None:
            if isinstance(self.data, dict):
                raise ValueError(
                    'dict-form data holds named datasets; pass one of '
                    f'{list(self.data)}'
                )
            data = self.data
        else:
            if not isinstance(self.data, dict):
                raise ValueError(
                    'single-frame data holds one unnamed dataset; pass '
                    'name=None'
                )
            if name not in self.data:
                raise ValueError(
                    f'unknown dataset {name!r}; known: {list(self.data)}'
                )
            data = self.data[name]
        if not copy:
            return data
        return data.copy() if hasattr(data, 'copy') else deepcopy(data)

    # the domain naming a dataset by its drawing position, filled with the
    # 1-based position: the second dataset drawn resolves 'dataset_2.<key>'
    POSITION_DOMAIN_FMT = 'dataset_{index}'

    # the per-dataset elements a subclass draws, and what a dataset draws
    # when the elements selection does not say; both are declared by the
    # classes whose draw takes an elements option
    DATASET_ELEMENTS: tuple[str, ...] = ()
    DEFAULT_DATASET_ELEMENTS: tuple[str, ...] = ()

    def _resolve_drawn_elements(
        self,
        elements: Union[str, Sequence[str], dict[str, Union[str, Sequence[str]]]],
        names: list[Optional[str]]
    ) -> dict[Optional[str], set[str]]:
        """The elements each dataset draws, from the `elements` selection.

        Parameters
        ----------
        elements : str, sequence of str, dict, or None
            The selection as `draw` takes it, ``None`` meaning the class
            default (``DEFAULT_DATASET_ELEMENTS``): a name or a sequence of
            names applies to every dataset, while a dictionary keyed by
            dataset name selects per dataset, a dataset it does not name
            keeping the default selection. An element outside
            ``DATASET_ELEMENTS``, or a dictionary key that is not a drawn
            dataset, is refused.
        names : list of Optional[str]
            The datasets being drawn, in drawing order — the resolved
            `datasets` selection of `draw` (``[None]`` for the unnamed
            dataset of single-frame data). These are the keys of the
            result and the names a dictionary selection may use.

        Returns
        -------
        Dict[Optional[str], Set[str]]
            The elements to draw, per dataset.
        """
        def as_set(value: Union[str, Sequence[str]], owner: str) -> set[str]:
            selected = {value} if isinstance(value, str) else set(value)
            unknown = selected.difference(self.DATASET_ELEMENTS)
            if unknown:
                raise ValueError(
                    f"unknown element(s) {sorted(unknown)} in the elements "
                    f"selection{owner}; the dataset elements are "
                    f"{self.DATASET_ELEMENTS}."
                )
            return selected

        if elements is None:
            elements = self.DEFAULT_DATASET_ELEMENTS
        if not isinstance(elements, dict):
            shared = as_set(elements, '')
            return {name: set(shared) for name in names}

        unknown = set(elements).difference(names)
        if unknown:
            raise ValueError(
                f"the elements selection names dataset(s) not being drawn: "
                f"{sorted(map(str, unknown))}; drawn: "
                f"{[str(name) for name in names]}."
            )
        default = as_set(self.DEFAULT_DATASET_ELEMENTS, '')
        return {
            name: (as_set(elements[name], f' for {name!r}')
                   if name in elements else set(default))
            for name in names
        }

    def _target_positions(
        self,
        names: list[Optional[str]]
    ) -> dict[Optional[str], Optional[str]]:
        """The drawing-position domain of each dataset in a comparison.

        A dataset drawn alone keeps the standard keys; only a comparison
        gives the datasets after the first the identity of their drawing
        positions, and the first stays with the standard keys so a bare
        override still reaches it.

        Parameters
        ----------
        names : list of Optional[str]
            The datasets being drawn, in drawing order — the resolved
            `datasets` selection (``[None]`` for the unnamed dataset of
            single-frame data).

        Returns
        -------
        Dict[Optional[str], Optional[str]]
            Per dataset, its position domain (``'dataset_2'`` for the
            second drawn, and so on) — None for the first dataset and
            outside a comparison.
        """
        if len(names) <= 1:
            return {name: None for name in names}
        return {
            name: (self.POSITION_DOMAIN_FMT.format(index=index + 1)
                   if index else None)
            for index, name in enumerate(names)
        }

    def _warn_unmapped_positions(
        self,
        positions: Sequence[str],
        keys: Sequence[str],
        subjects: str = 'datasets',
    ) -> None:
        """
        Warn that positions without color entries repeat the colors of
        the first dataset.

        Parameters
        ----------
        positions : sequence of str
            The position domains no color entry addresses, in drawing
            order (``'dataset_4'``). An empty sequence warns nothing.
        keys : sequence of str
            The color keys each position needs (``'expected'``).
        subjects : str, default 'datasets'
            What the positions draw, as the warning names them.
        """
        if not positions:
            return
        wanted = ', '.join(
            ' / '.join(f"'{self.color_map.join(position, key)}'" for key in keys)
            for position in positions
        )
        self.stdout.warning(
            f'No color entries for {wanted}, so these {subjects} repeat '
            'the colors of the first; add the entries to color_map to '
            'tell them apart.'
        )

    def resolve_datasets(self, datasets: Optional[list[str]] = None) -> list[Optional[str]]:
        """
        Resolve a ``datasets=`` selection against the data.

        Single-frame data holds one unnamed dataset, so `datasets` must be
        left as ``None`` and the dataset draws under the null domain (bare
        keys). For dict-form data `datasets` names the keys to draw, in
        order, each drawn dataset taking its key as its styling domain;
        with no selection, a class whose datasets are ordinary co-equal
        targets draws them all in data order, while a class built around
        one predominant dataset (:attr:`DATASETS_REQUIRED`) requires the
        selection.

        Raises
        ------
        RuntimeError
            If no data is loaded: there is nothing to resolve a selection
            against.
        """
        if self.data is None:
            raise RuntimeError('no data loaded')
        if not isinstance(self.data, dict):
            if datasets is not None:
                raise ValueError(
                    'datasets= applies to dict-form data only; single-frame '
                    'data holds one unnamed dataset'
                )
            return [None]
        if datasets is None:
            if self.DATASETS_REQUIRED:
                raise ValueError(
                    'dict-form data requires datasets=: the datasets to '
                    f'draw, in order, chosen from {list(self.data)}'
                )
            return list(self.data)
        if isinstance(datasets, str):
            raise TypeError(
                'datasets must be a list of dataset names, not a string; '
                f'wrap the name: datasets=[{datasets!r}]'
            )
        if not datasets:
            raise ValueError(
                'datasets= must name at least one dataset to draw'
            )
        return self._resolve_selection(datasets, list(self.data), 'dataset')

    @staticmethod
    def _per_dataset(option: Any, dataset: Optional[str], default: Any = None) -> Any:
        """
        Resolve a per-draw option for one dataset.

        A plain value applies to every dataset; a dict keyed by dataset name
        applies per dataset, a dataset it does not name taking `default`.
        The dict form is unambiguous because these options' plain values
        (a data-key sequence, a bool) are never themselves dicts.
        """
        if isinstance(option, dict):
            return option.get(dataset, default)
        return option

    @staticmethod
    def _check_dataset_options(drawn: list[Optional[str]], **options: Any) -> None:
        """Refuse a per-dataset option that names a dataset not drawn."""
        for name, option in options.items():
            if not isinstance(option, dict):
                continue
            if drawn == [None]:
                raise ValueError(
                    f'{name} is keyed by dataset name, which applies to '
                    'dict-form data only; pass a plain value for '
                    'single-frame data'
                )
            unknown = [dataset for dataset in option if dataset not in drawn]
            if unknown:
                raise ValueError(
                    f'{name} names dataset(s) not drawn: '
                    f'{sorted(unknown, key=repr)}; drawn datasets are {drawn}'
                )

    def _init_color_map(
        self,
        color_map: Optional[dict[str, Optional[ColorType]]]
    ) -> None:
        """Initialize color map with validation."""
        try:
            data = mp.merge_classattr(type(self), 'COLOR_MAP')
            data &= color_map
            self._color_map = ScopeMap(
                data,
                separator=self.SCOPE_SEPARATOR,
            )
        except Exception as e:
            raise PlottingError(f"Failed to initialize color map: {str(e)}") from e

    def _parse_color_cycle(
        self,
        color_cycle: Optional[ColormapType]
    ):
        color_cycle = color_cycle or self.COLOR_CYCLE
        cmap = get_cmap(color_cycle)
        return cmap, get_color_iterator(cmap)

    def _init_color_cycle_map(
        self,
        color_cycle: Optional[ColormapType] = None,
        color_cycle_map: Optional[dict[str, ColormapType]] = None,
    ) -> None:
        """Initialize color cycle map with validation."""
        try:
            cmap, color_cycle = self._parse_color_cycle(color_cycle)
            self._cmap = cmap
            self._color_cycle = color_cycle
            self._cmap_map = ScopeMap(separator=self.SCOPE_SEPARATOR)
            self._color_cycle_map = ScopeMap(
                separator=self.SCOPE_SEPARATOR,
            )
            # domain-specific color cycles
            domain_data = mp.merge_classattr(
                type(self),
                'COLOR_CYCLE_MAP',
            )
            domain_data &= color_cycle_map
            self.update_color_cycle_map(domain_data)
            self.reset_color_index()
        except Exception as e:
            raise PlottingError(f"Failed to set color cycle: {str(e)}") from e

    def _init_label_map(
        self,
        label_map: Optional[dict[str, Optional[str]]] = None
    ) -> None:
        """Initialize label map with validation."""
        try:
            data = mp.merge_classattr(type(self), 'LABEL_MAP')
            if label_map is not None:
                data &= label_map
            self._label_map = ScopeMap(
                data,
                separator=self.SCOPE_SEPARATOR,
            )
        except Exception as e:
            raise PlottingError(f"Failed to initialize label map: {str(e)}") from e

    def _init_styles(
        self,
        styles: Optional[StyleSource] = None,
        styles_map: Optional[dict[str, StyleSource]] = None
    ) -> None:
        """Initialize the styles store.

        There is one store. A domain-scoped style may be written two ways,
        as a ``STYLES['<domain>.<artist>']`` key or as a
        ``STYLES_MAP['<domain>']['<artist>']`` entry, and both mean the same
        thing, so both are merged here in increasing precedence: a class's
        defaults under the caller's, and the map form under the styles form.
        Every entry is stored under its complete scope: a base artist under
        ``'<artist>'`` and a scoped style under ``'<domain>.<artist>'``.
        """
        try:
            style_values: ScopeMap[dict[str, Any]] = ScopeMap(
                template_styles.get(),
                separator=self.SCOPE_SEPARATOR,
                merge_strategy=_merge_mapping_values,
            )
            class_styles_map = mp.merge_classattr(
                type(self), 'STYLES_MAP'
            )
            style_values.merge_nested({
                scope: template_styles.parse(scoped_styles)
                for scope, scoped_styles in class_styles_map.items()
            }, depth=1)
            style_values.merge(mp.merge_classattr(
                type(self),
                'STYLES',
                parse=template_styles.parse,
            ))
            if styles_map is not None:
                style_values.merge_nested({
                    scope: template_styles.parse(scoped_styles)
                    for scope, scoped_styles in styles_map.items()
                }, depth=1)
            style_values.merge(template_styles.parse(styles))
            self._styles = style_values
        except Exception as e:
            raise PlottingError(f"Failed to initialize styles: {str(e)}") from e

    def _init_config(
        self,
        config: Optional[dict[str, Any]] = None,
        config_map: Optional[dict[str, Any]] = None
    ) -> None:
        """Combine class defaults and caller overrides into the config store."""
        try:
            scoped_options = self.DOMAIN_SCOPED_CONFIG or None
            config_values = PlotConfigMap(
                scoped_options=scoped_options,
                separator=self.SCOPE_SEPARATOR,
            )
            class_config_map = config_values.flatten_nested(
                mp.merge_classattr(type(self), 'CONFIG_MAP'),
                depth=1,
            )
            caller_config_map = (
                config_values.flatten_nested(
                    config_map,
                    depth=1,
                )
                if config_map is not None
                else None
            )
            config_values.update(mp.concat((
                class_config_map,
                mp.merge_classattr(type(self), 'CONFIG'),
                caller_config_map,
                config,
            )))
            self._config = config_values
        except Exception as e:
            raise PlottingError(f"Failed to initialize config: {str(e)}") from e

    @property
    def color_map(self) -> ScopeMap[Optional[ColorType]]:
        """Colors keyed by scopes selecting plotted objects."""
        return self._color_map

    @property
    def cmap(self):
        return self._cmap

    @property
    def color_cycle(self):
        return self._color_cycle

    @property
    def cmap_map(self) -> ScopeMap[Any]:
        """Colormaps keyed by scopes selecting plotted objects."""
        return self._cmap_map

    @property
    def color_cycle_map(self) -> ScopeMap[Iterator[Any]]:
        """Color iterators keyed by scopes selecting plotted objects."""
        return self._color_cycle_map

    @property
    def label_map(self) -> ScopeMap[Optional[str]]:
        """Display labels keyed by scopes selecting plotted objects."""
        return self._label_map

    @property
    def config(self) -> PlotConfigMap:
        """Plot configuration parameters.

        A plain key such as ``'draw_legend'`` applies to the whole plot. A key
        such as ``'comparison.draw_reference_line'`` applies to the named
        target. Use :attr:`base_config` for a live view containing only the
        settings that apply to the whole plot.
        """
        return self._config

    @property
    def styles(self) -> ScopeMap[dict[str, Any]]:
        """Complete map of artist options keyed by scope.

        Base artist entries use first-level scopes such as ``'errorbar'``.
        Target-specific entries append the artist name, such as
        ``'run2.expected.errorbar'``. Use :attr:`base_styles` for a live view
        containing only the base entries.
        """
        return self._styles

    @property
    def base_styles(self) -> ScopeMapView[dict[str, Any]]:
        """Live view of the first-level, target-independent style entries."""
        return self._styles.view(max_depth=1)

    @property
    def base_config(self) -> ScopeMapView[Any]:
        """Live view of configuration that applies to the whole plot."""
        return self._config.view(max_depth=1)

    @property
    def color_index(self) -> int:
        return self._color_index

    @property
    def handles(self) -> dict[str, Artist]:
        handles = {}
        for domain in self.legend_data.domains:
            handles[domain] = self.legend_data[domain].handle
        return handles

    @property
    def labels(self) -> dict[str, Artist]:
        labels = {}
        for domain in self.legend_data.domains:
            labels[domain] = self.legend_data[domain].label
        return labels

    @property
    def figure(self):
        return self._figure

    @property
    def axes(self) -> Optional[list[Axes]]:
        if self._figure is None:
            return None
        return self._figure.get_axes()

    @property
    def artists(self) -> dict[str, LazyArtist]:
        return self._artists

    @property
    def artist_axis_indices(self) -> dict[str, int]:
        return self._artist_axis_indices

    def update_color_cycle_map(
        self,
        data: Optional[dict[str, ColormapType]] = None
    ) -> None:
        """
        Update the color cycle map with additional color cycles.

        Parameters
        ----------
        data : Optional[Dict[str, ColormapType]], default None
            Additional color cycle mappings to apply

        Raises
        ------
        PlottingError
            If update fails
        """
        if not data:
            return

        try:
            parsed = {
                scope: self._parse_color_cycle(color_cycle)
                for scope, color_cycle in data.items()
            }
            self._cmap_map.update({
                scope: cmap_and_cycle[0]
                for scope, cmap_and_cycle in parsed.items()
            })
            self._color_cycle_map.update({
                scope: cmap_and_cycle[1]
                for scope, cmap_and_cycle in parsed.items()
            })
        except Exception as e:
            raise PlottingError(
                f"Failed to update color cycle map: {str(e)}"
            ) from e

    def update_styles_map(
        self,
        data: Optional[dict[str, StyleSource]] = None
    ) -> None:
        """
        Replace target-specific style entries from a nested mapping.

        Each ``data[scope][artist]`` entry replaces the complete
        ``styles['<scope>.<artist>']`` value. Other artists at the same scope
        remain unchanged.

        Parameters
        ----------
        data : Optional[Dict[str, StyleSource]], default None
            Additional style mappings to apply

        Raises
        ------
        PlottingError
            If style update fails
        """
        if not data:
            return

        try:
            self.styles.update_nested({
                scope: template_styles.parse(scoped_styles)
                for scope, scoped_styles in data.items()
            })
        except Exception as e:
            raise PlottingError(
                f"Failed to update styles map: {str(e)}"
            ) from e

    def update_config_map(
        self,
        data: Optional[dict[str, dict[str, Any]]] = None
    ) -> None:
        """Update target-specific settings from a nested mapping.

        Each ``data[target][option]`` value replaces the corresponding
        ``config['<target>.<option>']`` value. Other options remain unchanged.

        Parameters
        ----------
        data : Optional[Dict[str, Dict[str, Any]]], default None
            Additional configuration settings to apply

        Raises
        ------
        PlottingError
            If configuration update fails
        """
        if not data:
            return

        try:
            self.config.update_nested(mp.concat((data,)), depth=1)
        except Exception as e:
            raise PlottingError(
                f"Failed to update config map: {str(e)}"
            ) from e

    @staticmethod
    def _merge_under(
        base: Optional[dict[str, Any]],
        override: Optional[dict[str, Any]],
    ) -> Optional[dict[str, Any]]:
        """Merge `override` over `base`, passing either through unchanged
        when the other is None."""
        if base is None:
            return override
        if override is None:
            return mp.concat((base,), copy=True)
        return mp.concat((base, override), copy=True)

    @classmethod
    def _resolve_template(
        cls,
        template: Optional[Union[str, dict[str, Any]]]
    ) -> dict[str, Any]:
        """Resolve the `template` option to a dict of override fragments
        (``styles``, ``styles_map``, ``color_map``, ``label_map``,
        ``config``): a dict is taken as the fragments, a string as the path
        to a configuration file holding them (JSON, YAML or TOML, by
        extension) or the name of a class template (:attr:`TEMPLATES`,
        merged over the class hierarchy)."""
        if template is None:
            return {}
        if isinstance(template, dict):
            fragment = template
        elif os.path.exists(template):
            fragment = load_data_file(template)
        else:
            templates = mp.merge_classattr(cls, 'TEMPLATES', copy=True)
            if template.lower() in templates:
                fragment = templates[template.lower()]
            else:
                raise ValueError(f'unknown template: {template}')
        if not isinstance(fragment, dict):
            raise ValueError(
                'template configuration must be a mapping of override '
                f'fragments, got {type(fragment).__name__}'
            )
        valid_keys = {'styles', 'styles_map', 'color_map', 'label_map', 'config'}
        invalid_keys = set(fragment) - valid_keys
        if invalid_keys:
            raise ValueError(
                'invalid template configuration key(s): '
                f'{", ".join(sorted(invalid_keys))} '
                f'(expected any of: {", ".join(sorted(valid_keys))})'
            )
        return fragment

    def use_template(
        self,
        template: Union[str, dict[str, Any]]
    ) -> None:
        """
        Apply a template configuration onto this instance.

        Each fragment entry merges over the instance's current settings
        (constructor overrides included), key by key, so everything a
        fragment does not mention is kept.

        Parameters
        ----------
        template : str or dict
            Template configuration: the name of a class template (see
            :attr:`TEMPLATES`), the path to a configuration file (JSON,
            YAML or TOML), or a dict of override fragments (``styles``,
            ``styles_map``, ``color_map``, ``label_map``, ``config``).
        """
        fragment = self._resolve_template(template)
        style_updates: ScopeMap[dict[str, Any]] = ScopeMap(
            separator=self.styles.separator,
            merge_strategy=self.styles.merge_strategy,
        )
        style_updates.merge_nested({
            scope: template_styles.parse(scoped_styles)
            for scope, scoped_styles
            in (fragment.get('styles_map') or {}).items()
        }, depth=1)
        style_updates.merge(template_styles.parse(fragment.get('styles')))
        self.styles.merge(style_updates)
        self.color_map.update(fragment.get('color_map') or {})
        self.label_map.update(fragment.get('label_map') or {})
        self.config.merge(mp.concat((fragment.get('config'),)))

    def is_domain_scoped_config(self, name: str) -> bool:
        """Return whether a config option accepts target-specific values.

        Parameters
        ----------
        name : str
            The config option name.

        Returns
        -------
        bool
            Whether `name` may have a target prefix in `config` or
            `config_map`.
        """
        return name in self.DOMAIN_SCOPED_CONFIG

    def _validate_config_scope_names(self) -> None:
        """Reject scoped options whose final target name has the wrong role."""
        if not self.DOMAIN_SCOPED_CONFIG:
            return
        for path in self.config:
            domain, option = self.config.split(path)
            if domain is None:
                continue
            role = self.DOMAIN_SCOPED_CONFIG.get(option)
            if role is None:
                continue
            _, innermost = self.config.split(domain)
            if '*' in innermost:
                continue
            registered = self._name_roles.get(innermost)
            if registered is None or registered.role != role:
                found = (
                    'not a registered name' if registered is None
                    else f'a {registered.role}'
                )
                raise ValueError(
                    f"config[{path!r}] sets {option!r}, whose "
                    f"final target part must name a {role} or contain '*'; "
                    f"{innermost!r} is {found}."
                )

    def get_target_styles(
        self,
        artist: Optional[str] = None,
        target: Optional[str] = None,
        merge: bool = True,
        default_label: Optional[str] = None,
        values: Optional[dict] = None,
        overrides: Optional[dict[str, Any]] = None,
        *,
        aliases: Sequence[str] = (),
    ) -> dict[str, Any]:
        """
        Get a copy of the styles for an artist, resolved for a target.

        With an `artist`, resolution addresses the concrete
        ``'<target>.<artist>'`` domain in :attr:`styles`. Matching entries are
        merged from least to most specific, so ``styles['plot']`` is followed
        by ``styles['expected.plot']`` and then
        ``styles['run2.expected.plot']`` for target ``'run2.expected'``;
        wildcard scopes participate in the same order. The base entry is
        omitted when `merge` is false. Constructor `styles_map` entries are
        flattened into this same store. The target's mapped color and label
        (and any `default_label`) are overlaid last.

        Without an `artist`, each selected target is treated as a structural
        prefix and its direct children are merged over :attr:`base_styles`.

        Parameters
        ----------
        artist : Optional[str], default None
            The styles key of the artist (e.g. 'plot', 'legend',
            'fill_between'). When None, the direct entries below each target
            scope are merged as one style collection.
        target : str, optional
            Primary target or domain context. When None, only the base entry
            is returned.
        merge : bool, default True
            Include the base ``styles[artist]`` entry underneath the
            target-specific entries.
        default_label : Optional[str], default None
            Fallback label used when neither ``label_map`` nor the resolved
            styles supply a ``'label'`` (e.g. pass the target name to label an
            otherwise-unlabeled artist). Applied only when `artist` is given.
        values : Optional[dict], default None
            Per-draw values forwarded to the label resolution, filling
            ``%(name)conv`` placeholders in a label template with numbers
            derived from the data (see :meth:`get_target_label`). Without
            them, a value-bearing template would resolve with unresolved
            placeholders (and warn).
        overrides : Optional[dict], default None
            Options applied last onto the returned copy — the place for
            a draw argument that overrides a styles value. An entry
            whose value is None is skipped, so an unset argument can be
            passed as is: ``get_target_styles('values',
            overrides={'fontsize': value_size})`` applies `value_size`
            only when the caller gave one.
        aliases : sequence of str, optional
            Alternative domains for `target`, in priority order after it.
            Each alias must have the same depth as `target`; aliases of a
            multi-component target must also have the same final component.
            For example, ``target='run2.observed'`` with
            ``aliases=('dataset_2.observed',)`` prefers styles naming the
            dataset over equally specific styles naming its drawing position.

        Returns
        -------
        Dict[str, Any]
            A merged copy, safe to modify and splat into a draw call.

        Raises
        ------
        TypeError
            If `target` is not a string or `aliases` is not an ordered
            sequence of strings.
        ValueError
            If a target domain is malformed, an alias is incompatible, or
            aliases are given without `target`.
        """
        components = []
        if target is None:
            if aliases:
                raise ValueError('aliases require a target')
            base = (
                dict(self.base_styles)
                if artist is None else self.styles.get(artist, {})
            )
            components.append(base)
        elif artist is None:
            if merge:
                components.append(self.base_styles)
            lookup_domains = normalize_domains(
                target,
                aliases=aliases,
                separator=self.styles.separator,
            )
            for domain in reversed(lookup_domains):
                components.append(self.styles.view(domain, max_depth=1))
        else:
            resolved_items = self.styles.iter_resolved_items(
                target,
                aliases=aliases,
                domain_suffix=artist,
            )
            base_scope = self.styles.join(artist)
            for scope, entry in reversed(tuple(resolved_items)):
                if not merge and scope == base_scope:
                    continue
                components.append(entry)
        styles = defaultdict(dict, mp.concat(components, copy=True))
        if artist is not None:
            self._resolve_target_color_label(
                styles,
                target,
                artist=artist,
                default_label=default_label,
                values=values,
                aliases=aliases,
            )
        if overrides:
            styles.update({
                key: value for key, value in overrides.items()
                if value is not None
            })
        return styles

    def _resolve_target_color_label(
        self,
        styles: dict[str, Any],
        target: Optional[str],
        artist: Optional[str] = None,
        default_label: Optional[str] = None,
        values: Optional[dict] = None,
        *,
        aliases: Sequence[str] = (),
    ) -> None:
        """
        Overlay a target's ``color_map`` / ``label_map`` values onto a resolved
        styles dict, in place. `values` fills ``%(name)conv`` placeholders in the
        label (see :meth:`get_target_label`).

        A mapped color is written to the artist's color attribute(s)
        (:func:`~quickstats.plots.artists.get_artist_color_keys`) and a mapped
        label to ``'label'``, each only when the map holds an entry; fine-grained
        colors (``edgecolor``, ``markerfacecolor``, ``ecolor``, ...) are not
        touched. A field artist (:func:`~quickstats.plots.artists.is_field_artist`)
        instead takes the colormap resolved by :meth:`get_target_cmap` as
        ``'cmap'`` (an unmapped object keeps the artist's own) and takes no mapped
        color or label.

        The final component of the primary lookup domain is the object key and
        the preceding path is its context, so ``'alt.expected'`` resolves
        ``color_map['alt.expected']`` falling back to ``color_map['expected']``
        (see :meth:`get_target_color`). `default_label` fills ``'label'`` only
        when neither ``label_map`` nor the resolved styles supply one.
        """
        parent_domains = key = None
        if target is not None:
            parent_domains, key = self.color_map.split_domain(
                target,
                aliases=aliases,
            )
        if is_field_artist(artist):
            # the colormap mapped to the object, where a discrete artist
            # takes the color; an unmapped object keeps the artist's own. No
            # mapped label: a field's legend entry carries one through
            # update_legend_handles.
            cmap = self.get_target_cmap(
                artist,
                target,
                default=None,
                aliases=aliases,
            )
            if (cmap is None) and (target is not None):
                if key is None:
                    # Whole-domain aliases name the object itself, rather
                    # than a context to prepend to an object key, so the
                    # object's colormap is resolved exactly over the target
                    # and its aliases (see the discrete branch below).
                    cmap = self.cmap_map.resolve(
                        target,
                        aliases=aliases,
                        fallback=False,
                    )
                else:
                    cmap = self.get_target_cmap(
                        key,
                        parent_domains[0] if parent_domains else None,
                        default=None,
                        aliases=parent_domains[1:] if parent_domains else (),
                    )
            if cmap is not None:
                styles['cmap'] = cmap
            return
        mapped_label = None
        if target is not None and key is None:
            # Whole-domain aliases name the object itself, rather than a
            # context to prepend to an object key. Resolve them together so
            # an explicitly stored None also terminates the cascade.
            color_item = next(
                self.color_map.iter_resolved_items(
                    target,
                    aliases=aliases,
                    fallback=False,
                ),
                None,
            )
            if color_item is not None and color_item[1] is not None:
                for color_key in get_artist_color_keys(artist):
                    styles[color_key] = color_item[1]
            label_item = next(
                self.label_map.iter_resolved_items(
                    target,
                    aliases=aliases,
                    fallback=False,
                ),
                None,
            )
            if label_item is not None:
                mapped_label = self.get_target_label(
                    label_item[0],
                    fallback=False,
                    values=values,
                )
        elif target is not None:
            target_domain = (
                parent_domains[0] if parent_domains else None
            )
            domain_aliases = (
                parent_domains[1:] if parent_domains else ()
            )
            color = self.get_target_color(
                key,
                target_domain,
                aliases=domain_aliases,
            )
            if color is not None:
                for color_key in get_artist_color_keys(artist):
                    styles[color_key] = color
            mapped_label = self.get_target_label(
                key,
                target_domain,
                values=values,
                aliases=domain_aliases,
            )
        if mapped_label is not None:
            styles['label'] = mapped_label
        elif default_label is not None:
            styles.setdefault('label', default_label)

    def get_target_config(
        self,
        name: str,
        target: Optional[str] = None,
        fallback: bool = True,
        *,
        aliases: Sequence[str] = (),
    ) -> Any:
        """Return the config value that applies to a target.

        A target-specific value is preferred over the plain setting. For
        `name='option'` and `target='a.b'`, ``'a.b.option'`` takes priority
        over ``'a.*.option'``, then ``'b.option'``, then ``'option'``.
        `aliases` provides alternative names for the same target.

        Parameters
        ----------
        name : str
            Config option to retrieve.
        target : str, optional
            Primary target name. When None, only the plain option is used.
        fallback : bool, default True
            If true, consider matching wildcard and shorter keys ending in
            the same option, followed by the plain option. If false, consider
            only exact keys for `target` and its aliases. Ignored when
            `target` is None, because the plain option is then an exact
            lookup.
        aliases : sequence of str, optional
            Alternative names for `target`, in priority order after it.
            Each alias must have the same number of parts as `target`. If the
            target has multiple parts, each alias must end with the same part.

        Returns
        -------
        Any
            Config value selected for the target.

        Raises
        ------
        TypeError
            If `target` is not a string or `aliases` is not an ordered
            sequence of strings.
        ValueError
            If a target domain is malformed, an alias is incompatible,
            aliases are given without `target`, or the option is not set.
        """
        value = self.config.resolve(
            target,
            aliases=aliases,
            domain_suffix=name,
            fallback=fallback,
            default=NOTSET,
        )
        if value is NOTSET:
            raise ValueError(f'config option not set: {name}')
        return value

    @classmethod
    def _atom_from_label(cls, label: Optional[str]) -> Optional[str]:
        """Derive a naming atom from a display label.

        Each character of :attr:`_RESERVED_CHARS` is replaced with ``'_'``, so a
        prose label (``'Obs. limit'``) still yields a valid atom. Returns None for
        a label that is None or empty, leaving the artist to :meth:`add_artist`'s
        anonymous name.
        """
        if not label:
            return None
        for char in cls._RESERVED_CHARS:
            label = label.replace(char, '_')
        return label

    def _register_name(
        self,
        name: Any,
        role: str,
        atomic: bool = True,
        transient: bool = False,
    ) -> None:
        """Record one name's role in the ledger.

        The name must be a non-empty string matching none of the class's
        :attr:`RESERVED_NAMES` (each matched as a regular expression
        against the whole name), and no name may carry two different roles
        (re-registering under the same role updates the entry's transient
        flag). Nothing is recorded unless every check passes.

        `atomic` says the name becomes a component of a dotted domain (a
        dataset, a target, a series, an element) and so may not carry any
        character of :attr:`_RESERVED_CHARS`. Pass False for a name that is
        only ever looked up whole, such as a row labelling an axis.

        `transient` says a draw binds the name from the data;
        :meth:`reset_metadata` drops it when the next frame is drawn, so a
        draw registers it after :meth:`draw_frame`. A persistent name lives
        until the thing it names is removed through
        :meth:`_unregister_names`.
        """
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"{role} name must be a non-empty string, got {name!r}."
            )
        if atomic:
            for char, meaning in self._RESERVED_CHARS.items():
                if char in name:
                    raise ValueError(
                        f"{role} name {name!r} contains {char!r}, which the "
                        f"dotted key grammar reserves as {meaning}"
                    )
        reserved = next((entry for entry in self.RESERVED_NAMES
                         if re.fullmatch(entry, name)), None)
        if reserved is not None:
            # a name the class also uses for one of its own keys would take
            # that key's colors, labels and styles
            shape = ('' if reserved == name
                     else f" by the name shape {reserved!r}")
            raise ValueError(
                f"{role} name {name!r} is reserved{shape} "
                f"({sorted(self.RESERVED_NAMES)})."
            )
        entry = self._name_roles.get(name)
        if (entry is not None) and (entry.role != role):
            raise ValueError(
                f"name {name!r} is used both as a {entry.role} and as a "
                f"{role}; a name carries one role, so that a name meaning two "
                "things is refused rather than resolving one of them."
            )
        self._name_roles[name] = _NameEntry(role, transient)

    def _unregister_names(self, role: str) -> None:
        """Drop every atom of `role`, for a store whose contents have been
        removed or replaced."""
        self._name_roles = {
            atom: entry for atom, entry in self._name_roles.items()
            if entry.role != role
        }

    @staticmethod
    def _resolve_selection(
        requested: Optional[Sequence[str]],
        known: Sequence[str],
        kind: str,
    ) -> list[str]:
        """Resolve a draw-time selection of items against the known ones.

        This is the pattern behind arguments like ``draw(datasets=...)``:
        the caller picks which of the `known` items to
        render and in what order. ``None`` selects everything, in the known
        order; otherwise the selection must be a duplicate-free subset of
        `known`, returned in the requested order. An item not in `known` raises,
        listing the known ones; `kind` names the item type in the error message.
        """
        if requested is None:
            return list(known)
        requested = list(requested)
        unknown = [name for name in requested if name not in known]
        if unknown:
            raise ValueError(
                f"unknown {kind} name(s): {', '.join(map(repr, unknown))}; "
                f"known: {sorted(known)}."
            )
        if len(set(requested)) != len(requested):
            raise ValueError(f"{kind} selection must not contain duplicates.")
        return requested

    def get_target_color(
        self,
        name: str,
        target: Optional[str] = None,
        fallback: bool = True,
        *,
        aliases: Sequence[str] = (),
    ) -> Optional[ColorType]:
        """
        Get the color mapped to an object, resolved for a target.

        Resolves ``color_map['<target>.<name>']`` through every scope
        addressing the domain, deeper scopes first and exact components
        before wildcards, down to the bare ``color_map['<name>']``: a
        target ``'a.b'`` tries ``'a.b.<name>'``, ``'a.*.<name>'``,
        ``'a.b.*'``, ``'b.<name>'``, ``'*.<name>'``, ``'b.*'``,
        ``'<name>'``, then ``'*'``. The first stored value ends the
        cascade, an explicit ``None`` included.

        Parameters
        ----------
        name : str
            The name to get the color for
        target : str, optional
            Primary target domain, which may be dotted. When None, only the
            bare ``color_map['<name>']`` is consulted.
        fallback : bool, default True
            Whether to cascade beyond the full ``'<target>.<name>'`` key.
            Ignored when `target` is None, because the bare key is then an
            exact lookup.
        aliases : sequence of str, optional
            Alternative domains for `target`, in priority order after it.
            Each alias must have the same depth as `target`; aliases of a
            multi-component target must also have the same final component.

        Returns
        -------
        Optional[ColorType]
            The target color if found

        Raises
        ------
        TypeError
            If `target` is not a string or `aliases` is not an ordered
            sequence of strings.
        ValueError
            If a target domain is malformed, an alias is incompatible, or
            aliases are given without `target`.
        """
        return self.color_map.resolve(
            target,
            aliases=aliases,
            domain_suffix=name,
            fallback=fallback,
        )

    def get_target_cmap(
        self,
        name: str,
        target: Optional[str] = None,
        fallback: bool = True,
        default: Any = NOTSET,
        *,
        aliases: Sequence[str] = (),
    ) -> Optional[Any]:
        """
        Get the colormap mapped to an object, resolved exactly as
        :meth:`get_target_color` resolves a color: ``cmap_map['<target>.<name>']``,
        cascading (with `fallback`) through every scope of the domain down to
        the bare ``cmap_map['<name>']``.

        The objects a plot maps a colormap to are its own: a frame's
        ``'axis'`` takes one as its prop cycle, and a dataset drawn as a
        colormapped field takes one for that field (see
        :meth:`_resolve_target_color_label`).

        Parameters
        ----------
        name : str
            The object to get the colormap for.
        target : str, optional
            Primary target domain, which may be dotted. When None, only the
            bare ``cmap_map['<name>']`` is consulted.
        fallback : bool, default True
            Whether to cascade beyond the full ``'<target>.<name>'`` key.
            Ignored when `target` is None, because the bare key is then an
            exact lookup.
        default : Any, optional
            What an object with no mapped colormap resolves to. Unset, it is
            the plot's own colormap (the ``color_cycle`` option); pass None to
            tell a mapped colormap from the default.
        aliases : sequence of str, optional
            Alternative domains for `target`, in priority order after it.
            Each alias must have the same depth as `target`; aliases of a
            multi-component target must also have the same final component.

        Returns
        -------
        Optional[Any]
            The mapped colormap, or `default`.

        Raises
        ------
        TypeError
            If `target` is not a string or `aliases` is not an ordered
            sequence of strings.
        ValueError
            If a target domain is malformed, an alias is incompatible, or
            aliases are given without `target`.
        """
        if default is NOTSET:
            default = self.cmap
        return self.cmap_map.resolve(
            target,
            aliases=aliases,
            domain_suffix=name,
            fallback=fallback,
            default=default,
        )

    def _lookup_label(
        self,
        name: str,
        target: Optional[str] = None,
        fallback: bool = True,
        *,
        aliases: Sequence[str] = (),
    ) -> Optional[str]:
        """Resolve ``label_map['<target>.<name>']`` by the scope order of
        :meth:`get_target_color`, without filling templates."""
        return self.label_map.resolve(
            target,
            aliases=aliases,
            domain_suffix=name,
            fallback=fallback,
        )

    def _fill_label_templates(
        self,
        label: str,
        target: Optional[str] = None,
        values: Optional[dict] = None,
        _resolving: Optional[frozenset] = None,
        *,
        aliases: Sequence[str] = (),
    ) -> str:
        r"""
        Resolve ``%(name)s`` placeholders in a label template.

        Each ``%(name)conv`` placeholder is looked up first in `values` (per-draw
        values derived from the data, formatted with the ``printf`` conversion:
        ``%(bestfit).2f``, ``%(nevents)d``) and then in the label map with the
        same ``<target>.`` domain fallback. The map lookup is recursive, since
        a filled value may itself carry placeholders, and is guarded against
        reference cycles: `_resolving` holds the names of the entries whose
        templates are being filled up the call chain, and a placeholder naming
        one of them is emptied with a warning. :meth:`get_target_label` seeds
        it with the entry it resolves, so a template referring back to its own
        entry is caught at the first re-entry. ``%%`` is a literal percent.

        Anything that is not a ``%(...)`` placeholder is left untouched: the
        resolver never inspects a brace, so LaTeX groupings (``$q_{\mu}^{obs}$``,
        ``\frac{a}{b}``, nested ``\sqrt{x^{2}}``) and ``str.format`` fields
        (``{level:.0%}``) pass through verbatim. An unresolved placeholder is
        replaced with an empty string and a warning is emitted.
        """
        if not isinstance(label, str) or '%' not in label:
            return label
        values = values or {}
        _resolving = _resolving or frozenset()

        def resolve_from_map(name: str) -> str:
            if name in _resolving:
                self.stdout.warning(
                    f'Cyclic label placeholder "%({name})"; '
                    'substituting an empty string.'
                )
                return ''
            raw = self._lookup_label(name, target, aliases=aliases)
            if raw is None:
                self.stdout.warning(
                    f'Unresolved label placeholder "%({name})"; '
                    'substituting an empty string.'
                )
                return ''
            return self._fill_label_templates(
                raw,
                target,
                values,
                _resolving | {name},
                aliases=aliases,
            )

        formatter = PartialPercentFormatter(missing_key_handler=resolve_from_map)
        return formatter.format_map(label, values)

    def get_masked_styles(
        self,
        artist: str,
        target: str,
        aliases: Sequence[str] = (),
        label: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """
        Resolve the styles of the masked part of a target.

        Parameters
        ----------
        artist : str
            The artist the target draws with, e.g. ``'errorbar'``. The
            ``masked.<artist>`` entry styles the masked part of every
            target.
        target : str
            The target name. Its own entry
            (``'<target>.masked.<artist>'``) is merged over the
            ``masked.<artist>`` entry.
        aliases : sequence of str, optional
            Alternative names of the target, in priority order after
            it, such as the kind a dataset is drawn as.
        label : str, optional
            The target's legend label, the ``%(label)s`` value of the
            ``'masked'`` label template. Without one, a template using
            it leaves the masked part unlabeled.

        Returns
        -------
        Optional[Dict[str, Any]]
            The entries of the masked domain, labeled by the
            ``'<target>.masked'`` label, or None when no entry styles
            the masked part, which is then left out of the draw. The
            target's own styles are not included: a draw layers the
            masked entries over them.
        """
        masked_domain = self.styles.join(target, 'masked')
        masked_aliases = tuple(self.styles.join(alias, 'masked') for alias in aliases)
        scopes = self.styles.matching_scopes(masked_domain, aliases=masked_aliases,
                                             domain_suffix=artist)
        # no masked style specification: at most the artist's bare entry
        # matches, and that entry styles the visible part
        if all(scope == artist for scope in scopes):
            return None
        # fills the %(label)s placeholder of the 'masked' label template
        masked_styles = self.get_target_styles(artist, masked_domain, merge=False,
                                               aliases=masked_aliases, values={'label': label})
        # a target without a label gives the template nothing to fill, so the
        # masked part stays unlabeled unless a plain entry names it
        template = self._lookup_label('masked', target, aliases=aliases)
        if label is None and '%(label)' in (template or ''):
            masked_styles['label'] = None
        # a suppressed label stays explicit: a draw layers these entries over
        # the target's styles, which carry the target's label
        masked_styles.setdefault('label', None)
        return masked_styles

    def get_target_label(
        self,
        name: str,
        target: Optional[str] = None,
        fallback: bool = True,
        values: Optional[dict] = None,
        *,
        aliases: Sequence[str] = (),
    ) -> Optional[str]:
        r"""
        Get the label for a domain, with ``%(name)s`` placeholders resolved.

        Resolves ``label_map['<target>.<name>']`` by the scope order of
        :meth:`get_target_color`, then fills any ``%(name)conv``
        placeholders in the template. Each placeholder is looked up first in `values` (per-draw
        numbers derived from the data, formatted with the ``printf`` conversion,
        e.g. ``%(bestfit).2f``) and then in the label map the same way, so a
        template ``r'$f(%(teststat)s|\mu)$'`` with ``label_map['teststat']`` set
        is resolved automatically. LaTeX braces and ``str.format`` fields are left
        untouched; an unresolved placeholder becomes an empty string (with a
        warning), as does one that refers back to an entry being resolved,
        `name` itself included. The full syntax, with examples, is documented in
        :doc:`/plotting/label-templates`.

        A label that resolves to an empty string is rejected (raises); to hide a
        legend entry, use a ``'_'``-prefixed label (matplotlib's convention).

        Parameters
        ----------
        name : str
            The name to get label for
        target : str, optional
            Primary target domain for a per-target label. When None, only the
            bare ``label_map['<name>']`` is consulted.
        fallback : bool, default True
            Whether to fall back to matching wildcard, shorter-domain, and
            name-only keys. Ignored when `target` is None, because the bare
            key is then an exact lookup.
        values : dict, optional
            Per-draw values filling ``%(name)conv`` placeholders; they take
            precedence over the label map.
        aliases : sequence of str, optional
            Alternative domains for `target`, in priority order after it.
            Each alias must have the same depth as `target`; aliases of a
            multi-component target must also have the same final component.

        Returns
        -------
        Optional[str]
            The target label if found, or ``None`` if no label is mapped.

        Raises
        ------
        PlottingError
            If the label resolves to an empty string.
        TypeError
            If `target` is not a string or `aliases` is not an ordered
            sequence of strings.
        ValueError
            If a target domain is malformed, an alias is incompatible, or
            aliases are given without `target`.
        """
        label = self._lookup_label(
            name,
            target,
            fallback,
            aliases=aliases,
        )
        if label is None:
            return None
        label = self._fill_label_templates(
            label,
            target,
            values,
            frozenset({name}),
            aliases=aliases,
        )
        if label == '':
            raise PlottingError(
                f"label for {name!r} resolved to an empty string; use a "
                "'_'-prefixed label to hide the legend entry instead"
            )
        return label

    def get_member_labels(
        self,
        target: str,
        members: Iterable[str],
        *,
        aliases: Sequence[str] = (),
    ) -> list[str]:
        """
        Resolve the labels of a target's members.

        Parameters
        ----------
        target : str
            The domain the members' labels are keyed under
            (``'<target>.<member>'``), which may be dotted.
        members : iterable of str
            The member names.
        aliases : sequence of str, optional
            Alternative domains for `target`, as in
            :meth:`get_target_label`.

        Returns
        -------
        List[str]
            One label per member: its ``'<target>.<member>'`` label, or
            its name when no entry addresses it.
        """
        return [
            self.get_target_label(member, target, aliases=aliases) or member
            for member in members
        ]

    def get_member_colors(
        self,
        target: str,
        members: Iterable[str],
        *,
        aliases: Sequence[str] = (),
    ) -> list[ColorType]:
        """
        Resolve the colors of a target's members.

        Parameters
        ----------
        target : str
            The domain the members' colors are keyed under
            (``'<target>.<member>'``), which may be dotted.
        members : iterable of str
            The member names.
        aliases : sequence of str, optional
            Alternative domains for `target`, as in
            :meth:`get_target_color`.

        Returns
        -------
        List[ColorType]
            One color per member: its ``'<target>.<member>'`` color, or
            the next color of the cycle when no entry addresses it.
        """
        colors = []
        for member in members:
            color = self.get_target_color(member, target, aliases=aliases)
            colors.append(self.get_next_color() if color is None else color)
        return colors

    def get_member_config(
        self,
        option: str,
        target: str,
        members: Iterable[str],
        *,
        aliases: Sequence[str] = (),
    ) -> list[Any]:
        """
        Resolve a config option for each of a target's members.

        Parameters
        ----------
        option : str
            The config option.
        target : str
            The domain the members' entries are keyed under
            (``'<target>.<member>'``), which may be dotted.
        members : iterable of str
            The member names.
        aliases : sequence of str, optional
            Alternative domains for `target`, as in
            :meth:`get_target_config`.

        Returns
        -------
        List[Any]
            One value per member: from an entry addressing the member
            (``'<target>.<member>'``, a wildcard form or its bare
            name), else from the target's own entry, else the plain
            option.
        """
        values = []
        for member in members:
            scopes = self.config.matching_scopes(
                self.config.join(target, member),
                aliases=[self.config.join(alias, member) for alias in aliases],
                domain_suffix=option,
            )
            scoped = next((scope for scope in scopes if scope != option), None)
            values.append(
                self.config[scoped] if scoped is not None
                else self.get_target_config(option, target, aliases=aliases)
            )
        return values

    def add_artist(
        self,
        artist: LazyArtist,
        name: Optional[str] = None,
        axis_index: int = 0,
        overwrite: bool = False
    ) -> str:
        """
        Register an artist to be drawn, and return the name it is registered
        under.

        The name is the artist's domain: :meth:`draw_artists` resolves its
        styles from the ``'<name>.<key>'`` entries and its color and label
        from the maps, so the name must be a naming atom. `name` is the
        caller's own, and is rejected when it is not one. Without it the name
        is taken from the artist's label, sanitised of reserved grammar
        characters (see :meth:`_atom_from_label`). An artist with neither is
        anonymous: it is drawn without a domain, so it addresses nothing and
        is not registered as an atom.
        """
        if not isinstance(artist, LazyArtist):
            raise TypeError('`artist` must be an instance of LazyArtist.')
        name = name or self._atom_from_label(artist.label)
        if name is None:
            name = f'_{unique_string()}'
        else:
            self._register_name(name, 'artist')
        if (name in self._artists) and (not overwrite):
            raise PlottingError(
                f"artist {name!r} is already registered; use a distinct name "
                "or pass overwrite=True"
            )
        self._artists[name] = artist
        self._artist_axis_indices[name] = axis_index
        return name

    def remove_artist(self, name: str) -> None:
        """Remove a registered artist by name (no-op if it is not registered)."""
        self._artists.pop(name, None)
        self._artist_axis_indices.pop(name, None)
        self._name_roles.pop(name, None)

    def has_artist(self, name: str) -> bool:
        """Whether an artist is registered under `name`."""
        return name in self._artists

    def add_point(
        self,
        x: float,
        y: float,
        label: Optional[str] = None,
        name: Optional[str] = None,
        axis_index: int = 0,
        **kwargs
    ) -> None:
        """
        Add a point to the plot.

        Parameters
        ----------
        x : float
            X-coordinate
        y : float
            Y-coordinate
        label : Optional[str], default None
            Point label
        name : Optional[str], default None
            Registry name of the artist (defaults to a name derived from the
            label)
        axis_index : int, default 0
            Index of the axis to draw on
        **kwargs : Any
            Point styles

        Raises
        ------
        PlottingError
            If point with same name already exists
        """
        artist = Point(x=x, y=y, label=label, styles=kwargs)
        self.add_artist(artist, name=name, axis_index=axis_index)

    def add_fill_between(
        self,
        x: ArrayLike,
        y1: ArrayLike,
        y2: ArrayLike=0,
        label: Optional[str] = None,
        name: Optional[str] = None,
        axis_index: int = 0,
        **kwargs
    ) -> None:
        artist = FillBetween(x=x, y1=y1, y2=y2, label=label, styles=kwargs)
        self.add_artist(artist, name=name, axis_index=axis_index)

    def add_ellipse(
        self,
        xy: tuple[float, float],
        width: float,
        height: float,
        angle: float = 0,
        label: Optional[str] = None,
        name: Optional[str] = None,
        axis_index: int = 0,
        **kwargs
    ) -> None:
        artist = Ellipse(xy=xy, width=width, height=height, angle=angle, label=label, styles=kwargs)
        self.add_artist(artist, name=name, axis_index=axis_index)

    def add_errorband(
        self,
        x: ArrayLike,
        y: ArrayLike,
        yerrlo: ArrayLike,
        yerrhi: ArrayLike,
        offset_error: bool = False,
        label: Optional[str] = None,
        name: Optional[str] = None,
        plot_styles: Optional[dict[str, Any]]=None,
        fill_styles: Optional[dict[str, Any]]=None,
        axis_index: int = 0,
    ) -> None:
        """
        Add a curve with a shaded error band.

        Parameters
        ----------
        x, y : array-like
            The curve points.
        yerrlo, yerrhi : array-like
            The band's lower/upper bounds: absolute band-edge positions by
            default, or offsets below/above `y` when `offset_error` is True.
        offset_error : bool, default False
            Interpret `yerrlo` / `yerrhi` as offsets from `y` instead of
            absolute positions.
        label : str, optional
            Legend label.
        name : str, optional
            Registry name; defaults to a name derived from the label.
        plot_styles : dict, optional
            Style overrides for the line (``ax.plot``).
        fill_styles : dict, optional
            Style overrides for the band (``ax.fill_between``).
        axis_index : int, default 0
            Index of the axis the artist draws on.
        """
        # an absent style is no entry, not an empty one: the styles_map holds
        # per-artist dicts, so a None would not validate
        styles_map = {
            key: value
            for key, value in (('plot', plot_styles),
                               ('fill_between', fill_styles))
            if value is not None
        }
        if offset_error:
            graph = Graph1D(x, y, yerr=(yerrlo, yerrhi))
        else:
            graph = Graph1D.from_bounds(x, y, ylow=yerrlo, yhigh=yerrhi)
        artist = ErrorBand(graph=graph, label=label, styles_map=styles_map)
        self.add_artist(artist, name=name, axis_index=axis_index)

    def add_vline(
        self,
        x: float,
        ymin:float=0.,
        ymax:float=1.,
        label: Optional[str] = None,
        name: Optional[str] = None,
        axis_index: int = 0,
        **kwargs
    ) -> None:
        """Add a vertical line at `x`; `ymin` / `ymax` are axis fractions (0 bottom, 1 top)."""
        artist = VLine(x=x, ymin=ymin, ymax=ymax, label=label, styles=kwargs)
        self.add_artist(artist, name=name, axis_index=axis_index)

    def add_hline(
        self,
        y: float,
        xmin:float=0.,
        xmax:float=1.,
        label: Optional[str] = None,
        name: Optional[str] = None,
        axis_index: int = 0,
        **kwargs
    ) -> None:
        """Add a horizontal line at `y`; `xmin` / `xmax` are axis fractions (0 left, 1 right)."""
        artist = HLine(y=y, xmin=xmin, xmax=xmax, label=label, styles=kwargs)
        self.add_artist(artist, name=name, axis_index=axis_index)

    def add_annotation(
        self,
        text: str,
        xy: tuple[float, float],
        label: Optional[str] = None,
        name: Optional[str] = None,
        axis_index: int = 0,
        **kwargs
    ) -> None:
        """
        Add an annotation to the plot.

        Parameters
        ----------
        text : str
            Annotation text
        xy : tuple[float, float]
            The (x, y) position to annotate
        label : Optional[str], default None
            Only used to derive the registry name when `name` is not
            given. Text artists have no legend representation in
            matplotlib, so no legend entry is created.
        name : Optional[str], default None
            Registry name of the artist (defaults to a name derived
            from the label)
        axis_index : int, default 0
            Index of the axis to draw on
        **kwargs : Any
            Additional annotation options
        """
        artist = Annotation(text=text, xy=xy, label=label, styles=kwargs)
        self.add_artist(artist, name=name, axis_index=axis_index)

    def add_text(
        self,
        text: str,
        x: float,
        y: float,
        dy: float = 0.01,
        transform_x: TransformType = "axis",
        transform_y: TransformType = "axis",
        label: Optional[str] = None,
        name: Optional[str] = None,
        axis_index: int = 0,
        **kwargs
    ) -> None:
        r"""
        Add a (possibly multiline) text to the plot.

        Parameters
        ----------
        text : str
            Text to draw. A newline or a ``//`` starts a new line
            (see the Notes), so ``'ATLAS // internal'`` and
            ``'ATLAS\ninternal'`` both draw two stacked lines.
        x, y : float
            Position of the text
        dy : float, default 0.01
            Vertical gap between consecutive lines, in axis fractions
        transform_x, transform_y : TransformType, default "axis"
            Coordinate system of `x` / `y` ("figure", "axis" or "data")
        label : Optional[str], default None
            Only used to derive the registry name when `name` is not
            given. Text artists have no legend representation in
            matplotlib, so no legend entry is created.
        name : Optional[str], default None
            Registry name of the artist (defaults to a name derived
            from the label)
        axis_index : int, default 0
            Index of the axis to draw on
        **kwargs : Any
            Additional text options

        Notes
        -----
        The text is rendered by ``draw_multiline_text``, which differs
        from passing a ``'\n'``-separated string to ``ax.text``:

        * ``//`` also starts a new line, so multiline text can be written
          in sources where a literal newline is awkward (a config file,
          a command-line option).
        * Each line is its own text artist, placed `dy` axis fractions
          below the rendered extent of the line above, so the spacing
          follows the actual line heights (a taller LaTeX line pushes the
          next line down) instead of matplotlib's uniform font-relative
          line spacing.
        * Each line is stripped of surrounding whitespace, so the text
          can be laid out readably at the call site
          (``'ATLAS // internal'``).
        * Every line is anchored at (`x`, `y`) in the requested
          coordinate system and placed below the line before by a
          distance in points, so the block stays together at its data
          position when the axis range or the axes size changes later.
        """
        artist = Text(text=text, x=x, y=y, dy=dy,
                      transform_x=transform_x,
                      transform_y=transform_y,
                      label=label, styles=kwargs)
        self.add_artist(artist, name=name, axis_index=axis_index)

    def set_analysis_label(
        self,
        preset: Optional[Union[str, dict[str, Any]]] = None,
        *,
        collab: Optional[str] = None,
        status: Optional[Union[str, ResultStatus]] = None,
        energy: Optional[str] = None,
        lumi: Optional[str] = None,
        main_text: Optional[str] = None,
        extra_text: Optional[str] = None,
        styles: Optional[dict[str, Any]] = None,
        axis_index: Optional[int] = None,
        **kwargs: Any
    ) -> None:
        """
        Set the analysis label block of the plot: the collaboration wordmark
        with its result status, the energy / luminosity line, and any
        surrounding text.

        A plot has one analysis label. The first call creates it from the
        options given, directly or through `preset`, and only those pieces
        are drawn. A later call updates the options it gives and keeps the
        others. Within a call, an explicit parameter overrides the preset's
        entry and None leaves the entry as it is; an empty string removes a
        text piece. :meth:`unset_analysis_label` removes the label.

        Parameters
        ----------
        preset : Optional[Union[str, dict[str, Any]]], default None
            A named options preset (``'atlas'``, ``'atlas_run2'``,
            ``'atlas_run3'``, ``'cms'``; see
            :mod:`~quickstats.plots.template_analysis_label_options`) or a
            dict of options.
        collab : Optional[str], default None
            Collaboration wordmark rendered in bold italics at the label
            position, e.g. ``'ATLAS'`` or ``'CMS'``.
        status : Optional[Union[str, ResultStatus]], default None
            Result status annotating the wordmark: a
            :class:`~quickstats.plots.template.ResultStatus` name, e.g.
            ``'int'`` (rendered "Internal"), ``'wip'``, ``'prelim'``,
            ``'sim'``, ``'final'`` (rendered without text), or free text
            used verbatim. Drawn only together with `collab`.
        energy : Optional[str], default None
            Center-of-mass energy, e.g. ``'13 TeV'``; drawn below the
            wordmark with a sqrt(s) prefix.
        lumi : Optional[str], default None
            Integrated luminosity, e.g. ``'140 fb$^{-1}$'``; joined with
            `energy` on the same line.
        main_text : Optional[str], default None
            Text above the wordmark, e.g. an analysis title; ``//`` starts
            a new line.
        extra_text : Optional[str], default None
            Text below the energy / luminosity line, e.g. a channel or
            selection label (``'ggF category//2 b-tags'``); ``//`` starts
            a new line.
        styles : Optional[dict[str, Any]], default None
            Matplotlib text properties of every line of the label, e.g.
            ``{'color': 'gray', 'fontsize': 16}``, merged over the
            ``'text'`` and ``'analysis_label.text'`` styles entries. A
            ``fontsize`` or vertical alignment here sizes and places the
            energy / luminosity and `extra_text` lines; the main lines take
            the `fontsize` and `vertical_align` parameters. A later call
            replaces the dict of an earlier one.
        axis_index : Optional[int], default None
            Index of the axis to draw on. None keeps the label's current
            axis, or the first axis when the label is created.
        **kwargs : Any
            The remaining label parameters (see
            :class:`~quickstats.plots.artists.AnalysisLabel`): `loc`,
            `fontsize` and `vertical_align` (the main lines), `dy`,
            `dy_main`, and `horizontal_align`, `transform_x` and
            `transform_y`, which apply to every line.

        Raises
        ------
        PlottingError
            If the options carry none of `collab`, `energy` and `lumi`: the
            label refuses to draw as pure free text (use :meth:`add_text`
            for that).

        Examples
        --------
        Label the plot with the ATLAS Run 2 preset, an internal result at
        13 TeV and 140 fb$^{-1}$, then mark it preliminary; the second call
        keeps the energy and luminosity::

            plot.set_analysis_label('atlas_run2')
            plot.set_analysis_label(status='prelim')
        """
        options = dict(template_analysis_label_options.parse(preset))
        explicit = {
            'collab': collab,
            'status': status,
            'energy': energy,
            'lumi': lumi,
            'main_text': main_text,
            'extra_text': extra_text,
            'styles': styles,
        }
        options.update(
            {key: value for key, value in explicit.items() if value is not None}
        )
        options.update(kwargs)
        name = 'analysis_label'
        label = self._artists.get(name)
        if label is None:
            label = AnalysisLabel(**options)
        else:
            label = replace(label, **options)
        if axis_index is None:
            axis_index = self._artist_axis_indices.get(name, 0)
        self.add_artist(label, name=name, axis_index=axis_index, overwrite=True)

    def unset_analysis_label(self) -> None:
        """Remove the analysis label block from the plot (no-op when none is
        set)."""
        self.remove_artist('analysis_label')

    def set_color_cycle(self, color_cycle: Optional[ColormapType] = None) -> None:
        """
        Set the color cycle for the plot.

        Parameters
        ----------
        color_cycle : Optional[ColormapType], default None
            The color cycle to use. Can be:
            - A string name of a colormap
            - A Colormap instance
            - A list of colors

        Raises
        ------
        PlottingError
            If colormap creation fails
        """
        try:
            self._cmap, self._color_cycle = self._parse_color_cycle(color_cycle)
            self.reset_color_index()
        except Exception as e:
            raise PlottingError(f"Failed to set color cycle: {str(e)}") from e

    def get_axis_index(self, ax: Axes, raise_error: bool = False) -> Optional[int]:
        if (self.axes is None):
            return None
        if (ax not in self.axes):
            if raise_error:
                raise ValueError('`ax` is not an axis in the current figure')
            return None
        return self.axes.index(ax)

    def get_colors(self) -> list[ColorType]:
        """
        Get the list of colors from the current color cycle.

        Returns
        -------
        List[ColorType]
            List of colors
        """
        return get_color_cycle(self.cmap).by_key()["color"]

    def get_next_color(self) -> ColorType:
        colors = self.get_colors()
        n_colors = len(colors)
        if self._color_index == n_colors:
            self.stdout.warning(
                'Number of artists exceeds available colors in the color map. Colors will be recycled.'
            )
        color = colors[self._color_index % n_colors]
        self._color_index += 1
        return color

    def reset_color_index(self) -> None:
        self._color_index = 0

    def get_default_legend_order(self) -> list[str]:
        """
        Get the default legend order seeded at each reset.

        Returns an empty list by default, so the legend order falls back at
        render time to the class-level :attr:`LEGEND_ORDER` plus any further
        labeled artists (see :meth:`_default_legend_targets`). Override this to
        seed a fixed order used verbatim, with no trailing artists appended.

        Returns
        -------
        List[str]
            Default legend order (empty by default).
        """
        return []

    def reset_legend_data(self) -> None:
        """Reset legend data and order."""
        self.legend_data = NamedTreeNode(separator=self.SCOPE_SEPARATOR)
        self.legend_order = self.get_default_legend_order()
        self._global_legend_aliases: set[str] = set()

    def _default_legend_targets(self) -> list[str]:
        """Resolve the default legend targets when no explicit order is set.

        The class-level :attr:`LEGEND_ORDER` gives the canonical order of the
        standard objects; any further labeled artists (a user ``add_hline``, a
        theory curve) follow in registration order. Names in ``LEGEND_ORDER``
        that were not drawn are pruned downstream by
        :meth:`get_legend_handles_labels`. With an empty ``LEGEND_ORDER`` this
        is just the registration order.

        Returns
        -------
        List[str]
            The default legend targets.
        """
        labeled = self.get_labeled_legend_domains()
        if self._global_legend_aliases:
            # a domain-scoped entry whose bare name holds a global handle is
            # already shown through it; the scoped entries stay addressable
            # through an explicit legend order
            separator = self.legend_data.separator
            # bare names always stay; a scoped name is skipped when its
            # bare suffix holds a global alias
            labeled = [
                name for name in labeled
                if separator not in name
                or name.rpartition(separator)[2] not in
                self._global_legend_aliases
            ]
        if not self.LEGEND_ORDER:
            return labeled
        # a name owned by the artist registry (a user add_hline / add_point,
        # rendered by finalize) is an extra, not the standard object, even when
        # it reuses a standard name, so it trails in registration order like
        # any other extra rather than taking the standard object's slot,
        # matching a plain registration-order default
        canonical = [name for name in self.LEGEND_ORDER if not self.has_artist(name)]
        return canonical + [name for name in labeled if name not in canonical]

    def get_labeled_legend_domains(self) -> list[str]:
        """
        Get list of domains that have valid legend labels.

        Returns
        -------
        List[str]
            List of domain names with valid legend labels
        """
        try:
            return [
                domain for domain in self.legend_data.domains
                if cast(LegendEntry, self.legend_data.get(domain)).has_valid_label()
            ]
        except Exception as e:
            raise PlottingError(
                f"Failed to get labeled legend domains: {str(e)}"
            ) from e

    def get_handle(self, domain: str) -> Optional[Artist]:
        """
        Get legend handle for a domain.

        Parameters
        ----------
        domain : str
            The domain to get handle for

        Returns
        -------
        Optional[Artist]
            The legend handle if found
        """
        entry = self.legend_data.get(domain)
        return entry.handle if entry is not None else None

    def update_legend_handles(
        self,
        handles: dict[str, Artist],
        domain: Optional[str] = None,
        ax: Optional[Axes] = None,
        overwrite: bool = False,
        labels: Optional[dict[str, Optional[str]]] = None,
        globalize: bool = False,
    ) -> None:
        """
        Update legend handles.

        Parameters
        ----------
        handles : Dict[str, Artist]
            Mapping of names to handles
        domain : Optional[str], default None
            The domain context
        globalize : bool, default False
            Also register each handle under its bare name as the global
            entry, if no entry holds that name yet — so of several domains
            registering the same names, the first drawn provides the global
            handles. The default legend then shows each name once (see
            :meth:`_default_legend_targets`), while the domain-scoped
            entries stay addressable through an explicit legend order. A
            later registration of the bare name itself replaces the global
            alias. Only meaningful with `domain`.
        ax : Optional[Axes], default None
            The axis the handles belong to; entries then only appear in
            legends drawn on that axis
        overwrite : bool, default False
            Whether to allow replacing an existing legend entry. When False, a
            name already registered in the current draw raises. Each draw
            resets the legend registry (see ``draw_frame``), so redraws start
            clean.
        labels : Optional[Dict[str, Optional[str]]], default None
            Per-name label overrides, keyed like `handles`. A name present
            here (with a non-None value) registers with the given label
            instead of the one read off the artist, so one artist can serve
            several entries with different labels without being mutated. Pass
            resolved text (e.g. ``get_target_label`` output); a ``None`` value
            falls back to the artist's own label, so unfiltered
            ``get_target_label`` results are safe to pass. An empty string
            raises; use a ``'_'``-prefixed label to hide the entry
            (matplotlib's convention). A name absent from `handles` raises.
            Overrides are validated before anything is registered.

        Raises
        ------
        PlottingError
            If handle validation fails, a name is already registered and
            ``overwrite`` is False, a label override is an empty string or
            not a string, or `labels` names an entry not in `handles`.
        """
        labels = labels or {}
        if globalize:
            separator = self.legend_data.separator
            dotted = sorted(name for name in handles
                            if name and separator in name)
            if dotted:
                raise PlottingError(
                    f"globalize takes atom names (no {separator!r}); got "
                    f"{dotted}. A composite name cannot be told apart from "
                    "a domain-scoped entry, so its duplicates would survive "
                    "the default legend."
                )
        unknown = set(labels) - set(handles)
        if unknown:
            raise PlottingError(
                "labels names entries not in handles: "
                f"{sorted(unknown, key=repr)}"
            )
        for name, label in labels.items():
            if label is None:
                continue
            if not isinstance(label, str):
                raise PlottingError(
                    f"label override for {name!r} must be a string, got "
                    f"{type(label).__name__}"
                )
            if label == '':
                raise PlottingError(
                    f"label override for {name!r} is an empty string; use a "
                    "'_'-prefixed label to hide the legend entry instead"
                )
        try:
            axis_index = self.get_axis_index(ax)
            for name, handle in handles.items():
                key = (
                    domain if name is None
                    else self.legend_data.format(domain, name) if domain
                    else name
                )
                if (
                    (not overwrite)
                    and (self.legend_data.get(key) is not None)
                    and (key not in self._global_legend_aliases)
                ):
                    raise PlottingError(
                        f"legend entry {key!r} is already registered; use a "
                        "distinct name or pass overwrite=True"
                    )
                handle, label = resolve_handle_label(handle)
                if labels.get(name) is not None:
                    label = labels[name]
                entry = LegendEntry(handle=handle, label=label, axis_index=axis_index)
                # an explicit registration of a bare name claims it from the
                # global alias a domain-scoped one left behind
                self._global_legend_aliases.discard(key)
                self.legend_data[key] = entry
                if (
                    globalize and domain and (name is not None)
                    and self.legend_data.get(name) is None
                ):
                    self._global_legend_aliases.add(name)
                    self.legend_data[name] = entry

        except PlottingError:
            raise
        except Exception as e:
            raise PlottingError(f"Failed to update legend handles: {str(e)}") from e

    def get_legend_handles_labels(
        self,
        domains: Optional[Union[str, Sequence[str]]] = None,
        targets: Optional[list[str]] = None,
        ax: Optional[Axes] = None
    ) -> tuple[list[Artist], list[str]]:
        """
        Get handles and labels for legend creation.

        Parameters
        ----------
        domains : str or sequence of str, optional
            Domains to include in the legend
        targets : Optional[List[str]], default None
            Custom targets to include in the result.
        ax : Optional[Axes], default None
            Restrict the result to entries registered on this axis.

        Returns
        -------
        Tuple[List[Artist], List[str]]
            Tuple of (handles, labels) for creating the legend

        Notes
        -----
        If domains is None, all domains are included.
        Handles and labels are returned in the order specified by legend_order.
        """
        if domains is None:
            domains = [None]
        elif isinstance(domains, str):
            domains = [domains]

        handles: list[Artist] = []
        labels: list[str] = []

        if targets is None:
            targets = self.legend_order or self._default_legend_targets()

        axis_index = None if ax is None else self.get_axis_index(ax, raise_error=True)
        try:
            for name in targets:
                for domain in domains:
                    key = (
                        self.legend_data.format(domain, name)
                        if domain else name
                    )

                    entry = self.legend_data.get(key)
                    if entry is None:
                        continue

                    if entry.label.startswith("_"):
                        continue

                    if ((entry.axis_index is not None) and
                        (axis_index is not None) and
                        (entry.axis_index != axis_index)):
                        continue

                    handles.append(entry.handle)
                    labels.append(entry.label)

            return handles, labels

        except Exception as e:
            raise PlottingError(
                f"Failed to get legend handles and labels: {str(e)}"
            ) from e

    def add_legend_decoration(
        self,
        decorator: Artist,
        targets: list[str],
        domain: Optional[str] = None
    ) -> None:
        """
        Add a decorator to specified legend entries.

        Parameters
        ----------
        decorator : Artist
            The matplotlib artist to use as a decorator
        targets : List[str]
            List of legend entry names to decorate
        domain : Optional[str], default None
            Domain context for the targets

        Raises
        ------
        PlottingError
            If decoration fails for any target
        ValueError
            If decorator is not a valid Artist
        """
        if not isinstance(decorator, Artist):
            raise ValueError(f"Decorator must be an Artist, got {type(decorator)}")

        try:
            if domain is not None:
                targets = [
                    self.legend_data.format(domain, target)
                    for target in targets
                ]

            for target in targets:
                entry = self.legend_data.get(target)
                if entry is None:
                    continue

                handle = entry.handle
                if isinstance(handle, (list, tuple)):
                    new_handle = (*handle, decorator)
                else:
                    new_handle = (handle, decorator)

                # Update the entry with new handle
                self.legend_data[target] = LegendEntry(
                    handle=new_handle,
                    label=entry.label,
                    axis_index=entry.axis_index
                )

        except Exception as e:
            raise PlottingError(
                f"Failed to add legend decoration: {str(e)}"
            ) from e

    def draw_frame(
        self,
        frametype: Union[str, FrameType] = 'single',
        **kwargs: dict[str, Any]
    ) -> Union[Axes, tuple[Axes, ...]]:
        """
        Draw the plot frame.

        Parameters
        ----------
        frametype : str or FrameType, default "single"
            Type of frame to draw
        **kwargs : Any
            Additional frame options

        Returns
        -------
        Union[Axes, Tuple[Axes, ...]]
            The created axes
        """
        # a fresh frame begins a fresh draw: clear the legend/handle registry
        # and color state so every (re)draw starts clean across all plots
        self.reset_metadata()
        frametype = FrameType.parse(frametype)
        # copy=True: the frame builders derive nested entries (e.g. the
        # ratio gridspec) from this merge, and an uncopied merge would
        # alias and mutate the instance styles across draws
        styles = mp.concat(
            (self.base_styles, kwargs.pop('styles', None)),
            copy=True,
        )
        standard_kwargs = {
            "figure_index" : self.figure_index,
            **kwargs
        }
        if frametype == FrameType.SINGLE:
            figure, ax = single_frame(
                styles=styles,
                prop_cycle=get_color_cycle(self.get_target_cmap('axis')),
                **standard_kwargs
            )
        elif frametype == FrameType.DOUBLE:
            figure, ax = ratio_frame(
                styles=styles,
                prop_cycle=get_color_cycle(self.get_target_cmap('axis')),
                **standard_kwargs
            )
        elif frametype == FrameType.MULTIROW:
            # each axis domain resolves the colormap mapped to its 'axis'
            # object ('<domain>.axis', cascading to 'axis'), falling back
            # inside the frame to the shared cycle; the raw color_cycle_map
            # holds color iterators, not prop cycles, so the conversion
            # happens here
            nrows = kwargs.get('nrows', 1)
            axis_domains = kwargs.get('domains') or [
                AXES_DOMAIN_FMT.format(index=index) for index in range(nrows)
            ]
            prop_cycle_map = {
                axis_domain: get_color_cycle(
                    self.get_target_cmap('axis', axis_domain))
                for axis_domain in axis_domains
            }
            frame_styles = {
                axis_domain: dict(
                    self.styles.view(axis_domain, max_depth=1)
                )
                for axis_domain in axis_domains
            }
            figure, ax = multirow_frame(
                main_styles=styles,
                main_prop_cycle=get_color_cycle(self.get_target_cmap('axis')),
                styles_map=frame_styles,
                prop_cycle_map=prop_cycle_map,
                **standard_kwargs
            )
        else:
            raise ValueError(f'Unknown frame type: {frametype}')

        self._figure = figure
        return ax

    def draw_legends(
        self,
        handles: Optional[list[Artist]] = None,
        labels: Optional[list[str]] = None,
        handler_map: Optional[dict[Any, Any]] = None,
        domains: Optional[Union[str, Sequence[str]]] = None,
        targets: Optional[list[str]] = None,
        **kwargs: Any
    ) -> list[Optional[Legend]]:
        if not self.axes:
            return
        for ax in self.axes:
            self.draw_legend(
                ax,
                handles=handles,
                labels=labels,
                handler_map=handler_map,
                domains=domains,
                targets=targets,
                **kwargs
            )

    def _resolve_polygon_legend_handle(self) -> bool:
        """Whether an outline-only polygon handle renders as a line.

        Only a polygon with an edge and no fill is ever converted; a filled
        band keeps its box either way.
        """
        setting = self.get_target_config('polygon_legend_handle')
        if setting not in ('box', 'line'):
            raise ValueError(
                f"config option 'polygon_legend_handle' must be 'box' or "
                f"'line'; got {setting!r}."
            )
        return setting == 'line'

    def draw_legend(
        self,
        ax: Axes,
        handles: Optional[list[Artist]] = None,
        labels: Optional[list[str]] = None,
        handler_map: Optional[dict[Any, Any]] = None,
        domains: Optional[Union[str, Sequence[str]]] = None,
        targets: Optional[list[str]] = None,
        **kwargs: Any
    ) -> Optional[Legend]:
        """
        Draw the plot legend.

        Parameters
        ----------
        ax : Axes
            The axes to draw on
        handles : Optional[List[Artist]], default None
            Legend handles
        labels : Optional[List[str]], default None
            Legend labels
        handler_map : Optional[Dict[Any, Any]], default None
            Custom handler mappings
        domains : str or sequence of str, optional
            Domains to include
        targets : Optional[List[str]], default None
            Legend entry names to include, in order (defaults to the
            resolved legend order)
        **kwargs : Any
            Additional legend options

        Returns
        -------
        Optional[Legend]
            The created legend if handles exist
        """
        if handles is None and labels is None:
            handles, labels = self.get_legend_handles_labels(domains, targets=targets, ax=ax)
        if not handles:
            return None

        handler_map = handler_map or {}
        clip_legend_patch = self.config.get('clip_legend_patch', True)
        if (tuple not in handler_map):
            handler_map[tuple] = CustomHandlerTuple(clip_to_patch=clip_legend_patch)
        handler_map = mp.concat((CUSTOM_HANDLER_MAP, handler_map))
        styles = mp.concat((self.get_target_styles("legend"), kwargs), copy=True)
        styles["handler_map"] = handler_map

        handles = remake_handles(
            handles,
            polygon_to_line=self._resolve_polygon_legend_handle(),
            fill_border=self.get_target_config('polygon_legend_border'),
            border_styles=self.get_target_styles('legend_border'),
        )

        return ax.legend(handles, labels, **styles)

    def draw_axis_labels(
        self,
        ax: Axes,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        xlabellinebreak: Optional[int] = None,
        ylabellinebreak: Optional[int] = None,
        combined_styles: Optional[dict[str, Any]] = None,
        title: Optional[str] = None,
    ) -> None:
        """
        Draw axis labels and title.

        Parameters
        ----------
        ax : Axes
            The axes to draw on
        xlabel : Optional[str], default None
            X-axis label
        ylabel : Optional[str], default None
            Y-axis label
        xlabellinebreak : Optional[int], default None
            Maximum x-label line width in characters; longer labels wrap
            at word boundaries
        ylabellinebreak : Optional[int], default None
            Maximum y-label line width in characters; longer labels wrap
            at word boundaries
        combined_styles : Optional[Dict[str, Any]], default None
            Combined styles for labels
        title : Optional[str], default None
            Plot title
        """
        combined_styles = combined_styles or self.base_styles

        # matplotlib passes an axis label's text on as 'label', which a
        # 'label' key in the styles entry would collide with
        if xlabel is not None:
            xlabel_styles = dict(combined_styles["xlabel"])
            xlabel_styles.pop("label", None)
            xlabel_styles["xlabel"] = _wrap_axis_label(xlabel, xlabellinebreak)
            ax.set_xlabel(**xlabel_styles)

        if ylabel is not None:
            ylabel_styles = dict(combined_styles["ylabel"])
            ylabel_styles.pop("label", None)
            ylabel_styles["ylabel"] = _wrap_axis_label(ylabel, ylabellinebreak)
            ax.set_ylabel(**ylabel_styles)

        if title is not None:
            title_styles = dict(combined_styles["title"])
            title_styles["label"] = title
            ax.set_title(**title_styles)

    def draw_axis_components(
        self,
        ax: Axes,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        ylim: Optional[tuple[float, float]] = None,
        xlim: Optional[tuple[float, float]] = None,
        xticks: Optional[list[float]] = None,
        yticks: Optional[list[float]] = None,
        xticklabels: Optional[list[str]] = None,
        yticklabels: Optional[list[str]] = None,
        combined_styles: Optional[dict[str, Any]] = None,
        title: Optional[str] = None,
        fit_labels: bool = True,
        styles_overrides: Optional[dict[str, dict[str, Any]]] = None,
    ) -> None:
        """
        Draw axis components including labels, ticks, and limits.

        Parameters
        ----------
        ax : Axes
            The axes to draw on
        xlabel : Optional[str], default None
            X-axis label
        ylabel : Optional[str], default None
            Y-axis label
        ylim : Optional[Tuple[float, float]], default None
            Y-axis limits
        xlim : Optional[Tuple[float, float]], default None
            X-axis limits
        xticks : Optional[List[float]], default None
            X-axis tick positions
        yticks : Optional[List[float]], default None
            Y-axis tick positions
        xticklabels : Optional[List[str]], default None
            X-axis tick labels, styled by the ``xticklabel`` entry of
            `combined_styles`. Besides text options, the entry may
            carry ``pad`` (tick-label padding in points) and
            ``position`` (the axis side the ticks sit on, e.g.
            ``'top'``).
        yticklabels : Optional[List[str]], default None
            Y-axis tick labels, styled by the ``yticklabel`` entry of
            `combined_styles`, with the same ``pad`` and ``position``
            keys.
        combined_styles : Optional[Dict[str, Any]], default None
            Combined styles for components
        title : Optional[str], default None
            Plot title
        fit_labels : bool, default True
            Grow the margins so the labels drawn here sit inside the
            figure (:meth:`fit_axis_labels`; a user turns the fitting
            off through the ``autofit_labels`` config option). Pass
            False from a class that runs its own layout pass
            afterwards. A class changing the axis limits after this
            call re-fits with :meth:`fit_axis_labels`, whose
            growth-only margins compose.
        styles_overrides : Optional[dict of dict], default None
            Options applied over the matching `combined_styles`
            entries — the place for a draw argument that overrides a
            styles value, e.g. ``styles_overrides={'xticklabel':
            {'fontsize': label_size}}``. An option whose value is None
            is skipped, so an unset argument can be passed as is.
        """
        combined_styles = combined_styles or self.base_styles
        if styles_overrides:
            given = {
                entry: {key: value for key, value in options.items()
                        if value is not None}
                for entry, options in styles_overrides.items()
            }
            given = {entry: options for entry, options in given.items()
                     if options}
            if given:
                combined_styles = mp.concat((combined_styles, given),
                                            copy=True)

        # Draw labels
        self.draw_axis_labels(
            ax,
            xlabel,
            ylabel,
            xlabellinebreak=self.get_target_config("xlabellinebreak"),
            ylabellinebreak=self.get_target_config("ylabellinebreak"),
            combined_styles=combined_styles,
            title=title,
        )

        # Format ticks
        try:
            format_axis_ticks(
                ax,
                **combined_styles["axis"],
                xtick_styles=combined_styles["xtick"],
                ytick_styles=combined_styles["ytick"],
            )
        except Exception as e:
            raise PlottingError(f"Failed to format axis ticks: {str(e)}") from e

        # Optional grid
        if self.config.get("draw_grid", False):
            grid_styles = combined_styles.get("grid", {}) or {}
            ax.grid(**grid_styles)

        # Set limits and ticks
        if ylim is not None:
            ax.set_ylim(*ylim)
        if xlim is not None:
            ax.set_xlim(*xlim)
        if xticks is not None:
            ax.set_xticks(xticks)
        if yticks is not None:
            ax.set_yticks(yticks)
        # the 'xticklabel' / 'yticklabel' styles entries may carry two
        # keys that are not text options: 'pad' (tick-label padding)
        # and 'position' (the axis side the ticks sit on)
        if xticklabels is not None:
            xticklabel_styles = dict(combined_styles.get('xticklabel', {}))
            pad = xticklabel_styles.pop('pad', None)
            position = xticklabel_styles.pop('position', None)
            xticklabel_styles['labels'] = xticklabels
            ax.set_xticklabels(**xticklabel_styles)
            if pad is not None:
                ax.tick_params(axis='x', which='major', pad=pad)
            if position is not None:
                ax.xaxis.set_ticks_position(position)
        if yticklabels is not None:
            yticklabel_styles = dict(combined_styles.get('yticklabel', {}))
            pad = yticklabel_styles.pop('pad', None)
            position = yticklabel_styles.pop('position', None)
            yticklabel_styles['labels'] = yticklabels
            ax.set_yticklabels(**yticklabel_styles)
            if pad is not None:
                ax.tick_params(axis='y', which='major', pad=pad)
            if position is not None:
                ax.yaxis.set_ticks_position(position)

        if fit_labels:
            self.fit_axis_labels(ax)

    def _margin_pad_inches(self) -> float:
        """Margin padding in inches, tracking the rendered y-tick length.

        ``format_axis_ticks`` reads ``'y_axis_styles'`` first and falls
        back to the flat ``'axis'`` value.
        """
        axis_styles = self.get_target_styles("axis")
        y_axis_styles = axis_styles.get("y_axis_styles") or {}
        return float(
            y_axis_styles.get("major_length",
                              axis_styles.get("major_length", 6))
        ) / 72.0

    def _label_margin_pad(self) -> float:
        """The clearance kept between fitted labels and the figure
        edge: the rendered y-tick length plus the ``margin_pad`` config
        option, in inches."""
        return self._margin_pad_inches() + float(self.get_target_config('margin_pad'))

    def fit_axis_labels(
        self,
        ax: Axes,
        through: Optional[Axes] = None,
    ) -> None:
        """
        Grow the figure until the axis labels sit inside it.

        Fits the tick labels, the axis labels and the title of `ax`
        against every figure edge — rotated tick labels can overhang
        any side — growing each margin by whatever they overflow while
        keeping ``margin_pad`` config inches of clearance (plus the
        rendered tick length); a side where everything already sits
        inside is untouched. While the ``autofit_labels`` config
        option is off, the call does nothing, so the fitting can be
        turned off everywhere at once. An unset label or title (an
        empty text), a hidden axis, and a tick label outside the axis
        view interval (a locator can propose ticks past the limits,
        which matplotlib keeps but never draws) all contribute
        nothing.

        Call after everything on the axes is drawn. The axes owning
        the layout — `ax` itself, or `through` when given — must be
        manually positioned (see
        :class:`~quickstats.plots.layout.AxesLayout`); only `ax`'s own
        labels are fitted, so a figure holding several axes takes one
        call per axes.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes whose labels must fit.
        through : matplotlib.axes.Axes, optional
            The axes the figure growth is applied through. Give this
            when `ax` cannot own the layout because matplotlib
            re-derives its position — a colorbar's axes, whose
            colorbar installs an axes locator — and pass an ordinary
            axes such as the one the colorbar attaches to.

        Notes
        -----
        Every other axes of the figure is anchored through the growth:
        panels, twins and derived axes (a colorbar's strip) are all
        inch-designed layout products, so they hold their place in
        inches rather than drifting with the figure fractions.
        """
        if not self.get_target_config('autofit_labels'):
            return
        owner = ax if through is None else through
        layout = AxesLayout(owner)
        pad = self._label_margin_pad()
        artists: list[Artist] = [ax.title]
        for axis in (ax.xaxis, ax.yaxis):
            if not axis.get_visible():
                continue
            artists.append(axis.label)
            lo, hi = sorted(axis.get_view_interval())
            artists.extend(
                label for loc, label in zip(axis.get_ticklocs(),
                                            axis.get_ticklabels())
                if lo <= loc <= hi
            )
        # one measurement decides all four margins and one growth
        # applies them together: measuring renders the canvas, and the
        # per-side amounts are independent (the labels keep their
        # position against the axes when a margin grows), so fitting
        # side by side would only repeat the render four times
        boxes = layout.extents(artists)
        if not len(boxes):
            return
        fig_w, fig_h = layout.figure.get_size_inches()
        amounts = {
            'left': pad - boxes[:, 0].min(),
            'right': boxes[:, 2].max() + pad - fig_w,
            'bottom': pad - boxes[:, 1].min(),
            'top': boxes[:, 3].max() + pad - fig_h,
        }
        # sub-tolerance amounts are measurement jitter, not overflow
        layout.grow(**{
            side: amount for side, amount in amounts.items()
            if amount > 1e-6
        }, anchored=[
            other for other in owner.figure.axes if other is not owner
        ])

    def set_axis_range(
        self,
        ax: Axes,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        ymin: Optional[float] = None,
        ymax: Optional[float] = None,
        xpadlo: Optional[float] = None,
        xpadhi: Optional[float] = None,
        xpad: Optional[float] = None,
        ypadlo: Optional[float] = None,
        ypadhi: Optional[float] = None,
        ypad: Optional[float] = None,
    ) -> None:
        """
        Set axis ranges with optional padding.

        Parameters
        ----------
        ax : Axes
            The axes to modify
        xmin : Optional[float], default None
            Minimum x-value
        xmax : Optional[float], default None
            Maximum x-value
        ymin : Optional[float], default None
            Minimum y-value
        ymax : Optional[float], default None
            Maximum y-value
        xpadlo : Optional[float], default None
            Lower x-padding fraction: the share of the padded span, in
            value on a linear scale and in decades on a log scale, that
            lies below the current lower limit, so it must be
            non-negative and ``xpadlo + xpadhi`` must be less than 1
        xpadhi : Optional[float], default None
            Upper x-padding fraction, the counterpart of `xpadlo` above
            the current upper limit
        xpad : Optional[float], default None
            Upper x-padding fraction (shorthand for ``xpadhi``); a
            (lower, upper) pair sets both
        ypadlo : Optional[float], default None
            Lower y-padding fraction, following the `xpadlo` contract
        ypadhi : Optional[float], default None
            Upper y-padding fraction, following the `xpadlo` contract
        ypad : Optional[float], default None
            Upper y-padding fraction (shorthand for ``ypadhi``); a
            (lower, upper) pair sets both

        Raises
        ------
        PlottingError
            If the limits cannot be set, in particular for a negative
            padding fraction or a pair of fractions summing to 1 or
            more on a linear scale
        """
        try:
            xlim, ylim = get_axis_limits(
                ax,
                xmin=xmin,
                xmax=xmax,
                ymin=ymin,
                ymax=ymax,
                xpadlo=xpadlo,
                xpadhi=xpadhi,
                xpad=xpad,
                ypadlo=ypadlo,
                ypadhi=ypadhi,
                ypad=ypad,
            )
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
        except Exception as e:
            raise PlottingError(f"Failed to set axis range: {str(e)}") from e

    def resolve_axis_range(
        self,
        ax: Axes,
        xlim: Optional[Sequence[Optional[float]]] = None,
        ylim: Optional[Sequence[Optional[float]]] = None,
        default_xlim: Optional[Sequence[float]] = None,
        default_ylim: Optional[Sequence[float]] = None,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """
        Resolve the axis range of `ax` from the caller's limits and the
        range the class computes.

        A bound given in `xlim` or `ylim` is kept as given. A bound left as
        None takes `default_xlim` or `default_ylim`, or the current range of
        `ax` without a default, moved out to show a registered
        artist that lies beyond it, plus the axes margin. Call it after
        :meth:`finalize`, which draws the registered artists.

        Parameters
        ----------
        ax : Axes
            The axes whose range is resolved
        xlim, ylim : sequence of two floats or None, optional
            The caller's limits; either bound may be None
        default_xlim, default_ylim : sequence of two floats, optional
            The range the class computes for the bounds the caller leaves
            unset

        Returns
        -------
        tuple
            The (xmin, xmax) and (ymin, ymax) limits
        """
        artist_limits = self._artist_data_limits.get(
            self.get_axis_index(ax, raise_error=True), Bbox.null())
        xmargin, ymargin = ax.margins()
        resolved = []
        for axis, limits, default, (artist_low, artist_high), margin in (
            (ax.xaxis, xlim, default_xlim, artist_limits.intervalx, xmargin),
            (ax.yaxis, ylim, default_ylim, artist_limits.intervaly, ymargin),
        ):
            given_low, given_high = limits or (None, None)
            low, high = default or axis.get_view_interval()
            widen_low = given_low is None and artist_low < low
            widen_high = given_high is None and artist_high > high
            if given_low is not None:
                low = given_low
            if given_high is not None:
                high = given_high
            if widen_low or widen_high:
                scale = axis.get_transform()
                scaled_low, scaled_high = scale.transform([
                    artist_low if widen_low else low,
                    artist_high if widen_high else high,
                ])
                pad = margin * (scaled_high - scaled_low)
                padded_low, padded_high = scale.inverted().transform(
                    [scaled_low - pad, scaled_high + pad])
                if widen_low:
                    low = padded_low
                if widen_high:
                    high = padded_high
            resolved.append((low, high))
        return tuple(resolved)

    def decorate_comparison_axis(
        self,
        ax: Axes,
        ax_ratio: Axes,
        mode: Union[HistComparisonMode, str, Callable] = "ratio",
        ylabel: Optional[str] = None,
        ylim: Optional[Sequence[float]] = None,
        ypad: Optional[float] = 0.1,
        reference_value: Optional[float] = None,
        xticks: Optional[Sequence[float]] = None,
        xticklabels: Optional[Sequence[str]] = None,
    ) -> None:
        """
        Decorate a comparison axis (ratio or difference plot).

        Parameters
        ----------
        ax : Axes
            The main axes; its x-label is moved to the ratio axis
        ax_ratio : Axes
            The comparison axes to decorate
        mode : Union[HistComparisonMode, str, Callable], default "ratio"
            Comparison mode: ``'ratio'``, ``'difference'`` or a callable
            ``f(target, reference)`` of the compared histograms
        ylabel : str, optional
            Y-axis label; ``None`` (the default) uses the mode's default
            ("Ratio" / "Difference", none for a callable), and ``""``
            draws none
        ylim : Optional[Sequence[float]], default None
            Y-axis limits
        ypad : Optional[float], default 0.1
            Centralization padding
        reference_value : Optional[float], default None
            The value the reference line is drawn at and the axis centred
            on, the value the mode gives for the reference compared with
            itself: the caller computes it for a callable mode (the
            histogram family passes
            :meth:`Histogram1D.comparison_reference_value`); ``None``
            takes the named mode's own value, 1 for a ratio and 0 for a
            difference, and for a callable mode draws no line and does not
            centre, as no histogram is at hand here
        xticks : Optional[Sequence[float]], default None
            X-axis tick positions
        xticklabels : Optional[Sequence[str]], default None
            X-axis tick labels, styled by the ``xticklabel`` styles entry
        """
        if ylim is not None:
            ax_ratio.set_ylim(ylim)

        xlabel = ax.get_xlabel()
        if callable(mode):
            default_ylabel = None
        else:
            mode = HistComparisonMode.parse(mode)
            default_ylabel = {HistComparisonMode.RATIO: "Ratio",
                              HistComparisonMode.DIFFERENCE: "Difference"}[mode]
            if reference_value is None:
                reference_value = {HistComparisonMode.RATIO: 1,
                                   HistComparisonMode.DIFFERENCE: 0}[mode]
        if reference_value is not None:
            if ylim is None:
                centralize_axis(ax_ratio, which="y", ref_value=reference_value, padding=ypad)
            if self.get_target_config('draw_reference_line', 'comparison'):
                ax_ratio.axhline(reference_value, **self.get_target_styles('reference_line'))
        if ylabel is None:
            ylabel = default_ylabel
        self.draw_axis_components(
            ax_ratio, xlabel=xlabel, ylabel=ylabel,
            xticks=xticks, xticklabels=xticklabels,
            combined_styles=self.get_target_styles(target='comparison'),
        )
        ax.set(xlabel=None)
        ax.tick_params(axis="x", labelbottom=False)

    def reset_color_cycle(self) -> None:
        """Restart the color cycle from the beginning of the colormap."""
        self._color_cycle = get_color_iterator(self.cmap)
        self.reset_color_index()

    def reset_metadata(self) -> None:
        """
        Reset all metadata including legend data and order.

        Called when starting a new plot or clearing the current one. The
        naming atoms a draw bound are dropped; the persistent ones remain.
        """
        self._color_index = 0
        self.reset_legend_data()
        self._artist_data_limits: dict[int, Bbox] = {}
        self._name_roles = {
            atom: entry for atom, entry in self._name_roles.items()
            if not entry.transient
        }

    def reset_artists(self) -> None:
        self._artists.clear()
        self._artist_axis_indices.clear()
        self._unregister_names('artist')

    def reset(self) -> None:
        """Reset all plot data."""
        self.reset_metadata()
        self.reset_artists()

    def draw_artists(self, ax: Axes) -> None:
        """Draw the registered artists assigned to `ax`, register their
        legend handles and record their data limits."""
        axis_index = self.get_axis_index(ax, raise_error=True)
        handles = {}
        existing = set(ax.get_children())
        for name, artist in self._artists.items():
            if self.artist_axis_indices.get(name, 0) != axis_index:
                continue
            # the registry name is the artist's target identity: styles resolve
            # from '<name>.<key>' entries, mirroring how labels/colors resolve
            # from the label/color maps. Anonymous artists ('_'-prefixed) carry
            # no domain and draw from the base styles only.
            domain = None if name.startswith('_') else name
            # resolve the label at draw time (an explicit artist label wins,
            # else label_map[name]) so label_map edits before draw() take
            # effect and nothing is baked when the artist is added
            label = artist.label
            if (label is None) and (domain is not None):
                label = self.get_target_label(domain)
            # the registry name also resolves the major color from color_map
            # (mirroring the label); the Artist writes it to its color_keys
            color = None if domain is None else self.get_target_color(domain)
            handle = artist.draw(
                ax, self.styles, domain=domain, label=label, color=color
            )
            # a text artist (Annotation/Text) draws no legend-capable handle
            # and returns None; registering it would add a dead entry that no
            # legend can render
            if (not name.startswith('_')) and (handle is not None):
                handles[name] = handle
        drawn = [child for child in ax.get_children() if child not in existing]
        self._artist_data_limits[axis_index] = get_data_limits(ax, drawn)
        self.update_legend_handles(handles, ax=ax)

    def finalize(self) -> None:
        """Finalize the plot by drawing the registered artists on every axis."""
        if self.axes is None:
            return
        for ax in self.axes:
            self.draw_artists(ax)

    def stretch_axis(
        self,
        ax: Axes,
        xlim: Optional[tuple[float, float]] = None,
        ylim: Optional[tuple[float, float]] = None,
    ) -> None:
        """
        Stretch axis limits to encompass new ranges.

        Extends the current limits without shrinking the existing view.

        Parameters
        ----------
        ax : Axes
            The axes to modify
        xlim : Optional[Tuple[float, float]], default None
            New x-axis range to include
        ylim : Optional[Tuple[float, float]], default None
            New y-axis range to include

        Raises
        ------
        PlottingError
            If axis stretching fails
        """
        try:
            if xlim is not None:
                curr_xlim = ax.get_xlim()
                ax.set_xlim(
                    min(xlim[0], curr_xlim[0]),
                    max(xlim[1], curr_xlim[1])
                )

            if ylim is not None:
                curr_ylim = ax.get_ylim()
                ax.set_ylim(
                    min(ylim[0], curr_ylim[0]),
                    max(ylim[1], curr_ylim[1])
                )

        except Exception as e:
            raise PlottingError(
                f"Failed to stretch axis limits: {str(e)}"
            ) from e

    @staticmethod
    def close_all_figures() -> None:
        """Close all open matplotlib figures."""
        plt.close("all")


    def draw(
        self,
        xlabel:Optional[str]=None,
        ylabel:Optional[str]=None,
        title:Optional[str]=None,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        ymin: Optional[float] = None,
        ymax: Optional[float] = None,
        xpad:Optional[float]=None,
        ypad:Optional[float]=None,
        logx:bool=False,
        logy:bool=False,
        legend_order:Optional[list[str]]=None,
    ):
        """Draw the plot: create the frame, render the registered artists,
        decorate the axes, and draw the legend when the ``draw_legend``
        config option is true. Returns the created axes."""
        ax = self.draw_frame(logx=logx, logy=logy)

        self.finalize()
        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel, title=title)
        self.set_axis_range(ax, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, xpad=xpad, ypad=ypad)

        if legend_order is None:
            self.legend_order = list(self.handles)
        else:
            self.legend_order = list(legend_order)

        if self.get_target_config('draw_legend'):
            self.draw_legend(ax, targets=legend_order)

        return ax
