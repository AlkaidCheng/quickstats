from __future__ import annotations

from typing import Optional, Union, Any

from quickstats.concepts import Histogram1D
from collections.abc import Callable, Sequence

from matplotlib.axes import Axes

from quickstats.core import mappings as mp
from .core import DataFormat, PlotFormat, ErrorDisplayFormat
from .histogram_plot import HistogramPlot
from .colors import ColormapType, ColorType



class DataModelingPlot(HistogramPlot):
    """
    Plot data histograms against model curves, with an optional comparison
    panel below.

    Every histogram in `data` is a user-named target drawn in one of
    the roles, under the scope chosen by the `analytic_model` flag:

    - scopes: ``BINNED``, ``ANALYTIC``
    - roles: ``DATA``, ``MODEL``, ``COMPARISON``

    ``DATA`` holds the observed points and ``MODEL`` the fitted curves; the
    ``BINNED`` scope draws in histogram formats (step histogram with a
    shaded error band) while ``ANALYTIC`` draws in point formats (error
    bars for the data, a continuous line with a filled error band for the
    model). ``COMPARISON`` is the comparison panel under the same scopes.
    Together they form the ``<scope>.<role>`` config domains (e.g.
    ``BINNED.MODEL``, ``ANALYTIC.COMPARISON``). The role and scope words
    are this class's reserved domain vocabulary (see ``RESERVED_NAMES``);
    a target may not take any of them as its name.

    Styling resolves per role then per target: the ``DATA`` / ``MODEL``
    ``'DATA.*'`` / ``'MODEL.*'`` scopes of ``STYLES_MAP`` carry the role
    defaults (data markers, model lines, the dashed ``masked_errorbar`` for
    the masked section of a model); a target's own ``'<target>.<artist>'``
    styles or ``styles_map['<target>']`` entries override them, and a
    role-wide user override takes the same wildcard spelling
    (``styles_map={'MODEL.*': ...}``). Colors resolve through
    `color_map` (keyed by target name) with the color cycle as the fallback
    for unmapped targets; labels resolve through `label_map` with the keys
    ``'<target>'``, ``'<target>.masked'`` (the masked section) and
    ``'<target>.error'`` (the error entry when ``isolate_error_legend`` is
    set).

    The ``plot_format`` / ``error_format`` options resolve per target: a
    `config_map` scope addressing the target (exact, suffix or wildcard,
    e.g. ``'obs'`` or ``'ob*'``) wins; otherwise the class's
    ``'<scope>.<role>'`` default applies (``'BINNED.DATA'``,
    ``'ANALYTIC.MODEL'``, ``'BINNED.COMPARISON'``, ...); otherwise the
    un-scoped ``config`` value.
    """

    # These words are reserved domain components that scope this class's own
    # entries: the 'DATA'/'MODEL' styles below and the '<scope>.<role>' config
    # keys (scope BINNED/ANALYTIC, role DATA/MODEL/COMPARISON). A target may
    # not take any of them as its name.
    RESERVED_NAMES = frozenset(
        {'DATA', 'MODEL', 'COMPARISON', 'BINNED', 'ANALYTIC'}
    )

    # a data/model pair is the class's point: the input is a mapping of at
    # least two named datasets (the minimum is enforced in parse_data)
    DATA_FORMAT = DataFormat.MAPPING

    STYLES_MAP = {
        'DATA.*': {
            'errorbar': {
                'marker': 'o',
                'linestyle': 'none'
            }
        },
        'MODEL.*': {
            # do not draw marker for models
            'errorbar': {
                'marker': 'none',
                'linestyle': '-',
                'elinewidth': 0,
                'capsize': 0
            },
            'masked_errorbar': {
                'marker': 'none',
                'linestyle': '--',
                'elinewidth': 0,
                'capsize': 0
            }
        }
    }

    CONFIG_MAP = {
        'BINNED.DATA': {
            'plot_format': 'hist',
            'error_format': 'shade'
        },
        'BINNED.MODEL': {
            'plot_format': 'hist',
            'error_format': 'shade'
        },
        'BINNED.COMPARISON': {
            'plot_format': 'hist',
            'error_format': 'shade'
        },
        'ANALYTIC.DATA': {
            'plot_format': 'errorbar',
            'error_format': 'errorbar'
        },
        'ANALYTIC.MODEL': {
            'plot_format': 'errorbar',
            'error_format': 'fill'
        },
        'ANALYTIC.COMPARISON': {
            'plot_format': 'errorbar',
            'error_format': 'errorbar'
        },
    }

    def __init__(
        self,
        data: dict[str, Histogram1D],
        analytic_model: bool = False,
        color_map: Optional[dict[str, ColorType]] = None,
        color_cycle: Optional[ColormapType] = None,
        color_cycle_map: Optional[dict[str, ColormapType]] = None,
        label_map: Optional[dict[str, str]] = None,
        styles: Optional[dict[str, Any]] = None,
        styles_map: Optional[dict[str, Union[dict[str, Any], str]]] = None,
        config: Optional[dict[str, Any]] = None,
        config_map: Optional[dict[str, dict[str, Any]]] = None,
        template: Optional[Union[dict, str]] = None,
        figure_index: Optional[int] = None,
        verbosity: Union[int, str] = 'INFO'
    ) -> None:
        """
        Initialize DataModelingPlot.

        Parameters
        ----------
        data : Dict[str, Histogram1D]
            Input histograms: a dictionary mapping target names to
            histograms, holding at least two datasets (the data and the
            models drawn against them). A target name may not contain
            ``.`` or ``*`` or reuse one of the class's reserved words
            (``RESERVED_NAMES``). A single histogram on its own belongs
            to :class:`~quickstats.plots.HistogramPlot`.
        analytic_model : bool, default False
            Whether the models are analytic (continuous) rather than binned.
            Selects the ``'ANALYTIC.<role>'`` (errorbar / fill) over the
            ``'BINNED.<role>'`` (hist / shade) format defaults.
        color_map : Optional[Dict[str, ColorType]], default None
            Mapping of target names to colors; unmapped targets take the
            next color from the color cycle.
        color_cycle : Optional[ColormapType], default None
            Color cycle for automatic color assignment.
        color_cycle_map : Optional[Dict[str, ColormapType]], default None
            Per-domain color cycle overrides.
        label_map : Optional[Dict[str, str]], default None
            Mapping of targets to display labels. Standard keys:
            ``'<target>'`` (the legend entry, defaulting to the target
            name), ``'<target>.masked'`` (the masked section of a masked
            model) and ``'<target>.error'`` (the error entry when the
            ``isolate_error_legend`` config is set).
        styles : Optional[Dict[str, Any]], default None
            Global styles, including domain-qualified keys such as
            ``'DATA.errorbar'``, ``'MODEL.masked_errorbar'`` or
            ``'<target>.hist'``.
        styles_map : Optional[Dict[str, Union[Dict[str, Any], str]]], default None
            Per-domain style overrides, merged over `styles`.
        config : Optional[Dict[str, Any]], default None
            Configuration overrides, e.g. ``plot_format`` / ``error_format``
            (the un-scoped defaults), ``isolate_error_legend`` or
            ``inherit_color``.
        config_map : Optional[Dict[str, Dict[str, Any]]], default None
            Per-domain configuration overrides. Scopes addressing a target
            (``'obs'``, ``'ob*'``) override its formats; the
            ``'<scope>.<role>'`` keys override a whole role's defaults.
        template : dict or str, optional
            Template configuration merged beneath the explicit options: the
            name of a class template, the path to a configuration file (JSON,
            YAML or TOML), or a dict of override fragments (``styles``,
            ``styles_map``, ``color_map``, ``label_map``, ``config``).
        figure_index : Optional[int], default None
            Index of the matplotlib figure to draw on.
        verbosity : Union[int, str], default 'INFO'
            Logging verbosity.

        Raises
        ------
        TypeError
            If `data` is not a dictionary, or a value of the dictionary
            is not a histogram.
        ValueError
            If the dictionary holds fewer than two datasets, or a target
            name contains ``.`` or ``*`` or is a reserved word.
        """
        super().__init__(
            data=data,
            color_map=color_map,
            color_cycle=color_cycle,
            label_map=label_map,
            styles=styles,
            styles_map=styles_map,
            config=config,
            config_map=config_map,
            template=template,
            figure_index=figure_index,
            verbosity=verbosity
        )
        self.update_color_cycle_map(color_cycle_map)
        self.analytic_model = analytic_model

    def parse_data(self, data: Any) -> dict[str, Histogram1D]:
        """
        Read `data` as a mapping of at least two named histograms.

        Parameters
        ----------
        data : Any
            The input data, as the caller supplied it.

        Returns
        -------
        Dict[str, Histogram1D]
            The value ``self.data`` takes.

        Raises
        ------
        TypeError
            If `data` is not a dictionary, or a value of the dictionary
            cannot be read as a histogram.
        ValueError
            If the dictionary holds fewer than two datasets, or names one
            by an invalid key.
        """
        if not isinstance(data, dict):
            raise TypeError(
                f'data must be {self._data_form_text()}, got '
                f'{type(data).__name__}; to plot a single histogram, use '
                'HistogramPlot'
            )
        if len(data) < 2:
            raise ValueError(
                'data must hold at least two named datasets (the data and '
                'the models drawn against them); to plot a single '
                'histogram, use HistogramPlot'
            )
        return super().parse_data(data)

    def _target_format_option(
        self,
        name: str,
        target: str
    ) -> Optional[Any]:
        """
        Resolve a per-target ``plot_format`` / ``error_format`` override.

        Returns the value carried by the most specific ``config_map`` scope
        addressing `target` (exact, suffix or wildcard). The un-scoped
        ``config`` entry is not consulted.

        Parameters
        ----------
        name : str
            The config option ('plot_format' or 'error_format').
        target : str
            The target name.

        Returns
        -------
        Optional[Any]
            The value carried by the most specific matching scope, or None.
        """
        for scope in self._matching_scopes(self.config_map.domains, target):
            entry = self.config_map.get(scope)
            if entry is not None and entry.get(name) is not None:
                return entry[name]
        return None

    def resolve_plot_options(
        self,
        targets: dict[str, Union[str, list[str]]]
    ) -> dict[str, Any]:
        """
        Resolve the drawing options for each target.

        Parameters
        ----------
        targets : Dict[str, Union[str, List[str]]]
            The targets to draw, keyed by role: ``'DATA'`` and ``'MODEL'``,
            each a dataset name or a non-empty list of dataset names.

        Returns
        -------
        Dict[str, Any]
            A map from target name to its resolved ``plot_format``,
            ``error_format``, ``styles``, ``masked_styles`` and
            ``error_styles``.

        Raises
        ------
        ValueError
            If a role names no target, or a named target is unknown or
            duplicated.
        RuntimeError
            If no data is loaded, or a target appears in both roles.
        """
        if self.data is None:
            raise RuntimeError('no data loaded')
        resolved: dict[str, list[str]] = {}
        for role, param in (('DATA', 'data_targets'),
                            ('MODEL', 'model_targets')):
            requested = targets.get(role)
            if isinstance(requested, str):
                requested = [requested]
            if not requested:
                raise ValueError(
                    f'{param} must name at least one dataset to draw in '
                    f'the {role} role; a draw requires both data_targets '
                    'and model_targets (to draw one role alone, use '
                    'HistogramPlot)'
                )
            resolved[role] = self._resolve_selection(
                requested, list(self.data), 'dataset'
            )
        data_targets = resolved['DATA']
        model_targets = resolved['MODEL']
        overlap_targets = set(data_targets).intersection(set(model_targets))
        if overlap_targets:
            raise RuntimeError(
                f'Found overlap between data targets and model targets: '
                f'{", ".join(overlap_targets)}'
            )
        self.reset_color_index()
        plot_options = {}
        scope = 'ANALYTIC' if self.analytic_model else 'BINNED'
        for role, role_targets in [('DATA', data_targets),
                                   ('MODEL', model_targets)]:
            default_plot_format = self.get_target_config('plot_format', f'{scope}.{role}')
            default_error_format = self.get_target_config('error_format', f'{scope}.{role}')
            for target in role_targets:
                plot_format = PlotFormat.parse(
                    self._target_format_option('plot_format', target)
                    or default_plot_format
                )
                # one resolution per artist: the composed '<role>.<target>'
                # domain reaches the 'DATA.*'/'MODEL.*' role defaults, the
                # target's own entries and the color/label maps through the
                # ordinary cascade
                domain = f'{role}.{target}'
                styles = self.get_target_styles(plot_format.artist, domain,
                                                merge=False, default_label=target)
                styles.setdefault('color', styles.get('color') or self.get_next_color())

                error_format = ErrorDisplayFormat.parse(
                    self._target_format_option('error_format', target)
                    or default_error_format
                )
                error_styles = self.get_target_styles(error_format.artist, domain,
                                                      merge=False)
                isolate_error_legend = self.get_target_config('isolate_error_legend', target)
                if isolate_error_legend:
                    error_target = self.label_map.format(target, 'error')
                    error_styles.setdefault(
                        'label',
                        self.get_target_label('error', target) or error_target)
                else:
                    error_styles.setdefault('label', styles['label'])
                masked_styles = self.get_target_styles(
                    f'masked_{plot_format.artist}', domain, merge=False
                )
                plot_options[target] = {
                    'plot_format': plot_format,
                    'error_format': error_format,
                    'styles': styles,
                    'masked_styles': masked_styles or None,
                    'error_styles': error_styles
                }

        return plot_options

    def resolve_comparison_options(
        self,
        comparison_options: Optional[dict[str, Any]] = None,
        plot_options: Optional[dict[str, dict[str, Any]]] = None
    ) -> Optional[dict[str, Any]]:
        """
        Resolve the comparison panel options, seeding the class's
        ``'<scope>.COMPARISON'`` format defaults.

        Parameters
        ----------
        comparison_options : Optional[Dict[str, Any]], default None
            Comparison options dictionary; None disables the panel.
        plot_options : Optional[Dict[str, Dict[str, Any]]], default None
            The resolved plot options of the main-panel targets.

        Returns
        -------
        Optional[Dict[str, Any]]
            Resolved comparison options, or None if not provided.
        """
        if comparison_options is None:
            return None
        comparison_options = mp.concat((comparison_options,), copy=True)
        scope = 'ANALYTIC' if self.analytic_model else 'BINNED'
        default_plot_format = self.get_target_config('plot_format', f'{scope}.COMPARISON')
        default_error_format = self.get_target_config('error_format', f'{scope}.COMPARISON')
        comparison_options.setdefault('plot_format', default_plot_format)
        comparison_options.setdefault('error_format', default_error_format)
        return super().resolve_comparison_options(comparison_options, plot_options)

    def draw(
        self,
        data_targets: Union[str, list[str]],
        model_targets: Union[str, list[str]],
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        unit: Optional[str] = None,
        divide_bin_width: bool = False,
        normalize: bool = False,
        show_error: bool = True,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        ymin: Optional[float] = None,
        ymax: Optional[float] = None,
        ypad: float = 0.3,
        logx: bool = False,
        logy: bool = False,
        mask_condition: Optional[Union[Sequence[float], Callable]] = None,
        comparison_options: Optional[dict[str, Any]] = None,
        legend_order: Optional[list[str]] = None,
        primary_target: Optional[str] = None,
    ) -> Union[Axes, tuple[Axes, Axes]]:
        """
        Draw the data and model histograms.

        Every draw names targets for both roles: the ``DATA`` targets are
        drawn against the ``MODEL`` targets.

        Parameters
        ----------
        data_targets : Union[str, List[str]]
            The target(s) drawn in the ``DATA`` role: a dataset name or a
            non-empty list of dataset names.
        model_targets : Union[str, List[str]]
            The target(s) drawn in the ``MODEL`` role: a dataset name or a
            non-empty list of dataset names.
        xlabel : Optional[str], default None
            The x-axis label.
        ylabel : Optional[str], default None
            The y-axis label; defaults to the configured ``default_ylabel``
            template.
        unit : Optional[str], default None
            The unit of the observable, appended to the axis labels.
        divide_bin_width : bool, default False
            Whether to divide the bin content by the bin width.
        normalize : bool, default False
            Whether to normalize the histograms.
        show_error : bool, default True
            Whether to display the error representations.
        xmin, xmax, ymin, ymax : Optional[float], default None
            Axis range bounds.
        ypad : float, default 0.3
            Fraction of the y-axis padded above the data.
        logx, logy : bool, default False
            Whether the x/y axis is logarithmic.
        mask_condition : Optional[Union[Sequence[float], Callable]], default None
            A ``(low, high)`` range or a ``f(bin_centers, bin_content)``
            predicate masking bins from the draw. With an ``errorbar``
            plot format the masked section draws separately with the
            ``masked_errorbar`` styles; with a histogram format the masked
            bins are simply not drawn (equivalent to zero bin content).
        comparison_options : Optional[Dict[str, Any]], default None
            The comparison panel: a ``'components'`` list of
            ``reference`` / ``target`` pairs. By default a component is
            drawn like the plot itself: as a histogram with shaded
            errors for a binned model, as error bars for an analytic
            one (the ``'BINNED.COMPARISON'`` / ``'ANALYTIC.COMPARISON'``
            ``config_map`` entries). The full syntax, with examples, is
            documented in :doc:`/plotting/comparison-options`.
        legend_order : Optional[List[str]], default None
            The legend entries to draw, in order; defaults to every
            labeled entry.
        primary_target : Optional[str], default None
            The target whose binning resolves the ``default_ylabel``
            bin-width field.

        Returns
        -------
        Union[Axes, Tuple[Axes, Axes]]
            The main axis, or the (main, comparison) axes when a
            comparison panel is drawn.

        Raises
        ------
        ValueError
            If a role names no target, or a named target is unknown or
            duplicated.
        """
        targets = {
            'DATA': data_targets,
            'MODEL': model_targets
        }
        return super().draw(
            datasets=targets,
            xlabel=xlabel,
            ylabel=ylabel,
            unit=unit,
            divide_bin_width=divide_bin_width,
            normalize=normalize,
            show_error=show_error,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            ypad=ypad,
            logy=logy,
            logx=logx,
            mask_condition=mask_condition,
            comparison_options=comparison_options,
            legend_order=legend_order,
            primary_target=primary_target,
        )
