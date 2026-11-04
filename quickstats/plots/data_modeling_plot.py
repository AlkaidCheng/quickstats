from __future__ import annotations

from typing import Optional, Union, Any

from quickstats.concepts import Histogram1D, StackedHistogram
from collections.abc import Callable, Sequence

from matplotlib.axes import Axes

from quickstats.core import mappings as mp
from .core import DataFormat, PlotFormat, ErrorDisplayFormat
from .histogram_plot import HistogramPlot
from .comparison_options import DistributionComparisonOptions
from .colors import ColormapType, ColorType



class DataModelingPlot(HistogramPlot):
    r"""
    Plot data histograms against the models describing them, with an
    optional comparison panel below.

    The input is a mapping of at least two named histograms; each draw
    names which of them are the data (`data_targets`) and which are
    the models (`model_targets`). By default everything draws in
    histogram form — step histograms with a shaded error band per bin.
    With ``analytic_model=True`` the models are treated as continuous
    shapes: the data draws as points with error bars and the models as
    lines with a filled error band. In the typical use case the data
    is an observed spectrum and the model a fitted pdf, such as a
    signal-plus-background fit over a mass distribution.

    Examples
    --------
    An observed spectrum drawn against its fit::

        from quickstats.concepts import Histogram1D

        edges = np.linspace(100., 150., 6)
        obs = Histogram1D(
            bin_content=np.array([12., 25., 33., 24., 11.]),
            bin_edges=edges)
        fit = Histogram1D(
            bin_content=np.array([13., 24., 34., 22., 12.]),
            bin_edges=edges)
        DataModelingPlot({'obs': obs, 'fit': fit}).draw(
            data_targets='obs', model_targets='fit',
            xlabel=r'$m_{\gamma\gamma}$ [GeV]')

    An analytic model, with a ratio panel underneath::

        plot = DataModelingPlot({'obs': obs, 'fit': fit},
                                analytic_model=True)
        ax, ax_comp = plot.draw(
            'obs', 'fit',
            comparison_options={
                'components': {'reference': 'fit', 'target': 'obs'},
                'ylabel': 'Data / Fit'})

    Mapped colors and labels, the data points restyled on their own
    and every model's line thickened at once::

        DataModelingPlot(
            {'obs': obs, 'fit': fit},
            analytic_model=True,
            color_map={'obs': 'black', 'fit': 'crimson'},
            label_map={'obs': 'Data', 'fit': 'S+B fit'},
            styles={'obs.errorbar': {'marker': 's'}},
            styles_map={'MODEL': {'errorbar': {'linewidth': 3}}},
        ).draw(data_targets='obs', model_targets='fit')

    Parameters
    ----------
    data : dict of Histogram1D or StackedHistogram
        The input histograms, keyed by dataset name: at least two (the
        data and the models drawn against them). A stacked histogram
        draws as its members, one colored and labeled artist each, in
        the typical use case a model made of background components. A
        name may not contain ``.`` or ``*`` or be one of the class's
        reserved words (``DATA``, ``MODEL`` or ``COMPARISON``, and the
        ``error``, ``masked`` and ``comparison`` of every histogram
        plot). A single histogram on its own belongs to
        :class:`~quickstats.plots.HistogramPlot`.
    analytic_model : bool, default False
        Whether the models are continuous shapes rather than binned:
        the data then draws as points with error bars and the models
        as lines with a filled error band, instead of step histograms
        with shaded errors.
    color_map : dict, optional
        Colors by dataset name; unmapped datasets take the next color
        from the color cycle. The members of a stacked dataset are
        colored one by one, by a ``'<dataset>.<member>'`` entry
        (``'bkg.ttbar'``) or a bare ``'<member>'`` entry, else from
        the cycle.
    color_cycle : str or list or Colormap, optional
        The color cycle for datasets without a mapped color: a
        colormap name, a Colormap instance, or a list of colors.
    color_cycle_map : dict, optional
        Color-cycle overrides by dataset name.
    label_map : dict, optional
        Legend labels by dataset name (default: the name itself). The
        masked section of a masked model takes an entry like
        ``'fit.masked'``, or ``'MODEL.masked'`` for every model, and
        its error band ``'fit.error'`` when the
        ``isolate_error_legend`` config gives the band its own legend
        entry. The members of a stacked dataset are legend entries of
        their own, labeled by their names unless a
        ``'<dataset>.<member>'`` entry (``'bkg.ttbar'``) or a bare
        ``'<member>'`` entry relabels them.
    styles : dict, optional
        Style overrides. The step histograms take the ``hist`` entry,
        the points and model lines ``errorbar``, a filled error band
        ``fill_between`` and the per-bin shaded band ``bar``; the
        masked section of a masked dataset drawn as points or a
        model line takes ``masked.errorbar`` (a model's dashed by
        default). An entry can be scoped to one dataset
        (``'obs.errorbar'``, ``'fit.hist'``) or to all data / all
        models at once (``'DATA.errorbar'``,
        ``'MODEL.masked.errorbar'``).
    styles_map : dict, optional
        Per-dataset style overrides, merged over `styles`: keyed by
        dataset name (``'obs'``), or by ``'DATA'`` / ``'MODEL'`` to
        cover every dataset drawn as data / as a model. A dataset-name
        entry takes priority over the corresponding kind entry.
    config : dict, optional
        Configuration overrides, e.g. ``plot_format`` /
        ``error_format`` (the fallback formats),
        ``isolate_error_legend`` (each error band gets its own legend
        entry) or ``inherit_color`` (the error decoration takes its
        dataset's color).
    config_map : dict, optional
        Per-dataset configuration overrides. An entry keyed by
        dataset name sets that dataset's formats
        (``{'obs': {'plot_format': 'errorbar'}}``); the
        ``'DATA'`` and ``'MODEL'`` entries set defaults for every
        dataset drawn as the corresponding kind. ``'COMPARISON'`` sets
        the comparison-panel defaults. Dataset-name entries take
        priority over these kind entries.
    template : str or dict, optional
        Template configuration merged beneath the explicit options:
        the name of a class template, the path to a configuration
        file (JSON, YAML or TOML), or a dict of override fragments
        (``styles``, ``styles_map``, ``color_map``, ``label_map``,
        ``config``).
    figure_index : int, optional
        Index of the matplotlib figure to draw on.
    verbosity : int or str, default 'INFO'
        Logging verbosity.
    """

    # These names identify the kind of dataset or panel being drawn.
    RESERVED_NAMES = HistogramPlot.RESERVED_NAMES | {'DATA', 'MODEL', 'COMPARISON'}

    # a data/model pair is the class's point: the input is a mapping of at
    # least two named datasets (the minimum is enforced in parse_data)
    DATA_FORMAT = DataFormat.MAPPING

    STYLES_MAP = {
        'DATA': {
            'errorbar': {
                'marker': 'o',
                'linestyle': 'none'
            }
        },
        'MODEL': {
            # do not draw marker for models
            'errorbar': {
                'marker': 'none',
                'linestyle': '-',
                'elinewidth': 0,
                'capsize': 0
            },
        },
        'MODEL.masked': {
            'errorbar': {
                'marker': 'none',
                'linestyle': '--',
                'elinewidth': 0,
                'capsize': 0
            }
        }
    }

    MODE_CONFIG_MAP = {
        'binned': {
            'DATA': {
                'plot_format': 'hist',
                'error_format': 'shade'
            },
            'MODEL': {
                'plot_format': 'hist',
                'error_format': 'shade'
            },
            'COMPARISON': {
                'plot_format': 'hist',
                'error_format': 'shade'
            }
        },
        'analytic': {
            'DATA': {
                'plot_format': 'errorbar',
                'error_format': 'errorbar'
            },
            'MODEL': {
                'plot_format': 'errorbar',
                'error_format': 'fill'
            },
            'COMPARISON': {
                'plot_format': 'errorbar',
                'error_format': 'errorbar'
            }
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
        model_mode = 'analytic' if analytic_model else 'binned'
        config_map = mp.concat((self.MODE_CONFIG_MAP[model_mode], config_map))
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

    def resolve_plot_options(
        self,
        targets: dict[str, Union[str, list[str]]]
    ) -> dict[str, Any]:
        """
        Resolve the drawing options for each target.

        Parameters
        ----------
        targets : Dict[str, Union[str, List[str]]]
            The targets to draw, keyed by kind: ``'DATA'`` and ``'MODEL'``,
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
            If a kind names no target, or a named target is unknown or
            duplicated.
        RuntimeError
            If no data is loaded, or a target is both data and a model.
        """
        if self.data is None:
            raise RuntimeError('no data loaded')
        resolved: dict[str, list[str]] = {}
        for kind, param in (('DATA', 'data_targets'),
                            ('MODEL', 'model_targets')):
            requested = targets.get(kind)
            if isinstance(requested, str):
                requested = [requested]
            if not requested:
                raise ValueError(
                    f'{param} must name at least one dataset to draw in '
                    f'the {kind} kind; a draw requires both data_targets '
                    'and model_targets (to draw only data or only models, '
                    'use HistogramPlot)'
                )
            resolved[kind] = self._resolve_selection(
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
        for kind, kind_targets in [('DATA', data_targets),
                                   ('MODEL', model_targets)]:
            aliases = (kind,)
            for target in kind_targets:
                plot_format = PlotFormat.parse(
                    self.get_target_config(
                        'plot_format', target, aliases=aliases
                    )
                )
                styles = self.get_target_styles(
                    plot_format.artist,
                    target,
                    merge=False,
                    default_label=target,
                    aliases=aliases,
                )
                # the dataset's own label, which fills its masked entry's
                # template
                label = styles.get('label')
                data = self.get_dataset(target, copy=False)
                if isinstance(data, StackedHistogram):
                    # the members are the drawn artists and the legend
                    # entries, each colored and labeled under the dataset's
                    # domain; an explicit per-member color list stands
                    if not isinstance(styles.get('color'), list):
                        styles['color'] = self.get_stack_member_colors(
                            target, data.histograms)
                    styles['label'] = self.get_stack_member_labels(
                        target, data.histograms)
                else:
                    styles.setdefault(
                        'color', styles.get('color') or self.get_next_color()
                    )

                error_format = ErrorDisplayFormat.parse(
                    self.get_target_config(
                        'error_format', target, aliases=aliases
                    )
                )
                error_styles = self.get_target_styles(
                    error_format.artist,
                    target,
                    merge=False,
                    aliases=aliases,
                )
                isolate_error_legend = self.get_target_config(
                    'isolate_error_legend', target, aliases=aliases
                )
                if isolate_error_legend:
                    error_target = self.label_map.join(target, 'error')
                    error_styles.setdefault(
                        'label',
                        self.get_target_label(
                            'error', target, aliases=aliases
                        ) or error_target,
                    )
                else:
                    error_styles.setdefault('label', styles['label'])
                plot_options[target] = {
                    'plot_format': plot_format,
                    'error_format': error_format,
                    'styles': styles,
                    'masked_styles': self.resolve_masked_styles(
                        plot_format, target, aliases=aliases, label=label),
                    'error_styles': error_styles
                }

        return plot_options

    def get_comparison_defaults(self) -> dict[str, Any]:
        """The defaults of the comparison panel options left unset: the
        ``comparison_mode`` config entry and the ``'COMPARISON'``
        config_map formats, which follow the model mode."""
        return {
            'mode': self.get_target_config('comparison_mode'),
            'plot_format': self.get_target_config('plot_format', 'COMPARISON'),
            'error_format': self.get_target_config('error_format', 'COMPARISON'),
        }

    def draw(
        self,
        data_targets: Union[str, list[str]],
        model_targets: Union[str, list[str]],
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        title: Optional[str] = None,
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
        comparison_options: Optional[Union[DistributionComparisonOptions, dict[str, Any], list[dict[str, Any]]]] = None,
        legend_order: Optional[list[str]] = None,
        primary_target: Optional[str] = None,
    ) -> Union[Axes, tuple[Axes, Axes]]:
        """
        Draw the data and model histograms.

        Each draw names which datasets are the data and which are the
        models; the data is drawn against the models.

        Parameters
        ----------
        data_targets : Union[str, List[str]]
            The dataset(s) drawn as data: a name or a non-empty list
            of names.
        model_targets : Union[str, List[str]]
            The dataset(s) drawn as models: a name or a non-empty list
            of names.
        xlabel : Optional[str], default None
            The x-axis label.
        ylabel : Optional[str], default None
            The y-axis label; defaults to the configured ``default_ylabel``
            template.
        title : Optional[str], default None
            Title of the plot, drawn with the ``title`` styles entry.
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
            ``masked.errorbar`` styles; with a histogram format the masked
            bins are simply not drawn (equivalent to zero bin content).
        comparison_options : DistributionComparisonOptions, dict or list of dict, default None
            The comparison panel, a :class:`~quickstats.plots.DistributionComparisonOptions`
            or a dict with its keys: a ``'components'`` list of
            ``reference`` / ``target`` pairs. By default a component is
            drawn like the plot itself: as a histogram with shaded
            errors for a binned model, as error bars for an analytic
            one. The ``'COMPARISON'`` `config_map` entry changes these
            defaults. The full syntax, with examples, is documented in
            :doc:`/plotting/comparison-options`.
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
            If `data_targets` or `model_targets` names no dataset, or
            a named dataset is unknown or duplicated.
        """
        targets = {
            'DATA': data_targets,
            'MODEL': model_targets
        }
        return super().draw(
            datasets=targets,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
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
