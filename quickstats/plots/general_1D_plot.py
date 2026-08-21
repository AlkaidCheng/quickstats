from __future__ import annotations

from typing import Optional, Union, Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from quickstats.maths.histograms import bin_center_to_bin_width
from .core import ErrorDisplayFormat
from .colors import ColorType, ColormapType
from .multi_data_plot import MultiDataPlot
from .stat_plot_config import StatPlotConfig

PlotStyles = dict[str, Any]
StatConfigs = list[StatPlotConfig]
DatasetsType = Optional[Union[str, list[Optional[str]]]]

# stat-store key for a default (datasets=None) configuration made before any
# data is loaded: the selection cannot resolve yet, so the configurations
# apply to whichever dataset has no configuration of its own at draw time
_ALL_DATASETS = object()

class General1DPlot(MultiDataPlot):
    """
    Class for plotting general 1D data.

    Notes
    -----
    With a single (un-named) DataFrame, the data curve registers under the
    name ``'plot'``: its legend label, color and styles are addressable
    through ``label_map`` / ``color_map`` / ``styles_map`` with that key.
    With a dictionary of DataFrames, each curve registers under its dataset
    name.

    Examples
    --------
    A single DataFrame, its curve labeled and colored through the
    ``'plot'`` key::

        plot = General1DPlot(df, label_map={'plot': 'Simulation'},
                             color_map={'plot': 'darkred'})
        plot.draw('x', 'y')

    A dictionary of DataFrames, each curve addressed by its dataset name::

        plot = General1DPlot({'obs': df_obs, 'exp': df_exp},
                             label_map={'obs': 'Observed', 'exp': 'Expected'},
                             color_map={'exp': 'gray'})
        plot.draw('x', 'y')
    """

    COLOR_CYCLE: str = 'default'

    STYLES: PlotStyles = {
        'plot': {
            'marker': 'o',
            'markersize': 8
        },
        'fill_between': {
            'alpha': 0.3,
            'hatch': None,
            'linewidth': 1.0,
        }
    }

    CONFIG: dict[str, bool] = {
        'error_format': 'fill',
        'isolate_error_legend': False,
        'inherit_color': True,
        'error_on_top': False
    }

    def __init__(
        self,
        data: Union[pd.DataFrame, dict[str, pd.DataFrame]],
        color_map: Optional[dict[str, ColorType]] = None,
        color_cycle: Optional[ColormapType] = None,
        color_cycle_map: Optional[dict[str, ColormapType]] = None,
        label_map: Optional[dict[str, str]] = None,
        styles: Optional[Union[PlotStyles, str]] = None,
        styles_map: Optional[dict[str, Union[PlotStyles, str]]] = None,
        config: Optional[dict[str, Any]] = None,
        config_map: Optional[dict[str, dict[str, Any]]] = None,
        template: Optional[Union[dict[str, Any], str]] = None,
        **kwargs
    ) -> None:
        """
        Initialize General1DPlot.

        Parameters
        ----------
        data : Union[pd.DataFrame, Dict[str, pd.DataFrame]]
            Data to plot, single DataFrame or dictionary of DataFrames
        color_map : Optional[Dict[str, ColorType]], default None
            Color overrides by dataset name
        color_cycle : Optional[ColormapType], default None
            Color cycle for plots
        color_cycle_map : Optional[Dict[str, ColormapType]], default None
            Per-dataset color-cycle overrides, replacing the color cycle
            for the datasets they address
        label_map : Optional[Dict[str, str]], default None
            Mapping of datasets to display labels
        styles : Optional[Union[PlotStyles,str]], default None
            Global plot styles
        styles_map : Optional[Dict[str, Union[PlotStyles, str]]], default None
            Dataset-specific style overrides
        config : Optional[Dict[str, Any]], default None
            Plot configuration parameters
        config_map : Optional[Dict[str, Dict[str, Any]]], default None
            Dataset-specific configuration updates
        template : dict or str, optional
            Template configuration merged beneath the explicit options: the
            name of a class template (see :attr:`TEMPLATES`), the path to a
            configuration file (JSON, YAML or TOML), or a dict of override
            fragments (``styles``, ``styles_map``, ``color_map``,
            ``label_map``, ``config``).
        **kwargs
            Additional options forwarded to the base class
            (``figure_index``, ``verbosity``).
        """
        self.stat_configs: dict[Optional[str], StatConfigs] = {}
        super().__init__(
            data=data,
            color_map=color_map,
            color_cycle=color_cycle,
            color_cycle_map=color_cycle_map,
            label_map=label_map,
            styles=styles,
            styles_map=styles_map,
            config_map=config_map,
            config=config,
            template=template,
            **kwargs
        )

    def configure_stats(
        self,
        stat_configs: StatConfigs,
        datasets: DatasetsType = None,
        extend: bool = True,
    ) -> None:
        """
        Configure statistical annotations for datasets.

        Parameters
        ----------
        stat_configs : List[StatPlotConfig]
            Statistical configurations to apply
        datasets : Optional[Union[str, List[Optional[str]]]], default None
            Datasets to configure, by name; None applies to every dataset.
            A dataset configured by name keeps its own configurations
            instead of the default set.
        extend : bool, default True
            Whether to extend existing configurations
        """
        if datasets is None:
            # before any data is loaded the selection cannot resolve; the
            # default set is stored whole and applies at draw time to every
            # dataset without a configuration of its own
            datasets = (
                [_ALL_DATASETS] if self.data is None else self.resolve_datasets()
            )
        elif not isinstance(datasets, list):
            datasets = [datasets]

        for name in datasets:
            if extend and name in self.stat_configs:
                self.stat_configs[name].extend(stat_configs)
            else:
                # an independent list per dataset, so extending one dataset's
                # configurations later mutates neither its siblings nor the
                # caller's list (the configs are stateful under set_data)
                self.stat_configs[name] = list(stat_configs)

    def get_dataset_data(
        self,
        name: Optional[str],
        xattrib: str,
        yattrib: str,
        yerrloattrib: Optional[str] = None,
        yerrhiattrib: Optional[str] = None,
        xerrloattrib: Optional[str] = None,
        xerrhiattrib: Optional[str] = None
    ):
        # reset_index returns a new frame, so the stored dataset is not copied twice
        data = self.get_dataset(name, copy=False).reset_index()
        x, y = data[xattrib].values, data[yattrib].values
        indices = np.argsort(x)
        x, y = x[indices], y[indices]

        if ((xerrloattrib and xerrloattrib in data) and
            (xerrhiattrib and xerrhiattrib in data)):
            xerrlo = data[xerrloattrib].values[indices]
            xerrhi = data[xerrhiattrib].values[indices]
            xerr = (xerrlo, xerrhi)
        else:
            xerr = None

        if ((yerrloattrib and yerrloattrib in data) and
            (yerrhiattrib and yerrhiattrib in data)):
            yerrlo = data[yerrloattrib].values[indices]
            yerrhi = data[yerrhiattrib].values[indices]
            yerr = (yerrlo, yerrhi)
        else:
            yerr = None
        return x, y, xerr, yerr

    def draw_single_dataset(
        self,
        ax: Axes,
        name: Optional[str],
        xattrib: str,
        yattrib: str,
        yerrloattrib: Optional[str] = None,
        yerrhiattrib: Optional[str] = None,
        xerrloattrib: Optional[str] = None,
        xerrhiattrib: Optional[str] = None,
        draw_stats: bool = True,
        offset_error: bool = False,
        domain: Optional[str] = None,
        axis_index: int = 0,
        key: Optional[str] = None
    ):

        x, y, xerr, yerr = self.get_dataset_data(
            name,
            xattrib=xattrib,
            yattrib=yattrib,
            yerrloattrib=yerrloattrib,
            yerrhiattrib=yerrhiattrib,
            xerrloattrib=xerrloattrib,
            xerrhiattrib=xerrhiattrib
        )

        handles: dict[str, Any] = {}
        # `key` lets a caller draw several targets from one dataset (e.g. one
        # per column): the drawing registers and resolves under it instead of
        # the dataset name. Without it, the lone dataset of a single-DataFrame
        # plot has no name and registers under the artist name 'plot', so the
        # entry is addressable through label_map / color_map / styles_map and
        # reaches the legend when labeled (a None key would store at the
        # legend registry root, which no legend renders)
        identity = key if key is not None else name
        key = identity if identity is not None else 'plot'
        # a panel/axis `domain` scopes the whole resolution: a
        # '<domain>.<key>' map or styles entry overrides the bare '<key>'
        # entry for that panel alone, while the right-anchored cascade keeps
        # bare entries shared across panels
        target = key if domain is None else f'{domain}.{key}'
        config_target = identity if domain is None else target
        # get_target_styles injects the mapped color as 'color' and, when the
        # target is unmapped and unlabeled, falls back to its identity
        styles = self.get_target_styles('plot', target, default_label=identity)
        # ax.plot returns a list of lines; unpack the single 1D handle
        handles[key], = ax.plot(x, y, **styles)

        if (xerr is not None) or (yerr is not None):
            error_format = self.get_target_config('error_format', config_target)
            error_format = ErrorDisplayFormat.parse(error_format)
            # the error is its own sub-domain: styles, color and label resolve
            # from '<name>.error', with the raw domain as the label fallback
            error_target = self.label_map.format(identity, 'error')
            error_scope = (error_target if domain is None
                           else f'{domain}.{error_target}')
            error_styles = self.get_target_styles(error_format.artist, error_scope,
                                                  default_label=error_target)
            isolate_error_legend = self.get_target_config('isolate_error_legend', config_target)
            error_on_top = self.get_target_config('error_on_top', config_target)

            inherit_color = self.get_target_config('inherit_color', config_target)
            if inherit_color and ('facecolor' not in error_styles) and ('edgecolor' not in error_styles):
                error_styles.setdefault('color', handles[key].get_color())

            # a shared-legend error inherits the plot's label; an isolated error
            # keeps its framework-injected '<target>.error' label. An unlabeled
            # plot hides the error entry instead of passing a missing label
            # through (styles is a defaultdict, so a plain lookup would hand
            # matplotlib the literal '{}')
            if (not isolate_error_legend) and (not error_on_top):
                error_styles['label'] = styles.get('label', '_nolegend_')

            zorder = handles[key].get_zorder()
            error_styles.setdefault('zorder', zorder + (0.1 if error_on_top else -0.1))

            if error_format == ErrorDisplayFormat.ERRORBAR:
                if not offset_error:
                    if xerr is not None:
                        xerr = (x - xerr[0], xerr[1] - x)
                    if yerr is not None:
                        yerr = (y - yerr[0], yerr[1] - y)
                error_handle = ax.errorbar(x, y, yerr=yerr, xerr=xerr, **error_styles)
            elif error_format == ErrorDisplayFormat.FILL:
                if xerr is not None:
                    raise RuntimeError('xerr does not support the fill error format')
                if yerr is None:
                    yerr = (y, y)
                if offset_error:
                    error_handle = ax.fill_between(x, y - yerr[0], y + yerr[1], **error_styles)
                else:
                    error_handle = ax.fill_between(x, yerr[0], yerr[1], **error_styles)
            elif error_format == ErrorDisplayFormat.SHADE:
                if xerr is None:
                    xerr = bin_center_to_bin_width(x, allow_uneven=True) / 2.
                    if offset_error:
                        xerr = (xerr, xerr)
                    else:
                        xerr = (x - xerr, x + xerr)
                if yerr is None:
                    yerr = (np.zeros_like(x), np.zeros_like(x))
                if offset_error:
                    height = yerr[0] + yerr[1]
                    bottom = y - yerr[0]
                    widths = xerr[0] + xerr[1]
                    left = x - xerr[0]
                else:
                    height = yerr[1] - yerr[0]
                    bottom = yerr[0]
                    widths = xerr[1] - xerr[0]
                    left = xerr[0]
                error_styles['align'] = 'edge'
                error_handle = ax.bar(left, height=height, bottom=bottom, width=widths, **error_styles)
            else:
                raise RuntimeError(f'unsupported error format: {error_format.name}')


            if not isolate_error_legend:
                if error_on_top:
                    handles[key] = (handles[key], error_handle)
                else:
                    handles[key] = (error_handle, handles[key])
            else:
                handles[error_target] = error_handle

        stat_configs = None
        if draw_stats:
            # a dataset with no configuration of its own takes the default
            # set configured before the data was loaded
            stat_configs = self.stat_configs.get(identity)
            if stat_configs is None:
                stat_configs = self.stat_configs.get(_ALL_DATASETS)
        if stat_configs:
            for i, stat_config in enumerate(stat_configs):
                stat_config.set_data(y)
                stat_handle = stat_config.apply(ax, handles[key])
                stat_target = self.legend_data.format(name, f"stat_handle_{i}")
                handles[stat_target] = stat_handle

        self.update_legend_handles(handles, domain=domain, ax=ax)

    def draw(
        self,
        xattrib: str,
        yattrib: str,
        yerrloattrib: Optional[str] = None,
        yerrhiattrib: Optional[str] = None,
        xerrloattrib: Optional[str] = None,
        xerrhiattrib: Optional[str] = None,
        datasets: Optional[list[str]] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        title: Optional[str] = None,
        ymin: Optional[float] = None,
        ymax: Optional[float] = None,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        ypad: float = 0.3,
        logx: bool = False,
        logy: bool = False,
        draw_stats: bool = True,
        offset_error: bool = False,
        legend_order: Optional[list[str]] = None,
    ) -> Axes:
        """
        Draw complete plot with all datasets.

        Parameters
        ----------
        xattrib : str
            Column name for x values
        yattrib : str
            Column name for y values
        yerrloattrib : Optional[str], default None
            Column name for lower y errors
        yerrhiattrib : Optional[str], default None
            Column name for upper y errors
        xerrloattrib : Optional[str], default None
            Column name for lower x errors
        xerrhiattrib : Optional[str], default None
            Column name for upper x errors
        datasets : Optional[List[str]], default None
            The datasets to draw, by name; None draws every dataset in
            data order
        xlabel : Optional[str], default None
            X-axis label
        ylabel : Optional[str], default None
            Y-axis label
        title : Optional[str], default None
            Title
        ymin, ymax : Optional[float], default None
            Y-axis limits
        xmin, xmax : Optional[float], default None
            X-axis limits
        ypad : float, default 0.3
            Y-axis padding fraction
        logx, logy : bool, default False
            Use logarithmic scale
        draw_stats : bool, default True
            Draw statistical annotations
        offset_error : bool, default False
            Interpret the error columns as offsets from the nominal
            values; by default they are absolute (lo, hi) positions
        legend_order : Optional[List[str]], default None
            Custom legend order

        Returns
        -------
        matplotlib.axes.Axes
            The plotted axes
        """
        self.reset_metadata()
        ax = self.draw_frame(logx=logx, logy=logy)

        for name in self.resolve_datasets(datasets):
            self.draw_single_dataset(
                ax,
                name=name,
                xattrib=xattrib,
                yattrib=yattrib,
                yerrloattrib=yerrloattrib,
                yerrhiattrib=yerrhiattrib,
                xerrloattrib=xerrloattrib,
                xerrhiattrib=xerrhiattrib,
                draw_stats=draw_stats,
                offset_error=offset_error,
            )

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel,
                                   title=title)
        self.set_axis_range(ax, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, ypad=ypad)
        self.finalize()

        if self.config['draw_legend']:
            self.draw_legend(ax, targets=legend_order)

        return ax
