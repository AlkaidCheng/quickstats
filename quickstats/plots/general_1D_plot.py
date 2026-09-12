from __future__ import annotations

from typing import Optional, Union, Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from quickstats.concepts import Graph1D
from quickstats.maths.histograms import bin_center_to_bin_width
from .core import ErrorDisplayFormat
from .colors import ColorType, ColormapType
from .artists import has_color_specification
from .multi_data_plot import MultiDataPlot
from .template import resolve_artist_color
from .stat_plot_config import StatAxis, StatPlotConfig

PlotStyles = dict[str, Any]
StatConfigs = list[StatPlotConfig]
DatasetsType = Optional[Union[str, list[Optional[str]]]]

# stat-store key for a default (datasets=None) configuration made before any
# data is loaded: the selection cannot resolve yet, so the configurations
# apply to whichever dataset has no configuration of its own at draw time
_ALL_DATASETS = object()

class General1DPlot(MultiDataPlot):
    """
    Plot y-versus-x curves read from the columns of one or more
    DataFrames.

    Each dataset draws as one line through its points, sorted in x —
    in the typical use case, a measured or expected quantity scanned
    against a model parameter. Error columns, when named in
    :meth:`draw`, surround the line with a filled band, error bars or
    shaded boxes (the ``error_format`` config option), and statistical
    annotations configured through :meth:`configure_stats` draw on
    top.

    Examples
    --------
    A single DataFrame with a y-error band; its one curve is labeled
    and colored through the key ``'plot'``::

        import numpy as np
        import pandas as pd
        from quickstats.plots import General1DPlot

        x = np.linspace(0.0, 2.0, 20)
        df = pd.DataFrame({'x': x, 'y': x**2,
                           'lo': x**2 - 0.5, 'hi': x**2 + 0.5})
        plot = General1DPlot(df, label_map={'plot': 'Simulation'},
                             color_map={'plot': 'darkred'})
        plot.draw('x', 'y', yerrloattrib='lo', yerrhiattrib='hi',
                  xlabel='x', ylabel='y')

    A dictionary of DataFrames, each curve addressed by its dataset
    name::

        df_exp = pd.DataFrame({'x': x, 'y': x**2 + 0.2})
        plot = General1DPlot({'obs': df, 'exp': df_exp},
                             label_map={'obs': 'Observed',
                                        'exp': 'Expected'},
                             color_map={'exp': 'gray'})
        plot.draw('x', 'y')

    One dataset's line restyled on its own, and the errors drawn as
    error bars instead of a band::

        plot = General1DPlot({'obs': df, 'exp': df_exp},
                             styles={'exp.plot': {'linestyle': '--'}},
                             config={'error_format': 'errorbar'})
        plot.draw('x', 'y', yerrloattrib='lo', yerrhiattrib='hi')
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
        data : pandas.DataFrame or dict of (str, pandas.DataFrame)
            Input data. Either a single DataFrame or a dictionary
            mapping dataset names to DataFrames. The one curve of a
            single (un-named) DataFrame is addressed in the maps below
            by the key ``'plot'``.
        color_map : dict, optional
            Color overrides by dataset name; a dataset without an
            entry takes the next color of the color cycle.
        color_cycle : ColormapType, optional
            The color cycle the curves take their colors from.
        color_cycle_map : dict, optional
            Per-dataset color-cycle overrides, replacing the color
            cycle for the datasets they address.
        label_map : dict, optional
            Legend-label overrides by dataset name; an unmapped
            dataset is labeled by its name. Named datasets always
            appear in the legend; a single unnamed DataFrame draws no
            legend unless a label is given for its ``'plot'`` key (or
            a labeled extra artist is added).
        styles : dict or str, optional
            Style overrides. The curves take the ``plot`` entry and
            the error bands ``fill_between`` (``errorbar`` or ``bar``
            under the other error formats); an entry can be scoped to
            one dataset with the qualified key ``<dataset>.plot``.
        styles_map : dict, optional
            Style overrides for individual datasets, keyed by dataset
            name and merged over `styles`.
        config : dict, optional
            Configuration overrides:

            - ``error_format``: how the error columns draw —
              ``'fill'`` (default) for a filled band, ``'errorbar'``
              for error bars, ``'shade'`` for shaded boxes.
            - ``inherit_color``: draw the errors in the color of their
              curve (default True).
            - ``isolate_error_legend``: give the errors a legend entry
              of their own instead of merging them into the curve's
              (default False).
            - ``error_on_top``: draw the errors above the curve
              instead of beneath it (default False).

            The inherited options apply as well, ``draw_legend`` among
            them.
        config_map : dict, optional
            Configuration overrides for single datasets, keyed by
            dataset name.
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
            Statistical configurations to apply. Each is computed from
            the column of its ``measured_axis``: the y column by default,
            the x column for a vertical measure such as
            :class:`~quickstats.plots.stat_plot_config.AverageLineV` or a
            configuration built with ``measured_axis='x'``.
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
        xerrhiattrib: Optional[str] = None,
        offset_error: bool = False,
    ) -> Graph1D:
        """
        Return the points of a dataset as a :class:`~quickstats.concepts.Graph1D`.

        Parameters
        ----------
        name : str, optional
            The dataset; None for the lone dataset of a single-DataFrame plot.
        xattrib, yattrib : str
            The columns holding the parameter and the value.
        yerrloattrib, yerrhiattrib, xerrloattrib, xerrhiattrib : str, optional
            The columns holding the lower and upper error on the value and
            on the parameter; both of a pair must be given and present for
            the error to be read.
        offset_error : bool, default False
            Read the error columns as distances below and above the value;
            by default they are the absolute (lo, hi) positions.

        Returns
        -------
        Graph1D
            The points sorted by `xattrib`, with their errors as offsets.
        """
        # reset_index returns a new frame, so the stored dataset is not copied twice
        data = self.get_dataset(name, copy=False).reset_index()
        x, y = data[xattrib].values, data[yattrib].values
        xlo, xhi = self._column_pair(data, xerrloattrib, xerrhiattrib)
        ylo, yhi = self._column_pair(data, yerrloattrib, yerrhiattrib)
        if offset_error:
            return Graph1D(x, y, xerr=None if xlo is None else (xlo, xhi),
                           yerr=None if ylo is None else (ylo, yhi))
        return Graph1D.from_bounds(x, y, ylow=ylo, yhigh=yhi, xlow=xlo, xhigh=xhi)

    @staticmethod
    def _column_pair(
        data: pd.DataFrame, loattrib: Optional[str], hiattrib: Optional[str]
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """The values of a pair of columns, or (None, None) when the pair is
        not given in full."""
        if not (loattrib and hiattrib and loattrib in data and hiattrib in data):
            return None, None
        return data[loattrib].values, data[hiattrib].values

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

        graph = self.get_dataset_data(
            name,
            xattrib=xattrib,
            yattrib=yattrib,
            yerrloattrib=yerrloattrib,
            yerrhiattrib=yerrhiattrib,
            xerrloattrib=xerrloattrib,
            xerrhiattrib=xerrhiattrib,
            offset_error=offset_error,
        )
        x, y = graph.x, graph.y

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
        line, = ax.plot(x, y, **styles)
        handles[key] = line

        if graph.has_xerr or graph.has_yerr:
            error_format = self.get_target_config('error_format', config_target)
            error_format = ErrorDisplayFormat.parse(error_format)
            # the error is its own sub-domain: styles, color and label resolve
            # from '<name>.error', with the raw domain as the label fallback
            error_target = self.label_map.join(identity, 'error')
            error_scope = (error_target if domain is None
                           else f'{domain}.{error_target}')
            error_styles = self.get_target_styles(error_format.artist, error_scope,
                                                  default_label=error_target)
            isolate_error_legend = self.get_target_config('isolate_error_legend', config_target)
            error_on_top = self.get_target_config('error_on_top', config_target)

            # the error takes the line's visible color unless its styles name
            # a color of their own for its artist
            inherit_color = self.get_target_config('inherit_color', config_target)
            if inherit_color and not has_color_specification(error_styles, error_format.artist):
                error_styles['color'] = resolve_artist_color(line)

            # a shared-legend error inherits the plot's label; an isolated error
            # keeps its framework-injected '<target>.error' label. An unlabeled
            # plot hides the error entry instead of passing a missing label
            # through (styles is a defaultdict, so a plain lookup would hand
            # matplotlib the literal '{}')
            if (not isolate_error_legend) and (not error_on_top):
                error_styles['label'] = styles.get('label', '_nolegend_')

            zorder = line.get_zorder()
            error_styles.setdefault('zorder', zorder + (0.1 if error_on_top else -0.1))

            if error_format == ErrorDisplayFormat.ERRORBAR:
                error_handle = ax.errorbar(x, y, xerr=graph.xerr, yerr=graph.yerr, **error_styles)
            elif error_format == ErrorDisplayFormat.FILL:
                if graph.has_xerr:
                    raise RuntimeError('xerr does not support the fill error format')
                low, high = graph.y_bounds
                error_handle = ax.fill_between(x, low, high, **error_styles)
            elif error_format == ErrorDisplayFormat.SHADE:
                # one bar per point, spanning its x error or, without one,
                # the bin around it, from the lower to the upper y bound
                if graph.has_xerr:
                    left, right = graph.x_bounds
                else:
                    half_width = bin_center_to_bin_width(x, allow_uneven=True) / 2.
                    left, right = x - half_width, x + half_width
                bottom, top = graph.y_bounds
                error_styles['align'] = 'edge'
                error_handle = ax.bar(left, height=top - bottom, bottom=bottom, width=right - left,
                                      **error_styles)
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
                # a configuration measures the column of the axis it is drawn
                # along: the x column for a vertical measure, the y column for
                # a horizontal one
                measured = x if stat_config.measured_axis == StatAxis.X else y
                stat_config.set_data(measured)
                # the statistic matches the line, whether or not the legend
                # handle has been paired with the error decoration
                stat_handle = stat_config.apply(ax, line)
                stat_target = self.legend_data.format(identity, f"stat_handle_{i}")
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
            Name of the column holding the x values.
        yattrib : str
            Name of the column holding the y values.
        yerrloattrib : str, optional
            Name of the column holding the lower y errors; the y
            errors draw only when both y-error columns are named.
        yerrhiattrib : str, optional
            Name of the column holding the upper y errors.
        xerrloattrib : str, optional
            Name of the column holding the lower x errors; the x
            errors draw only when both x-error columns are named.
        xerrhiattrib : str, optional
            Name of the column holding the upper x errors.
        datasets : list of str, optional
            The datasets to draw, by name; None draws every dataset in
            data order.
        xlabel : str, optional
            The x-axis label.
        ylabel : str, optional
            The y-axis label.
        title : str, optional
            The plot title.
        ymin, ymax : float, optional
            Y-axis limits.
        xmin, xmax : float, optional
            X-axis limits.
        ypad : float, default 0.3
            Fraction of the y range kept clear above the drawn data.
        logx, logy : bool, default False
            Draw the axis on a logarithmic scale.
        draw_stats : bool, default True
            Draw the statistical annotations configured through
            :meth:`configure_stats`.
        offset_error : bool, default False
            Interpret the error columns as offsets from the nominal
            values; by default they are absolute (lo, hi) positions.
        legend_order : list of str, optional
            The legend entries to show, by name and in order; None
            keeps every entry.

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
