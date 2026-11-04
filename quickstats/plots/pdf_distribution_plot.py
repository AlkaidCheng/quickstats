from typing import Optional, Union
from collections.abc import Callable, Sequence
import numbers

import numpy as np

from quickstats import DescriptiveEnum
from quickstats.core import mappings as mp
from quickstats.utils.common_utils import combine_dict
from quickstats.maths.histograms import HistComparisonMode, bin_center_to_bin_edge
from quickstats.concepts import Graph1D, Histogram1D
from quickstats.core.typing import NOTSET
from quickstats.maths.errors import ErrorInput, regularize_errors, select_errors

from .core import ErrorDisplayFormat, PlotFormat
from .abstract_plot import AbstractPlot
from .masked_series import MaskedSeries
from .comparison_options import DistributionComparisonOptions
from .core import DataFormat
from .template import suggest_markersize, centralize_axis, resolve_artist_color

class PdfPlotType(DescriptiveEnum):
    """The artist a distribution is drawn with."""
    ERRORBAR = (0, "Draw the distribution as points with error bars")
    HIST     = (1, "Draw the distribution as histogram bars")

def _parse_dataset(data: Union[dict, Graph1D]) -> Graph1D:
    """Read one dataset into a :class:`Graph1D`: a graph as it is, or a dict
    of arrays with ``'x'`` and ``'y'`` and, per axis, either the symmetric
    ``'xerr'`` / ``'yerr'`` array or the ``'xerrlo'`` / ``'xerrhi'`` and
    ``'yerrlo'`` / ``'yerrhi'`` pair. Naming both forms on one axis, or one
    array of a pair, is refused."""
    if isinstance(data, Graph1D):
        return data
    if not isinstance(data, dict):
        raise TypeError(f'a dataset must be a dict of arrays or a Graph1D, got {type(data).__name__}')
    errors = {}
    for axis in ('x', 'y'):
        symmetric = data.get(f'{axis}err')
        low, high = data.get(f'{axis}errlo'), data.get(f'{axis}errhi')
        if symmetric is None and low is None and high is None:
            errors[axis] = None
        elif symmetric is not None:
            if low is not None or high is not None:
                raise ValueError(f'invalid data: received both "{axis}err" and "{axis}errlo"/"{axis}errhi" attributes')
            errors[axis] = symmetric
        elif low is None or high is None:
            raise ValueError(f'invalid data: "{axis}errlo" and "{axis}errhi" must be given together')
        else:
            errors[axis] = (low, high)
    return Graph1D(data['x'], data['y'], xerr=errors['x'], yerr=errors['y'])


class PdfDistributionPlot(AbstractPlot):
    r"""
    Plot one or more binned distributions on a shared x axis, each as
    points with error bars or as histogram bars.

    Part of the data can be masked, given as an x range or as a
    condition on the points, in the typical use case to blind a signal
    region: a curve drawn without error data keeps a dashed segment
    across each masked run, with its own legend entry, as do histogram
    bars, which turn half-transparent there, while a dataset drawn with
    error bars simply skips the masked bins. A comparison panel below
    the main axes shows the ratio or difference of two datasets. In the typical use case a fitted pdf
    is drawn over the observed data — a signal-plus-background fit on
    a mass spectrum, say — with a ratio panel underneath.

    Examples
    --------
    A fit drawn over data, with a filled error band on the fit and a
    ratio panel::

        x = np.linspace(0, 10, 21)
        fit_y = np.exp(-x / 3.1) * 98
        plot = PdfDistributionPlot(
            {'data': {'x': x, 'y': np.exp(-x / 3) * 100,
                      'yerr': np.sqrt(np.exp(-x / 3) * 100)},
             'fit': {'x': x, 'y': fit_y, 'yerr': 0.05 * fit_y}})
        plot.set_error_options('fit', display_format='fill',
                               styles={'alpha': 0.3})
        ax, ax_ratio = plot.draw(
            xlabel=r'$m_{\gamma\gamma}$ [GeV]', ylabel='Events',
            comparison_options={
                'components': {'reference': 'data', 'target': 'fit'},
                'ylabel': 'Fit / Data'})

    The signal region masked, with its own legend labels::

        plot = PdfDistributionPlot(
            {'data': {'x': x, 'y': np.exp(-x / 3) * 100}},
            label_map={'data': 'Sideband data',
                       'data.masked': 'Blinded region'})
        ax = plot.draw(mask_condition=[4, 6])

    The same, masking every point above a threshold instead of a
    range; the condition takes the x and y arrays of each dataset::

        ax = plot.draw(mask_condition=lambda x, y: y > 30)

    Mapped colors, with the data points restyled on their own::

        plot = PdfDistributionPlot(
            {'data': {'x': x, 'y': np.exp(-x / 3) * 100,
                      'yerr': np.sqrt(np.exp(-x / 3) * 100)},
             'fit': {'x': x, 'y': np.exp(-x / 3.1) * 98}},
            color_map={'data': 'black', 'fit': 'crimson'},
            styles={'data.errorbar': {'marker': 's'}})
        ax = plot.draw()

    Parameters
    ----------
    data : dict
        The input distributions, keyed by dataset name. Each dataset
        is a :class:`~quickstats.concepts.Graph1D`, or a dict of arrays
        it is read into: ``'x'`` and ``'y'``, plus optional error
        arrays — symmetric ``'xerr'`` / ``'yerr'``, or asymmetric
        ``'xerrlo'`` / ``'xerrhi'`` and ``'yerrlo'`` / ``'yerrhi'``.
        A name may not contain ``.`` or ``*`` or be one of the class's
        reserved words (``masked`` or ``comparison``).
    plot_options : dict, optional
        Artist options by dataset name, merged over that dataset's
        styles at draw time, e.g. ``{'fit': {'linestyle': '--'}}``.
        An entry naming no loaded dataset is kept and applies whenever
        a dataset of that name is drawn.
    color_map : dict, optional
        Colors by dataset name; unmapped datasets take the next color
        from the color cycle.
    label_map : dict, optional
        Legend labels by dataset name (default: the name itself). The
        masked part of a dataset takes the ``'masked'`` entry, a template
        in which ``%(label)s`` is the dataset label (default
        ``'%(label)s (masked)'``), or its own entry per dataset such as
        ``'data.masked'``, which overrides the template.
    color_cycle : str or list or Colormap, optional
        The color cycle for datasets without a mapped color: a
        colormap name, a Colormap instance, or a list of colors.
    styles : dict or str, optional
        Style overrides. The points take the ``errorbar`` entry, a
        curve drawn without error data ``plot``, histogram bars
        ``bar``, and the 'fill' / 'shade' error bands
        ``fill_between``; each can be scoped to one dataset
        (``'data.errorbar'``, ``'fit.plot'``). The masked part
        takes ``'masked.plot'`` for its line (dashed by default) and
        ``'masked.bar'`` for its bars (half-transparent by default),
        also per dataset (``'data.masked.plot'``). The comparison panel's
        horizontal reference line takes ``'reference_line'``, and its
        axis labels and ticks take entries such as
        ``'comparison.ylabel'``. The annotation text set with
        :meth:`set_annotation` takes ``'annotate'``.
    styles_map : dict, optional
        Per-dataset style overrides, merged over `styles` and keyed
        by dataset name.
    config : dict, optional
        Configuration overrides. ``draw_reference_line`` (default
        True) draws the comparison panel's horizontal line at 1
        (ratio) or 0 (difference); the panel's options are those of
        :class:`~quickstats.plots.DistributionComparisonOptions`, documented with
        examples in :doc:`/plotting/comparison-options`.
    config_map : dict, optional
        Per-dataset configuration overrides;
        ``{'comparison': {'draw_reference_line': False}}`` turns the
        reference line off for the comparison panel alone.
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

    parse_dataset = staticmethod(_parse_dataset)
    # the legend suffix of a dataset's masked entry and the scope of the
    # comparison panel; a dataset so named would take their labels,
    # styles and config
    RESERVED_NAMES = frozenset({'masked', 'comparison'})
    DATA_FORMAT = DataFormat.MAPPING

    LABEL_MAP = {
        # the masked part of a dataset; %(label)s is the dataset label
        'masked': '%(label)s (masked)',
    }

    STYLES = {
        'errorbar': {
            "marker": 'o',
            "markersize": None,
            "linewidth": 0,
            "elinewidth": 1,
            "capsize": 3,
            "capthick": 1
        },
        "annotate": {
            "xy": (0.05, 0.9),
            "xycoords": "axes fraction",
            "horizontalalignment": "left",
            "verticalalignment": "top",
            "fontsize": 20
        },
        "legend": {
            "borderpad": 1
        },
        "ratio_frame": {
            "height_ratios": (4, 1)
        },
        # the masked part's overrides, merged over the resolved dataset
        # styles at the draw site
        'masked.plot': {
            'linestyle': '--'
        },
        'masked.bar': {
            'alpha': 0.5
        },
        # the comparison panel's reference line; the inherited entry pins
        # zorder 0, the class keeps the line at the artist default
        'reference_line': {
            'zorder': 2
        }
    }

    def __init__(self, data:dict,
                 plot_options:Optional[dict]=None,
                 color_map:Optional[dict]=None,
                 label_map:Optional[dict]=None,
                 color_cycle:Optional[dict]=None,
                 styles:Optional[Union[dict, str]]=None,
                 styles_map:Optional[dict]=None,
                 config:Optional[dict]=None,
                 config_map:Optional[dict]=None,
                 template:Optional[Union[dict, str]]=None,
                 figure_index:Optional[int]=None,
                 verbosity:Union[int, str]='INFO'):
        # before the data is loaded, which gives each dataset its defaults
        self.error_options = {}
        super().__init__(data=data,
                         color_map=color_map,
                         color_cycle=color_cycle,
                         label_map=label_map,
                         styles=styles,
                         styles_map=styles_map,
                         config=config,
                         config_map=config_map,
                         template=template,
                         figure_index=figure_index,
                         verbosity=verbosity)
        if plot_options is None:
            self.plot_options = {}
        else:
            self.plot_options = plot_options

        self.annotation = None

    def load_data(self, data:Optional[dict]=None) -> None:
        """Load the datasets and give each one its default error options;
        options set for other names are kept, applying whenever a later
        load holds a dataset of that name."""
        super().load_data(data)
        if data is None:
            return
        for name in self.data:
            if name not in self.error_options:
                self.set_error_options(name)

    def draw_single_data(self, ax, data, name:Optional[str]=None,
                         mask_condition:Optional[Union[Sequence[float], Callable]]=None,
                         show_error:bool=True,
                         plot_type:Union[PdfPlotType, str]="errorbar"):
        """Draw one dataset onto `ax` and register its legend entries.

        Everything the drawing needs resolves from `name`: the styles of each
        component and their mapped color and label, the dataset's entry in
        `plot_options`, and its error options. A blinded dataset drawn as a
        curve or as bars gets a second entry, ``'<name>.masked'``, for its
        masked part; one drawn as error bars skips its masked bins.

        Parameters
        ----------
        ax : Axes
            The axes to draw on.
        data : Graph1D or dict
            The dataset, as :meth:`parse_dataset` reads it.
        name : str, optional
            The dataset name the styles, options and legend entries resolve
            under; None draws under the base styles alone.
        mask_condition : sequence of float or callable, optional
            The points to mask, as an x range or a condition on the points.
        show_error : bool, default True
            Draw the error decoration the dataset's error options select.
        plot_type : PdfPlotType or str, default 'errorbar'
            Points with error bars, or histogram bars.

        Returns
        -------
        Artist or tuple of Artist
            The drawn handle: one artist, a (decoration, points) pair, or
            the (visible, masked) pair of a blinded curve or histogram.
        """
        data = self.parse_dataset(data)
        plot_type = PdfPlotType.parse(plot_type)
        series = self._build_series(data, mask_condition)
        handles = {}
        if plot_type == PdfPlotType.HIST:
            # a histogram is drawn as bars and does not use the error data;
            # a single bin has no np.diff; fall back to a unit bar width
            defaults = {'width': np.diff(series.x)[0] if series.size > 1 else 1.0,
                        'align': 'center'}
            styles, masked_styles = self._masked_styles('bar', name, series.is_masked(), defaults)
            handle = series.draw(ax, 'bar', styles, masked_styles)
        elif plot_type == PdfPlotType.ERRORBAR:
            if not (series.has_xerr or series.has_yerr):
                styles, masked_styles = self._masked_styles('plot', name, series.is_masked())
                handle = series.draw(ax, 'plot', styles, masked_styles)
            else:
                # the points with content: an empty bin draws nothing, and the
                # masked bins are left out, as error bars carry no masked part
                points = series[series.y_raw != 0]
                handle = self._draw_points(ax, points, name,
                                           error_format=None if not show_error else NOTSET,
                                           nbins=series.size)
                handles[name] = handle
                self.update_legend_handles(handles)
                return handle
        else:
            # PdfPlotType.parse maps None to None
            raise ValueError(f"invalid plot_type: {plot_type}")
        # a masked draw returns the (visible, masked) pair, two legend entries
        if type(handle) is tuple:
            handles[name] = handle[0]
            handles[self.legend_data.format(name, 'masked')] = handle[1]
        else:
            handles[name] = handle
        self.update_legend_handles(handles)
        return handle

    def _build_series(self, data: Graph1D,
                mask_condition:Optional[Union[Sequence[float], Callable]]=None) -> MaskedSeries:
        """Return a dataset as a :class:`MaskedSeries` with the mask
        condition applied."""
        return MaskedSeries(data.x, data.y_raw, mask_condition, xerr=data.xerr, yerr=data.yerr_raw)

    def _masked_styles(self, artist:str, name:Optional[str], masked:bool=False,
                       defaults:Optional[dict]=None):
        """Resolve the styles of `artist` for the dataset `name`, its
        `plot_options` entry over them, and, when masking, the styles of its
        masked part: the ``masked`` entry of the dataset merged over the
        dataset styles, labelled by the dataset's ``masked`` label entry.
        Returns the ``(styles, masked_styles)`` pair, the second None when
        not masking."""
        styles = self.get_target_styles(artist, name, default_label=name,
                                        overrides=self.plot_options.get(name))
        for key, value in (defaults or {}).items():
            styles.setdefault(key, value)
        if not masked:
            return styles, None
        label = styles.get('label')
        masked_domain = self.styles.join(name, 'masked')
        # the masked domain's styles resolve their own label, the 'masked'
        # template, which takes the dataset label as its placeholder value
        masked_styles = mp.concat(
            (styles, self.get_target_styles(artist, masked_domain, merge=False,
                                            values={'label': label})), copy=True)
        masked_styles['label'] = self.get_target_label('masked', name, values={'label': label})
        return styles, masked_styles

    def _draw_points(self, ax, points: MaskedSeries, name:Optional[str]=None, *,
                     plot_options:Optional[dict]=None,
                     error_format:Union[ErrorDisplayFormat, str, None, NOTSET]=NOTSET,
                     error_styles:Optional[dict]=None,
                     nbins:Optional[int]=None):
        """Draw the points of a series as error bars, with their error shown
        by the dataset's error format, as bars on the points, as a band or as
        shaded boxes, or not at all when it is None. The points and the
        decoration each resolve their styles under `name`, the dataset's
        `plot_options` and error options over them and the given overrides
        over those, and draw through the series, which leaves the masked
        points out of both; the pair of handles shares one legend entry."""
        error_options = self.error_options.get(name) or {}
        if error_format is NOTSET:
            error_format = error_options.get('display_format')
        elif error_format is not None:
            error_format = ErrorDisplayFormat.parse(error_format)
        error_styles = combine_dict(error_options.get('styles'), error_styles)
        point_styles = self.get_target_styles(
            'errorbar', name, default_label=name,
            overrides=combine_dict(self.plot_options.get(name), plot_options))
        # resolve the markersize suggestion only after the styles merge so that
        # a user-specified markersize (per-dataset options or styles['errorbar'])
        # takes precedence over the suggestion
        if point_styles.get('markersize', None) is None:
            point_styles['markersize'] = suggest_markersize(points.size if nbins is None else nbins)
        if error_format == ErrorDisplayFormat.ERRORBAR:
            point_styles = mp.concat((point_styles, error_styles))
        else:
            point_styles.update(elinewidth=0, capsize=0, capthick=0)
        handle = points.draw(ax, 'errorbar', point_styles)
        if error_format is None or error_format == ErrorDisplayFormat.ERRORBAR or not points.has_yerr:
            return handle
        decoration_styles = self.get_target_styles('fill_between', name, overrides=error_styles)
        decoration_styles.pop('label', None)
        decoration_styles.setdefault('zorder', 5)
        if error_format == ErrorDisplayFormat.FILL:
            decoration = points.draw(ax, 'fill_between', decoration_styles)
        elif error_format == ErrorDisplayFormat.SHADE:
            # boxes one bin wide; a selection of points carries no bin edges,
            # so the width is the spacing of the first two points
            decoration_styles.setdefault('width', np.diff(points.x)[0] if points.size > 1 else 1.0)
            decoration = points.draw(ax, 'error_box', decoration_styles)
        else:
            raise RuntimeError(f"unknown error display format: {error_format}")
        # the decoration first so the marker draws on top in the legend swatch
        return (decoration, handle)

    def get_drawn_color(self, name:str):
        """Return the visible color of the dataset `name` as drawn, or None
        when it is not drawn: the color of its points, curve or bars, read
        from the masked part when the visible part drew nothing."""
        handle = self.get_handle(name)
        if type(handle) is tuple:
            # a (decoration, points) pair: the points carry the color
            handle = handle[-1]
        color = resolve_artist_color(handle)
        if color is None:
            color = resolve_artist_color(self.get_handle(self.legend_data.format(name, 'masked')))
        return color

    def draw_comparison(self, ax, reference:Histogram1D, target:Histogram1D,
                        xlabel:Optional[str]=None,
                        ylabel:Optional[str]=None,
                        mode:Union[HistComparisonMode, str, Callable]="ratio",
                        plot_options:Optional[dict]=None, show_error:bool=True,
                        xerr:ErrorInput=None,
                        error_format:Union[ErrorDisplayFormat, str, None, NOTSET]=NOTSET,
                        error_styles:Optional[dict]=None,
                        name:Optional[str]=None,
                        ypad:Optional[float]=None):
        """Draw the comparison of `target` with `reference` onto `ax` and
        return the drawn handle.

        The comparison is :meth:`Histogram1D.compare` under `mode`: a
        :class:`HistComparisonMode` or its name, ``'ratio'`` or
        ``'difference'``, or a callable ``f(target, reference)`` of the two
        histograms returning the comparison histogram. Masked bins and bins
        without a finite comparison are not drawn; the errors are those of
        the comparison histogram, and `xerr` gives the x errors of the drawn
        points. The panel's reference line sits at the value the mode gives
        for the reference compared with itself (1 for a ratio, 0 for a
        difference); a callable giving no constant there draws no reference
        line and takes no default axis label. Pass the target's dataset name
        as `name` so the drawn points take that dataset's styles and colors.
        `ypad` is the padding fraction of the axis centred on the reference
        value."""
        comparison = target.compare(reference, mode=mode)
        if callable(mode):
            default_ylabel = None
        else:
            default_ylabel = {HistComparisonMode.RATIO: "Fit / Data",
                              HistComparisonMode.DIFFERENCE: "Fit - Data"}[
                                  HistComparisonMode.parse(mode)]
        y_all = np.asarray(comparison.bin_content_clean, dtype=float)
        xerr_all = regularize_errors(xerr, comparison.nbins, 'xerr', finite=False)
        yerr_all = regularize_errors(comparison.bin_errors, comparison.nbins, 'yerr', finite=False)
        # a bin draws when its comparison and its errors are finite: a ratio
        # over an empty bin has neither a value nor a bounded error to show
        drawn = np.isfinite(y_all)
        for errors in (xerr_all, yerr_all):
            if errors is not None:
                drawn &= np.isfinite(errors[0]) & np.isfinite(errors[1])
        if comparison.is_masked():
            drawn &= ~comparison.bin_mask
        if not drawn.any():
            raise ValueError(
                'no bins to compare: the reference and target share no bins '
                'with a finite comparison'
            )
        points = MaskedSeries(comparison.bin_centers[drawn], y_all[drawn],
                              xerr=select_errors(xerr_all, drawn), yerr=select_errors(yerr_all, drawn))
        reference_value = reference.comparison_reference_value(mode)

        handle = self._draw_points(ax, points, name,
                                   plot_options=plot_options,
                                   error_format=error_format if show_error else None,
                                   error_styles=error_styles,
                                   nbins=comparison.nbins)

        ylim = list(ax.get_ylim())
        low, high = points.y_raw.min(), points.y_raw.max()
        if ylim[0] > low:
            ylim[0] = low
        if ylim[1] < high:
            ylim[1] = high
        ax.set_ylim(ylim)

        if reference_value is not None:
            centralize_axis(ax, which="y", ref_value=reference_value,
                            **({} if ypad is None else {'padding': ypad}))
            if self.get_target_config('draw_reference_line', 'comparison'):
                ax.axhline(reference_value, **self.get_target_styles('reference_line'))
        if ylabel is None:
            ylabel = default_ylabel
        self.draw_axis_components(
            ax, xlabel=xlabel, ylabel=ylabel,
            combined_styles=self.get_target_styles(target='comparison'),
        )
        return handle

    def _build_histogram(self, data: Graph1D,
                         mask_condition:Optional[Union[Sequence[float], Callable]]=None) -> Histogram1D:
        """Return a dataset as a :class:`Histogram1D` on the bin edges its x
        values imply, carrying its y errors, with the mask condition
        applied."""
        histogram = Histogram1D(bin_content=data.y_raw,
                                bin_edges=bin_center_to_bin_edge(data.x, allow_uneven=True),
                                bin_errors=data.yerr_raw,
                                error_mode='sumw2')
        if mask_condition is not None:
            histogram.mask(mask_condition)
        return histogram

    def set_annotation(self, params:Optional[dict]=None,
                       stats:Optional[dict]=None,
                       val_fmt:str="{:.2f}",
                       **styles):
        text = ""
        if params:
            for param, value in params.items():
                if isinstance(value, float):
                    value = val_fmt.format(value)
                text += f"{param} = {value}\n"
            text += "\n"
        if stats:
            for stat, value in stats.items():
                if isinstance(value, float):
                    value = val_fmt.format(value)
                text += f"{stat} = {value}\n"
        self.annotation = {
            "text": text,
            **styles
        }

    def set_error_options(self, name:str,
                          display_format:Optional[Union[ErrorDisplayFormat, str]]="errorbar",
                          styles:Optional[dict]=None):
        """Set how the errors of the dataset `name` are displayed; the
        entry applies whenever a dataset of that name is drawn."""
        if display_format is not None:
            display_format = ErrorDisplayFormat.parse(display_format)
        self.error_options[name] = {
            "display_format": display_format,
            "styles": styles
        }

    def draw(self, xlabel:Optional[str]=None, ylabel:Optional[str]=None,
             title:Optional[str]=None,
             datasets:Optional[list[str]]=None,
             logx:bool=False, logy:bool=False,
             mask_condition:Optional[Union[Sequence[float], Callable]]=None,
             show_error:bool=True,
             plot_type:Union[PdfPlotType, str]='errorbar',
             comparison_options:Optional[Union[DistributionComparisonOptions, dict, list[dict]]]=None,
             xmin:Optional[float]=None, xmax:Optional[float]=None,
             ymin:Optional[float]=None, ymax:Optional[float]=None,
             ypad:Optional[float]=None,
             legend_order:Optional[list[str]]=None):
        """Draw the selected datasets (all by default), with optional
        masking and comparison panels.

        Parameters
        ----------
        xlabel, ylabel : Optional[str], default None
            Axis labels of the main panel.
        title : Optional[str], default None
            Title of the plot, drawn with the ``title`` styles entry.
        datasets : Optional[list[str]], default None
            Datasets to draw, by name (default: all loaded datasets).
        logx, logy : bool, default False
            Use a logarithmic x/y-axis.
        mask_condition : sequence of float or callable, optional
            The points masked on every dataset drawn: a ``[min, max]``
            range of x, or a predicate ``f(x, y)`` taking the arrays of a
            dataset and returning a boolean mask of its points.
        show_error : bool, default True
            Draw the error decoration of each dataset.
        plot_type : PdfPlotType or str, default 'errorbar'
            Draw the distributions as points with error bars
            ('errorbar') or as histogram bars ('hist').
        comparison_options : DistributionComparisonOptions, dict or list of dict, default None
            The comparison panel, a :class:`~quickstats.plots.DistributionComparisonOptions`
            or a dict with its keys::

                {'components': {'reference': 'data', 'target': 'fit',
                                'error_styles': {'alpha': 0.3}},
                 'ylabel': 'Fit / Data'}

            A list is read as the panel's components, so
            ``[{'reference': 'data', 'target': 'fit'}]`` is the panel with
            everything else left at its default. The options and their
            defaults are those of :class:`~quickstats.plots.DistributionComparisonOptions`
            and :class:`~quickstats.plots.DistributionComparisonComponent`; an unknown
            key is refused. A component is drawn as error bars, so its
            plot format must be ``'errorbar'``; its error format defaults
            from the panel's, then from :meth:`set_error_options` on the
            target, and a ``show_error`` of False draws it without
            errors. The panel
            is documented with examples in
            :doc:`/plotting/comparison-options`.
        xmin, xmax, ymin, ymax : Optional[float], default None
            Axis range of the main panel.
        ypad : Optional[float], default None
            Upper y-padding fraction of the main panel.
        legend_order : Optional[list[str]], default None
            Legend entry names, taken verbatim; defaults to the drawn
            datasets with each masked entry appended as it is drawn.
            The masked part of a blinded dataset is the entry
            ``'<name>.masked'``.

        Returns
        -------
        matplotlib.axes.Axes or (Axes, Axes)
            The main axes, or (main, ratio) axes when
            `comparison_options` is given.
        """
        plot_type = PdfPlotType.parse(plot_type)
        datasets = self.resolve_datasets(datasets)
        if comparison_options is not None:
            comparison_options = DistributionComparisonOptions.parse(
                comparison_options, defaults={'mode': 'ratio', 'plot_format': 'errorbar'})
            ax, ax_ratio = self.draw_frame(frametype='ratio', logx=logx, logy=logy)
        else:
            ax = self.draw_frame(frametype='single', logx=logx, logy=logy)
            ax_ratio = None

        # a caller's order is verbatim; the default is the drawn datasets
        # with each masked entry appended as it is drawn
        if legend_order is not None:
            self.legend_order = list(legend_order)
        default_order = list(datasets)
        for name in datasets:
            self.draw_single_data(ax, self.get_dataset(name, copy=False), name,
                                  mask_condition=mask_condition, show_error=show_error,
                                  plot_type=plot_type)
            masked_name = self.legend_data.format(name, 'masked')
            if self.get_handle(masked_name) is not None:
                default_order.append(masked_name)
        if legend_order is None:
            self.legend_order = default_order
        # render any framework-registered artists (add_hline, ...) on every panel
        self.finalize()
        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel, title=title)
        self.set_axis_range(ax, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, ypad=ypad)
        self.draw_legend(ax)

        if comparison_options is not None:
            for component in comparison_options.components:
                target = component.target
                plot_format = comparison_options.resolve(component, 'plot_format')
                if plot_format != PlotFormat.ERRORBAR:
                    raise ValueError(
                        f"a comparison component of {type(self).__name__} is drawn as "
                        f"error bars: plot_format must be 'errorbar', got {plot_format.name.lower()!r}")
                error_format = comparison_options.resolve(component, 'error_format')
                # the component's own options go over the target's; the
                # points inherit the target's drawn color unless given one
                plot_options = dict(component.styles or {})
                if 'color' not in plot_options and 'color' not in (self.plot_options.get(target) or {}):
                    color = self.get_drawn_color(target)
                    if color is not None:
                        plot_options['color'] = color
                comparison_show_error = component.show_error
                if comparison_show_error is None:
                    comparison_show_error = show_error
                reference_data = self.get_dataset(component.reference, copy=False)
                self.draw_comparison(ax_ratio,
                                     self._build_histogram(reference_data, mask_condition),
                                     self._build_histogram(
                                         self.get_dataset(target, copy=False), mask_condition),
                                     name=target,
                                     xlabel=ax.get_xlabel(),
                                     ylabel=comparison_options.ylabel,
                                     mode=comparison_options.resolve(component, 'mode'),
                                     plot_options=plot_options,
                                     show_error=comparison_show_error,
                                     xerr=reference_data.xerr,
                                     error_format=NOTSET if error_format is None else error_format,
                                     error_styles=component.error_styles,
                                     ypad=comparison_options.ypad)
            if comparison_options.ylim is not None:
                ax_ratio.set_ylim(comparison_options.ylim)
            ax.set(xlabel=None)
            ax.tick_params(axis="x", labelbottom=False)

        if self.annotation:
            kwargs = combine_dict(self.get_target_styles('annotate'), self.annotation)
            ax.annotate(**kwargs)

        if comparison_options is not None:
            return ax, ax_ratio

        return ax

    @classmethod
    def from_roofit_data(cls, data:"ROOT.RooDataSet",
                         pdf:Optional["ROOT.RooAbsPdf"]=None,
                         observable:Optional["ROOT.RooRealVar"]=None,
                         bin_range:Optional[list]=None,
                         bin_error:bool=True,
                         nbins_data:Optional[int]=None,
                         nbins_pdf:Optional[int]=1000,
                         mask_condition:Optional[Union[Sequence[float], Callable]]=None,
                         **kwargs):
        from quickstats.utils.roofit_utils import export_hist_data
        hist_data = export_hist_data(data, pdf,
                                     observable=observable,
                                     bin_range=bin_range,
                                     bin_error=bin_error,
                                     nbins_data=nbins_data,
                                     nbins_pdf=nbins_pdf)
        plotter = cls(hist_data, **kwargs)
        return plotter

    @classmethod
    def from_dataframes(cls, collective_df:dict[str, "pandas.DataFrame"],
                        observable:str, weight:Optional[Union[float, str]]=None,
                        bin_range:Optional[Union[list, tuple]]=None,
                        nbins:int=10, normalize:bool=True,
                        x_scale:Optional[float]=None,
                        error_mode:str="auto", **kwargs):
        from quickstats.maths.statistics import get_hist_data
        data = {}
        for key, df in collective_df.items():
            x = df[observable].values
            if x_scale is not None:
                x = x * x_scale
            if weight is None:
                weights = None
            elif isinstance(weight, numbers.Number):
                weights = np.full(shape=len(df.index), fill_value=weight)
            else:
                weights = df[weight].values
            hist_data = get_hist_data(x, weights, normalize=normalize,
                                      bin_range=bin_range, bins=nbins,
                                      error_mode=error_mode)
            data[key] = hist_data
        plotter = cls(data, **kwargs)
        return plotter
