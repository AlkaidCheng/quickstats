from typing import Optional, Union
import numbers

import numpy as np

from quickstats import DescriptiveEnum
from quickstats.core import mappings as mp
from quickstats.utils.common_utils import combine_dict

from .core import ErrorDisplayFormat
from .abstract_plot import AbstractPlot
from .core import DataFormat, as_instance_of
from .template import suggest_markersize, centralize_axis

class PdfPlotType(DescriptiveEnum):
    """The artist a distribution is drawn with."""
    ERRORBAR = (0, "Draw the distribution as points with error bars")
    HIST     = (1, "Draw the distribution as histogram bars")

class PdfDistributionPlot(AbstractPlot):
    r"""
    Plot one or more binned distributions on a shared x axis, each as
    points with error bars or as histogram bars.

    An x range can be blinded: a curve drawn without error data keeps
    a dashed segment across the blinded range, with its own legend
    entry, as do histogram bars, which turn half-transparent there,
    while a dataset drawn with error bars simply skips the blinded
    bins. A comparison panel below the main axes shows the ratio or
    difference of two datasets. In the typical use case a fitted pdf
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

    The signal region blinded, with its own legend labels::

        plot = PdfDistributionPlot(
            {'data': {'x': x, 'y': np.exp(-x / 3) * 100}},
            label_map={'data': 'Sideband data',
                       'data.blind': 'Blinded region'})
        ax = plot.draw(blind_range=[4, 6])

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
        is a dict of arrays: ``'x'`` and ``'y'``, plus optional error
        arrays — symmetric ``'xerr'`` / ``'yerr'``, or asymmetric
        ``'xerrlo'`` / ``'xerrhi'`` and ``'yerrlo'`` / ``'yerrhi'``.
    plot_options : dict, optional
        Artist options by dataset name, merged over that dataset's
        styles at draw time, e.g. ``{'fit': {'linestyle': '--'}}``.
        An entry naming no loaded dataset is kept and applies whenever
        a dataset of that name is drawn.
    color_map : dict, optional
        Colors by dataset name; unmapped datasets take the next color
        from the color cycle.
    label_map : dict, optional
        Legend labels by dataset name (default: the name itself). An
        entry like ``'data.blind'`` labels the blind segment of the
        dataset ``'data'``, defaulting to the dataset label with
        " (blind)" appended.
    color_cycle : str or list or Colormap, optional
        The color cycle for datasets without a mapped color: a
        colormap name, a Colormap instance, or a list of colors.
    styles : dict or str, optional
        Style overrides. The points take the ``errorbar`` entry, a
        curve drawn without error data ``plot``, histogram bars
        ``bar``, and the 'fill' / 'shade' error bands
        ``fill_between``; each can be scoped to one dataset
        (``'data.errorbar'``, ``'fit.plot'``). The blind segment
        takes ``'blind.plot'`` for its line (dashed by default) and
        ``'blind.bar'`` for its bars (half-transparent by default),
        also per dataset (``'data.blind.plot'``). The comparison panel's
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
        (ratio) or 0 (difference); the panel and its options are
        documented in :doc:`/plotting/comparison-options`.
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

    parse_dataset = staticmethod(as_instance_of(dict))
    DATA_FORMAT = DataFormat.MAPPING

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
        # the blind segment's overrides, merged over the resolved sideband
        # options at the draw site
        'blind.plot': {
            'linestyle': '--'
        },
        'blind.bar': {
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
        self.colors = {}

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

    def get_error_data(self, data):
        xerr = data.get('xerr', None)
        yerr = data.get('yerr', None)
        xerrlo = data.get('xerrlo', None)
        yerrlo = data.get('yerrlo', None)
        xerrhi = data.get('xerrhi', None)
        yerrhi = data.get('yerrhi', None)
        if all(err is None for err in [xerr, yerr, xerrlo, yerrlo, xerrhi, yerrhi]):
            return {"xerr": None, "yerr": None}
        if (xerr is not None) and ((xerrlo is not None) or (xerrhi is not None)):
            raise ValueError("invalid data: received both \"xerr\" and \"xerrlo\"/\"xerrhi\" attributes")
        if (yerr is not None) and ((yerrlo is not None) or (yerrhi is not None)):
            raise ValueError("invalid data: received both \"yerr\" and \"yerrlo\"/\"yerrhi\" attributes")
        error_data = {}
        if xerr is not None:
            error_data['xerr'] = np.array(xerr)
        elif ((xerrlo is not None) or (xerrhi is not None)):
            error_data['xerr'] = (np.array(xerrlo), np.array(xerrhi))
        else:
            error_data['xerr'] = None
        if yerr is not None:
            error_data['yerr'] = np.array(yerr)
        elif ((yerrlo is not None) or (yerrhi is not None)):
            error_data['yerr'] = (np.array(yerrlo), np.array(yerrhi))
        else:
            error_data['yerr'] = None
        return error_data

    def _get_selected_err(self, err, mask):
        if err is None:
            return None
        elif isinstance(err, tuple):
            new_err = []
            for err_i in err:
                new_err.append(err_i[mask])
            return tuple(new_err)
        else:
            return err[mask]

    def draw_single_data(self, ax, data, label:str, label_blind:Optional[str]=None,
                         blind_range:Optional[list[float]]=None,
                         plot_options:Optional[dict]=None, show_error:bool=True,
                         error_format:Union[ErrorDisplayFormat, str]="errorbar",
                         error_styles:Optional[dict]=None,
                         plot_type:Union[PdfPlotType, str]="errorbar",
                         name:Optional[str]=None):
        plot_type = PdfPlotType.parse(plot_type)
        pdata = self.process_data(data, blind_range=blind_range)
        has_errorbar = not ((pdata['xerr'] is None) and (pdata['yerr'] is None))
        draw_blind = blind_range is not None
        if plot_type == PdfPlotType.HIST:
            # a histogram is drawn as bars and does not use the error data
            x = pdata['x']
            y = pdata['y']
            # a single bin has no np.diff; fall back to a unit bar width
            width = np.diff(x)[0] if len(x) > 1 else 1.0
            combined_options = combine_dict(self.get_target_styles('bar', name), plot_options)
            # width/align assigned on the copy so a user 'width'/'align' in
            # the bar styles cannot collide with a splatted literal
            combined_options.setdefault('width', width)
            combined_options.setdefault('align', 'center')
            combined_options.setdefault('label', label)
            if draw_blind:
                # take one color off the cycle for both regions: an empty bar
                # draw would otherwise consume a color of its own
                if 'color' not in combined_options:
                    combined_options['color'] = ax._get_patches_for_fill.get_next_color()
                handle_sideband = ax.bar(x[pdata['sideband']], y[pdata['sideband']],
                                         **combined_options)
                blind_domain = 'blind' if name is None else f'{name}.blind'
                combined_options.update(
                    self.get_target_styles('bar', blind_domain, merge=False))
                if label_blind is None:
                    combined_options['label'] = f"{label} (blind)"
                else:
                    combined_options['label'] = label_blind
                handle_blind = ax.bar(x[pdata['blind']], y[pdata['blind']],
                                      **combined_options)
                handle = (handle_sideband, handle_blind)
            else:
                handle = ax.bar(x, y, **combined_options)
        elif plot_type == PdfPlotType.ERRORBAR:
            if not has_errorbar:
                combined_options = combine_dict(self.get_target_styles('plot', name), plot_options)
                combined_options.setdefault('label', label)
                if draw_blind:
                    # draw sideband low
                    handle_sblo = ax.plot(pdata['x'][pdata['sideband_lo']],
                                          pdata['y'][pdata['sideband_lo']],
                                          **combined_options)
                    # avoid going through internal color cycle for the three regions
                    combined_options['color'] = handle_sblo[0].get_color()
                    # draw sideband high
                    ax.plot(pdata['x'][pdata['sideband_hi']],
                            pdata['y'][pdata['sideband_hi']],
                            **combined_options)
                    blind_domain = 'blind' if name is None else f'{name}.blind'
                    combined_options.update(
                        self.get_target_styles('plot', blind_domain, merge=False))
                    if label_blind is None:
                        combined_options['label'] = f"{label} (blind)"
                    else:
                        combined_options['label'] = label_blind
                    # bridge the blind region to whichever sidebands exist so the
                    # dashed line stays continuous; guard against an empty sideband
                    # (a blind range at or beyond an edge of the data)
                    x_blind = list(pdata['x'][pdata['blind']])
                    y_blind = list(pdata['y'][pdata['blind']])
                    x_lo, y_lo = pdata['x'][pdata['sideband_lo']], pdata['y'][pdata['sideband_lo']]
                    x_hi, y_hi = pdata['x'][pdata['sideband_hi']], pdata['y'][pdata['sideband_hi']]
                    if len(x_lo):
                        x_blind = [x_lo[-1]] + x_blind
                        y_blind = [y_lo[-1]] + y_blind
                    if len(x_hi):
                        x_blind = x_blind + [x_hi[0]]
                        y_blind = y_blind + [y_hi[0]]
                    handle_blind = ax.plot(x_blind, y_blind, **combined_options)
                    handle = (handle_sblo[0], handle_blind[0])
                else:
                    handle = ax.plot(pdata['x'], pdata['y'], **combined_options)
                    handle = handle[0]
            else:
                combined_options = combine_dict(plot_options, {"label": label})
                if draw_blind:
                    x = pdata['x'][pdata['sideband']]
                    y = pdata['y'][pdata['sideband']]
                    xerr = self._get_selected_err(pdata['xerr'], pdata['sideband'])
                    yerr = self._get_selected_err(pdata['yerr'], pdata['sideband'])
                else:
                    x = pdata['x']
                    y = pdata['y']
                    xerr = pdata['xerr']
                    yerr = pdata['yerr']
                if not show_error:
                    error_format = None
                y_nonzero = np.where(y != 0)
                x, y = x[y_nonzero], y[y_nonzero]
                if (xerr is not None):
                    if isinstance(xerr, tuple):
                        xerr = (xerr[0][y_nonzero], xerr[1][y_nonzero])
                    else:
                        xerr = xerr[y_nonzero]
                if (yerr is not None):
                    if isinstance(yerr, tuple):
                        yerr = (yerr[0][y_nonzero], yerr[1][y_nonzero])
                    else:
                        yerr = yerr[y_nonzero]
                handle = self._draw_data(ax, x, y, xerr, yerr,
                                         name=name,
                                         plot_options=combined_options,
                                         error_format=error_format,
                                         error_styles=error_styles,
                                         nbins=len(pdata['x']))
        else:
            # PdfPlotType.parse maps None to None
            raise ValueError(f"invalid plot_type: {plot_type}")
        return handle

    def process_data(self, data, blind_range:Optional[list[float]]=None):
        processed_data = {}
        processed_data['x'] = data['x']
        processed_data['y'] = data['y']
        error_data = self.get_error_data(data)
        processed_data['xerr'] = error_data['xerr']
        processed_data['yerr'] = error_data['yerr']
        if blind_range is not None:
            x = processed_data['x']
            blind_min = blind_range[0]
            blind_max = blind_range[1]
            sideband_lo = (x <= blind_min)
            sideband_hi = (x >= blind_max)
            blind = (x > blind_min) & (x < blind_max)
            processed_data['sideband_lo'] = sideband_lo
            processed_data['sideband_hi'] = sideband_hi
            processed_data['blind'] = blind
            processed_data['sideband'] = ~blind
        return processed_data

    def _draw_data(self, ax, x:np.ndarray, y:np.ndarray,
                   xerr:Optional[np.ndarray]=None,
                   yerr:Optional[np.ndarray]=None,
                   plot_options:Optional[dict]=None,
                   error_format:Optional[Union[ErrorDisplayFormat, str]]="errorbar",
                   error_styles:Optional[dict]=None,
                   nbins:Optional[int]=None,
                   name:Optional[str]=None):
        combined_options = combine_dict(self.get_target_styles('errorbar', name), plot_options)
        # resolve the markersize suggestion only after the styles merge so that
        # a user-specified markersize (per-dataset options or styles['errorbar'])
        # takes precedence over the suggestion
        if combined_options.get('markersize', None) is None:
            if nbins is None:
                nbins = len(x)
            combined_options['markersize'] = suggest_markersize(nbins)
        if error_format is None:
            combined_options['elinewidth'] = 0
            combined_options['capsize'] = 0
            combined_options['capthick'] = 0
            handle = ax.errorbar(x, y, xerr=xerr, yerr=yerr,
                                 **combined_options)
        elif (error_format == ErrorDisplayFormat.ERRORBAR):
            # combined_options is already a private copy: concat merges the
            # error styles over it without deep-copying the whole dict again
            combined_options = mp.concat((combined_options, error_styles))
            handle = ax.errorbar(x, y, xerr=xerr, yerr=yerr,
                                 **combined_options)
        elif (error_format == ErrorDisplayFormat.FILL):
            combined_options['elinewidth'] = 0
            combined_options['capsize'] = 0
            combined_options['capthick'] = 0
            handle = ax.errorbar(x, y, xerr=xerr, yerr=yerr,
                                 **combined_options)
            fill_options = combine_dict(self.get_target_styles('fill_between', name), error_styles)
            if "zorder" not in fill_options:
                fill_options["zorder"] = 5
            if yerr is not None:
                # yerr is either a symmetric array or an (lower, upper) tuple;
                # indexing [0]/[1] on a symmetric array takes two scalars and
                # crashes when the y!=0 filter leaves it empty, so split it here
                if isinstance(yerr, tuple):
                    yerr_lo, yerr_hi = yerr
                else:
                    yerr_lo = yerr_hi = yerr
                handle_fill = ax.fill_between(x, y - yerr_lo, y + yerr_hi,
                                              **fill_options)
                # combine band and points into a single legend entry
                # (fill first so the marker/line draws on top in the legend)
                handle = (handle_fill, handle)
        elif (error_format == ErrorDisplayFormat.SHADE):
            # shade the error range in each bin as a bar around the point
            combined_options['elinewidth'] = 0
            combined_options['capsize'] = 0
            combined_options['capthick'] = 0
            handle = ax.errorbar(x, y, xerr=xerr, yerr=yerr,
                                 **combined_options)
            bar_options = combine_dict(self.get_target_styles('fill_between', name), error_styles)
            bar_options.setdefault('zorder', 5)
            if yerr is not None:
                if isinstance(yerr, tuple):
                    yerr_lo, yerr_hi = yerr
                else:
                    yerr_lo = yerr_hi = yerr
                width = np.diff(x)[0] if len(x) > 1 else 1.0
                bar_options.setdefault('width', width)
                handle_shade = ax.bar(x, yerr_lo + yerr_hi,
                                      bottom=y - yerr_lo, **bar_options)
                handle = (handle_shade, handle)
        else:
            raise RuntimeError(f"unknown error display format: {error_format}")
        return handle

    def draw_comparison(self, ax, reference_data, target_data,
                        xlabel:Optional[str]=None,
                        ylabel:Optional[str]=None, mode:str="ratio",
                        plot_options:Optional[dict]=None, show_error:bool=True,
                        blind_range:Optional[list[float]]=None,
                        error_format:Union[ErrorDisplayFormat, str]="errorbar",
                        error_styles:Optional[dict]=None,
                        name:Optional[str]=None):
        """Draw a target/reference comparison onto `ax` — `mode` 'ratio'
        or 'diff'/'difference' — and return the drawn handle; pass the
        target's dataset name as `name` so the drawn points take that
        dataset's styles and colors."""
        pdata_ref = self.process_data(reference_data, blind_range=blind_range)
        pdata_tgt = self.process_data(target_data, blind_range=blind_range)
        if not np.allclose(pdata_tgt['x'], pdata_ref['x']):
            raise RuntimeError("cannot compare two distributions with different binnings")
        pdata_comp = {}
        pdata_comp['x'] = pdata_ref['x']
        pdata_comp['yerr'] = 0
        pdata_comp['xerr'] = pdata_ref['xerr']
        if pdata_ref['yerr'] is None:
            if isinstance(pdata_tgt['yerr'], tuple):
                yerr_ref = (np.zeros(pdata_ref['y'].shape), np.zeros(pdata_ref['y'].shape))
            else:
                yerr_ref = np.zeros(pdata_ref['y'].shape)
        else:
             yerr_ref = pdata_ref['yerr']
        if pdata_tgt['yerr'] is None:
            if isinstance(pdata_ref['yerr'], tuple):
                yerr_tgt = (np.zeros(pdata_tgt['y'].shape), np.zeros(pdata_tgt['y'].shape))
            else:
                yerr_tgt = np.zeros(pdata_tgt['y'].shape)
        else:
             yerr_tgt = pdata_tgt['yerr']
        if mode == "ratio":
            vmode = 0
        elif mode in ["diff", "difference"]:
            vmode = 1
        else:
            raise ValueError(f"unsupported mode \"{mode}\", choose between \"ratio\" and \"difference\"")
        valid_mask = (pdata_tgt['y'] > 0) & (pdata_ref['y'] > 0)
        if vmode == 0:
            pdata_comp['y'] = pdata_tgt['y'] / pdata_ref['y']
            if isinstance(yerr_ref, tuple):
                errlo = np.sqrt((yerr_ref[0]/pdata_ref['y'])**2 + (yerr_tgt[0]/pdata_tgt['y'])**2)
                errhi = np.sqrt((yerr_ref[1]/pdata_ref['y'])**2 + (yerr_tgt[1]/pdata_tgt['y'])**2)
                pdata_comp['yerr'] = (errlo, errhi)
            else:
                pdata_comp['yerr'] = np.sqrt((yerr_ref/pdata_ref['y'])**2 + (yerr_tgt/pdata_tgt['y'])**2)
        elif vmode == 1:
            pdata_comp['y'] = pdata_tgt['y'] - pdata_ref['y']
            if isinstance(yerr_ref, tuple):
                errlo = np.sqrt(yerr_ref[0]**2 + yerr_tgt[0]**2)
                errhi = np.sqrt(yerr_ref[1]**2 + yerr_tgt[1]**2)
                pdata_comp['yerr'] = (errlo, errhi)
            else:
                pdata_comp['yerr'] = np.sqrt(yerr_ref**2 + yerr_tgt**2)

        combined_options = combine_dict(plot_options)

        draw_blind = blind_range is not None
        if draw_blind:
            valid_mask &= pdata_ref['sideband']
        if not valid_mask.any():
            raise ValueError(
                'no bins to compare: the reference and target share no bins '
                'with positive values on both sides'
            )
        x = pdata_comp['x'][valid_mask]
        y = pdata_comp['y'][valid_mask]
        xerr = self._get_selected_err(pdata_comp['xerr'], valid_mask)
        yerr = self._get_selected_err(pdata_comp['yerr'], valid_mask)

        if not show_error:
            error_format = None
        handle = self._draw_data(ax, x, y, xerr, yerr,
                                 plot_options=combined_options,
                                 error_format=error_format,
                                 error_styles=error_styles,
                                 nbins=len(pdata_comp['x']),
                                 name=name)

        ylim = list(ax.get_ylim())
        if ylim[0] > np.min(y):
            ylim[0] = np.min(y)
        if ylim[1] < np.max(y):
            ylim[1] = np.max(y)
        ax.set_ylim(ylim)

        if vmode == 0:
            centralize_axis(ax, which="y", ref_value=1)
            if self.get_target_config('draw_reference_line', 'comparison'):
                ax.axhline(1, **self.get_target_styles('reference_line'))
        elif vmode == 1:
            centralize_axis(ax, which="y", ref_value=0)
            if self.get_target_config('draw_reference_line', 'comparison'):
                ax.axhline(0, **self.get_target_styles('reference_line'))
        if ylabel is None:
            if vmode == 0:
                ylabel = "Fit / Data"
            elif vmode == 1:
                ylabel = "Fit - Data"
        self.draw_axis_components(
            ax, xlabel=xlabel, ylabel=ylabel,
            combined_styles=self.get_target_styles(target='comparison'),
        )
        return handle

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
             datasets:Optional[list[str]]=None,
             logx:bool=False, logy:bool=False,
             blind_range:Optional[list[float]]=None,
             show_error:bool=True,
             plot_type:Union[PdfPlotType, str]='errorbar',
             comparison_options:Optional[Union[dict, list[dict]]]=None,
             xmin:Optional[float]=None, xmax:Optional[float]=None,
             ymin:Optional[float]=None, ymax:Optional[float]=None,
             ypad:Optional[float]=None,
             legend_order:Optional[list[str]]=None):
        """Draw the selected datasets (all by default), with optional
        blinding and comparison panels.

        Parameters
        ----------
        xlabel, ylabel : Optional[str], default None
            Axis labels of the main panel.
        datasets : Optional[list[str]], default None
            Datasets to draw, by name (default: all loaded datasets).
        logx, logy : bool, default False
            Use a logarithmic x/y-axis.
        blind_range : Optional[list[float]], default None
            A ``[min, max]`` range of x blinded on every dataset drawn.
        show_error : bool, default True
            Draw the error decoration of each dataset.
        plot_type : PdfPlotType or str, default 'errorbar'
            Draw the distributions as points with error bars
            ('errorbar') or as histogram bars ('hist').
        comparison_options : Optional[Union[dict, list[dict]]], default None
            The comparison panel::

                {'components': {'reference': 'data', 'target': 'fit',
                                'error_styles': {'alpha': 0.3}},
                 'ylabel': 'Fit / Data'}

            A list is read as the panel's components, so
            ``[{'reference': 'data', 'target': 'fit'}]`` is the panel with
            everything else left at its default.
            A component's options default from the target dataset's; its
            error options come from :meth:`set_error_options` on the
            target, and an explicit ``'error_format': None`` draws it
            without error decoration. The full syntax, with examples, is
            documented in :doc:`/plotting/comparison-options`.
        xmin, xmax, ymin, ymax : Optional[float], default None
            Axis range of the main panel.
        ypad : Optional[float], default None
            Upper y-padding fraction of the main panel.
        legend_order : Optional[list[str]], default None
            Legend entry names, taken verbatim; defaults to the drawn
            datasets with each blind entry appended as it is drawn.

        Returns
        -------
        matplotlib.axes.Axes or (Axes, Axes)
            The main axes, or (main, ratio) axes when
            `comparison_options` is given.
        """
        plot_type = PdfPlotType.parse(plot_type)
        datasets = self.resolve_datasets(datasets)
        if comparison_options is not None:
            ax, ax_ratio = self.draw_frame(frametype='ratio', logx=logx, logy=logy)
        else:
            ax = self.draw_frame(frametype='single', logx=logx, logy=logy)
            ax_ratio = None

        # a caller's order is verbatim; the default is the drawn datasets
        # with each blind entry appended as it is drawn
        if legend_order is not None:
            self.legend_order = list(legend_order)
        default_order = list(datasets)
        for name in datasets:
            data = self.get_dataset(name, copy=False)
            label = self.get_target_label(name) or name
            # the blind segment's label is the dataset-scoped 'blind' entry
            label_blind = self.get_target_label('blind', name)
            plot_options = self.plot_options.get(name, {})
            if (name not in self.error_options) or \
               (self.error_options[name]["display_format"] is None):
                error_format = None
                error_styles = None
            else:
                error_format = self.error_options[name]["display_format"]
                error_styles = self.error_options[name]["styles"]
            handle = self.draw_single_data(ax, data, label,
                                           label_blind=label_blind,
                                           blind_range=blind_range,
                                           plot_options=plot_options,
                                           show_error=show_error,
                                           error_format=error_format,
                                           error_styles=error_styles,
                                           plot_type=plot_type,
                                           name=name)
            # a plain tuple handle groups several artists into one drawn entity:
            # a (fill, errorbar) band+points, or the blind (sideband, blind) line
            # pair. Its last element is the color-bearing artist. The exact
            # type check excludes a bare errorbar handle (ErrorbarContainer
            # subclasses tuple).
            is_pair = type(handle) is tuple
            main_handle = handle[-1] if is_pair else handle
            if plot_type == PdfPlotType.HIST:
                # a BarContainer: the visible color is the first bar's
                # facecolor, from whichever region of a blind pair has bars
                containers = handle if is_pair else (handle,)
                drawn = next((c for c in containers if len(c)), None)
                self.colors[name] = drawn[0].get_facecolor() if drawn is not None else None
            elif not main_handle.get_children():
                self.colors[name] = main_handle.get_color()
            else:
                self.colors[name] = main_handle[0].get_color()
            # the blind draw returns a (sideband, blind) pair — plain lines (a
            # tuple whose main handle has no child artists) or bar containers —
            # which becomes two legend entries: the main entry and a separate
            # "(blind)" one. Every other tuple handle (fill + errorbar) is a
            # single combined entry.
            blind_pair = is_pair and (plot_type == PdfPlotType.HIST
                                      or not main_handle.get_children())
            if blind_pair:
                blind_name = f"{name}_blind"
                default_order.append(blind_name)
                self.update_legend_handles({name: handle[0], blind_name: handle[1]})
            else:
                self.update_legend_handles({name: handle})

        if legend_order is None:
            self.legend_order = default_order

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel)
        self.set_axis_range(ax, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, ypad=ypad)
        # render any framework-registered artists (add_hline, ...) on every panel
        self.finalize()
        self.draw_legend(ax)

        if comparison_options is not None:
            if isinstance(comparison_options, list):
                comparison_options = {'components': comparison_options}
            else:
                comparison_options = dict(comparison_options)
            if 'components' not in comparison_options:
                raise ValueError(
                    "comparison_options is missing the 'components' key: a "
                    "component is {'reference': <dataset>, "
                    "'target': <dataset>, ...} (see "
                    "docs/plotting/comparison-options)"
                )
            components = comparison_options.pop('components')
            if not isinstance(components, list):
                components = [components]
            default_mode = comparison_options.pop('mode', 'ratio')
            ylabel = comparison_options.pop('ylabel', None)
            for options in components:
                reference = options['reference']
                target    = options['target']
                mode      = options.get('mode', default_mode)
                styles    = options.get('styles', {})
                plot_options = self.plot_options.get(target, {})
                plot_options = combine_dict(plot_options, styles)
                if ('color' not in plot_options) and (target in self.colors):
                    plot_options['color'] = self.colors[target]
                # the component's own error options; anything not given on
                # the component defaults from the target's error options
                target_error_options = self.error_options.get(target, {})
                if 'error_format' in options:
                    error_format = options['error_format']
                    if error_format is not None:
                        error_format = ErrorDisplayFormat.parse(error_format)
                else:
                    error_format = target_error_options.get("display_format")
                if error_format is None:
                    error_styles = None
                else:
                    error_styles = combine_dict(target_error_options.get("styles"),
                                                options.get('error_styles'))
                comparison_show_error = options.get('show_error', None)
                if comparison_show_error is None:
                    comparison_show_error = show_error
                self.draw_comparison(ax_ratio,
                                     self.get_dataset(reference, copy=False),
                                     self.get_dataset(target, copy=False),
                                     name=target,
                                     xlabel=ax.get_xlabel(),
                                     ylabel=ylabel, mode=mode,
                                     plot_options=plot_options,
                                     show_error=comparison_show_error,
                                     error_format=error_format,
                                     error_styles=error_styles,
                                     blind_range=blind_range)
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
                         blind_range:Optional[list[float]]=None,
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
