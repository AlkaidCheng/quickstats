from typing import Optional, Union, Dict, Tuple, List, Any, TypeVar

import numpy as np
from numpy.typing import NDArray
from matplotlib.artist import Artist
from matplotlib.axes import Axes

from quickstats.core import mappings as mp 
from quickstats.maths.numerics import get_subsequences
from quickstats.concepts import Histogram1D, StackedHistogram
from .abstract_plot import AbstractPlot
from .template import get_artist_colors, is_transparent_color, remake_handles
from .core import PlotFormat, ErrorDisplayFormat

# Type aliases for better readability
NumericArray = NDArray[np.float64]
HistogramType = TypeVar('HistogramType', Histogram1D, StackedHistogram)
ErrorType = Optional[Union[Tuple[NumericArray, NumericArray], NumericArray]]

def validate_arrays(y1: NumericArray, y2: NumericArray) -> None:
    """
    Validate if two arrays are consistent by checking their values match.

    Parameters
    ----------
    y1 : NumericArray
        First array to compare
    y2 : NumericArray
        Second array to compare

    Raises
    ------
    ValueError
        If arrays have different shapes or values don't match
    """
    if y1.shape != y2.shape:
        raise ValueError(f"Arrays have different shapes: {y1.shape} vs {y2.shape}")
    
    if not np.allclose(y1, y2):
        raise ValueError(
            "Histogram bin values do not match the supplied weights. Please check your inputs."
        )

def apply_mask_to_error(
    error: ErrorType,
    mask: np.ndarray,
) -> ErrorType:
    """
    Apply boolean mask to error data.

    Parameters
    ----------
    error : ErrorType
        Error data as either tuple of arrays or single array
    mask : NumericArray
        Boolean mask to apply

    Returns
    -------
    ErrorType
        Masked error data or None if no error data provided
    """
    if error is None:
        return None
    
    try:
        if isinstance(error, tuple):
            return error[0][mask], error[1][mask]
        return error[mask]
    except IndexError as e:
        raise ValueError(f"Error array shape doesn't match mask shape: {e}") from e

def has_color_specification(styles: Dict[str, Any]) -> bool:
    """
    Check if style dictionary contains color-related options.

    Parameters
    ----------
    styles : Dict[str, Any]
        Dictionary of style options

    Returns
    -------
    bool
        True if any color option present
    """
    return bool(styles.keys() & {'color', 'facecolor', 'edgecolor', 'colors'})

class HistogramPlot(AbstractPlot):
    """
    Enhanced histogram plotting class with support for various styles and error displays.
    """

    COLOR_CYCLE = "atlas_hdbs"

    STYLES = {
        "hist": {
            "histtype": "step",
            "linestyle": "-",
            "linewidth": 2,
        },
        "errorbar": {
            "marker": "o",
            "markersize": 10,
            "linestyle": "none",
            "linewidth": 0,
            "elinewidth": 2,
            "capsize": 0,
            "capthick": 0,
        },
        "fill_between": {
            "alpha": 0.5,
            "color": "gray",
        },
        "bar": {
            "linewidth": 0,
            "alpha": 0.5,
            "color": "gray",
        },
    }

    CONFIG = {
        "show_xerr": False,
        "error_on_top": True,
        "inherit_color": True,
        "combine_stacked_error": False,
        "box_legend_handle": False,
        "isolate_error_legend": False,
    }

    def draw_hist(
        self,
        ax: Axes,
        histogram: HistogramType,
        styles: Optional[Dict[str, Any]] = None,
    ) -> List[Artist]:
        """
        Draw histogram on given axis.

        Parameters
        ----------
        ax : Axes
            Matplotlib axes to draw on
        histogram : HistogramType
            Histogram data to plot
        styles : Optional[Dict[str, Any]], optional
            Additional style options, by default None

        Returns
        -------
        List[Artist]
            Handles for drawn histogram elements

        Raises
        ------
        TypeError
            If histogram type is unsupported
        ValueError
            If histogram data is invalid
        """
        styles = mp.concat((self.styles["hist"], styles), copy=True)

        try:
            if isinstance(histogram, Histogram1D):
                n, _, patches = ax.hist(
                    histogram.bin_centers,
                    weights=histogram.bin_content,
                    bins=histogram.bin_edges,
                    **styles,
                )
                handles = [patches]
                validate_arrays(n, histogram.bin_content)
                
            elif isinstance(histogram, StackedHistogram):
                x = [h.bin_centers for h in histogram.histograms.values()]
                y = [h.bin_content for h in histogram.histograms.values()]
                n, _, patches = ax.hist(
                    x,
                    weights=y,
                    bins=histogram.bin_edges,
                    stacked=True,
                    **styles,
                )
                handles = list(patches)
                
                y_base = 0.
                for n_i, y_i in zip(n, y):
                    validate_arrays(n_i - y_base, y_i)
                    y_base += y_i
                    
            else:
                raise TypeError(f"Unsupported histogram type: {type(histogram)}")
                
            return handles
            
        except Exception as e:
            raise ValueError(f"Failed to draw histogram: {str(e)}") from e

    def draw_errorbar(
        self,
        ax: Axes,
        histogram: HistogramType,
        styles: Optional[Dict[str, Any]] = None,
        with_error: bool = True,
    ) -> Artist:
        """
        Draw error bars for histogram data.

        Parameters
        ----------
        ax : Axes
            Matplotlib axes to draw on
        histogram : HistogramType
            Histogram data to plot
        styles : Optional[Dict[str, Any]], optional
            Additional style options, by default None
        with_error : bool, optional
            Whether to display error bars, by default True

        Returns
        -------
        Artist
            Handle for error bar plot

        Raises
        ------
        ValueError
            If error bar plotting fails
        """
        styles = mp.concat((self.styles["errorbar"], styles))
        x = histogram.bin_centers
        y = histogram.bin_content

        xerr = None
        yerr = None
        
        if with_error:
            xerr = histogram.bin_widths / 2 if self.config['show_xerr'] else None
            yerr = histogram.bin_errors

        if histogram.is_masked():
            mask = ~histogram.bin_mask
            x = x[mask]
            y = y[mask]
            xerr = apply_mask_to_error(xerr, mask)
            yerr = apply_mask_to_error(yerr, mask)

        try:
            return ax.errorbar(x, y, xerr=xerr, yerr=yerr, **styles)
        except Exception as e:
            raise ValueError(f"Failed to draw error bars: {str(e)}") from e

    def draw_filled_error(
        self,
        ax: Axes,
        histogram: HistogramType,
        styles: Optional[Dict[str, Any]] = None,
    ) -> Artist:
        """
        Draw filled error regions on plot.

        Parameters
        ----------
        ax : Axes
            Matplotlib axes to draw on
        histogram : HistogramType
            Histogram data to plot
        styles : Optional[Dict[str, Any]], optional
            Additional style options, by default None

        Returns
        -------
        Artist
            Handle for filled error region

        Raises
        ------
        RuntimeError
            If histogram is fully masked
        ValueError
            If filled error drawing fails
        """
        styles = mp.concat((self.styles['fill_between'], styles), copy=True)
        x = histogram.bin_centers
        rel_yerr = histogram.rel_bin_errors
        
        if rel_yerr is None:
            rel_yerr = (histogram.bin_content, histogram.bin_content)
            styles['color'] = 'none'
            styles.pop('facecolor', None)
            styles.pop('edgecolor', None)

        try:
            handle = None
            if histogram.is_masked():
                # handle cases where data is not continuous
                indices = np.arange(len(x))
                mask = ~histogram.bin_mask
                section_indices = get_subsequences(indices, mask, min_length=2)
                
                if not len(section_indices):
                    raise RuntimeError('Histogram is fully masked, nothing to draw')
                    
                for indices in section_indices:
                    mask = np.full(x.shape, False)
                    mask[indices] = True
                    x_i = x[mask]
                    rel_yerr_i = apply_mask_to_error(rel_yerr, mask)
                    
                    # Extend to edge
                    x_i[0] = histogram.bin_edges[indices[0]]
                    x_i[-1] = histogram.bin_edges[indices[-1] + 1]
                    
                    if (handle is not None) and (not has_color_specification(styles)):
                        styles['color'] = handle.get_facecolors()[0]
                    
                    handle_i = ax.fill_between(x_i, rel_yerr_i[0], rel_yerr_i[1], **styles)
                    if handle is None:
                        handle = handle_i
            else:
                handle = ax.fill_between(x, rel_yerr[0], rel_yerr[1], **styles)
                
            return handle
            
        except Exception as e:
            raise ValueError(f"Failed to draw filled error: {str(e)}") from e

    def draw_shaded_error(
        self,
        ax: Axes,
        histogram: HistogramType,
        styles: Optional[Dict[str, Any]] = None,
    ) -> Artist:
        """
        Draw shaded error bars as bar plot.

        Parameters
        ----------
        ax : Axes
            Matplotlib axes to draw on
        histogram : HistogramType
            Histogram data to plot
        styles : Optional[Dict[str, Any]], optional
            Additional style options, by default None

        Returns
        -------
        Artist
            Handle for drawn bars

        Raises
        ------
        ValueError
            If error bar shading fails
        """
        styles = mp.concat((self.styles["bar"], styles), copy=True)
        x = histogram.bin_centers
        y = histogram.bin_content
        yerr = histogram.bin_errors

        if yerr is None:
            yerr = (np.zeros_like(y), np.zeros_like(y))
            styles["color"] = "none"
            styles.pop("facecolor", None)
            styles.pop("edgecolor", None)

        height = yerr[0] + yerr[1]
        bottom = y - yerr[0]
        widths = histogram.bin_widths

        try:
            return ax.bar(x, height=height, bottom=bottom, width=widths, **styles)
        except Exception as e:
            raise ValueError(f"Failed to draw shaded error: {str(e)}") from e

    def draw_histogram_data(
        self,
        ax: Axes,
        histogram: HistogramType,
        plot_format: Union[PlotFormat, str] = 'errorbar',
        error_format: Union[ErrorDisplayFormat, str] = 'errorbar',
        styles: Optional[Dict[str, Any]] = None,
        error_styles: Optional[Dict[str, Any]] = None,
        domain: str = 'main'
    ) -> Dict[str, Union[Artist, Tuple[Artist, Artist]]]:
        """
        Draw histogram data with specified plot and error formats.

        Parameters
        ----------
        ax : Axes
            Matplotlib axes to draw on
        histogram : HistogramType
            Histogram data to plot
        plot_format : Union[PlotFormat, str], optional
            Format for plotting histogram, by default 'errorbar'
        error_format : Union[ErrorDisplayFormat, str], optional
            Format for plotting error, by default 'errorbar'
        styles : Optional[Dict[str, Any]], optional
            Style options for plot, by default None
        error_styles : Optional[Dict[str, Any]], optional
            Style options for error representation, by default None
        domain : str, optional
            Domain name for legend labels, by default 'main'

        Returns
        -------
        Dict[str, Union[Artist, Tuple[Artist, Artist]]]
            Handles for plot and error elements

        Raises
        ------
        ValueError
            If plotting fails
        """
        styles = styles or {}
        error_styles = error_styles or {}
        plot_format = PlotFormat.parse(plot_format)
        error_format = ErrorDisplayFormat.parse(error_format)

        plot_handles: List[Artist] = []
        error_handles: List[Artist] = []

        try:
            if plot_format == PlotFormat.HIST:
                handles = self.draw_hist(ax, histogram, styles=styles)
                plot_handles.extend(handles)

            def custom_draw(
                histogram_current: HistogramType,
                styles_current: Dict[str, Any],
                error_styles_current: Dict[str, Any]
            ) -> None:
                if plot_format == PlotFormat.ERRORBAR:
                    with_error = error_format == ErrorDisplayFormat.ERRORBAR
                    handle = self.draw_errorbar(
                        ax,
                        histogram_current,
                        styles=styles_current,
                        with_error=with_error
                    )
                    plot_handles.append(handle)

                # inherit colors from plot handle
                # priority: edgecolor > facecolor
                if not has_color_specification(error_styles_current):
                    plot_handle = plot_handles[len(error_handles)]
                    
                    if plot_format == PlotFormat.HIST:
                        # take care of case histtype = 'step' or 'stepfilled'
                        plot_handle = plot_handle[0] if isinstance(plot_handle, list) else plot_handle
                        colors = get_artist_colors(plot_handle)
                        color = colors['edgecolor']
                        if is_transparent_color(color):
                            color = colors['facecolor']
                    elif plot_format == PlotFormat.ERRORBAR:
                        plot_handle = plot_handle[0]
                        colors = get_artist_colors(plot_handle)
                        color = colors['markeredgecolor']
                        if is_transparent_color(color):
                            color = colors['markerfacecolor']
                    else:
                        raise ValueError(f'Unsupported plot format: {plot_format}')

                    zorder = plot_handle.get_zorder()
                    if self.config['error_on_top']:
                        error_styles_current['zorder'] = zorder + 0.1
                    if self.config['inherit_color']:
                        error_styles_current['color'] = color

                if error_styles_current.get('color', None) is None:
                    error_styles_current.pop('color', None)

                if error_format == ErrorDisplayFormat.FILL:
                    handle = self.draw_filled_error(ax, histogram_current, styles=error_styles_current)
                    error_handles.append(handle)
                elif error_format == ErrorDisplayFormat.SHADE:
                    handle = self.draw_shaded_error(ax, histogram_current, styles=error_styles_current)
                    error_handles.append(handle)
                elif (error_format == ErrorDisplayFormat.ERRORBAR) and (plot_format != PlotFormat.ERRORBAR):
                    error_styles_current = mp.concat((error_styles_current, {'marker': 'none'}), copy=True)
                    handle = self.draw_errorbar(
                        ax,
                        histogram_current,
                        styles=error_styles_current,
                        with_error=True
                    )
                    error_handles.append(handle)

            combine_stacked_error = self.config['combine_stacked_error']
            # must draw error for individual histogram when plot with errorbar
            if plot_format == PlotFormat.ERRORBAR:
                combine_stacked_error = False

            if isinstance(histogram, Histogram1D) or \
               (isinstance(histogram, StackedHistogram) and combine_stacked_error):
                error_color = error_styles.get('color')
                # use artist default color when drawn
                if isinstance(error_color, list):
                    error_color = None
                error_label = error_styles.get('label')
                if isinstance(error_label, list):
                    error_label = self.label_map.get(f'{domain}.error', domain)
                error_styles = mp.concat(
                    (error_styles, {'color': error_color, 'label': error_label}),
                    copy=True
                )
                custom_draw(histogram, styles, error_styles)
            elif isinstance(histogram, StackedHistogram):
                def make_list(option: Any) -> List[Any]:
                    if option is None:
                        return [None] * histogram.count
                    if not isinstance(option, list):
                        return [option] * histogram.count
                    if len(option) != histogram.count:
                        raise ValueError(
                            f"Option list length ({len(option)}) does not match histogram count ({histogram.count})"
                        )
                    return option

                colors = make_list(styles.get('color', None))
                labels = make_list(styles.get('label', None))
                error_colors = make_list(error_styles.get('color', None))
                error_labels = make_list(error_styles.get('label', None))

                for i, (_, histogram_i) in enumerate(histogram.offset_histograms):
                    styles_i = mp.concat(
                        (styles, {'color': colors[i], 'label': labels[i]}),
                        copy=True
                    )
                    error_styles_i = mp.concat(
                        (error_styles, {'color': error_colors[i], 'label': error_labels[i]}),
                        copy=True
                    )
                    custom_draw(histogram_i, styles_i, error_styles_i)

            handles = {}
            # there should be one-to-one correspondence between plot handle and error handle
            # except when plotting stacked histograms but showing merged errors
            if isinstance(histogram, StackedHistogram) and combine_stacked_error:
                if len(plot_handles) != histogram.count or (len(error_handles) != 1 and histogram.has_errors()):
                    raise ValueError(
                        f"Mismatch in handle counts. Expected {histogram.count} plot handles "
                        f"and 1 error handle, got {len(plot_handles)} and {len(error_handles)}"
                    )
                for name, handle in zip(histogram.histograms.keys(), plot_handles):
                    handles[f'{domain}.{name}'] = handle
                if histogram.has_errors():
                    handles[f'{domain}.error'] = error_handles[0]
            else:
                if plot_format == PlotFormat.ERRORBAR and error_format == ErrorDisplayFormat.ERRORBAR:
                    error_handles = [None] * len(plot_handles)
                elif len(plot_handles) != len(error_handles):
                    raise ValueError(
                        f"Mismatch in handle counts: {len(plot_handles)} plot handles "
                        f"vs {len(error_handles)} error handles"
                    )

                if isinstance(histogram, StackedHistogram):
                    keys = [f'{domain}.{name}' for name in histogram.histograms.keys()]
                else:
                    keys = [domain]

                isolate_error_legend = self.config['isolate_error_legend']
                for key, plot_handle, error_handle in zip(keys, plot_handles, error_handles):
                    # case histogram plot with histtype = 'step' or 'stepfilled'
                    if isinstance(plot_handle, list):
                        plot_handle = plot_handle[0]

                    if error_handle is None:
                        handles[key] = plot_handle
                    else:
                        if isolate_error_legend:
                            handles[key] = plot_handle
                            handles[f'{key}.error'] = error_handle
                        else:
                            handles[key] = (
                                (plot_handle, error_handle)
                                if self.config['error_on_top']
                                else (error_handle, plot_handle)
                            )

            if not self.config['box_legend_handle']:
                handles = {
                    key: remake_handles([handle], polygon_to_line=True, fill_border=False)[0]
                    for key, handle in handles.items()
                }

            return handles

        except Exception as e:
            raise ValueError(f"Failed to draw histogram data: {str(e)}") from e