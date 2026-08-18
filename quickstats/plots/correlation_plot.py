from typing import Optional, Union
from collections.abc import Callable

import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from quickstats.plots import AbstractPlot
from quickstats.plots.core import DataFormat, as_dataframe
from .template import format_axis_ticks
from .colors import get_color_brightness, inverse_brightness_color


class CorrelationPlot(AbstractPlot):
    """
    Plot a correlation matrix as an annotated heatmap.

    Appearance flows entirely through the styles system.  The class-level
    ``STYLES`` keys specific to this plot are:

    - ``'matshow'``    : options forwarded to ``ax.matshow``; ``'cmap'`` is the
      default colormap and ``'vmin'`` / ``'vmax'`` the default color range
      (overridable per-draw with the ``cmap``, ``vmin``, ``vmax`` and ``norm``
      arguments).
    - ``'values'``     : options forwarded to the per-cell value ``ax.text``
      (alignment, ``fontsize``).  ``'color'`` is the value-text color; the
      default ``'auto'`` picks a per-cell contrast color, and it is overridable
      per-draw with the ``value_color`` argument.
    - ``'gridline'``   : options forwarded to the separating ``ax.axhline`` /
      ``ax.axvline`` calls (``linestyle``, ``color``); toggled by the
      ``draw_gridlines`` config flag.
    - ``'axis_divider'`` : geometry of the colorbar axes (``position``,
      ``size``, ``pad``), forwarded to the axis divider's ``append_axes``.
    - ``'xticklabel'`` / ``'yticklabel'`` : options for the tick labels
      (``rotation``, ``fontsize``), plus ``'pad'`` (tick-label padding) and
      ``'position'`` (the axis side the ticks sit on).

    Parameters
    ----------
    data : pandas.DataFrame
        The (square) correlation matrix to draw.
    label_map : dict, optional
        Mapping of row/column names to display labels.  The special key
        ``'colorbar'`` sets the colorbar label (see the ``colorbar_label``
        draw argument).
    color_map : dict, optional
        Color overrides for artists added through the registry
        (add_hline, add_point, ...), keyed by artist name.
    styles : dict or str, optional
        Global style overrides, or the name of a registered style template.
    config : dict, optional
        Configuration overrides.
    styles_map : dict, optional
        Per-name style overrides for artists added through the registry,
        e.g. ``styles_map={'ref': {'hline': {'linestyle': ':'}}}``.
    analysis_label_options : dict or str, optional
        Options for analysis-label rendering.
    template : dict or str, optional
        Template configuration merged beneath the explicit options: the
        name of a class template (see :attr:`TEMPLATES`), the path to a
        configuration file (JSON, YAML or TOML), or a dict of override
        fragments (``styles``, ``styles_map``, ``color_map``,
        ``label_map``, ``config``).
    figure_index : int, optional
        Index of the matplotlib figure to draw on.
    verbosity : int or str, default 'INFO'
        Logging verbosity.
    """

    parse_dataset = staticmethod(as_dataframe)
    DATA_FORMAT = DataFormat.SINGLE

    STYLES = {
        'axis': {
            'major_length': 0,
            'minor_length': 0,
            'major_width': 0,
            'minor_width': 0
        },
        'xlabel': {
            'loc' : 'center'
        },
        'ylabel': {
            'loc' : 'center'
        },
        'colorbar': {
        },
        'colorbar_label': {
            'labelpad': 12,
            'fontsize': 15
        },
        'colorbar_axis': {},
        'axis_divider': {
            'position': 'right',
            'size': '5%',
            'pad': 0.05
        },
        'matshow': {
            'cmap': 'RdBu_r',
            'vmin': -1,
            'vmax': 1
        },
        'values': {
            'horizontalalignment': 'center',
            'verticalalignment': 'center',
            'fontsize': 12,
            'color': 'auto'
        },
        'gridline': {
            'linestyle': ':',
            'color': '0.35'
        },
        'xticklabel': {
            'rotation': 45,
            'fontsize': 17,
            'pad': 6,
            'position': 'bottom'
        },
        'yticklabel': {
            'rotation': 0,
            'fontsize': 17,
            'pad': None,
            'position': 'left'
        }
    }

    CONFIG = {
        'draw_gridlines': True
    }

    def __init__(self, data:pd.DataFrame,
                 color_map: Optional[dict] = None,
                 label_map:Optional[dict]=None,
                 styles: Optional[Union[dict, str]] = None,
                 config: Optional[dict] = None,
                 styles_map: Optional[dict] = None,
                 analysis_label_options: Optional[Union[dict, str]] = None,
                 template: Optional[Union[dict, str]] = None,
                 figure_index: Optional[int] = None,
                 verbosity: Union[int, str] = 'INFO'):

        super().__init__(data=data,
                         color_map=color_map,
                         label_map=label_map,
                         styles=styles,
                         config=config,
                         styles_map=styles_map,
                         analysis_label_options=analysis_label_options,
                         template=template,
                         figure_index=figure_index,
                         verbosity=verbosity)

    def draw(self, cmap: Optional[str] = None,
             label_size: Optional[float] = None,
             figscale: float = 1, show_values: bool = True,
             value_color: Optional[Union[str, Callable]] = None,
             value_size: Optional[float] = None,
             value_precision: int = 2,
             title: Optional[str] = None,
             xlabel: Optional[str] = None, ylabel: Optional[str] = None,
             vmin: Optional[float] = None, vmax: Optional[float] = None,
             norm: Optional[Normalize] = None, draw_colorbar: bool = False,
             colorbar_label: Optional[str] = None):
        """Draw the correlation matrix as an annotated heatmap and return
        the matplotlib axes."""
        size = np.max([len(self.data.columns), len(self.data.index)])
        figsize = size * figscale
        ax = self.draw_frame()
        # figsize scales with the matrix dimensions, so it is set per-draw on
        # the frame rather than via the (shared) figure styles.
        self.figure.set_size_inches(figsize, figsize)

        matshow_styles = self.get_target_styles('matshow')
        if cmap is not None:
            matshow_styles['cmap'] = cmap
        if norm is not None:
            matshow_styles['norm'] = norm
        if vmin is not None:
            matshow_styles['vmin'] = vmin
        if vmax is not None:
            matshow_styles['vmax'] = vmax
        # a norm carries its own data range; the plain limits must not
        # accompany it
        if matshow_styles.get('norm') is not None:
            matshow_styles.pop('vmin', None)
            matshow_styles.pop('vmax', None)
        handle = ax.matshow(self.data, **matshow_styles)

        if draw_colorbar:
            from mpl_toolkits.axes_grid1 import make_axes_locatable
            divider = make_axes_locatable(ax)
            cax = divider.append_axes(**self.get_target_styles('axis_divider'))
            colorbar_styles = self.get_target_styles('colorbar')
            colorbar_styles['cax'] = cax
            cbar = self.figure.colorbar(handle, **colorbar_styles)
            if colorbar_label is None:
                colorbar_label = self.get_target_label('colorbar')
            if colorbar_label:
                colorbar_label_styles = self.get_target_styles('colorbar_label')
                colorbar_label_styles['label'] = colorbar_label
                cbar.set_label(**colorbar_label_styles)
            format_axis_ticks(cax, **self.get_target_styles('colorbar_axis'))

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel)

        xticks = np.arange(0, len(self.data.columns), 1)
        yticks = np.arange(0, len(self.data.index), 1)
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)

        # tick-label pad and axis-side sit off the set_xticklabels call, so pull
        # them out of the styles copy before splatting the rest
        xticklabel_styles = self.get_target_styles('xticklabel')
        if label_size is not None:
            xticklabel_styles['fontsize'] = label_size
        xlabelpad = xticklabel_styles.pop('pad', None)
        xlabelpos = xticklabel_styles.pop('position', 'top')
        ax.set_xticklabels(
            [self.get_target_label(label) or label
             for label in self.data.columns],
            **xticklabel_styles
        )
        if xlabelpad is not None:
            ax.tick_params(axis='x', which='major', pad=xlabelpad)

        yticklabel_styles = self.get_target_styles('yticklabel')
        if label_size is not None:
            yticklabel_styles['fontsize'] = label_size
        ylabelpad = yticklabel_styles.pop('pad', None)
        ylabelpos = yticklabel_styles.pop('position', 'left')
        ax.set_yticklabels(
            [self.get_target_label(label) or label
             for label in self.data.index],
            **yticklabel_styles
        )
        if ylabelpad is not None:
            ax.tick_params(axis='y', which='major', pad=ylabelpad)

        ax.xaxis.set_ticks_position(xlabelpos)
        ax.yaxis.set_ticks_position(ylabelpos)

        if show_values:
            fmt_str = f'{{:0.{value_precision}f}}'
            value_styles = self.get_target_styles('values')
            # the value-text color is resolved per cell (auto-contrast), so it
            # never reaches the ax.text splat directly
            if value_color is None:
                value_color = value_styles.get('color', 'auto')
            value_styles.pop('color', None)
            if value_size is not None:
                value_styles['fontsize'] = value_size
            for (i, j), z in np.ndenumerate(self.data.values):
                if (value_color == "auto") or callable(value_color):
                    background_rgba = handle.cmap(handle.norm(z))
                    r, g, b, _ = background_rgba
                    brightness = get_color_brightness(r, g, b)
                    if callable(value_color):
                        text_color = value_color(brightness)
                    else:
                        text_color = inverse_brightness_color(brightness, 0.5)
                else:
                    text_color = value_color
                cell_styles = dict(value_styles)
                cell_styles['color'] = text_color
                ax.text(j, i, fmt_str.format(z), **cell_styles)

        if self.config['draw_gridlines']:
            gridline_styles = self.get_target_styles('gridline')
            for i in range(len(yticks) - 1):
                ax.axhline(i + 0.5, **gridline_styles)
            for i in range(len(xticks) - 1):
                ax.axvline(i + 0.5, **gridline_styles)

        if title is not None:
            title_styles = self.get_target_styles('title')
            title_styles['label'] = title
            ax.set_title(**title_styles)

        # render any framework-registered artists (add_hline, ...)
        self.finalize()

        return ax
