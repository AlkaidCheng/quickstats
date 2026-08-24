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
    r"""
    Plot a correlation matrix as an annotated heatmap: one colored cell
    per matrix entry, the value printed inside each cell in a color
    picked to contrast with the cell, gridlines between the cells, and
    an optional colorbar. In the typical use case the matrix holds the
    correlation coefficients of the parameters of a fit.

    Examples
    --------
    A three-parameter correlation matrix, drawn with a colorbar::

        corr = pd.DataFrame(
            [[1.0, -0.4, 0.2],
             [-0.4, 1.0, 0.6],
             [0.2, 0.6, 1.0]],
            columns=['mu', 'mu_XS', 'theta_JES'],
            index=['mu', 'mu_XS', 'theta_JES'],
        )
        CorrelationPlot(corr).draw(draw_colorbar=True)

    Display labels for the parameters, a different colormap, and the
    cell values printed to one decimal place::

        CorrelationPlot(
            corr,
            label_map={'mu': r'$\mu$', 'mu_XS': r'$\mu_{XS}$',
                       'theta_JES': r'$\theta_{JES}$'},
            styles={'matshow': {'cmap': 'coolwarm'}},
        ).draw(value_precision=1)

    Parameters
    ----------
    data : pandas.DataFrame
        The (square) correlation matrix to draw.
    label_map : dict, optional
        Mapping of row/column names to display labels.  The special key
        ``'colorbar'`` sets the colorbar label (see the ``colorbar_label``
        draw argument).
    color_map : dict, optional
        Color overrides, keyed by artist name. The heatmap itself is
        colored by the ``matshow`` colormap (see `styles`), so this only
        affects extra artists added with methods such as
        :meth:`add_hline` and :meth:`add_point`.
    styles : dict or str, optional
        Style overrides, or the name of a built-in style template. The
        entries specific to this plot:

        - ``matshow``: options of the heatmap; ``cmap`` is the colormap
          (``'RdBu_r'`` by default) and ``vmin`` / ``vmax`` the color
          range (-1 to 1 by default), each overridable per-draw with
          the argument of the same name.
        - ``values``: options of the per-cell value texts (alignment,
          ``fontsize``); ``color`` is the value-text color, and the
          default ``'auto'`` picks a per-cell contrast color (the
          ``value_color`` draw argument overrides it).
        - ``gridline``: options of the lines separating the cells
          (``linestyle``, ``color``); toggled by the ``draw_gridlines``
          config option.
        - ``axis_divider``: geometry of the colorbar axes (``position``,
          ``size``, ``pad``).
        - ``xticklabel`` / ``yticklabel``: options of the tick labels
          (``rotation``, ``fontsize``), plus ``pad`` (tick-label
          padding) and ``position`` (the axis side the ticks sit on).
    config : dict, optional
        Configuration overrides. ``draw_gridlines`` (default True) draws
        the lines separating the cells.
    styles_map : dict, optional
        Per-name style overrides, e.g.
        ``styles_map={'ref': {'hline': {'linestyle': ':'}}}``. Like
        `color_map`, this only affects extra artists added with methods
        such as :meth:`add_hline` and :meth:`add_point`.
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
                 template: Optional[Union[dict, str]] = None,
                 figure_index: Optional[int] = None,
                 verbosity: Union[int, str] = 'INFO'):

        super().__init__(data=data,
                         color_map=color_map,
                         label_map=label_map,
                         styles=styles,
                         config=config,
                         styles_map=styles_map,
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
        """Draw the correlation matrix as an annotated heatmap.

        Parameters
        ----------
        cmap : str, optional
            Colormap of the heatmap, overriding the ``matshow`` styles
            entry (``'RdBu_r'`` by default).
        label_size : float, optional
            Font size of the tick labels on both axes, overriding the
            ``xticklabel`` / ``yticklabel`` styles entries.
        figscale : float, default 1
            Figure inches per matrix row: the figure is square, with a
            side of ``max(nrows, ncols) * figscale`` inches.
        show_values : bool, default True
            Print each cell's value inside the cell.
        value_color : str or callable, optional
            Color of the printed values: a color, ``'auto'`` to pick a
            per-cell color contrasting with the cell's background, or a
            callable receiving the background brightness (0 to 1) and
            returning a color. Defaults to the ``color`` entry of the
            ``values`` styles (``'auto'``).
        value_size : float, optional
            Font size of the printed values, overriding the ``values``
            styles entry.
        value_precision : int, default 2
            Number of decimal places of the printed values.
        title : str, optional
            Plot title.
        xlabel, ylabel : str, optional
            Axis labels.
        vmin, vmax : float, optional
            Color range of the heatmap, overriding the ``matshow``
            styles entries (-1 and 1 by default); ignored when a
            normalization is in effect.
        norm : matplotlib.colors.Normalize, optional
            Normalization of the color scale, replacing `vmin` / `vmax`.
        draw_colorbar : bool, default False
            Draw a colorbar next to the matrix.
        colorbar_label : str, optional
            Colorbar label. Defaults to the ``'colorbar'`` entry of the
            label map.

        Returns
        -------
        matplotlib.axes.Axes
            The plotted axes.
        """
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
