from typing import Any, Optional, Union

import pandas as pd
import numpy as np
from matplotlib.collections import LineCollection

from quickstats.plots import AbstractPlot


class TomographyPlot(AbstractPlot):
    """
    Plot a tomography scan: one horizontal segment per row of the input
    data, spanning the row's low and high x values at the row's y value.

    All segments are drawn as one line collection under the single named
    target ``segment``. Its color resolves through `color_map` (key
    ``segment``), its legend label through `label_map` (key ``segment``;
    unset by default, so no legend is drawn — set a label to list the
    segments in a legend), and its styles through `styles` / `styles_map`
    with the artist-qualified key ``segment.line_collection`` (base key
    ``line_collection``).

    Parameters
    ----------
    data : pandas.DataFrame
        The input data, one segment per row; must contain at least one
        row. The columns to read are named at draw time (`xloattrib`,
        `xhiattrib`, `yattrib`).
    color_map : dict, optional
        Color overrides by target (``segment``).
    label_map : dict, optional
        Label overrides by target (``segment``).
    styles : dict or str, optional
        Style overrides, including the artist-qualified key listed above.
    styles_map : dict, optional
        Per-domain style overrides, merged over `styles`.
    config : dict, optional
        Configuration overrides.
    config_map : dict, optional
        Per-domain configuration overrides.
    analysis_label_options : dict or str, optional
        Options for the analysis label block; not drawn when omitted.
    template : str or dict, optional
        A template configuration applied under the other options.
    verbosity : int or str, default 'INFO'
        Logging verbosity.
    """

    STYLES = {
        'line_collection': {
            'linewidths': 1
        }
    }

    COLOR_MAP = {
        'segment': 'r'
    }

    LEGEND_ORDER = ('segment',)

    def __init__(self,
                 data: pd.DataFrame,
                 color_map: Optional[dict[str, Any]] = None,
                 label_map: Optional[dict[str, str]] = None,
                 styles: Optional[Union[dict, str]] = None,
                 styles_map: Optional[dict[str, Any]] = None,
                 config: Optional[dict[str, Any]] = None,
                 config_map: Optional[dict[str, Any]] = None,
                 analysis_label_options: Optional[Union[dict, str]] = None,
                 template: Optional[Union[str, dict]] = None,
                 verbosity: Optional[Union[int, str]] = 'INFO'):
        super().__init__(data=data,
                         color_map=color_map,
                         label_map=label_map,
                         styles=styles,
                         styles_map=styles_map,
                         config=config,
                         config_map=config_map,
                         analysis_label_options=analysis_label_options,
                         template=template,
                         verbosity=verbosity)

    def parse_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Validate the input data.

        Parameters
        ----------
        data : pandas.DataFrame
            The input data, one segment per row; must contain at least
            one row.

        Returns
        -------
        pandas.DataFrame
            The input frame, unchanged.

        Raises
        ------
        TypeError
            If `data` is not a pandas DataFrame.
        ValueError
            If `data` has no rows.
        """
        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                f'`data` must be a pandas DataFrame, got {type(data).__name__}'
            )
        if not len(data.index):
            raise ValueError('`data` must contain at least one row (no segments to draw)')
        return data

    def draw(self,
             xloattrib: str,
             xhiattrib: str,
             yattrib: str,
             xlabel: Optional[str] = None,
             ylabel: Optional[str] = None,
             xmin: Optional[float] = None,
             xmax: Optional[float] = None,
             ymin: Optional[float] = None,
             ymax: Optional[float] = None,
             ypadlo: Optional[float] = 0.05,
             ypadhi: Optional[float] = 0.05,
             logy: bool = False):
        """Draw one horizontal segment per row, from ``xlo`` to ``xhi`` at height ``y``.

        Parameters
        ----------
        xloattrib, xhiattrib : str
            Column names for each segment's start and end x positions.
        yattrib : str
            Column name for each segment's y position.
        xlabel, ylabel : Optional[str], default None
            Axis labels.
        xmin, xmax, ymin, ymax : Optional[float], default None
            Axis ranges.
        ypadlo, ypadhi : Optional[float], default 0.05
            Lower/upper y-axis padding fractions.
        logy : bool, default False
            Use a logarithmic y-axis.

        Returns
        -------
        Axes
        """
        ax = self.draw_frame(logy=logy)

        xlo_arr = self.data[xloattrib].values
        xhi_arr = self.data[xhiattrib].values
        y_arr = self.data[yattrib].values

        segments = []
        for xlo, xhi, y in zip(xlo_arr, xhi_arr, y_arr):
            segments.append([(xlo, y), (xhi, y)])

        # the target-resolved styles copy carries the mapped color and label
        styles = self.get_target_styles('line_collection', 'segment')
        line_collection = LineCollection(segments, **styles)

        data_xmin = np.min(xlo_arr)
        data_xmax = np.max(xhi_arr)
        data_ymin = np.min(y_arr)
        data_ymax = np.max(y_arr)
        ax.set_xlim(data_xmin, data_xmax)
        ax.set_ylim(data_ymin, data_ymax)

        ax.add_collection(line_collection)
        self.update_legend_handles({'segment': line_collection}, ax=ax)

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel)
        self.set_axis_range(ax, xmin=xmin, xmax=xmax,
                            ymin=ymin, ymax=ymax,
                            ypadlo=ypadlo, ypadhi=ypadhi)

        # render any framework-registered artists (add_hline, ...) before the legend
        self.finalize()
        # nothing carries a visible label by default, so no legend appears
        # unless the user maps one (label_map) or adds labelled artists
        if self.config['draw_legend']:
            self.draw_legend(ax)

        return ax
