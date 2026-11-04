from typing import Any, Optional, Union

import pandas as pd
import numpy as np
from matplotlib.collections import LineCollection

from quickstats.plots import AbstractPlot
from quickstats.plots.core import DataFormat, as_dataframe


class TomographyPlot(AbstractPlot):
    """
    Plot a tomography scan: one horizontal segment per row of the input
    data, spanning the row's low and high x values at the row's y value.

    In the typical use case the segments are the windows scanned by a
    bump hunt — each spanning the mass range it covers, drawn at the
    p-value of the excess found there — so the plot shows at a glance
    which regions of the spectrum are most discrepant with the
    background expectation, and over which widths. The data comes from
    :meth:`~quickstats.algorithms.bump_hunt.BumpHunt1D.get_tomography_data`
    (which :meth:`~quickstats.algorithms.bump_hunt.BumpHunt1D.plot_tomography`
    feeds straight into this class), read as a frame with its
    ``lower_edge`` / ``upper_edge`` / ``pval`` columns.

    Examples
    --------
    The windows of a bump-hunt scan, drawn at their p-values::

        df = pd.DataFrame({
            'lower_edge': [110.0, 115.0, 110.0],
            'upper_edge': [115.0, 120.0, 120.0],
            'pval': [0.30, 0.02, 0.08],
        })
        TomographyPlot(df).draw('lower_edge', 'upper_edge', 'pval',
                                xlabel='mass [GeV]', ylabel='p-value',
                                logy=True)

    Recolored, thicker segments, named in a legend::

        TomographyPlot(
            df,
            color_map={'segment': 'steelblue'},
            label_map={'segment': 'Scanned window'},
            styles={'segment.line_collection': {'linewidths': 2}},
        ).draw('lower_edge', 'upper_edge', 'pval', logy=True)

    Parameters
    ----------
    data : pandas.DataFrame
        The input data, one segment per row; must contain at least one
        row. The columns to read are named at draw time (`xloattrib`,
        `xhiattrib`, `yattrib`).
    color_map : dict, optional
        Color override for the segments, under the key ``segment``.
    label_map : dict, optional
        Legend label for the segments, under the key ``segment``. Unset
        by default, so no legend is drawn; set a label to list the
        segments in a legend.
    styles : dict or str, optional
        Style overrides. The segments take the ``line_collection`` entry
        (``segment.line_collection`` also addresses them).
    styles_map : dict, optional
        Per-target style overrides, merged over `styles`.
    config : dict, optional
        Configuration overrides.
    template : str or dict, optional
        A template configuration applied under the other options.
    figure_index : int, optional
        Index of the matplotlib figure to draw on.
    verbosity : int or str, default 'INFO'
        Logging verbosity.
    """

    DATA_FORMAT = DataFormat.SINGLE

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
                 template: Optional[Union[str, dict]] = None,
                 figure_index: Optional[int] = None,
                 verbosity: Optional[Union[int, str]] = 'INFO'):
        super().__init__(data=data,
                         color_map=color_map,
                         label_map=label_map,
                         styles=styles,
                         styles_map=styles_map,
                         config=config,
                         template=template,
                         figure_index=figure_index,
                         verbosity=verbosity)

    @staticmethod
    def parse_dataset(data: pd.DataFrame) -> pd.DataFrame:
        """
        Read the segments, refusing an empty frame.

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
        data = as_dataframe(data)
        if not len(data.index):
            raise ValueError('`data` must contain at least one row (no segments to draw)')
        return data

    @staticmethod
    def _finite_column(data: pd.DataFrame, attrib: str) -> np.ndarray:
        """Read `attrib` as floats, refusing a non-finite entry."""
        values = np.asarray(data[attrib].values, dtype=float)
        invalid = ~np.isfinite(values)
        if invalid.any():
            row = data.index.tolist()[int(np.argmax(invalid))]
            raise ValueError(
                f'column "{attrib}" holds a non-finite value at row '
                f'{row!r}; every drawn value must be finite'
            )
        return values

    def draw(self,
             xloattrib: str,
             xhiattrib: str,
             yattrib: str,
             xlabel: Optional[str] = None,
             ylabel: Optional[str] = None,
             title: Optional[str] = None,
             xmin: Optional[float] = None,
             xmax: Optional[float] = None,
             ymin: Optional[float] = None,
             ymax: Optional[float] = None,
             ypadlo: Optional[float] = 0.05,
             ypadhi: Optional[float] = 0.05,
             logy: bool = False):
        """Draw one horizontal segment per row, from ``xlo`` to ``xhi``
        at height ``y``.

        Parameters
        ----------
        xloattrib, xhiattrib : str
            Column names for each segment's start and end x positions.
            Every value must be finite.
        yattrib : str
            Column name for each segment's y position. Every value must
            be finite.
        xlabel, ylabel : Optional[str], default None
            Axis labels.
        title : Optional[str], default None
            Title of the plot, drawn with the ``title`` styles entry.
        xmin, xmax, ymin, ymax : Optional[float], default None
            Axis ranges.
        ypadlo, ypadhi : Optional[float], default 0.05
            Lower/upper y-axis padding fractions.
        logy : bool, default False
            Use a logarithmic y-axis.

        Returns
        -------
        Axes

        Raises
        ------
        ValueError
            If a drawn column holds a non-finite value.
        """
        xlo_arr = self._finite_column(self.data, xloattrib)
        xhi_arr = self._finite_column(self.data, xhiattrib)
        y_arr = self._finite_column(self.data, yattrib)

        ax = self.draw_frame(logy=logy)

        segments = []
        for xlo, xhi, y in zip(xlo_arr, xhi_arr, y_arr):
            segments.append([(xlo, y), (xhi, y)])

        # the target-resolved styles copy carries the mapped color and label
        styles = self.get_target_styles('line_collection', 'segment')
        line_collection = LineCollection(segments, **styles)

        # a collection's own data limits are wrong on a log axis
        ax.add_collection(line_collection, autolim=False)
        ax.update_datalim(np.reshape(segments, (-1, 2)))
        self.update_legend_handles({'segment': line_collection}, ax=ax)

        # render any framework-registered artists (add_hline, ...) before the legend
        self.finalize()

        # the range fits the segments and the registered artists exactly
        ax.margins(0)

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel, title=title)
        self.set_axis_range(ax, xmin=xmin, xmax=xmax,
                            ymin=ymin, ymax=ymax,
                            ypadlo=ypadlo, ypadhi=ypadhi)

        # nothing carries a visible label by default, so no legend appears
        # unless the user maps one (label_map) or adds labeled artists
        if self.config['draw_legend']:
            self.draw_legend(ax)

        return ax
