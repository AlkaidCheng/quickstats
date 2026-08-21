from __future__ import annotations

from typing import Any, Optional

from matplotlib.axes import Axes

from .multi_panel_1D_plot import MultiPanel1DPlot


class TwoPanel1DPlot(MultiPanel1DPlot):
    """
    Plot data as lines and/or markers on two vertically stacked panels
    sharing the x-axis.

    The two-panel case of :class:`MultiPanel1DPlot`, with each option
    named for its panel: the upper panel draws the `yattrib_upper`
    column and the lower panel `yattrib_lower`, every drawn dataset
    overlaid in both (or per panel through `datasets_upper` /
    `datasets_lower`). The panels are named ``upper`` and ``lower``, so
    panel-scoped colors, styles, cycles and legends take keys such as
    ``upper.<dataset>`` or ``lower.legend``.

    Examples
    --------
    Two quantities of two datasets, one quantity per panel::

        import pandas as pd
        from quickstats.plots import TwoPanel1DPlot

        nominal = pd.DataFrame({
            'mass': [200., 300., 400., 500.],
            'limit': [1.8, 1.1, 0.7, 0.5],
            'ratio': [1.0, 1.0, 1.0, 1.0],
        })
        smoothed = pd.DataFrame({
            'mass': [200., 300., 400., 500.],
            'limit': [1.7, 1.0, 0.75, 0.48],
            'ratio': [0.94, 0.91, 1.07, 0.96],
        })
        plot = TwoPanel1DPlot({'nominal': nominal, 'smoothed': smoothed})
        ax_upper, ax_lower = plot.draw(
            'mass', yattrib_upper='limit', yattrib_lower='ratio',
            xlabel='mass [GeV]', ylabel_upper='Upper limit',
            ylabel_lower='Ratio')

    One dataset restyled in the upper panel only, and the upper panel
    twice as tall::

        plot = TwoPanel1DPlot(
            {'nominal': nominal, 'smoothed': smoothed},
            color_map={'nominal': 'black', 'upper.smoothed': 'crimson'},
            styles={'gridspec': {'height_ratios': [2., 1.]}},
        )
        ax_upper, ax_lower = plot.draw(
            'mass', yattrib_upper='limit', yattrib_lower='ratio')

    Parameters
    ----------
    data : pandas.DataFrame or dict of (str, pandas.DataFrame)
        The input data: one DataFrame, or a dictionary of DataFrames
        keyed by dataset name.
    color_map : dict, optional
        Color overrides by dataset name; a panel-scoped
        ``upper.<dataset>`` / ``lower.<dataset>`` entry overrides the
        bare entry for that panel alone (the same scoping applies in
        `label_map`, `styles` and `config_map`).
    color_cycle : ColormapType, optional
        The color cycle of both panels, for datasets without a
        `color_map` entry; each panel cycles independently.
    color_cycle_map : dict, optional
        Per-panel color cycles, keyed ``upper.axis`` / ``lower.axis``;
        a panel without an entry falls back to `color_cycle`.
    label_map : dict, optional
        Legend-label overrides by dataset name.
    styles : dict or str, optional
        Style overrides. The lines take the ``plot`` entry and the
        error decorations ``fill_between`` (``errorbar`` or ``bar``
        under the other error formats); the ``gridspec`` entry holds
        the panel layout (``height_ratios``, ``hspace``); each panel's
        legend resolves from ``upper.legend`` / ``lower.legend`` over
        the base ``legend`` entry.
    styles_map : dict, optional
        Style overrides for individual datasets or panels, keyed by
        name and merged over `styles`.
    config : dict, optional
        Configuration overrides: ``error_format`` picks how errors are
        drawn (``'fill'``, ``'errorbar'`` or ``'shade'``);
        ``inherit_color`` matches the error decoration to its
        dataset's color; ``isolate_error_legend`` gives it its own
        legend entry; ``error_on_top`` draws it over the data.
    config_map : dict, optional
        Configuration overrides for individual datasets, keyed by
        dataset name.
    template : str or dict, optional
        A template configuration applied under the other options.
    figure_index : int, optional
        Index of the matplotlib figure to draw on.
    verbosity : int or str, default 'INFO'
        Logging verbosity.
    """

    COLOR_CYCLE = 'simple_contrast'

    STYLES = {
        'gridspec': {
            'height_ratios': (1, 1),
            'hspace': 0.05
        }
    }

    # the panel names of the styles / color-cycle / legend grammar; a
    # dataset of either name would collide with them
    RESERVED_NAMES = frozenset({'upper', 'lower'})

    PANEL_DOMAINS = ('upper', 'lower')

    def panel_domain(self, index: int) -> str:
        """The name panel `index` styles and registers under."""
        return self.PANEL_DOMAINS[index]

    def draw(
        self,
        xattrib: str,
        yattrib_upper: str,
        yattrib_lower: str,
        datasets_upper: Optional[list[str]] = None,
        datasets_lower: Optional[list[str]] = None,
        yerrloattrib_upper: Optional[str] = None,
        yerrhiattrib_upper: Optional[str] = None,
        yerrloattrib_lower: Optional[str] = None,
        yerrhiattrib_lower: Optional[str] = None,
        offset_error: bool = False,
        xlabel: Optional[str] = None,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        ylabel_upper: Optional[str] = None,
        ylabel_lower: Optional[str] = None,
        ymin_upper: Optional[float] = None,
        ymax_upper: Optional[float] = None,
        ymin_lower: Optional[float] = None,
        ymax_lower: Optional[float] = None,
        ypad_upper: float = 0.3,
        ypad_lower: float = 0.3,
        title: Optional[str] = None,
        logx: bool = False,
        logy_upper: bool = False,
        logy_lower: bool = False,
        legend_order: Optional[list[str]] = None,
        height_ratios: Optional[list[float]] = None,
        hspace: Optional[float] = None,
    ) -> tuple[Axes, Axes]:
        """
        Draw the two panels.

        Parameters
        ----------
        xattrib : str
            Column name for the x values, shared by both panels.
        yattrib_upper, yattrib_lower : str
            Column name for each panel's y values.
        datasets_upper, datasets_lower : list of str, optional
            Datasets drawn in each panel, by name; either defaults to
            every loaded dataset. Must be left as None for a single
            unnamed DataFrame.
        yerrloattrib_upper, yerrhiattrib_upper : str, optional
            Column names for the upper panel's lower/upper y errors.
        yerrloattrib_lower, yerrhiattrib_lower : str, optional
            The same for the lower panel.
        offset_error : bool, default False
            Interpret the error columns as offsets from the nominal
            values; by default they are absolute (lo, hi) positions.
        xlabel : str, optional
            X-axis label, drawn under the lower panel.
        xmin, xmax : float, optional
            X-axis limits, shared by both panels.
        ylabel_upper, ylabel_lower : str, optional
            Y-axis labels of the two panels.
        ymin_upper, ymax_upper, ymin_lower, ymax_lower : float, optional
            Y-axis limits of the two panels.
        ypad_upper, ypad_lower : float, default 0.3
            Y-axis padding fractions of the two panels.
        title : str, optional
            Plot title, drawn above the upper panel.
        logx : bool, default False
            Use a logarithmic x-axis.
        logy_upper, logy_lower : bool, default False
            Use a logarithmic y-axis on the upper/lower panel.
        legend_order : list of str, optional
            Order of the legend entries, by dataset name, applied to
            both panels; a panel shows only the listed entries it drew.
        height_ratios : list of float, optional
            Relative panel heights, overriding the ``gridspec`` styles
            entry.
        hspace : float, optional
            Vertical gap between the panels, overriding the
            ``gridspec`` styles entry.

        Returns
        -------
        (Axes, Axes)
            The upper and lower axes.
        """
        if datasets_upper is None and datasets_lower is None:
            datasets: Optional[list[Any]] = None
        else:
            datasets = [
                list(datasets_upper) if datasets_upper is not None
                else self.resolve_datasets(None),
                list(datasets_lower) if datasets_lower is not None
                else self.resolve_datasets(None),
            ]
        axes = super().draw(
            xattrib,
            [yattrib_upper, yattrib_lower],
            datasets=datasets,
            yerrloattribs=[yerrloattrib_upper, yerrloattrib_lower],
            yerrhiattribs=[yerrhiattrib_upper, yerrhiattrib_lower],
            offset_error=offset_error,
            xlabel=xlabel,
            xmin=xmin,
            xmax=xmax,
            ylabels=[ylabel_upper, ylabel_lower],
            ymins=[ymin_upper, ymin_lower],
            ymaxs=[ymax_upper, ymax_lower],
            ypads=[ypad_upper, ypad_lower],
            title=title,
            logx=logx,
            logys=[logy_upper, logy_lower],
            legend_order=legend_order,
            height_ratios=height_ratios,
            hspace=hspace,
        )
        return axes[0], axes[1]
