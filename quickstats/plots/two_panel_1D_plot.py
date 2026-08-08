from __future__ import annotations

from typing import Any, Optional, Union

import pandas as pd
from matplotlib.axes import Axes

from quickstats.plots import General1DPlot
from .colors import ColormapType, ColorType


class TwoPanel1DPlot(General1DPlot):
    r"""
    Plot 1D data on two vertically stacked panels sharing the x-axis.

    Each dataset of `data_map` is a named target drawn with the parent
    :class:`General1DPlot` machinery (a ``plot`` line, optionally an error
    band resolved from the ``<target>.error`` sub-domain). The two panels
    are the fixed domains ``upper`` and ``lower``: a target drawn in a
    panel registers its legend entry under ``<panel>.<target>``, so the
    same target may appear in both panels and each panel legends its own
    entries. The panel names are reserved and cannot be used as dataset
    names.

    Colors resolve through `color_map`, keyed by dataset name: the
    ``<target>`` entry colors that dataset's line (and, under
    ``inherit_color``, its error band), a ``<target>.error`` entry colors
    the band alone, and a panel-qualified ``upper.<target>`` /
    ``lower.<target>`` entry scopes the color to one panel. A dataset
    without a mapped color takes the next color of its panel's cycle.
    Labels resolve through `label_map` (dataset names, plus the
    ``<target>.error`` entries for isolated error legends). Styles resolve
    through `styles` / `styles_map` with the artist-qualified keys
    ``<target>.plot`` and, for the error band, ``<target>.error.<artist>``
    (e.g. ``A.error.fill_between``; ``error.<artist>`` addresses every
    band). Each panel's legend resolves from the domain-qualified
    ``upper.legend`` / ``lower.legend`` entries falling back to the base
    ``legend`` entry. The ``gridspec`` styles entry holds the panel layout
    (``height_ratios``, ``hspace``).

    The color cycles follow the panel domains: `color_cycle` supplies both
    panels (each panel cycles independently, so the first dataset of each
    panel takes the first cycle color), while a `color_cycle_map` entry
    keyed ``upper`` or ``lower`` overrides the cycle of that panel — the
    more specific map wins, and a panel without an entry falls back to
    `color_cycle`.

    Parameters
    ----------
    data : pandas.DataFrame or dict of (str, pandas.DataFrame)
        Input data. Either a single DataFrame or a dictionary mapping
        dataset names to DataFrames.
    color_map : dict, optional
        Color overrides by dataset name (``<target>``, ``<target>.error``,
        panel-scoped ``<panel>.<target>``); see the class docstring.
    color_cycle : ColormapType, optional
        The color cycle of both panels, for datasets without a `color_map`
        entry; each panel cycles independently.
    color_cycle_map : dict, optional
        Per-panel color cycles, keyed ``upper`` / ``lower``. A mapped
        panel uses its own cycle; a panel without an entry falls back to
        `color_cycle` (the more specific map wins).
    label_map : dict, optional
        Label overrides by dataset name.
    styles : dict or str, optional
        Style overrides, including the domain-qualified keys listed above.
    styles_map : dict, optional
        Per-domain style overrides, merged over `styles`.
    analysis_label_options : dict or str, optional
        Options for the analysis label block; not drawn when omitted.
    config : dict, optional
        Configuration overrides (see ``CONFIG``): ``error_format`` selects
        the error artist (``fill``, ``errorbar`` or ``shade``),
        ``isolate_error_legend`` gives an error band its own legend entry,
        ``inherit_color`` colors the error band from its line and
        ``error_on_top`` stacks the error band above the line.
    config_map : dict, optional
        Per-target configuration overrides.
    figure_index : int, optional
        Index of the matplotlib figure to draw on.
    verbosity : int or str, default 'INFO'
        Logging verbosity.

    Examples
    --------
    A resonance search scanned in the signal mass: the expected upper
    limit (with its one-sigma band) in the upper panel and the signal
    efficiency in the lower, compared between two data-taking runs::

        import numpy as np
        import pandas as pd
        from quickstats.plots import TwoPanel1DPlot

        masses = np.arange(300, 801, 50)

        def scan(lumi_scale, efficiency_offset):
            limit = 30.0 * np.exp(-masses / 400.0) / lumi_scale
            return pd.DataFrame({
                'mass': masses,
                'limit': limit,
                'limit_lo': 0.7 * limit,
                'limit_hi': 1.4 * limit,
                'efficiency': 0.30 + efficiency_offset
                              + 3e-4 * (masses - 300),
            })

        data = {'Run 2': scan(1.0, 0.0), 'Run 3': scan(1.6, 0.05)}
        plot = TwoPanel1DPlot(data)
        ax_upper, ax_lower = plot.draw(
            'mass',
            yattrib_upper='limit',
            yerrloattrib_upper='limit_lo', yerrhiattrib_upper='limit_hi',
            yattrib_lower='efficiency',
            xlabel=r'$m_{X}$ [GeV]',
            ylabel_upper=r'95% CL limit on $\sigma$ [fb]',
            ylabel_lower='Signal efficiency',
            logy_upper=True)

    Giving the lower panel its own colors, as an explicit list::

        plot = TwoPanel1DPlot(
            data,
            color_cycle_map={'lower': ['tab:orange', 'tab:purple']})
    """

    COLOR_CYCLE = 'simple_contrast'

    STYLES = {
        'fill_between': {
             'alpha': 0.3,
             'hatch': None,
             'linewidth': 1.0
        },
        'gridspec': {
            'height_ratios': (1, 1),
            'hspace': 0.05
        }
    }

    CONFIG: dict[str, Any] = {
        'error_format': 'fill',
        'isolate_error_legend': False,
        'inherit_color': True,
        'error_on_top': True
    }

    # the panel domains of the legend registry and the styles / color-cycle
    # grammar; a dataset of either name would collide with them
    RESERVED_NAMES = frozenset({'upper', 'lower'})

    def __init__(
        self,
        data: Union[pd.DataFrame, dict[str, pd.DataFrame]],
        color_map: Optional[dict[str, ColorType]] = None,
        color_cycle: Optional[ColormapType] = None,
        color_cycle_map: Optional[dict[str, ColormapType]] = None,
        label_map: Optional[dict[str, str]] = None,
        styles: Optional[Union[dict[str, Any], str]] = None,
        styles_map: Optional[dict[str, Union[dict[str, Any], str]]] = None,
        analysis_label_options: Optional[Union[str, dict[str, Any]]] = None,
        config: Optional[dict[str, Any]] = None,
        config_map: Optional[dict[str, dict[str, Any]]] = None,
        verbosity: Union[int, str] = 'INFO'
    ) -> None:
        """
        Initialize TwoPanel1DPlot.

        Parameters
        ----------
        data : pandas.DataFrame or dict of (str, pandas.DataFrame)
            Input data. Either a single DataFrame or a dictionary mapping
            dataset names to DataFrames.
        color_map : dict, optional
            Color overrides by dataset name.
        color_cycle : ColormapType, optional
            The color cycle of both panels; each panel cycles
            independently.
        color_cycle_map : dict, optional
            Per-panel color cycles keyed ``upper`` / ``lower``, falling
            back to `color_cycle`.
        label_map : dict, optional
            Label overrides by dataset name.
        styles : dict or str, optional
            Global style overrides.
        styles_map : dict, optional
            Per-domain style overrides.
        analysis_label_options : dict or str, optional
            Options for the analysis label block.
        config : dict, optional
            Configuration overrides.
        config_map : dict, optional
            Per-target configuration overrides.
        verbosity : int or str, default 'INFO'
            Logging verbosity.
        """
        super().__init__(
            data_map=data,
            color_map=color_map,
            color_cycle=color_cycle,
            color_cycle_map=color_cycle_map,
            label_map=label_map,
            styles=styles,
            styles_map=styles_map,
            analysis_label_options=analysis_label_options,
            config=config,
            config_map=config_map,
            verbosity=verbosity
        )

    @staticmethod
    def _qualify_legend_order(
        order: Optional[list[str]],
        panel: str
    ) -> Optional[list[str]]:
        """Qualify a user legend order with its panel domain.

        The legend registry keys are panel-qualified (``<panel>.<target>``);
        a bare name addresses the entry within the panel, while an already
        qualified name is kept as given.
        """
        if order is None:
            return None
        return [name if name.startswith(f'{panel}.') else f'{panel}.{name}'
                for name in order]

    def draw(
        self,
        xattrib: str,
        yattrib_upper: str,
        yattrib_lower: str,
        targets_upper: Optional[list[str]] = None,
        targets_lower: Optional[list[str]] = None,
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
        ymin_lower: Optional[float] = None,
        ymin_upper: Optional[float] = None,
        ymax_lower: Optional[float] = None,
        ymax_upper: Optional[float] = None,
        ypad_upper: Optional[float] = 0.3,
        ypad_lower: Optional[float] = 0.3,
        title: Optional[str] = None,
        logx: bool = False,
        logy_upper: bool = False,
        logy_lower: bool = False,
        legend_order_upper: Optional[list[str]] = None,
        legend_order_lower: Optional[list[str]] = None
    ) -> tuple[Axes, Axes]:
        """Draw two vertically stacked panels sharing the x-axis.

        Parameters
        ----------
        xattrib : str
            Column name for the x values (shared by both panels).
        yattrib_upper, yattrib_lower : str
            Column name for each panel's y values.
        targets_upper, targets_lower : Optional[list[str]]
            Targets to draw in each panel; None draws all datasets.
        yerrloattrib_upper, yerrhiattrib_upper : Optional[str], default None
            Columns for the upper panel's lower/upper y errors.
        yerrloattrib_lower, yerrhiattrib_lower : Optional[str], default None
            Columns for the lower panel's lower/upper y errors.
        offset_error : bool, default False
            Interpret the error columns as offsets from the nominal
            values; by default they are absolute (lo, hi) positions.
        xlabel : Optional[str], default None
            X-axis label (drawn under the lower panel).
        xmin, xmax : Optional[float], default None
            X-axis range.
        ylabel_upper, ylabel_lower : Optional[str], default None
            Per-panel y-axis labels.
        ymin_upper, ymax_upper, ymin_lower, ymax_lower : Optional[float], default None
            Per-panel y-axis ranges.
        ypad_upper, ypad_lower : Optional[float], default 0.3
            Per-panel y-axis padding fractions.
        title : Optional[str], default None
            Plot title.
        logx : bool, default False
            Use a logarithmic x-axis.
        logy_upper, logy_lower : bool, default False
            Per-panel logarithmic y-axis.
        legend_order_upper, legend_order_lower : Optional[list[str]], default None
            Per-panel legend entry order; bare dataset names address the
            entries within the panel.

        Returns
        -------
        (Axes, Axes)
            The upper and lower axes.
        """
        self.reset_metadata()

        # the panels are the frame's axis domains: each resolves its own
        # color cycle (color_cycle_map['upper'/'lower'], falling back to the
        # shared cycle) and its per-axis styles
        ax_upper, ax_lower = self.draw_frame(
            frametype='multirow',
            nrows=2,
            domains=('upper', 'lower'),
            sharex=True,
            logxs=(logx, logx),
            logys=(logy_upper, logy_lower)
        )

        for (domain, ax, targets, yattrib,
             yerrloattrib, yerrhiattrib) in [
            ('upper', ax_upper, targets_upper, yattrib_upper, yerrloattrib_upper, yerrhiattrib_upper),
            ('lower', ax_lower, targets_lower, yattrib_lower, yerrloattrib_lower, yerrhiattrib_lower)
        ]:
            for target in self.resolve_targets(targets):
                self.draw_single_target(
                    ax,
                    target=target,
                    xattrib=xattrib,
                    yattrib=yattrib,
                    yerrloattrib=yerrloattrib,
                    yerrhiattrib=yerrhiattrib,
                    offset_error=offset_error,
                    domain=domain
                )

        self.draw_axis_components(ax_upper, ylabel=ylabel_upper, title=title)
        self.draw_axis_components(ax_lower, xlabel=xlabel, ylabel=ylabel_lower)
        self.set_axis_range(ax_upper, xmin=xmin, xmax=xmax,
                            ymin=ymin_upper, ymax=ymax_upper, ypad=ypad_upper)
        self.set_axis_range(ax_lower, xmin=xmin, xmax=xmax,
                            ymin=ymin_lower, ymax=ymax_lower, ypad=ypad_lower)

        # render any framework-registered artists (add_hline, ...) on both panels
        self.finalize()

        if self.config['draw_legend']:
            for panel, ax, order in [
                ('upper', ax_upper, legend_order_upper),
                ('lower', ax_lower, legend_order_lower)
            ]:
                # only the panel's own overrides are passed on: draw_legend
                # itself merges the base 'legend' entry underneath
                legend_styles = self.get_target_styles('legend', panel, merge=False)
                self.draw_legend(
                    ax,
                    targets=self._qualify_legend_order(order, panel),
                    **legend_styles
                )
        return ax_upper, ax_lower
