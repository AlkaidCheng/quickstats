from typing import Optional, Union

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from quickstats.core.typing import is_indexable_sequence
from quickstats.plots import General1DPlot
from quickstats.plots.settings import AXES_DOMAIN_FMT
from .colors import ColormapType

class MultiPanel1DPlot(General1DPlot):
    """
    Plot data as lines and/or markers on vertically stacked panels
    sharing the x-axis.

    Each panel shows one quantity — one y column of the data — against
    the common x column, with every drawn dataset overlaid in it, and
    has its own y-axis label, range, scale and legend. One column name
    draws a single panel; a list of names draws one panel per column,
    top to bottom.

    Examples
    --------
    Two quantities of one scan, one panel each::

        import numpy as np
        import pandas as pd
        from quickstats.plots import MultiPanel1DPlot

        x = np.linspace(0., 4., 21)
        df = pd.DataFrame({'x': x, 'yield': 100. * np.exp(-x),
                           'efficiency': 1. / (1. + x)})
        plot = MultiPanel1DPlot(df)
        axes = plot.draw('x', ['yield', 'efficiency'],
                         ylabels=['Yield', 'Efficiency'], xlabel='x',
                         logys=[True, False])

    Two datasets overlaid in every panel::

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
        plot = MultiPanel1DPlot({'nominal': nominal,
                                 'smoothed': smoothed})
        axes = plot.draw('mass', ['limit', 'ratio'],
                         ylabels=['Upper limit', 'Ratio'],
                         xlabel='mass [GeV]')

    The same plot with the top panel twice as tall and one dataset
    recolored in the top panel only::

        plot = MultiPanel1DPlot(
            {'nominal': nominal, 'smoothed': smoothed},
            color_map={'nominal': 'black', 'axis_0.smoothed': 'crimson'},
            styles={'gridspec': {'height_ratios': [2., 1.]}},
        )
        axes = plot.draw('mass', ['limit', 'ratio'])
    """

    STYLES = {
        'fill_between': {
             'alpha': 0.3,
             'hatch': None,
             'linewidth': 1.0
        },
        'gridspec': {
            'height_ratios': None,
            'hspace': 0.05
        }
    }

    CONFIG: dict[str, bool] = {
        'error_format': 'fill',
        'isolate_error_legend': False,
        'inherit_color': True,
        'error_on_top': True
    }

    def __init__(
        self,
        data:Union[pd.DataFrame, dict[str, pd.DataFrame]],
        color_map:Optional[dict]=None,
        color_cycle:Optional[ColormapType]=None,
        color_cycle_map:Optional[dict[str, ColormapType]]=None,
        label_map:Optional[dict]=None,
        styles:Optional[Union[dict, str]]=None,
        styles_map:Optional[dict]=None,
        config:Optional[dict]=None,
        config_map: Optional[dict] = None,
        template:Optional[Union[dict, str]]=None,
        figure_index:Optional[int]=None,
        verbosity:Union[int, str]='INFO'
    ) -> None:
        """
        Initialize MultiPanel1DPlot.

        Parameters
        ----------
        data : pandas.DataFrame or dict of (str, pandas.DataFrame)
            Input data. Either a single DataFrame or a dictionary mapping
            dataset names to DataFrames.
        color_map : dict, optional
            Color overrides by dataset name; a panel-scoped
            ``'axis_<i>.<dataset>'`` entry overrides the bare entry for
            that panel alone (the same scoping applies in `label_map`,
            `styles` and `config_map`).
        color_cycle : ColormapType, optional
            Color cycle for automatic color assignment.
        color_cycle_map : dict, optional
            Per-dataset color-cycle overrides, replacing the color cycle
            for the datasets they address.
        label_map : dict, optional
            Mapping of datasets to display labels.
        styles : dict or str, optional
            Global style overrides.
        styles_map : dict, optional
            Per-domain style overrides, merged over `styles`.
        config : dict, optional
            Plot configuration overrides. See
            :attr:`MultiPanel1DPlot.CONFIG`.
        config_map : dict, optional
            Per-domain configuration overrides.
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
        super().__init__(
            data=data,
            color_map=color_map,
            color_cycle=color_cycle,
            color_cycle_map=color_cycle_map,
            label_map=label_map,
            styles=styles,
            styles_map=styles_map,
            config=config,
            config_map=config_map,
            template=template,
            figure_index=figure_index,
            verbosity=verbosity
        )

    def draw(
        self,
        xattrib: str,
        yattribs: Union[str, list[str]],
        datasets: Optional[list[Union[str, list[str]]]] = None,
        yerrloattribs: Optional[Union[str, list[str]]] = None,
        yerrhiattribs: Optional[Union[str, list[str]]] = None,
        offset_error: bool = False,
        xlabel: Optional[str] = None,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        ylabels: Optional[Union[str, list[str]]] = None,
        ymins: Optional[Union[float, list[float]]] = None,
        ymaxs: Optional[Union[float, list[float]]] = None,
        ypads: Union[float, list[float]] = 0.3,
        title: Optional[str] = None,
        logx: bool = False,
        logys: Union[bool, list[bool]] = False,
        legend_order: Optional[list[str]] = None,
        height_ratios: Optional[list[float]] = None,
        hspace: Optional[float] = None
    ) -> Union[np.ndarray, list[Axes]]:
        """
        Draw the stacked panels, one per `yattribs` column.

        Parameters
        ----------
        xattrib : str
            Column name for the x values, shared by all panels.
        yattribs : str or list of str
            Column name(s) for the y values: one panel per column, top
            to bottom.
        datasets : list, optional
            Dataset names overlaid in every panel, in order; defaults
            to every loaded dataset. Must be left as None for a single
            unnamed DataFrame. Each panel may also take its own
            selection — a list with one entry per panel, each a name or
            a list of names — though overlaying the same datasets in
            every panel is the recommended use.
        yerrloattribs, yerrhiattribs : str or list of str, optional
            Column names for the lower/upper y errors, per panel; a
            single name applies to every panel.
        offset_error : bool, default False
            Interpret the error columns as offsets from the nominal
            values; by default they are absolute (lo, hi) positions.
        xlabel : str, optional
            X-axis label, drawn under the last panel.
        xmin, xmax : float, optional
            X-axis limits, shared by all panels.
        ylabels : str or list of str, optional
            Y-axis label, per panel; a single label applies to every
            panel.
        ymins, ymaxs : float or list of float, optional
            Y-axis limits, per panel; a single value applies to every
            panel.
        ypads : float or list of float, default 0.3
            Y-axis padding fraction, per panel; a single value applies
            to every panel.
        title : str, optional
            Plot title, drawn above the top panel.
        logx : bool, default False
            Use a logarithmic x-axis.
        logys : bool or list of bool, default False
            Use a logarithmic y-axis, per panel; a single boolean
            applies to every panel.
        legend_order : list of str, optional
            Order of the legend entries, by dataset name, applied to
            every panel; a panel shows only the listed entries it drew.
            When None, each panel legends its own entries in drawing
            order.
        height_ratios : list of float, optional
            Relative panel heights, overriding the ``gridspec`` styles
            entry.
        hspace : float, optional
            Vertical gap between the panels, overriding the
            ``gridspec`` styles entry.

        Returns
        -------
        list of matplotlib.axes.Axes
            The panel axes, top to bottom (a one-element list for a
            single panel).

        Raises
        ------
        ValueError
            If a `yattribs` column is repeated, a dataset name is
            unknown, or a list-valued per-panel option does not have
            one entry per panel.
        """
        columns = (list(yattribs) if is_indexable_sequence(yattribs)
                   else [yattribs])
        duplicated = {c for c in columns if columns.count(c) > 1}
        if duplicated:
            raise ValueError(
                f'duplicated column(s) in `yattribs`: {sorted(duplicated)}'
            )
        nrows = len(columns)
        # a selection holding a list entry is the per-panel form: one
        # entry per panel, a bare name meaning a one-dataset panel; a flat
        # list of names is the same overlay in every panel
        if datasets is not None and any(
                not isinstance(entry, str) for entry in datasets):
            if len(datasets) != nrows:
                raise ValueError(
                    'a per-panel `datasets` selection needs one entry '
                    'per `yattribs` column'
                )
            panel_names = [
                self.resolve_datasets(
                    [entry] if isinstance(entry, str) else list(entry))
                for entry in datasets
            ]
        else:
            panel_names = [self.resolve_datasets(datasets)] * nrows

        kwargs = {}
        for name, args, kind in [('yerrloattribs', yerrloattribs, 'string'),
                                 ('yerrhiattribs', yerrhiattribs, 'string'),
                                 ('ylabels', ylabels, 'string'),
                                 ('ymins', ymins, 'number'),
                                 ('ymaxs', ymaxs, 'number'),
                                 ('ypads', ypads, 'number'),
                                 ('logys', logys, 'boolean')]:
            if not is_indexable_sequence(args):
                args = [args] * nrows
            if len(args) != nrows:
                raise ValueError(
                    f'`{name}` must be a {kind} or a list of {kind} with size matching the number of panels from `yattribs`'
                )
            kwargs[name] = args

        gridspec = {}
        if height_ratios is not None:
            gridspec['height_ratios'] = height_ratios
        if hspace is not None:
            gridspec['hspace'] = hspace
        custom_styles = {
            'gridspec': gridspec
        }
        axes = self.draw_frame(
            nrows=nrows,
            frametype='multirow',
            logxs=logx,
            logys=kwargs['logys'],
            styles=custom_styles
        )
        if nrows == 1:
            axes = [axes]

        for index, ax in enumerate(axes):
            domain = AXES_DOMAIN_FMT.format(index=index)
            for name in panel_names[index]:
                self.draw_single_dataset(
                    ax,
                    name=name,
                    xattrib=xattrib,
                    yattrib=columns[index],
                    yerrloattrib=kwargs['yerrloattribs'][index],
                    yerrhiattrib=kwargs['yerrhiattribs'][index],
                    offset_error=offset_error,
                    domain=domain
                )

        self.finalize()

        for index, ax in enumerate(axes):
            ax_title = title if index == 0 else None
            ax_xlabel = xlabel if index == nrows - 1 else None
            self.draw_axis_components(ax, xlabel=ax_xlabel,
                                      ylabel=kwargs['ylabels'][index],
                                      title=ax_title)
            self.set_axis_range(
                ax, xmin=xmin, xmax=xmax,
                ymin=kwargs['ymins'][index],
                ymax=kwargs['ymaxs'][index],
                ypad=kwargs['ypads'][index]
            )

        if self.config['draw_legend']:
            # every entry registers under its panel's axis domain, so without
            # an explicit order each panel legends its own labeled entries in
            # registration order; the framework default targets carry the full
            # 'axis_<i>.<name>' paths, which must be cut back to panel-local
            # names before draw_legend re-scopes them with the panel domain
            labeled = (
                self.get_labeled_legend_domains()
                if legend_order is None else None
            )
            for index, ax in enumerate(axes):
                domain = AXES_DOMAIN_FMT.format(index=index)
                if labeled is not None:
                    prefix = domain + self.legend_data.separator
                    targets = [
                        name[len(prefix):] for name in labeled
                        if name.startswith(prefix)
                    ]
                else:
                    targets = legend_order
                legend_styles = self.get_target_styles(
                    'legend',
                    target=domain,
                    merge=True
                )
                self.draw_legend(
                    ax,
                    domains=domain,
                    targets=targets,
                    **legend_styles
                )

        return axes
