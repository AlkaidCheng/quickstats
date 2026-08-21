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
    Plot 1D data on vertically stacked panels sharing the x-axis, one panel
    per entry of ``panel_datasets``.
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
        panel_datasets: Optional[list[Union[str, list[str]]]] = None,
        yerrloattribs: Optional[Union[str, list[str]]] = None,
        yerrhiattribs: Optional[Union[str, list[str]]] = None,
        offset_error: bool = False,
        xlabel: Optional[str] = None,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        ylabels: Optional[Union[str, list[str]]] = None,
        ymins: Optional[Union[float, list[float]]] = None,
        ymaxs: Optional[Union[float, list[float]]] = None,
        ypads: Optional[Union[float, list[float]]] = None,
        title: Optional[str] = None,
        logx: bool = False,
        logys: Union[bool, list[bool]] = False,
        legend_order: Optional[list[str]] = None,
        height_ratios: Optional[list[float]] = None,
        hspace: Optional[float] = None
    ) -> Union[np.ndarray, list[Axes]]:
        """
        Draw the stacked panels. With several datasets loaded,
        `panel_datasets` assigns them to panels, one entry per panel
        (each a dataset name or a list of names) and is required. When
        it is omitted for a lone named dataset, or for a single unnamed
        DataFrame (where it must be omitted), `yattribs` sets the
        panels: one per listed column. Scalar-valued per-panel options
        (`yattribs`, `ylabels`, `ymins`, ..., `logys`) broadcast to
        every panel while list-valued ones must match the panel count.
        Returns the array of panel axes (a one-element list for a
        single panel).
        """
        n_auto_panels = (len(yattribs) if is_indexable_sequence(yattribs)
                         else 1)
        if not isinstance(self.data, dict):
            # a lone unnamed dataset: the only spellable entries would be
            # placeholder Nones, so the panels follow yattribs instead
            if panel_datasets is not None:
                raise ValueError(
                    'with a single unnamed dataset, `panel_datasets` must '
                    'be left as None: the panels follow `yattribs`, one '
                    'panel per entry.'
                )
            panel_datasets = [None] * n_auto_panels
        elif panel_datasets is None:
            if len(self.data) == 1:
                panel_datasets = [next(iter(self.data))] * n_auto_panels
            else:
                raise ValueError(
                    '`panel_datasets` is required when several datasets '
                    'are loaded: one entry per panel, each the dataset '
                    'name or the list of names drawn in that panel.'
                )
        nrows = len(panel_datasets)

        kwargs = {}
        for name, args, kind in [('yattribs', yattribs, 'string'),
                                 ('yerrloattribs', yerrloattribs, 'string'),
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
                    f'`{name}` must be a {kind} or a list of {kind} with size matching the number of panels from `panel_datasets`'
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
            datasets = panel_datasets[index]
            # a bare entry means a one-dataset panel; None is the name of
            # single-frame data's un-named dataset, so it normalizes like a
            # string
            if datasets is None or isinstance(datasets, str):
                datasets = [datasets]
            domain = AXES_DOMAIN_FMT.format(index=index)
            for name in datasets:
                self.draw_single_dataset(
                    ax,
                    name=name,
                    xattrib=xattrib,
                    yattrib=kwargs['yattribs'][index],
                    yerrloattrib=kwargs['yerrloattribs'][index],
                    yerrhiattrib=kwargs['yerrhiattribs'][index],
                    offset_error=offset_error,
                    domain=domain
                )

        self.finalize()

        for index, ax in enumerate(axes):
            ax_title = title if index == 0 else None
            self.draw_axis_components(ax, xlabel=xlabel, ylabel=kwargs['ylabels'][index], title=ax_title)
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
