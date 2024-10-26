from __future__ import annotations

from typing import Dict, Optional, Union, List, Any
from collections import defaultdict

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from quickstats.core import mappings as mp
from .colors import ColormapType
from .multi_data_plot import MultiDataPlot
from .stat_plot_config import StatPlotConfig

PlotStyles = Dict[str, Any]
StatConfigs = List[StatPlotConfig]
TargetType = Optional[Union[str, List[Optional[str]]]]

class General1DPlot(MultiDataPlot):
    """
    Class for plotting general 1D data.
    """

    COLOR_CYCLE: str = 'default'

    STYLES: PlotStyles = {
        'plot': {
            'marker': 'o',
            'markersize': 8
        },
        'fill_between': {
            'alpha': 0.3,
            'hatch': None,
            'linewidth': 1.0,
        },
    }

    CONFIG: Dict[str, bool] = {
        'isolate_error_legend': False,
        'inherit_color': True,
        'error_on_top': True,
        'draw_legend': True
    }

    def __init__(
        self,
        data_map: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
        color_cycle: Optional[ColormapType] = None,
        label_map: Optional[Dict[str, str]] = None,
        styles: Optional[Union[PlotStyles, str]] = None,
        styles_map: Optional[Dict[str, Union[PlotStyles, str]]] = None,
        analysis_label_options: Optional[Union[str, Dict[str, Any]]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Initialize General1DPlot.

        Parameters
        ----------
        data_map : Union[pd.DataFrame, Dict[str, pd.DataFrame]]
            Data to plot, single DataFrame or dictionary of DataFrames
        color_cycle : Optional[ColormapType], default None
            Color cycle for plots
        label_map : Optional[Dict[str, str]], default None
            Mapping of targets to display labels
        styles : Optional[Union[PlotStyles,str]], default None
            Global plot styles
        styles_map : Optional[Dict[str, Union[PlotStyles, str]]], default None
            Target-specific style overrides
        analysis_label_options : Optional[Union[str, Dict[str, Any]]], default None
            Options for analysis labels
        config : Optional[Dict[str, Any]], default None
            Plot configuration parameters
        """
        self.stat_configs: Dict[Optional[str], StatConfigs] = {}
        super().__init__(
            data_map=data_map,
            color_cycle=color_cycle,
            label_map=label_map,
            styles=styles,
            styles_map=styles_map,
            analysis_label_options=analysis_label_options,
            config=config,
        )

    def configure_stats(
        self,
        stat_configs: StatConfigs,
        targets: TargetType = None,
        extend: bool = True,
    ) -> None:
        """
        Configure statistical annotations for targets.

        Parameters
        ----------
        stat_configs : List[StatPlotConfig]
            Statistical configurations to apply
        targets : Optional[Union[str, List[Optional[str]]]], default None
            Targets to configure, if None applies to all
        extend : bool, default True
            Whether to extend existing configurations
        """
        if not isinstance(targets, list):
            targets = [targets]
            
        for target in targets:
            if extend and target in self.stat_configs:
                self.stat_configs[target].extend(stat_configs)
            else:
                self.stat_configs[target] = stat_configs

    def draw_single_data(
        self,
        ax: Axes,
        data: pd.DataFrame,
        xattrib: str,
        yattrib: str,
        yerrloattrib: Optional[str] = None,
        yerrhiattrib: Optional[str] = None,
        styles: Optional[PlotStyles] = None,
        stat_configs: Optional[StatConfigs] = None,
        domain: Optional[str] = None,
    ) -> None:
        """
        Draw single dataset with optional error bands and statistics.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axes to draw on
        data : pd.DataFrame
            Data to plot
        xattrib : str
            Column name for x values
        yattrib : str
            Column name for y values
        yerrloattrib : Optional[str], default None
            Column name for lower y errors
        yerrhiattrib : Optional[str], default None
            Column name for upper y errors
        styles : Optional[PlotStyles], default None
            Styles for this dataset
        stat_configs : Optional[StatConfigs], default None
            Statistical configurations
        domain : Optional[str], default None
            Domain name for this dataset
        """
        data = data.reset_index()
        x = data[xattrib].values
        y = data[yattrib].values
        
        indices = np.argsort(x)
        x = x[indices]
        y = y[indices]

        handles: Dict[str, Any] = {}
        styles = mp.concat((self.styles, styles), copy=True)
        styles = defaultdict(dict, styles)

        label = self.label_map.get(domain, domain)
        plot_handle = ax.plot(x, y, label=label, **styles['plot'])
        handles[domain] = plot_handle[0] if len(plot_handle) == 1 else plot_handle

        if yerrloattrib and yerrhiattrib:
            yerrlo = data[yerrloattrib].values[indices]
            yerrhi = data[yerrhiattrib].values[indices]
            
            if self.config['inherit_color']:
                styles['fill_between'].setdefault('color', handles[domain].get_color())
                
            zorder = handles[domain].get_zorder()
            styles['fill_between'].setdefault('zorder', 
                zorder + 0.1 if self.config['error_on_top'] else zorder - 0.1)
            
            error_domain = self.label_map.format(domain, 'error')
            error_label = self.label_map.get(error_domain, error_domain)
            error_handle = ax.fill_between(
                x, yerrlo, yerrhi,
                label=error_label,
                **styles['fill_between']
            )
            
            if not self.config['isolate_error_legend']:
                handles[domain] = (handles[domain], error_handle)
            else:
                handles[error_domain] = error_handle

        if stat_configs:
            for i, stat_config in enumerate(stat_configs):
                stat_config.set_data(y)
                stat_handle = stat_config.apply(ax, handles[domain])
                stat_domain = self.label_map.format(domain, f"stat_handle_{i}")
                handles[stat_domain] = stat_handle

        self.update_legend_handles(handles)
        self.legend_order.extend(handles.keys())

    def draw(
        self,
        xattrib: str,
        yattrib: str,
        yerrloattrib: Optional[str] = None,
        yerrhiattrib: Optional[str] = None,
        targets: Optional[List[str]] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        ymin: Optional[float] = None,
        ymax: Optional[float] = None,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        ypad: float = 0.3,
        logx: bool = False,
        logy: bool = False,
        draw_stats: bool = True,
        legend_order: Optional[List[str]] = None,
    ) -> Axes:
        """
        Draw complete plot with all datasets.

        Parameters
        ----------
        xattrib : str
            Column name for x values
        yattrib : str
            Column name for y values
        yerrloattrib : Optional[str], default None
            Column name for lower y errors
        yerrhiattrib : Optional[str], default None
            Column name for upper y errors
        targets : Optional[List[str]], default None
            Targets to plot
        xlabel : Optional[str], default None
            X-axis label
        ylabel : Optional[str], default None
            Y-axis label
        ymin, ymax : Optional[float], default None
            Y-axis limits
        xmin, xmax : Optional[float], default None
            X-axis limits
        ypad : float, default 0.3
            Y-axis padding fraction
        logx, logy : bool, default False
            Use logarithmic scale
        draw_stats : bool, default True
            Draw statistical annotations
        legend_order : Optional[List[str]], default None
            Custom legend order

        Returns
        -------
        matplotlib.axes.Axes
            The plotted axes
        """
        self.reset_metadata()
        ax = self.draw_frame(logx=logx, logy=logy)

        targets = self.resolve_targets(targets)
        for target in targets:
            self.draw_single_data(
                ax,
                self.data_map[target],
                xattrib=xattrib,
                yattrib=yattrib,
                yerrloattrib=yerrloattrib,
                yerrhiattrib=yerrhiattrib,
                styles=self.styles_map.get(target),
                stat_configs=self.stat_configs.get(target) if draw_stats else None,
                domain=target
            )

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel)
        self.set_axis_range(ax, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, ypad=ypad)
        self.finalize(ax)
        
        if legend_order is not None:
            self.legend_order = legend_order
            
        if self.config['draw_legend']:
            self.draw_legend(ax)

        return ax