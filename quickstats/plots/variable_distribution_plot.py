from typing import Optional, Union, Dict, List, Sequence

import pandas as pd
import numpy as np

from matplotlib import colors
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from quickstats.plots import AbstractPlot, get_color_cycle
from quickstats.plots.template import ratio_frames, suggest_markersize, centralize_axis
from quickstats.utils.common_utils import combine_dict
from quickstats.maths.numerics import safe_div
from quickstats.maths.statistics import min_max_to_range, get_hist_data

from .core import PlotFormat, ErrorDisplayFormat

class VariableDistributionPlot(AbstractPlot):
    
    COLOR_CYCLE = "simple_contrast"
    
    STYLES = {
        "hist": {
            'histtype' : 'step',
            'linestyle': '-'
        },
        "bar": {
            'linewidth' : 0,
            'alpha'     : 0.5
        },
        "fill_between": {
            'alpha' : 0.5
        },
        'errorbar': {
            "marker": 'o',
            "markersize": None,
            "linewidth": 0,
            "elinewidth": 1,
            "capsize": 3,
            "capthick": 1
        },        
    }
    
    CONFIG = {
        'ratio_line_styles':{
            'color': 'gray',
            'linestyle': '--'
        },
        'plot_format': 'hist',
        'error_format': 'shade'
    }
    
    def __init__(self, data_map:Union["pandas.DataFrame", Dict[str, "pandas.DataFrame"]],
                 plot_options:Optional[Dict]=None,
                 label_map:Optional[Dict]=None,
                 color_cycle:Optional[Union[List, str, "ListedColorMap"]]=None,
                 styles:Optional[Union[Dict, str]]=None,
                 analysis_label_options:Optional[Dict]=None,
                 config:Optional[Dict]=None,
                 verbosity:Optional[Union[int, str]]='INFO'):
        """
            Parameters
            ----------------------------------------------------------------------------
            data_map: pandas.DataFrame or dictionary of pandas.DataFrame
                Input dataframe(s). If a dictionary is given, it should be of the form
                {<sample_name>: <pandas.DataFrame>}
            plot_options: dicionary
                A dictionary containing the plot options for various group of samples.
                It should be of the form
                { <sample_group>:
                  {
                    "samples": <list of sample names>,
                    "styles" : <options in mpl.hist or mpl.errorbar>,
                    "error_styles": <options in mpl.bar>
                  }
                }
                where "styles" should match the options available in mpl.hist if
                `plot_format` = "hist" or mpl.errorbar if `plot_format` = "errorbar";
                "error_styles" should match the options available in mpl.errorbar if
                `error_format` = "errorbar", mpl.bar if `plot_format` = "shade" or
                mpl.fill_between if `error_format` = "fill"
                Note: If both `plot_format` and `error_format` are errorbar, "styles"
                will be used instead of "error_styles" for the error styles.
                
        """
        self.load_data(data_map)
        self.plot_options = plot_options
        self.label_map = label_map
        super().__init__(color_cycle=color_cycle,
                         styles=styles,
                         analysis_label_options=analysis_label_options,
                         config=config,
                         verbosity=verbosity)
    
    def load_data(self, data_map:Dict[str, pd.DataFrame]):
        if not isinstance(data_map, dict):
            data_map = {None: data_map}
        self.data_map = data_map
        
    def set_plot_format(self, plot_format:str):
        self.config['plot_format'] = PlotFormat.parse(plot_format)
        
    def set_error_format(self, error_format:str):
        self.config['error_format'] = ErrorDisplayFormat.parse(error_format)
        
    def is_single_data(self):
        return (None in self.data_map) and (len(self.data_map) == 1)
    
    def resolve_plot_options(self, plot_options:Optional[Dict]=None,
                             targets:Optional[List[str]]=None):
        plot_format = PlotFormat.parse(self.config['plot_format'])
        error_format = ErrorDisplayFormat.parse(self.config['error_format'])
        if self.is_single_data():
            if targets is not None:
                raise ValueError('no targets should be specified if only a single set of input data is given')
            targets = [None]
        elif targets is None:
            if plot_options is not None:
                targets = list(plot_options.keys())
            elif isinstance(self.data_map, dict):
                targets = list(self.data_map.keys())
        final_plot_options = {}
        colors = self.get_colors()
        n_colors, color_i = len(colors), 0
        if plot_options is None:
            plot_options = {}
        if self.label_map is not None:
            label_map = self.label_map
        else:
            label_map = {}
        for target in targets:
            options = combine_dict(plot_options.get(target, {}))
            # use default styles if not specified
            if 'styles' not in options:
                options['styles'] = combine_dict(self.get_styles(plot_format.mpl_method))
            if 'color' not in options['styles']:
                if color_i == n_colors:
                    self.stdout.warning("WARNING: Number of targets is more than the number of colors "
                                        "available in the color map. The colors will be repeated.")
                options['styles']['color'] = colors[color_i % n_colors]
                color_i += 1
            if 'label' not in options['styles']:
                options['styles']['label'] = label_map.get(target, target)
            if 'samples' not in options:
                options['samples'] = [target]
            if 'error_styles' not in options:
                options['error_styles'] = combine_dict(self.get_styles(error_format.mpl_method))
            if 'color' not in options['error_styles']:
                options['error_styles']['color'] = options['styles']['color']
            final_plot_options[target] = options
        return final_plot_options
        
    def _draw_data(self, ax, x:np.ndarray, y:np.ndarray,
                   xerr:Optional[np.ndarray]=None,
                   yerr:Optional[np.ndarray]=None,
                   styles:Optional[Dict]=None,
                   error_format:Optional[Union[ErrorDisplayFormat, str]]="shade",
                   error_styles:Optional[Dict]=None):
        combined_options = combine_dict(self.styles['errorbar'], styles)
        error_format = ErrorDisplayFormat.parse(error_format)
        if error_format is None:
            combined_options['elinewidth'] = 0
            combined_options['capsize'] = 0
            combined_options['capthick'] = 0
            handle = ax.errorbar(x, y, xerr=xerr, yerr=yerr,
                                 **combined_options)
        elif (error_format == ErrorDisplayFormat.ERRORBAR):
            combined_options = combine_dict(combined_options, error_styles)
            handle = ax.errorbar(x, y, xerr=xerr, yerr=yerr,
                                 **combined_options)
        elif (error_format == ErrorDisplayFormat.FILL):
            combined_options['capsize'] = 0
            combined_options['capthick'] = 0
            handle = ax.errorbar(x, y, xerr=xerr, yerr=yerr,
                                 **combined_options)
            fill_options = combine_dict(self.styles['fill_between'], error_styles)
            if "zorder" not in fill_options:
                fill_options["zorder"] = 5
            if yerr is not None:
                handle_fill = ax.fill_between(x, y - yerr, y + yerr,
                                              **fill_options)
            else:
                handle_fill = None
        elif (error_format == ErrorDisplayFormat.SHADE):
            combined_options['capsize'] = 0
            combined_options['capthick'] = 0
            handle = ax.errorbar(x, y, xerr=xerr, yerr=yerr,
                                 **combined_options)
            bar_options = combine_dict(error_styles)
            if ('color' not in bar_options) and ('color' in combined_options):
                bar_options['color'] = combined_options['color']
            if isinstance(yerr, tuple):
                handle = ax.bar(x=x, height=yerr[0] + yerr[1],
                                bottom=y - yerr[0], width=xerr,
                                **bar_options, zorder=-1)
            else:                
                handle = ax.bar(x=x, height=2*yerr,
                                bottom=y - yerr, width=2*xerr,
                                **bar_options, zorder=-1)
        else:
            raise RuntimeError(f"unkown error display format: {error_format}")
        return handle
        
    def draw_comparison(self, ax, reference_data, target_data, 
                        xlabel:str="", ylabel:str="",  mode:str="ratio",
                        styles:Optional[Dict]=None, show_error:bool=True,
                        error_format:Optional[Union[ErrorDisplayFormat, str]]="shade",
                        error_styles:Optional[Dict]=None,
                        draw_ratio_line:bool=True):
        if not np.allclose(target_data['x'], reference_data['x']):
            raise RuntimeError("cannot compare two distributions with different binnings")
        comp_data = {}
        comp_data['x'] = reference_data['x']
        comp_data['yerr'] = 0
        comp_data['xerr'] = reference_data['xerr']
        if reference_data['yerr'] is None:
            if isinstance(target_data['yerr'], tuple):
                yerr_ref = (np.zeros(reference_data['y'].shape), np.zeros(reference_data['y'].shape))
            else:
                yerr_ref = np.zeros(reference_data['y'].shape)
        else:
             yerr_ref = reference_data['yerr']
        if target_data['yerr'] is None:
            if isinstance(reference_data['yerr'], tuple):
                yerr_tgt = (np.zeros(target_data['y'].shape), np.zeros(target_data['y'].shape))
            else:
                yerr_tgt = np.zeros(target_data['y'].shape)
        else:
             yerr_tgt = target_data['yerr']
        if mode == "ratio":
            vmode = 0
        elif mode in ["diff", "difference"]:
            vmode = 1
        else:
            raise ValueError(f"unsupported mode \"{mode}\", choose between \"ratio\" and \"difference\"")
        if vmode == 0:
            comp_data['y'] = safe_div(target_data['y'], reference_data['y'], True)
            if isinstance(yerr_ref, tuple):
                errlo = np.sqrt(safe_div(yerr_ref[0], reference_data['y'], True)**2 + 
                                safe_div(yerr_tgt[0], target_data['y'], True)**2)
                errhi = np.sqrt(safe_div(yerr_ref[1], reference_data['y'], True)**2 + 
                                safe_div(yerr_tgt[1], target_data['y'], True)**2)
                comp_data['yerr'] = (errlo, errhi)
            else:
                comp_data['yerr'] = np.sqrt(safe_div(yerr_ref, reference_data['y'], True)**2 + 
                                            safe_div(yerr_tgt, target_data['y'], True)**2)
        elif vmode == 1:
            comp_data['y'] = target_data['y'] - reference_data['y']
            if isinstance(yerr_ref, tuple):
                errlo = np.sqrt(yerr_ref[0]**2 + yerr_tgt[0]**2)
                errhi = np.sqrt(yerr_ref[1]**2 + yerr_tgt[1]**2)
                comp_data['yerr'] = (errlo, errhi)
            else:
                comp_data['yerr'] = np.sqrt(yerr_ref**2 + yerr_tgt**2)
            
        styles = combine_dict(styles)
        if styles.get('markersize', None) is None:
            nbins = len(comp_data['x'])
            styles['markersize'] = suggest_markersize(nbins)
            
        if not show_error:
            error_format = None
        x = comp_data['x']
        y = comp_data['y']
        xerr = comp_data['xerr']
        yerr = comp_data['yerr']
        handle = self._draw_data(ax, x, y, xerr, yerr,
                                 styles=styles,
                                 error_format=error_format,
                                 error_styles=error_styles)
            
        ylim = list(ax.get_ylim())
        if ylim[0] > np.min(y):
            ylim[0] = np.min(y)
        if ylim[1] < np.max(y):
            ylim[1] = np.max(y)
        ax.set_ylim(ylim)
        
        if vmode == 0:
            centralize_axis(ax, which="y", ref_value=1)
            if draw_ratio_line:
                ratio_linestyles = self.config['ratio_line_styles']
                ax.axhline(1, zorder=0, **ratio_linestyles)
        elif vmode == 1:
            centralize_axis(ax, which="y", ref_value=0)
            if draw_ratio_line:
                ratio_linestyles = self.config['ratio_line_styles']
                ax.axhline(0, zorder=0, **ratio_linestyles)
        if not ylabel:
            if vmode == 0:
                ylabel = "Fit / Data"
            elif vmode == 1:
                ylabel = "Fit - Data"
            else:
                ylabel = ""
        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel)
        return handle
    
    def deduce_bin_range(self, samples:List[str], column_name:str):
        xmin = None
        xmax = None
        for sample in samples:
            df = self.data_map[sample]
            x = df[column_name].values
            if xmin is None:
                xmin = np.min(x)
            else:
                xmin = min(xmin, np.min(x))
            if xmax is None:
                xmax = np.max(x)
            else:
                xmax = min(xmax, np.max(x))
        return (xmin, xmax)
    
    def draw_error(self, ax, hist_data, bin_edges:np.ndarray,
                   error_format:Union[ErrorDisplayFormat, str],
                   styles:Optional[Dict]=None):
        if styles is None:
            styles = {}
        error_format = ErrorDisplayFormat.parse(error_format)
        x, y, yerr = hist_data['x'], hist_data['y'], hist_data['yerr']
        if error_format == ErrorDisplayFormat.FILL:
            if isinstance(yerr, tuple):
                handle = ax.fill_between(x, y - yerr[0], y + yerr[1],
                                         **styles, zorder=-1)
            else:
                handle = ax.fill_between(x, y - yerr, y + yerr,
                                         **styles, zorder=-1)
        elif error_format == ErrorDisplayFormat.SHADE:
            bin_widths = np.diff(bin_edges)
            if isinstance(yerr, tuple):
                handle = ax.bar(x=x, height=yerr[0] + yerr[1],
                                bottom=y - yerr[0], width=bin_widths,
                                **styles, zorder=-1)
            else:
                handle = ax.bar(x=x, height=2*yerr,
                                bottom=y - yerr, width=bin_widths,
                                **styles, zorder=-1)
        elif error_format == ErrorDisplayFormat.ERRORBAR:
            handle = ax.errorbar(**hist_data, **styles)
        else:
            handle = None
        return handle
    
    def draw(self, column_name:str, weight_name:Optional[str]="weight",
             targets:Optional[List[str]]=None,
             xlabel:str="", ylabel:str="Fraction of Events / {bin_width:.2f}",
             bins:Union[int, Sequence]=25, bin_range:Optional[Sequence]=None,
             normalize:bool=True, show_error:bool=True,
             xmin:Optional[float]=None, xmax:Optional[float]=None,
             ypad:float=0.4, rescale_by:Optional[float]=None, logy:bool=False,
             comparison_options:Optional[Union[Dict, List[Dict]]]=None):
        """
        
        Arguments:
            column_name: string
                Name of the variable in the dataframe(s).
            weight_name: (optional) string, default = "weight"
                If specified, weight the histogram by the "weight_name" variable
                in the dataframe.
            targets: (optional) list of str
                List of target inputs to be included in the plot. All inputs are
                included by default.
            xlabel: string, default = "Score"
                Label of x-axis.
            ylabel: string, default = "Fraction of Events / {bin_width}"
                Label of y-axis.
            boundaries: (optional) list of float
                If specified, draw score boundaries at given values.
            bins: int or sequence of scalars, default = 25
                If integer, it defines the number of equal-width bins in the given range.
                If sequence, it defines a monotonically increasing array of bin edges,
                including the rightmost edge.
            bin_range: (optional) (float, float)
                Range of histogram bins.
            normalize: bool, default = True
                Normalize the sum of histogram to unity.
            show_error: bool, default = True
                Whether to display data error.
            xmin: (optional) float
                Minimum range of x-axis.
            xmax: (optional) float
                Maximum range of x-axis.
            ypad: float, default = 0.4
                Fraction of the y-axis that should be padded.
            rescale_by: (optional) float
                Rescale variable values by a factor.
            logy: bool, default = False
                Use log scale for y-axis.
            comparison_options: (optional) dict or list of dict
                One or multiple dictionaries containing instructions on
                making comparison plots.                
        """
        plot_options = self.resolve_plot_options(self.plot_options, targets=targets)
        plot_format  = PlotFormat.parse(self.config['plot_format'])
        error_format = ErrorDisplayFormat.parse(self.config['error_format'])
        both_errorbar = ((plot_format == PlotFormat.ERRORBAR) and
                         (error_format == ErrorDisplayFormat.ERRORBAR))
        if comparison_options is not None:
            ax, ax_ratio = self.draw_frame(ratio_frames, logy=logy,
                                           **self.styles["ratio_frames"])
        else:
            ax = self.draw_frame(logy=logy)
        binned_data   = {}
        target_colors = {}
        if bin_range is None:
            relevant_samples = [sample for options in plot_options.values() \
                                for sample in options['samples']]
            bin_range = self.deduce_bin_range(relevant_samples, column_name)
            self.stdout.info(f"INFO: Using deduced bin range ({bin_range[0]:.3f}, {bin_range[1]:.3f})")
        for target, options in plot_options.items():
            samples, styles, error_styles = options['samples'], options['styles'], options['error_styles']
            df = pd.concat([self.data_map[sample] for sample in samples], ignore_index=True)
            x = df[column_name].values
            if rescale_by is not None:
                x = x * rescale_by
            if weight_name is not None:
                weights = df[weight_name]
            else:
                weights = None
            bin_edges = np.histogram_bin_edges(x, bins=bins, range=bin_range)
            hist_data = get_hist_data(x, weights, normalize=normalize,
                                      bin_range=bin_range, bins=bins,
                                      clip_weight=False,
                                      error_option='auto')
            binned_data[target] = hist_data
            if plot_format == PlotFormat.HIST:
                if normalize and (weights is not None):
                    weights = weights / weights.sum()
                hist_y, bin_edges, handle = ax.hist(x, bins, range=bin_range,
                                                    weights=weights, **styles,
                                                    zorder=-5)
                target_colors[target] = handle[0].get_edgecolor()
            elif plot_format == PlotFormat.ERRORBAR:
                if (not show_error) or (error_format != ErrorDisplayFormat.ERRORBAR):
                    handle = ax.errorbar(hist_data['x'], hist_data['y'], **styles)
                else:
                    handle = ax.errorbar(**hist_data, **styles)
                target_colors[target] = handle[0].get_color()
            if show_error and (not both_errorbar):
                self.draw_error(ax, hist_data, bin_edges=bin_edges,
                                error_format=error_format,
                                styles=error_styles)
        if isinstance(bins, int):
            bin_width = (bin_range[1] - bin_range[0]) / bins
            ylabel = ylabel.format(bin_width=bin_width)
        
        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel)
        self.set_axis_range(ax, xmin=xmin, xmax=xmax, ypad=ypad)

        handles, labels = ax.get_legend_handles_labels()
        new_handles = [Line2D([], [], c=h.get_edgecolor(), linestyle=h.get_linestyle(),
                       **self.styles['legend_Line2D']) if isinstance(h, Polygon) else h for h in handles]
        ax.legend(handles=new_handles, labels=labels, **self.styles['legend'])
        
        if comparison_options is not None:
            if not isinstance(comparison_options, list):
                comparison_options = [comparison_options]
            for options in comparison_options:
                reference = options['reference']
                target    = options['target']
                mode      = options.get('mode', "ratio")
                comp_ylabel = options.get('label', "")
                labelsize = options.get('labelsize', None)
                styles    = options.get('styles', {})
                error_format = options.get('error_format', 'shade')
                error_styles = options.get('error_styles', {})
                draw_ratio_line = options.get('draw_ratio_line', True)
                styles = combine_dict(styles)
                if ('color' not in styles) and (target in target_colors):
                    styles['color'] = target_colors[target]
                self.draw_comparison(ax_ratio,
                                     binned_data[reference],
                                     binned_data[target],
                                     xlabel=ax.get_xlabel(),
                                     ylabel=comp_ylabel, mode=mode,
                                     styles=styles,
                                     show_error=shade_error,
                                     error_format=error_format,
                                     error_styles=error_styles,
                                     draw_ratio_line=draw_ratio_line)
                if labelsize is not None:
                    ax_ratio.yaxis.label.set_size(labelsize)                
            ax.set(xlabel=None)
            ax.tick_params(axis="x", labelbottom=False)
                                    
        if comparison_options is not None:
            return ax, ax_ratio
        
        return ax