from typing import Optional, Union, Dict, List

from cycler import cycler

from quickstats.plots.color_schemes import QUICKSTATS_PALETTES

from quickstats.plots import AbstractPlot
from quickstats.plots.template import suggest_markersize
from quickstats.utils.common_utils import combine_dict

class PdfDistributionPlot(AbstractPlot):
    
    COLOR_CYCLE = QUICKSTATS_PALETTES['default']
    
    def __init__(self, collective_data,
                 plot_options:Optional[Dict]=None,
                 label_map:Optional[Dict]=None,
                 color_cycle:Optional[Dict]=None,
                 styles:Optional[Union[Dict, str]]='pdf_dist',
                 analysis_label_options:Optional[Union[Dict, str]]=None,
                 figure_index:Optional[int]=None):
        super().__init__(styles=styles, figure_index=figure_index,
                         analysis_label_options=analysis_label_options)
        self.collective_data = collective_data
        self.legend_order = list(collective_data.keys())
        if plot_options is None:
            self.plot_options = {}
        else:
            self.plot_options = plot_options
        if label_map is None:
            self.label_map = {}
        else:
            self.label_map = label_map
        if color_cycle is None:
            self.prop_cycle = (cycler(color=self.COLOR_CYCLE))
        else:
            self.prop_cycle = (cycler(color=color_cycle))

    def get_error_data(self, data):
        xerr = data.get('xerr', None)
        yerr = data.get('yerr', None)
        xerrlo = data.get('xerrlo', None)
        yerrlo = data.get('yerrlo', None)
        xerrhi = data.get('xerrhi', None)
        yerrhi = data.get('yerrhi', None)
        if all(err is None for err in [xerr, yerr, xerrlo, yerrlo, xerrhi, yerrhi]):
            return None
        if (xerr is not None) and ((xerrlo is not None) or (xerrhi is not None)):
            raise ValueError("invalid data: received both \"xerr\" and \"xerrlo\"/\"xerrhi\" attributes")
        if (yerr is not None) and ((yerrlo is not None) or (yerrhi is not None)):
            raise ValueError("invalid data: received both \"yerr\" and \"yerrlo\"/\"yerrhi\" attributes")
        error_data = {}
        if xerr is not None:
            error_data['xerr'] = xerr
        elif ((xerrlo is not None) or (xerrhi is not None)):
            error_data['xerr'] = (xerrlo, xerrhi)
        else:
            error_data['xerr'] = None
        if yerr is not None:
            error_data['yerr'] = yerr
        elif ((yerrlo is not None) or (yerrhi is not None)):
            error_data['yerr'] = (yerrlo, yerrhi)
        else:
            error_data['yerr'] = None
        return error_data
    
    def draw_single_data(self, ax, data, label:str, plot_options:Optional[Dict]=None, show_errorbar:bool=True):
        x = data['x']
        y = data['y']
        error_data = self.get_error_data(data)
        if error_data is None:
            combined_options = combine_dict(self.styles['plot'], plot_options)
            combined_options['label'] = label
            handle = ax.plot(x, y, **combined_options)
            handle = handle[0]
        else:
            combined_options = combine_dict(self.styles['errorbar'], plot_options)
            combined_options['label'] = label
            if combined_options.get('markersize', None) is None:
                nbins = len(x)
                combined_options['markersize'] = suggest_markersize(nbins)
            if not show_errorbar:
                combined_options['elinewidth'] = 0
                combined_options['capsize'] = 0
                combined_options['capthick'] = 0
            handle = ax.errorbar(x, y, xerr=error_data['xerr'], yerr=error_data['yerr'], **combined_options)         
        return handle
    
    def draw(self, xlabel:str="", ylabel:str="", show_errorbar:bool=True):
        
        ax = self.draw_frame(prop_cycle=self.prop_cycle)
        
        for name in self.collective_data:
            data = self.collective_data[name]
            label = self.label_map.get(name, name)
            plot_options = self.plot_options.get(name, {})
            handle = self.draw_single_data(ax, data, label, plot_options, show_errorbar=show_errorbar)
            self.update_legend_handles({name: handle})
        
        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel)
        handles, labels = self.get_legend_handles_labels()
        ax.legend(handles, labels, **self.styles['legend'])

        return ax