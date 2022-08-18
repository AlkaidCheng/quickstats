from typing import List, Union, Dict, Optional, Callable

import numpy as np
import matplotlib.pyplot as plt

from quickstats import GeneralEnum

class StatMeasure(GeneralEnum):
    MEAN   = (0, np.mean)
    STD    = (1, np.std)
    MIN    = (2, np.min)
    MAX    = (3, np.max)
    MEDIAN = (4, np.median)
    
    def __init__(self, enum_id:int, operator:Callable):
        self.operator = operator              

class StatPlotConfig:
    
    @property
    def stat_measures(self):
        return self._stat_measures
    
    @stat_measures.setter
    def stat_measures(self, values):
        parsed = []
        for value in values:
            parsed.append(StatMeasure.parse(value))
        self._stat_measures = parsed            
    
    def __init__(self, stat_measures:List[Union[StatMeasure, str]],
                 axis_method:str, options:Dict,
                 handle_return_method:Optional[Callable]=None):
        self.stat_measures = stat_measures
        self.axis_method   = axis_method
        self.options       = options
        self.quantities    = {}
        self.handle_return_method = handle_return_method
        
    def set_data(self, x:np.ndarray):
        quantities = {}
        for stat_measure in self.stat_measures:
            quantity = stat_measure.operator(x)
            name = stat_measure.name.lower()
            quantities[name] = quantity
        self.quantities = quantities
    
    def apply(self, ax):
        if not hasattr(ax, self.axis_method):
            raise RuntimeError(f"matplotlib.axes.Axes has no method named {self.axis_method}")
        if not self.quantities:
            raise RuntimeError(f"stat data not initialized")
        method = getattr(ax, self.axis_method)
        resolved_options = {}
        for name in self.options:
            if callable(self.options[name]):
                resolved_options[name] = self.options[name](self.quantities)
            else:
                resolved_options[name] = self.options[name]
        result = method(**resolved_options)
        if self.handle_return_method is not None:
            return self.handle_return_method(result)
        return result
    
class AverageLineH(StatPlotConfig):
    def __init__(self, **styles):
        options = {
            "y":  lambda x: x["mean"],
            **styles
        }
        super().__init__(["mean"], "axhline", options=options)
        
class AverageLineV(StatPlotConfig):
    def __init__(self, **styles):
        options = {
            "x":  lambda x: x["mean"],
            **styles
        }
        super().__init__(["mean"], "axvline", options=options)        
        
class StdBandH(StatPlotConfig):
    def __init__(self, **styles):
        options = {
            "ymin": lambda x: x["mean"] - x["std"],
            "ymax": lambda x: x["mean"] + x["std"],
            **styles
        }
        super().__init__(["mean", "std"], "axhspan", options=options)
        
class StdBandV(StatPlotConfig):
    def __init__(self, **styles):
        options = {
            "xmin": lambda x: x["mean"] - x["std"],
            "xmax": lambda x: x["mean"] + x["std"],
            **styles
        }
        super().__init__(["mean", "std"], "axvspan", options=options)        