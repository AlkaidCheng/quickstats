from typing import Optional
import numpy as np

from quickstats import cached_import
from quickstats.interface.root import TObject

class TF1(TObject):
    
    def __init__(self, f:"ROOT.TF1"):
        self.f = f
        
    def GenerateRandomArray(
        self,
        size:int,
        xmin:Optional[float]=None, xmax:Optional[float]=None,
        fmt:str="pointer"
    ):
        from quickstats.interface.cppyy.vectorize import vec_to_array, vec_to_view
        ROOT = cached_import("ROOT")
        if (xmin is None) and (xmax is None):
            rand_arr = ROOT.TF1Utils.GetRandomArray(self.f, size)
        else:
            rand_arr = ROOT.TF1Utils.GetRandomArray(self.f, size, xmin, xmax)
        if fmt == "numpy":
            return vec_to_array(rand_arr)
        elif fmt == "vector":
            return rand_arr
        elif fmt == "pointer":
            return vec_to_view(rand_arr)
        raise ValueError(f'invalid output format: {fmt}')