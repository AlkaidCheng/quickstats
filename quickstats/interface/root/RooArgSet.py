from typing import Dict, Union, List, Optional

import numpy as np

import cppyy

from quickstats import semistaticmethod

class RooArgSet:
    
    @staticmethod
    def from_list(args:List["ROOT.RooAbsArg"]):
        import ROOT
        return ROOT.RooArgSet(*args)
    
    @staticmethod
    def sort(argset:"ROOT.RooArgSet"):
        argset.sort()
        return argset
    
    def get_boundary_parameters(argset:"ROOT.RooArgSet"):
        return cppyy.gbl.RFUtils.GetBoundaryParameters(argset)
    
    def select_by_class(argset:"ROOT.RooArgSet", classname:str):
        return cppyy.gbl.RFUtils.SelectByClass(argset, classname)
    
    def exclude_by_class(argset:"ROOT.RooArgSet", classname:str):
        return cppyy.gbl.RFUtils.ExcludeByClass(argset, classname)
    
    def select_dependent_parameters(argset:"ROOT.RooArgSet", source:"ROOT.RooAbsArg"):
        return cppyy.gbl.RFUtils.SelectDependentParameters(argset, source)
    
    def get_set_difference(argset1:"ROOT.RooArgSet", argset2:"ROOT.RooArgSet"):
        return cppyy.gbl.RFUtils.GetRooArgSetDifference(argset1, argset2)
    
    def set_constant_state(argset:"ROOT.RooArgSet", value:bool=True):
        argset.setAttribAll('Constant', value)