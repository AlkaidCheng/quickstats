from typing import Optional, Union, List, Dict

from quickstats import DescriptiveEnum

class SystematicType(DescriptiveEnum):
    Norm  = (0, "Normalization sysetmatic")
    Shape = (1, "Shape systematic")
    Other = (2, "Unclassified systematic type")

class Systematic:
    
    KEYWORDS = {
        "NormSyst": "yield",
        "ShapeSyst": "shape"
    }
    
    def __init__(self):
        self.name = ""
        self.domain = ""
        self.process = ""
        self.whereto = ""
        self.constr_term = ""
        self.nominal = 0.
        self.beta = 0.
        self.errorlo = None
        self.errorhi = None
    
    def __eq__(self, other:"Systematic"):
        return (self.name == other.name) and (self.process == other.process) and (self.whereto == other.whereto)
    
    def is_equal(self, other:"Systematic"):
        return self.__eq__(other)

    def get_syst_type(self):
        if self.whereto == self.KEYWORDS["NormSyst"]:
            return SystematicType.Norm
        elif self.whereto == self.KEYWORDS["ShapeSyst"]:
            return SystematicType.Shape
        return SystematicType.Other