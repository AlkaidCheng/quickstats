from typing import List, Union, Optional

from pydantic import Field

from quickstats.core.typing import Scalar
from quickstats.workspace.settings import SELF_SYST_DOMAIN_KEYWORD
from .base_element import BaseElement
from .sample_factor import NormFactor, ShapeFactor
from .model import UserDefinedModel, HistogramModel, ExternalModel, CountingModel
from .systematic import Systematic

DESCRIPTIONS = {
    'name': 'Name of the sample / physics process.',
    'model': 'Pdf (or histogram) definition that models the sample shape. If the input is a string, it is recognized as a json/yaml file from which the model definition is imported. Optional in case of counting experiment.',
    'import_syst': 'Group(s) of common systematic uncertainties to be multiplied to the yield. Multiple systematic groups can be specified, with their names separated by commas. If not specified, no common yield uncertainties will be applied to current process automatically.',
    'shared_pdf': 'All the physics processes with the same "SharedPdf" name will share a common pdf. If not specified, current physics process will have a unique instead of shared pdf. Please note shape uncertainties on the pdf will be shared together with the pdf',
    'systematics': 'List of systematic definitions.',
    'xsection': 'Constant factor multiplied to the sample yield. Interpreted as the sample cross-section.',
    'selection_eff': 'Constant factor multiplied to the sample yield. Interpreted as the sample selection efficiency.',
    'branching_ratio': 'Constant factor multiplied to the sample yield. Interpreted as the sample branching ratio.',
    'acceptance': 'Constant factor multiplied to the sample yield. Interpreted as the sample acceptance.',
    'correction': 'Constant factor multiplied to the sample yield. Interpreted as the sample correction term.',
    'multiply_lumi': 'Whether to multiply the luminosity to the sample yield. Its default value depends on whether the "Lumi" attribute is provided for current category. If provided, then "True" is default. Otherwise, "False" is default.',
    'norm_factors': 'List of normalization factors which are multiplied to the sampled yield. A normalization factor can define a new object in the workspace or reference an already defined object.',
    'shape_factors': 'List of shape factors. A shape factor is a variable or function that will not be automatically multiplied to the yield. Instead the user needs to define in the config where to put it.'
}

modeltypes = Union[CountingModel, UserDefinedModel, HistogramModel, ExternalModel]
class Sample(BaseElement):
    name: str = Field(alias='Name', description=DESCRIPTIONS['name'])
    model: modeltypes = Field(alias='Model', description=DESCRIPTIONS['model'], discriminator='type')
    import_syst: str = Field(default='', alias='ImportSyst', description=DESCRIPTIONS['import_syst'])
    multiply_lumi: Optional[bool] = Field(default=None, alias='MultiplyLumi', description=DESCRIPTIONS['multiply_lumi'])
    shared_pdf: Optional[str] = Field(default=None, alias='SharedPdf', description=DESCRIPTIONS['shared_pdf'])
    norm_factors: List[NormFactor] = Field(default_factory=list, alias='NormFactors', description=DESCRIPTIONS['norm_factors'])
    shape_factors: List[ShapeFactor] = Field(default_factory=list, alias='ShapeFactors', description=DESCRIPTIONS['shape_factors'])
    systematics : List[Systematic] = Field(default_factory=list, alias='Systematics', description=DESCRIPTIONS['systematics'])
    xsection: Scalar = Field(default=1., alias='XSection', deprecated=True, description=DESCRIPTIONS['xsection'])
    selection_eff: Scalar = Field(default=1., alias='SelectionEff', deprecated=True, description=DESCRIPTIONS['selection_eff'])
    branching_ratio: Scalar = Field(default=1., alias='BR', deprecated=True, description=DESCRIPTIONS['branching_ratio'])
    acceptance: Scalar = Field(default=1., alias='Acceptance', deprecated=True, description=DESCRIPTIONS['acceptance'])
    correction: Scalar = Field(default=1., alias='Correction', deprecated=True, description=DESCRIPTIONS['correction'])

