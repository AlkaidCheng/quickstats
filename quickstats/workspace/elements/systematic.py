from typing import Optional, Union, Tuple, Literal

from pydantic import Field

from quickstats.core.typing import Scalar
from quickstats.workspace.settings import (
    CONSTR_GAUSSIAN, CONSTR_LOGN, CONSTR_ASYM, CONSTR_DFD,
    NORM_SYST_KEYWORD, SHAPE_SYST_KEYWORD
)
from .base_element import BaseElement

DESCRIPTIONS = {
    'name': 'Nuisance parameter name.',
    'constr': 'Constraint pdf type. Choose among "gaus" (Gaussian), "logn" (lognormal), "asym" (asymmetric), and "dfd" (double-fermi-dirac).',
    'central_value': 'Nominal value of the response function (usually 1).',
    'magnitude': 'Magnitude of the uncertainty.',
    'whereto': 'Choose between "yield" and "shape". Keyword "yield" means that the response function will be automatically multiplied to the yield of the designated physics process. Keyword "shape", on the other hand, means that the user needs to specify later where to put the response function.',
    'process': 'A label used to classify the systematic uncertainty. When specified for a common uncertainty, it can be used to direct a systematic uncertainty (like luminosity) to several relevant physics processes to simplify the implementation. When specified for a process-specific uncertainty, it can allow constructing multiple uncertainties under the same NP name for different effects (e.g. acceptance and correction factors uncertainties from the same source).',
    'beta': 'A scale factor to be multiplied to the uncertainty magnitude.'
}

ConstrTypes = Literal[CONSTR_GAUSSIAN, CONSTR_LOGN, CONSTR_ASYM, CONSTR_DFD]
WhereToTypes = Literal[NORM_SYST_KEYWORD, SHAPE_SYST_KEYWORD]

class Systematic(BaseElement):
    name : str = Field(alias='Name', description=DESCRIPTIONS['name'])
    constr : ConstrTypes = Field(alias='Constr', description=DESCRIPTIONS['constr'])
    magnitude : Union[float, str, Tuple[float, float], Tuple[str, str]] = Field(alias='Magnitude', description=DESCRIPTIONS['magnitude'])
    whereto : WhereToTypes = Field(alias='WhereTo', description=DESCRIPTIONS['whereto'])
    central_value : Scalar = Field(default=1., alias='ContralValue', description=DESCRIPTIONS['central_value'])
    process : Optional[str]  = Field(default=None, alias='Process', description=DESCRIPTIONS['process'])
    beta: Scalar = Field(default=1, alias='Beta', deprecated=True, description=DESCRIPTIONS['beta'])