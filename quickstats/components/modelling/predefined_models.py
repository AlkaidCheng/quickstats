from __future__ import annotations

from typing import Dict, Optional, Union, List, Tuple, Any
import copy

import numpy as np

from quickstats import cached_import
from quickstats.core.registries import get_registry, create_registry_metaclass
from quickstats.concepts import RealVariable, RealVariableSet, Histogram1D, AnalyticModel
from .data_source import DataSource

PredefinedModelRegistry = get_registry('predefined_models')
PredefinedModelRegistryMeta = create_registry_metaclass(PredefinedModelRegistry)

ParametersType = Union[
    List[RealVariable],
    Tuple[RealVariable, ...],
    RealVariableSet,
    Dict[str, Any]
]

class PredefinedModel(AnalyticModel, metaclass=PredefinedModelRegistryMeta):
    """
    Base class for predefined analytic models with default parameters and prefit capabilities.
    
    Inherits from AnalyticModel. Subclasses define a default formula and a set of 
    default parameters. They also implement `prefit` logic to estimate initial 
    parameter values from data.
    """
    __registry_key__ = "_base"
    
    # Default parameters defined as a factory string (e.g. "mean[0], sigma[1]")
    # or a RealVariableSet.
    DEFAULT_PARAMETERS: Union[RealVariableSet, str, None] = None
    
    # Default formula string (e.g., "RooGaussian")
    DEFAULT_FORMULA: Optional[str] = None

    def __init__(
        self,
        parameters: Optional[Union[RealVariableSet, Dict, List, str]] = None,
        formula: Optional[str] = None,
        name: Optional[str] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        verbosity: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize the PredefinedModel.

        Parameters
        ----------
        parameters : Optional[Union[RealVariableSet, Dict, List, str]]
            Parameters to override defaults. If None, uses DEFAULT_PARAMETERS.
        formula : Optional[str]
            Override the default formula.
        """
        formula = formula or self.DEFAULT_FORMULA
        if formula is None:
             raise ValueError(f"No formula specified for model '{self.__class__.__name__}'.")

        if self.DEFAULT_PARAMETERS is None:
            defaults = RealVariableSet()
        else:
            defaults = RealVariableSet(components=self.DEFAULT_PARAMETERS)

        if parameters is not None:
            if isinstance(parameters, RealVariableSet):
                user_params = parameters
            else:
                user_params = RealVariableSet(components=parameters)
            
            defaults.update(user_params)
    
        name = name or self.__registry_key__
        
        super().__init__(
            formula=formula,
            parameters=defaults,
            name=name,
            description=description,
            tags=tags,
            verbosity=verbosity,
            **kwargs
        )
        
        self.create_snapshot("initial")

    def prefit(self, data: DataSource) -> None:
        """
        Perform a prefit operation to initialize parameter values from a data source.
        To be implemented by subclasses.
        """
        pass

def extract_histogram_features(hist: Histogram1D) -> Dict[str, float]:
    """
    Extract relevant features from a histogram.

    Parameters
    ----------
    hist : "ROOT.TH1"
        The histogram to analyze.

    Returns
    -------
    Dict[str, float]
        A dictionary containing extracted features such as position of maximum,
        FWHM bounds, and effective sigma.
    """
    hist_max = hist.get_maximum()
    hist_bin_pos_max = hist.get_maximum_bin()
    bin_centers = hist.bin_centers
    hist_pos_max = bin_centers[hist_bin_pos_max]
    hist_pos_FWHM_low = bin_centers[hist.get_first_bin_above(0.5 * hist_max)]
    hist_pos_FWHM_high = bin_centers[hist.get_last_bin_above(0.5 * hist_max)]
    hist_sigma_effective = (hist_pos_FWHM_high - hist_pos_FWHM_low) / 2.355
    return {
        "pos_max": hist_pos_max,
        "FWHM_low": hist_pos_FWHM_low,
        "FWHM_high": hist_pos_FWHM_high,
        "sigma_effective": hist_sigma_effective
    }

class GaussianModel(PredefinedModel):
    __registry_key__ = 'Gaussian'
    __registry_aliases__ = ['Gauss', 'RooGaussian']
    
    DEFAULT_FORMULA = 'RooGaussian'
    DEFAULT_PARAMETERS = "mean[0, -inf, inf], sigma[1, 0.1, 10]"

    def prefit(self, data_source: DataSource) -> None:
        hist = data_source.as_histogram()
        features = extract_histogram_features(hist)
        
        self.parameters['mean'].set_data(
            value=features['pos_max'],
            range=(features['FWHM_low'], features['FWHM_high'])
        )
        self.parameters['sigma'].set_data(
            value=features['sigma_effective'],
            range=(0., 5 * features['sigma_effective'])
        )

class DSCBModel(PredefinedModel):
    __registry_key__ = 'DSCB'
    __registry_aliases__ = ['RooTwoSidedCBShape', 'RooDSCB', 'RooDSCBShape']
    
    DEFAULT_FORMULA = 'RooCrystalBall'
    DEFAULT_PARAMETERS = (
        "muCBNom[0, -inf, inf], sigmaCBNom[1, 0.1, 10], "
        "alphaCBLo[1, 0, 5], nCBLo[10, 0, 200], "
        "alphaCBHi[1, 0, 5], nCBHi[10, 0, 200]"
    )

    def prefit(self, data_source: DataSource) -> None:
        hist = data_source.as_histogram()
        features = extract_histogram_features(hist)
        delta = 1e-5
        
        self.parameters['muCBNom'].set_data(
            value=features['pos_max'],
            range=(features['FWHM_low'], features['FWHM_high'])
        )
        self.parameters['sigmaCBNom'].set_data(
            value=features['sigma_effective'],
            range=(delta, 5 * features['sigma_effective'])
        )

class CrystalBallModel(PredefinedModel):
    __registry_key__ = 'RooCrystalBall'
    __registry_aliases__ = ['RooCrystalBall_DSCB']
    
    DEFAULT_FORMULA = 'RooCrystalBall'
    DEFAULT_PARAMETERS = (
        "muNom[0, -inf, inf], sigmaL[1, 0.1, 10], sigmaR[1, 0.1, 10], "
        "alphaL[1, 0, 5], nL[10, 0, 200], "
        "alphaR[1, 0, 5], nR[10, 0, 200]"
    )

    def prefit(self, data_source: DataSource) -> None:
        hist = data_source.as_histogram()
        features = extract_histogram_features(hist)
        delta = 1e-5
        
        self.parameters['muNom'].set_data(
            value=features['pos_max'],
            range=(features['FWHM_low'], features['FWHM_high'])
        )
        self.parameters['sigmaL'].set_data(
            value=features['sigma_effective'],
            range=(delta, 5 * features['sigma_effective'])
        )
        self.parameters['sigmaR'].set_data(
            value=features['sigma_effective'],
            range=(delta, 5 * features['sigma_effective'])
        )

class BukinModel(PredefinedModel):
    __registry_key__ = 'Bukin'
    __registry_aliases__ = ['RooBukinPdf']
    DEFAULT_FORMULA = 'RooBukinPdf'
    DEFAULT_PARAMETERS = (
        "Xp[0, -inf, inf], sigp[1, 0.1, 10], "
        "xi[0, -1, 1], rho1[-0.1, -1, 0], rho2[0, 0, 1]"
    )

    def prefit(self, data_source: DataSource) -> None:
        hist = data_source.as_histogram()
        features = extract_histogram_features(hist)
        self.parameters['Xp'].set_data(
            value=features['pos_max'], range=(features['FWHM_low'], features['FWHM_high'])
        )
        self.parameters['sigp'].set_data(
            value=features['sigma_effective'], range=(0.1, 5 * features['sigma_effective'])
        )


class ExpGaussExpModel(PredefinedModel):
    __registry_key__ = 'ExpGaussExp'
    __registry_aliases__ = ['RooExpGaussExpShape']
    DEFAULT_FORMULA = 'RooExpGaussExpShape'
    DEFAULT_PARAMETERS = (
        "mean[0, -inf, inf], sigma[1, 0.1, 10], "
        "kLo[2.5, 0.01, 10], kHi[2.4, 0.01, 10]"
    )

    def prefit(self, data_source: DataSource) -> None:
        hist = data_source.as_histogram()
        features = extract_histogram_features(hist)
        self.parameters['mean'].set_data(
            value=features['pos_max'], range=(features['FWHM_low'], features['FWHM_high'])
        )
        self.parameters['sigma'].set_data(
            value=features['sigma_effective'], range=(0.1, 5 * features['sigma_effective'])
        )
        self.parameters['kLo'].set_data(value=2.5, range=(0.01, 10.0))
        self.parameters['kHi'].set_data(value=2.4, range=(0.01, 10.0))
        
class ExponentialModel(PredefinedModel):
    __registry_key__ = 'Exponential'
    __registry_aliases__ = ['Exp', 'RooExponential']
    
    DEFAULT_FORMULA = 'RooExponential'
    DEFAULT_PARAMETERS = "c[0, -20, 20]"

class ExpPolyModel(PredefinedModel):
    """
    Model for RooLegacyExpPoly.
    Constructor: (obs, RooArgList(coeffs), lowestOrder=0)
    """
    __registry_key__ = 'ExpPoly'
    __registry_aliases__ = ['RooLegacyExpPoly']
    DEFAULT_FORMULA = 'RooLegacyExpPoly'

    @property
    def order(self) -> int:
        return self._order
    
    def __init__(
        self,
        order: Optional[int] = None,
        coefficients: Optional[Union[RealVariableSet, List, str]] = None,
        **kwargs
    ):
        if order is None:
            if coefficients:
                temp_params = RealVariableSet(components=coefficients)
                order = len(temp_params)
            else:
                 raise ValueError('Either `order` or `coefficients` must be specified')
        
        self._order = order
        
        if coefficients is None:
             name_fmt = "c{deg}"
             comps = [f"{name_fmt.format(deg=i+1)}[0, -10, 10]" for i in range(self.order)]
             coefficients = ", ".join(comps)
             
        super().__init__(parameters=coefficients, **kwargs)

    def get_model_args(self) -> List[Any]:
        ROOT = cached_import('ROOT')
        coeffs_list = ROOT.RooArgList()
        for p in self.parameters:
            coeffs_list.add(p.to_root())
        return [coeffs_list]

class PowerSumModel(PredefinedModel):
    """
    Model for RooPowerSum.
    Formula: sum( c_i * x ^ e_i )
    Constructor: (obs, RooArgList(coeffs), RooArgList(exponents))
    """
    __registry_key__ = 'PowerSum'
    __registry_aliases__ = ['PowerSum', 'RooPowerSum']
    
    DEFAULT_FORMULA = 'RooPowerSum'
    
    def __init__(
        self,
        coefficients: Union[RealVariableSet, List, str],
        exponents: Union[RealVariableSet, List, str],
        **kwargs
    ):
        if isinstance(coefficients, RealVariableSet):
            self.coeffs = coefficients
        else:
            self.coeffs = RealVariableSet(components=coefficients)
        for coeff in self.coeffs:
            coeff.add_tags("coefficient")
            
        if isinstance(exponents, RealVariableSet):
            self.exps = exponents
        else:
            self.exps = RealVariableSet(components=exponents)
        for exp in self.exps:
            exp.add_tags("exponent")
        
        combined = RealVariableSet()
        combined.append(self.coeffs)
        combined.append(self.exps)
        
        super().__init__(parameters=combined, **kwargs)

    @property
    def coefficients(self) -> RealVariableSet:
        return RealVariableSet(
            name=f'{self.name}_coefficients',
            components=self.coeffs
        )

    @property
    def exponents(self) -> RealVariableSet:
        return RealVariableSet(
            name=f'{self.name}_exponents',
            components=self.exps
        )        

    def get_model_args(self) -> List[Any]:
        ROOT = cached_import('ROOT')
        
        coeffs_list = ROOT.RooArgList()
        for p in self.coefficients:
            coeffs_list.add(p.to_root())
            
        exps_list = ROOT.RooArgList()
        for p in self.exponents:
            exps_list.add(p.to_root())
            
        return [coeffs_list, exps_list]

# ==============================================================================
#  Generic Polynomial Models (ExpPoly2/3, Pow, Pow2)
# ==============================================================================        

class ExpPoly2Model(PredefinedModel):
    __registry_key__ = 'ExpPoly2'
    DEFAULT_FORMULA = "exp((@0 - 100)/100 * (@1 + @2*(@0 - 100)/100))"
    DEFAULT_PARAMETERS = "a1[0, -10, 10], a2[0, -10, 10]"

class ExpPoly3Model(PredefinedModel):
    __registry_key__ = 'ExpPoly3'
    DEFAULT_FORMULA = (
        "exp((@0 - 100)/100 * ("
        "@1 + "
        "@2*(@0 - 100)/100 + "
        "@3*(@0 - 100)/100*(@0 - 100)/100"
        "))"
    )
    DEFAULT_PARAMETERS = "a1[0, -20, 20], a2[0, -20, 20], a3[0, -200, 200]"

class PowModel(PredefinedModel):
    __registry_key__ = 'Pow'
    DEFAULT_FORMULA = "pow(@0/100., @1)"
    DEFAULT_PARAMETERS = "p1[0, -10, 0]"

class Pow2Model(PredefinedModel):
    __registry_key__ = 'Pow2'
    DEFAULT_FORMULA = "pow(@0/100., @1) + @2*pow(@0/100., @3)"
    DEFAULT_PARAMETERS = "p1[0, -10, 0], p2[0, -2, 2], p3[0, -10, 10]"

# ==============================================================================
#  Bernstein Models
# ==============================================================================

class BernsteinModel(PredefinedModel):
    DEFAULT_FORMULA = 'RooBernstein'

    def get_model_args(self) -> List[Any]:
        ROOT = cached_import('ROOT')
        param_list = ROOT.RooArgList()
        for p in self.parameters:
            param_list.add(p.to_root())
        return [param_list]

class Bern3Model(BernsteinModel):
    __registry_key__ = 'Bern3'
    DEFAULT_PARAMETERS = "a1[0, -10, 10], a2[0, -10, 10], a3[0, -10, 10], norm[1]"

class Bern4Model(Bern3Model):
    __registry_key__ = 'Bern4'
    DEFAULT_PARAMETERS = "a1[0,-10,10], a2[0,-10,10], a3[0,-10,10], a4[0,-10,10], norm[1]"

class Bern5Model(Bern3Model):
    __registry_key__ = 'Bern5'
    DEFAULT_PARAMETERS = "a1[0,-10,10], a2[0,-10,10], a3[0,-10,10], a4[0,-10,10], a5[0,-10,10], norm[1]"

class Bern6Model(Bern3Model):
    __registry_key__ = 'Bern6'
    DEFAULT_PARAMETERS = "a1[0,-10,10], a2[0,-10,10], a3[0,-10,10], a4[0,-10,10], a5[0,-10,10], a6[0,-10,10], norm[1]"

class Bern7Model(Bern3Model):
    __registry_key__ = 'Bern7'
    DEFAULT_PARAMETERS = "a1[0,-10,10], a2[0,-10,10], a3[0,-10,10], a4[0,-10,10], a5[0,-10,10], a6[0,-10,10], a7[0,-10,10], norm[1]"

def get_predefined_model(source: Union[str, PredefinedModel]) -> PredefinedModel:
    if isinstance(source, PredefinedModel):
        return source
    if isinstance(source, str):
        cls = PredefinedModelRegistry.get(source)
        if cls is None:
             raise ValueError(f"Unknown predefined model: '{source}'. Check registry.")
        return cls()
    raise ValueError(f"Invalid source for model: {type(source)}")
    
def get_predefined_model_map() -> Dict[str, List[str]]:
    """Return a mapping from each built-in model's registry key to its aliases.

    The registry key and all aliases are interchangeable: any of them can be
    passed as the ``model`` argument to :class:`DataModelling` or to
    :func:`get_predefined_model`.

    Returns
    -------
    Dict[str, List[str]]
        Dictionary where each key is the canonical model name and the
        corresponding value is a sorted list of accepted aliases.  Models
        with no aliases have an empty list.

    Examples
    --------
    >>> model_map = get_predefined_model_map()
    >>> model_map['Gaussian']
    ['Gauss', 'RooGaussian']

    >>> # Any of these are equivalent:
    >>> DataModelling(model='Gaussian', ...)
    >>> DataModelling(model='Gauss', ...)
    >>> DataModelling(model='RooGaussian', ...)
    """
    entries = PredefinedModelRegistry.all_entries(include_aliases=False)
    return {
        key: sorted(PredefinedModelRegistry._aliases.get(key, set()))
        for key in entries
    }