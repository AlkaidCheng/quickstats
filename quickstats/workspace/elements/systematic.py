from __future__ import annotations
from typing import Optional, Union, Tuple, Literal, TypeVar, List, TYPE_CHECKING, Any
from functools import cached_property

import numpy as np
from pydantic import Field, field_validator, PrivateAttr, ConfigDict, model_validator

from quickstats.core.typing import Scalar
from quickstats.core.datatypes import Owned
from quickstats.workspace.translation import (
    get_glob_name,
    get_constr_name
)
from quickstats.workspace.schema import (
    EPSILON,
    PRODTAG,
    BETATAG,
    CONSTR_GAUSSIAN,
    CONSTR_LOGN,
    CONSTR_ASYM,
    CONSTR_DFD,
    NORM_SYST_KEYWORD,
    SHAPE_SYST_KEYWORD,
    COMMON_SYST_DOMAIN_NAME,
    ErrorType,
    SystematicType,
    ConstraintType,
    SystematicConvention
)
from quickstats.maths.numerics import is_float
from .base_element import BaseElement

if TYPE_CHECKING:
    from .category import Category
    from .sample import Sample

T = TypeVar("T", bound="Systematic")

DESCRIPTIONS = {
    'name': 'Nuisance parameter name.',
    'constr': 'Constraint pdf type. Choose among "gaus" (Gaussian), "logn" (lognormal), "asym" (asymmetric), and "dfd" (double-fermi-dirac).',
    'central_value': 'Nominal value of the response function (usually 1).',
    'magnitude': 'Magnitude of the uncertainty.',
    'whereto': 'Choose between "yield" and "shape". Keyword "yield" means that the response function will be automatically multiplied to the yield of the designated physics process. Keyword "shape", on the other hand, means that the user needs to specify later where to put the response function.',
    'process': 'A label used to classify the systematic uncertainty. When specified for a common uncertainty, it can be used to direct a systematic uncertainty (like luminosity) to several relevant physics processes to simplify the implementation. When specified for a process-specific uncertainty, it can allow constructing multiple uncertainties under the same NP name for different effects (e.g. acceptance and correction factors uncertainties from the same source). By default, process is set to the domain where the systematic is defined, i.e. common domain if it is defined under a category, or the specific sample domain if it is defined under a sample.',
    'convention': 'Convention for the sign of systematic variations.',
}

ConstrTypes = Literal[CONSTR_GAUSSIAN, CONSTR_LOGN, CONSTR_ASYM, CONSTR_DFD]
WhereToTypes = Literal[NORM_SYST_KEYWORD, SHAPE_SYST_KEYWORD]
MagnitudeTypes = Union[float, str, Tuple[float, float], Tuple[str, str]]


def fix_systematic_sign(
    errorhi: Scalar,
    errorlo: Scalar,
    epsilon: float = EPSILON,
) -> Tuple[Scalar, Scalar]:
    """
    Fix relative sign of systematic error variations.

    Ensures systematic uncertainties follow the convention where upper and lower
    variations have opposite signs.The sign of the upper variation takes
    precedence over that of the lower variation.
    
    Parameters
    ----------
    errorhi : Scalar
        Upper systematic variation.
    errorlo : Scalar
        Lower systematic variation.
    epsilon : float, optional
        Small positive value used when upper variation is zero, by default 1e-8.

    Returns
    -------
    Tuple[Scalar, Scalar]
        Corrected (errorhi, errorlo) tuple.

    Fixing scheme
        - Both negative -> (negative, positive)
        - Upper zero, lower positive -> (-epsilon, positive)
        - Both positive -> (positive, negative)
        - Otherwise -> unchanged

    Examples:
        >>> fix_systematic_sign(-2.0, -1.0)
        (-2.0, 1.0)
        >>> fix_systematic_sign(0.0, 1.0)
        (-1e-8, 1.0)
        >>> fix_systematic_sign(2.0, 1.0)
        (2.0, -1.0)        
    """
    errorlo_sign = np.sign(errorlo)
    errorhi_sign = np.sign(errorhi)

    if errorlo_sign == errorhi_sign:
        return errorhi, -errorlo

    if errorlo_sign > 0 and errorhi_sign == 0:
        return -abs(epsilon), errorlo

    return errorhi, errorlo


def normalize_systematic_variations(
    errorhi: Scalar,
    errorlo: Scalar,
    convention: SystematicConvention = SystematicConvention.DIRECT,
    epsilon: float = 1e-8,
) -> Tuple[Scalar, Scalar]:
    """
    Normalize systematic error variations to the adaptive convention.

    Converts and regularizes systematic variations to ensure proper implementation
    of their response on target quantities. The output always follows the adaptive
    convention, which is required for historical implementation reasons.

    In the adaptive convention:
        - Anti-correlated variations (lower positive, upper negative) are swapped
          so that the upper variation becomes negative
        - The upper variation's sign determines the multiplicative factor applied
          by response functions
        - Variations with the same sign are corrected to have opposite signs

    The conversion process depends on the input convention:
        - DIRECT: Anti-correlated variations are swapped, then signs are fixed
        - ADAPTIVE: Only sign fixing is applied (no swapping needed)

    The adaptive convention ensures compatibility with:
        - Legacy ResponseFunction: Applies the multiplicative factor directly.
        - PiecewiseInterpolation with Beta factors: Applies the multiplicative
          factor, preserving the anti-correlated convention.
        - PiecewiseInterpolation without Beta factors: Variations are swapped
          back during response function construction to compensate for the
          absence of the multiplicative factor.

    Parameters
    ----------
    errorhi : Scalar
        Upper systematic variation.
    errorlo : Scalar
        Lower systematic variation.
    convention : SystematicConvention
        Input convention.  Can be:
        - DIRECT: Variations represent +1sigma (upper) and -1sigma (lower) as
            specified, requiring swapping for anti-correlated cases.
        - ADAPTIVE: Variations are already adjusted for correlation,
            requiring only sign fixing.
    epsilon : float, optional
        Small positive value, by default 1e-8.

    Returns
    -------
    Tuple[Scalar, Scalar]
        Normalized (errorlo, errorhi).

    Examples:
        >>> # Direct convention with anti-correlation -> swap then fix signs
        >>> normalize_systematic_variations(-2.0, 1.0, SystematicConvention.DIRECT)
        (2.0, -1.0)
        
        >>> # Direct convention with normal correlation -> fix signs only
        >>> normalize_systematic_variations(2.0, -1.0, SystematicConvention.DIRECT)
        (2.0, -1.0)
        
        >>> # Adaptive convention -> fix signs only (no swapping)
        >>> normalize_systematic_variations(1.0, 1.0, SystematicConvention.ADAPTIVE)
        (1.0, -1.0)
        
        >>> # Adaptive with anti-correlation -> already swapped, just fix signs
        >>> normalize_systematic_variations(-1.0, 2.0, SystematicConvention.ADAPTIVE)
        (-1.0, 2.0)        
    """
    if convention == SystematicConvention.DIRECT:
        # Anti-correlated case: swap variations so upper is negative
        if errorlo >= 0 and errorhi <= 0:
            errorlo, errorhi = abs(errorhi), -errorlo
    
    return fix_systematic_sign(errorhi, errorlo, epsilon)


def get_systematic_sign(value: Scalar) -> int:
    return int(np.sign(float(value))) or 1


class Systematic(BaseElement, Owned[Union['Category', 'Sample']]):
    """
    Represents a systematic uncertainty in the workspace.
    """

    name: str = Field(alias='Name', description=DESCRIPTIONS['name'], frozen=True)
    constr: ConstrTypes = Field(alias='Constr', description=DESCRIPTIONS['constr'], frozen=True)
    magnitude: MagnitudeTypes = Field(alias='Magnitude', description=DESCRIPTIONS['magnitude'], frozen=True)
    whereto: WhereToTypes = Field(alias='WhereTo', description=DESCRIPTIONS['whereto'], frozen=True)
    central_value: Scalar = Field(default=1., alias='CentralValue', description=DESCRIPTIONS['central_value'], frozen=True)
    process: Optional[str] = Field(default=None, alias='Process', description=DESCRIPTIONS['process'], frozen=True)
    convention: Optional[SystematicConvention] = Field(
        default=None, 
        alias='Convention', 
        description=DESCRIPTIONS['convention']
    )

    _raw_domain: PrivateAttr[str] = COMMON_SYST_DOMAIN_NAME
    _raw_errorlo: PrivateAttr[Optional[Union[str, Scalar]]] = None
    _raw_errorhi: PrivateAttr[Optional[Union[str, Scalar]]] = None
    _errorlo: PrivateAttr[Optional[Union[str, Scalar]]] = None
    _errorhi: PrivateAttr[Optional[Union[str, Scalar]]] = None
    
    _convention: PrivateAttr[SystematicConvention] = SystematicConvention.ADAPTIVE
    _use_beta: PrivateAttr[bool] = False

    @model_validator(mode='after')
    def _sync_convention(self) -> 'Systematic':
        """
        Synchronize internal convention state on initialization or assignment.
        """
        # If user explicitly specifies a convention, it overrides internal state
        if self.convention is not None and self.convention != self._convention:
            self._convention = self.convention
            if self._raw_errorhi is not None:
                self._normalize_errors()
        return self

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        
        if self.central_value < 0:
            raise ValueError(f"Negative central value (= {self.central_value}) is not allowed")
        
        if self.central_value == 0.0:
            constr_type = self.constr_type
            if constr_type in [ConstraintType.LogN, ConstraintType.Asym]:
                raise RuntimeError(
                    f"Failed to parse systematic {self.name}: "
                    f"{constr_type.description} does not allow zero central value"
                )
        elif (self.central_value != 1.0):
            self.stdout.warning(
                f'Received non-unit or non-zero central value (={self.central_value}) '
                f'for the systematic {self.name}. Will force it to unity during implementation.'
            )

        self._validate_magnitude(self.magnitude)

    def update_effective_settings(self, global_convention: SystematicConvention, use_beta: bool) -> None:
        """
        Update internal settings based on workspace global configuration.
        
        Parameters
        ----------
        global_convention : SystematicConvention
            Workspace-level systematic convention. Applied only if user hasn't specified one locally.
        use_beta : bool
            Workspace-level setting for beta factor implementation.
        """
        if self.convention is None:
            if self._convention != global_convention:
                self._convention = global_convention
                self._normalize_errors()
        
        self._use_beta = use_beta

    def reset_settings(self) -> None:
        """Reset internal settings to defaults (Adaptive, No Beta) if unspecified."""
        self._use_beta = False
        if self.convention is None:
            self._convention = SystematicConvention.ADAPTIVE
            self._normalize_errors()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Systematic):
            return NotImplemented
        return (
            self.name == other.name 
            and self.process == other.process 
            and self.whereto == other.whereto
            and self.domain == other.domain
        )

    def __hash__(self) -> int:
        return hash((self.name, self.process, self.whereto, self.domain))

    @field_validator('convention', mode='after')
    @classmethod
    def validate_convention(cls, v: Optional[Union[str, SystematicConvention]], info: Any) -> Optional[SystematicConvention]:
        if v is None:
            return None
        return SystematicConvention.parse(v)

    @property
    def errorlo(self) -> Optional[Union[str, Scalar]]:
        return self._errorlo

    @property
    def errorhi(self) -> Optional[Union[str, Scalar]]:
        return self._errorhi

    @property
    def sign(self) -> int:
        """Extract sign from upper error variation."""
        if is_float(self._errorhi):
            return get_systematic_sign(self._errorhi)
        return 1

    @property
    def use_beta(self) -> bool:
        return self._use_beta
    
    @cached_property
    def syst_type(self) -> SystematicType:
        syst_type = SystematicType.get_member_by_attribute("keyword", self.whereto)
        if not syst_type:
            raise ValueError(f'Unknown whereto: {self.whereto}')
        return syst_type

    @cached_property
    def constr_type(self) -> ConstraintType:
        constr_type = ConstraintType.get_member_by_attribute("keyword", self.constr)
        if not constr_type:
            raise ValueError(f'Unknown constraint: {self.constr}')
        return constr_type

    @cached_property
    def constr_class(self) -> str:
        return 'DFD' if self.constr_type == ConstraintType.DFD else 'Gaussian'

    @cached_property
    def is_shape(self) -> bool:
        return self.whereto == SHAPE_SYST_KEYWORD

    @property
    def is_common_raw_domain(self) -> bool:
        return self._raw_domain == COMMON_SYST_DOMAIN_NAME

    @property
    def is_common_domain(self) -> bool:
        return self.domain == COMMON_SYST_DOMAIN_NAME

    @cached_property
    def full_process(self) -> str:
        if self.is_common_raw_domain:
            return self.process or self._raw_domain
        elif not self.process:
            return self._raw_domain
        else:
            return f'{self._raw_domain}_{self.process}'

    def _clear_domain_caches(self) -> None:
        for attr in [
            'domain', 'tag_name', 'prod_nuis_name', 'full_process',
            'uncert_hi_name', 'uncert_lo_name', 'syst_type', 
            'constr_type', 'is_shape', 'is_common_domain'
        ]:
            self.__dict__.pop(attr, None)

    def set_raw_domain(self, value: str = COMMON_SYST_DOMAIN_NAME) -> None:
        """Set the raw domain context (called by parent container)."""
        self._raw_domain = value
        self._clear_domain_caches()

    @cached_property
    def domain(self) -> str:
        """
        Determine the effective domain for this systematic.
        
        Logic:
        - Common Domain (Category level):
            - If Process specified: use process name (Yield) or whereto_process (Shape)
            - If No Process: use whereto_NPName (Shape) or raw_domain (Yield)
        - Specific Domain (Sample level):
            - Shape: whereto_NPName_SampleName or whereto_SampleName_Process
            - Yield: SampleName
        """
        syst_type = self.syst_type
        
        # 1. Systematics defined in COMMON domain (Category)
        if self.is_common_raw_domain:
            if self.process:
                if syst_type == SystematicType.Shape:
                    return f"{self.whereto}_{self.process}"
                else:
                    return self.process
            else:
                if syst_type == SystematicType.Shape:
                    return f"{self.whereto}_{self.name}"
                elif syst_type == SystematicType.Norm:
                    return self._raw_domain
                else:
                     raise RuntimeError(f'Unknown systematic location {self.whereto}')
        
        # 2. Systematics defined in SPECIFIC domain (Sample)
        else:
            # Yield systematics -> Domain is always the Sample Name (raw_domain)
            if syst_type == SystematicType.Norm:
                return self._raw_domain
            
            # Shape systematics -> Domain depends on Process specifier
            # Default: whereto_NPName_SampleName
            # With Process: whereto_SampleName_Process
            if not self.process:
                return f"{self.whereto}_{self.name}_{self._raw_domain}"
            else:
                return f"{self.whereto}_{self._raw_domain}_{self.process}"

    @cached_property
    def tag_name(self) -> str:
        if not self.is_common_domain:
            return f"{self.whereto}_{self.name}_{self.full_process}"
        return f"{self.whereto}_{self.name}"

    @cached_property
    def glob_name(self) -> str:
        return get_glob_name(self.name)

    @cached_property
    def constr_name(self) -> str:
        return get_constr_name(self.name)

    @cached_property
    def prod_nuis_name(self) -> str:
        return f"{self.domain}_{self.name}{PRODTAG}"

    @property
    def nuis_name(self) -> str:
        if self.use_beta:
            return self.prod_nuis_name
        return self.name

    @property
    def beta_name(self) -> str:
        return f"{self.domain}_{self.name}{BETATAG}"

    @property
    def nominal(self) -> float:
        return self.central_value
    
    def get_interp_code(self, use_piecewise_interp: bool = True) -> int:
        if use_piecewise_interp:
            return self.constr_type.piecewise_interp_code
        return self.constr_type.resp_func_interp_code

    @property
    def nuis_expr(self) -> str:
        if self.use_beta:
            return f"prod::{self.nuis_name}({self.name}[0, -5, 5], {beta_name}[{self.sign}])"
        return f"{self.nuis_name}[0, -5, 5]"

    @cached_property
    def constr_expr(self) -> str:
        constr_type = self.constr_type
        constr_name = self.constr_name
        glob_name = self.glob_name
        nuis_name = self.name
        
        if constr_type == ConstraintType.DFD:
            return (f"EXPR::{constr_name}('1/((1+exp(@2*(@0-@3-@1)))*(1+exp(-1*@2*(@0-@3+@1))))', "
                    f"{nuis_name}, DFD_e[1], DFD_w[500], {glob_name}[0,-5,5])")
        else:
            return f"RooGaussian::{constr_name}({nuis_name},{glob_name}[0,-5,5],1)"

    @cached_property
    def uncert_hi_name(self) -> str:
        return f"{ErrorType.Upper.prefix}{self.tag_name}"

    @cached_property
    def uncert_lo_name(self) -> str:
        return f"{ErrorType.Lower.prefix}{self.tag_name}"

    def _set_symmetric_error(self, value: Union[str, Scalar]) -> None:
        try:
            cleaned_value = float(value)
        except (ValueError, TypeError):
            if isinstance(value, str):
                cleaned_value = value
            else:
                raise ValueError(f"Invalid systematic magnitude: {value}")
        self._errorlo = self._errorhi = cleaned_value

    def _normalize_errors(self) -> None:
        if (self._raw_errorhi is not None) and (self._raw_errorlo is not None):
            errorhi, errorlo = normalize_systematic_variations(
                errorhi=self._raw_errorhi,
                errorlo=self._raw_errorlo,
                convention=self._convention
            )
            self._errorhi = errorhi
            self._errorlo = errorlo

    def _set_asymmetric_error(self, errorhi: Union[str, Scalar], errorlo: Union[str, Scalar]) -> None:
        if self.constr != CONSTR_ASYM:
            self.stdout.warning(
                f'Systematic {self.name} uses asymmetric errors but has constraint type "{self.constr}". '
                f'Consider using "{CONSTR_ASYM}".'
            )
        
        if is_float(errorhi) and is_float(errorlo):
            self._raw_errorhi = float(errorhi)
            self._raw_errorlo = float(errorlo)
            self._normalize_errors()
        else:
            self._raw_errorhi = self._raw_errorlo = None
            self._errorhi = errorhi
            self._errorlo = errorlo

    def _validate_magnitude(self, value: MagnitudeTypes) -> None:
        if not isinstance(value, (list, tuple)):
            self._set_symmetric_error(value)
        elif len(value) == 2:
            errorhi, errorlo = value
            self._set_asymmetric_error(errorhi, errorlo)
        else:
            raise ValueError(f"Invalid systematic magnitude format: {value}")

    def get_uncert_expr(self, err_type: ErrorType, use_piecewise_interp: bool = True, use_constvar: bool = True) -> str:
        """
        Generates the factory expression for the uncertainty value.
        
        Expression Logic:
        
        Case error_hi:
            Case interp_code == 0 (gaussian constraint):
                Case nominal == 0 (spurious signal):
                    uncert = abs(error_val)
                Case nominal != 0:
                    uncert = 1 + abs(error_val)
            Case interp_code == 1 (lognormal) or 5 (asymmetric):
                uncert = (1 + abs(error_val / nominal))
        
        Case error_lo:
            Case interp_code == 0 (gaussian constraint):
                Case nominal == 0:
                    uncert = - abs(error_val)
                Case nominal != 0:
                    uncert = 1 - abs(error_val)
            Case interp_code == 1 (lognormal) or 5 (asymmetric):
                uncert = 1 / (1 + abs(error_val / nominal))
        
        Note: The sign effect in asymmetric case is handled by the beta variable.
        
        Parameters
        ----------
        err_type : ErrorType
            Type of error (Upper/Lower).
        use_piecewise_interp : bool, optional
            Whether to generate expression suitable for PiecewiseInterpolation, by default True.
        use_constvar : bool, default = True
            Whether to implement systematic uncertainty magnitudes with RooConstantVar.
            
        Returns
        -------
        str
            The factory string expression for the uncertainty.
        """
        if err_type == ErrorType.Upper:
            err_val = self.errorhi
            uncert_prefix = self.uncert_hi_name
        elif err_type == ErrorType.Lower:
            err_val = self.errorlo
            uncert_prefix = self.uncert_lo_name
        else:
             raise ValueError(f"Unknown ErrorType: {err_type}")
        
        if use_piecewise_interp:
            interp_code = self.constr_type.piecewise_interp_code
            if interp_code not in [0, 1, 5]:
                raise RuntimeError(f'Constraint type {self.constr_type} not supported for expression generation')
            
            linear_interp = (interp_code == 0)
            
            # Logic for exponential interpolation sign flipping
            exp = -1. if (err_type == ErrorType.Lower) and not linear_interp else 1.
            sign = -1. if (err_type == ErrorType.Lower) and linear_interp else 1.
            
            offset = 1. if (self.nominal != 0.) else 0.
            if self.nominal == 0. and not linear_interp:
                raise RuntimeError(f'Central value cannot be zero for non-Gaussian constraints ({self.name})')
                
            scale = 1. if linear_interp else self.nominal
            
            # If value is numeric, compute directly
            if is_float(err_val):
                val_float = float(err_val)
                uncert_value = (offset + sign * abs(val_float) / scale) ** exp
                if use_constvar:
                    return (uncert_prefix, uncert_value)
                return f"{uncert_prefix}[{uncert_value}]"
            
            # If value is a string (formula/variable), build expression
            scale_expr = "" if scale == 1. else f"/{scale}"
            sign_expr = "+" if sign > 0 else "-"
            uncert_value_expr = f"{offset}{sign_expr}abs(@0){scale_expr}"
            
            if exp < 0:
                uncert_value_expr = f"1./({uncert_value_expr})"
                
            return f"expr::{uncert_prefix}('{uncert_value_expr}', {err_val})"

        # Fallback
        if is_float(err_val):
            return f"{uncert_prefix}[{err_val}]"
        return str(err_val)

    def get_category(self) -> Optional["Category"]:
        from .category import Category
        from .sample import Sample
        
        owner = self.owner
        if isinstance(owner, Category):
            return owner
        if isinstance(owner, Sample):
            return owner.get_category()
        return None