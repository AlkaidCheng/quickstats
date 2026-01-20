from __future__ import annotations
import math
from typing import Optional, Union, List, Dict, Any, TYPE_CHECKING, Tuple

from pydantic import Field

from quickstats import root_version
from quickstats.core.datatypes import Owned
from quickstats.workspace.schema import (
    RESPONSE_PREFIX,
    GLOBALNOMZERO,
    GLOBALNOMONE
)
from .base_element import BaseElement
from .systematic import Systematic

if TYPE_CHECKING:
    from .category import Category
    from .workspace import Workspace


class SystematicDomain(BaseElement, Owned['Category']):
    """
    Transient grouping of systematics sharing the same domain.
    
    This object is created dynamically to generate response function configurations.
    """

    name: str = Field(alias='Name')
    
    systematics: Tuple[Systematic, ...] = Field(
        default_factory=tuple, 
        alias='Systematics',
        frozen=True
    )

    def model_post_init(self, __context: Any) -> None:
        """
        Validate consistency of the grouped systematics.
        """
        super().model_post_init(__context)
        
        if not self.systematics:
            return

        ref_is_shape = self.is_shape
        ref_central_val = self.nominal_value
        ref_use_beta = self.use_beta

        if not math.isclose(ref_central_val, 0) and not math.isclose(ref_central_val, 1):
            raise ValueError(f'Expected central value to be 0 or 1, got {ref_central_val}')

        for systematic in self.systematics[1:]:
            if systematic.is_shape != ref_is_shape:
                 raise ValueError(
                    f"Inconsistent systematic types in domain '{self.name}'. "
                    f"Cannot mix shape (is_shape={systematic.is_shape}) and "
                    f"yield (is_shape={ref_is_shape}) systematics."
                )

            if systematic.central_value != ref_central_val:
                 raise ValueError(
                    f"Inconsistent central values in domain '{self.name}'. "
                    f"Expected {ref_central_val}, got {systematic.central_value} "
                    f"for systematic '{systematic.name}'."
                )

            if systematic.use_beta != ref_use_beta:
                 raise ValueError(
                    f"Inconsistent beta factor usage in domain '{self.name}'. "
                    f"Expected use_beta={ref_use_beta}, got {systematic.use_beta} "
                    f"for systematic '{systematic.name}'."
                )

    @property
    def is_shape(self) -> bool:
        """Return the uniform is_shape status for all systematics in this domain."""
        if self.systematics:
            return self.systematics[0].is_shape
        return False

    @property
    def nominal_value(self) -> float:
        """Return the uniform nominal value for all systematics in this domain."""
        if self.systematics:
            return self.systematics[0].nominal
        return 1.0

    @property
    def use_beta(self) -> bool:
        """Return the uniform use_beta status for all systematics in this domain."""
        if self.systematics:
            return self.systematics[0].use_beta
        return False

    @property
    def nominal_var_name_old(self) -> str:
        return f"{self.response_name}_nominal"

    @property
    def nominal_var_name(self) -> str:
        nominal_value = self.nominal_value
        if math.isclose(nominal_value, 0):
            return GLOBALNOMZERO
        elif math.isclose(nominal_value, 1):
            return GLOBALNOMONE
        raise ValueError(f'Expected central value to be 0 or 1, got {nominal_value}')

    @property
    def use_piecewise_interp(self) -> bool:
        """
        Dynamically determine if piecewise interpolation should be used.
        Pulls setting from the parent Workspace via the Category owner.
        """
        if self.owner:
            workspace = self.owner.get_workspace()
            if workspace:
                return workspace.use_piecewise_interp
        return True # Default if detached

    @property
    def response_name(self) -> str:
        return f"{RESPONSE_PREFIX}{self.name}"

    @property
    def main_pi_name(self) -> str:
        return f"{self.response_name}_main_PI"

    def get_syst_pi_name(self, syst_name: str) -> str:
        return f"{self.response_name}_{syst_name}_PI"

    def get_response_config(self, use_piecewise_interp: Optional[bool] = None) -> Dict[str, Any]:
        """
        Generates configuration blueprint for the response function.
        
        This method returns a dictionary of string arguments (names, variables, titles)
        needed to construct the response function in the target backend.
        """
        if use_piecewise_interp is None:
            use_piecewise_interp = self.use_piecewise_interp

        if not use_piecewise_interp:
            return self._get_legacy_response_config()

        config = {
            'name': self.response_name,
            'type': 'PiecewiseInterpolation',
            'terms': []
        }

        supports_code_6 = root_version > (6, 34, 2)
        unit_nominal = math.isclose(self.nominal_value, 1)

        # Containers for the main exponential PI term components
        grouped_low = []
        grouped_high = []
        grouped_param = []
        grouped_code = []

        for systematic in self.systematics:
            code = systematic.get_interp_code(use_piecewise_interp)
            
            nuis_name = systematic.nuis_name
            uncert_lo = systematic.uncert_lo_name
            uncert_hi = systematic.uncert_hi_name

            # If not using beta, and systematic is anti-correlated (sign < 0),
            # we must swap High/Low so that +sigma pulls towards the "down" variation.
            if not self.use_beta and systematic.sign < 0:
                uncert_lo, uncert_hi = uncert_hi, uncert_lo

            if code == 0 and unit_nominal and supports_code_6:
                code = 6

            should_group = (code != 0)

            if should_group:
                grouped_low.append(uncert_lo)
                grouped_high.append(uncert_hi)
                grouped_param.append(nuis_name)
                grouped_code.append(code)
            else:
                # Legacy Linear (Code 0): Requires separate PI object
                term_name = self.get_syst_pi_name(nuis_name)
                config['terms'].append({
                    'name': term_name,
                    'low': [uncert_lo],
                    'high': [uncert_hi],
                    'params': [nuis_name],
                    'codes': [code]
                })

        # Add the main exponential PI term if it contains any components
        if grouped_param:
            config['terms'].append({
                'name': self.main_pi_name,
                'nominal': self.nominal_var_name,
                'low': grouped_low,
                'high': grouped_high,
                'params': grouped_param,
                'codes': grouped_code
            })

        return config

    def _get_legacy_response_config(self) -> dict[str, Any]:
        """Generate configuration for the legacy C++ ResponseFunction macro."""
        return {
            "name": self.response_name,
            "type": "ResponseFunction",
            "params": [s.name for s in self.systematics],
            "nominal": [s.nominal for s in self.systematics],
            "low": [s.uncert_lo_name for s in self.systematics],
            "high": [s.uncert_hi_name for s in self.systematics],
            "codes": [s.constr_type.resp_func_interp_code for s in self.systematics],
        }