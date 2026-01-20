from __future__ import annotations
from typing import List, Optional, Tuple, Union, TYPE_CHECKING, Set

from pydantic import Field, field_validator, model_validator, ValidationInfo, PrivateAttr

from quickstats.core.typing import Scalar
from quickstats.core.datatypes import Owned
from quickstats.utils.common_utils import remove_list_duplicates
from quickstats.interface.pydantic.containers import PydanticManagedList
from quickstats.interface.pydantic.helpers import resolve_model_import
from quickstats.workspace.schema import (
    SELF_SYST_DOMAIN_KEYWORD,
    YIELD_PREFIX,
    PDF_PREFIX,
    LUMI_NAME,
    NORM_PREFIX,
    XS_PREFIX,
    BR_PREFIX,
    EFFICIENCY_PREFIX,
    ACCEPTANCE_PREFIX,
    CORRECTION_PREFIX
)
from .base_element import BaseElement
from .sample_factor import NormFactor, ShapeFactor
from .model import (
    UserDefinedModel,
    HistogramModel,
    ExternalModel,
    CountingModel
)
from .systematic import Systematic

if TYPE_CHECKING:
    from .category import Category
    from .workspace import Workspace

DESCRIPTIONS = {
    'name': 'Name of the sample / physics process.',
    'model': 'Pdf (or histogram) definition that models the sample shape. If the input is a string, it is recognized as a json/yaml file from which the model definition is imported. Optional in case of counting experiment.',
    'import_syst': 'Group(s) of common systematic uncertainties to be multiplied to the yield. Multiple systematic groups can be specified, with their names separated by commas. If not specified, no common yield uncertainties will be applied to current process automatically.',
    'shared_pdf': 'All the physics processes with the same "SharedPdf" name will share a common pdf. If not specified, current physics process will have a unique instead of shared pdf. Please note shape uncertainties on the pdf will be shared together with the pdf.',
    'systematics': 'List of systematic definitions.',
    'norm': 'Constant factor multiplied to the sample yield. Interpreted as the sample normalization.',
    'xsection': 'Constant factor multiplied to the sample yield. Interpreted as the sample cross-section.',
    'selection_eff': 'Constant factor multiplied to the sample yield. Interpreted as the sample selection efficiency.',
    'branching_ratio': 'Constant factor multiplied to the sample yield. Interpreted as the sample branching ratio.',
    'acceptance': 'Constant factor multiplied to the sample yield. Interpreted as the sample acceptance.',
    'correction': 'Constant factor multiplied to the sample yield. Interpreted as the sample correction term.',
    'multiply_lumi': 'Whether to multiply the luminosity to the sample yield. Its default value depends on whether the "Lumi" attribute is provided for current category. If provided, then "True" is default. Otherwise, "False" is default.',
    'norm_factors': 'List of normalization factors which are multiplied to the sampled yield. A normalization factor can define a new object in the workspace or reference an already defined object.',
    'shape_factors': 'List of shape factors. A shape factor is a variable or function that will not be automatically multiplied to the yield. Instead the user needs to define in the config where to put it.',
    'import_items': 'List of json/yaml file names from which additional sample definitions are defined / appended. This usually applies to "systematics".'
}

ModelTypes = Union[CountingModel, UserDefinedModel, HistogramModel, ExternalModel]


class Sample(BaseElement, Owned['Category']):

    name: str = Field(alias='Name', description=DESCRIPTIONS['name'])
    model: ModelTypes = Field(alias='Model', description=DESCRIPTIONS['model'], discriminator='type')
    
    import_syst: List[str] = Field(
        default_factory=lambda: [SELF_SYST_DOMAIN_KEYWORD],
        alias='ImportSyst',
        description=DESCRIPTIONS['import_syst']
    )
    
    multiply_lumi: Optional[bool] = Field(default=None, alias='MultiplyLumi', description=DESCRIPTIONS['multiply_lumi'])
    shared_pdf: Optional[str] = Field(default=None, alias='SharedPdf', description=DESCRIPTIONS['shared_pdf'])
    
    norm_factors: PydanticManagedList[NormFactor, 'Sample'] = Field(
        default_factory=list, alias='NormFactors', description=DESCRIPTIONS['norm_factors'],
        frozen=True
    )
    
    shape_factors: PydanticManagedList[ShapeFactor, 'Sample'] = Field(
        default_factory=list, alias='ShapeFactors', description=DESCRIPTIONS['shape_factors'],
        frozen=True
    )
    
    systematics: PydanticManagedList[Systematic, 'Sample'] = Field(
        default_factory=list, alias='Systematics', description=DESCRIPTIONS['systematics'],
        frozen=True
    )
    
    norm: Optional[Scalar] = Field(default=None, alias='Norm', description=DESCRIPTIONS['norm'])
    xsection: Optional[Scalar] = Field(default=None, alias='XSection', description=DESCRIPTIONS['xsection'])
    selection_eff: Optional[Scalar] = Field(default=None, alias='SelectionEff', description=DESCRIPTIONS['selection_eff'])
    branching_ratio: Optional[Scalar] = Field(default=None, alias='BR', description=DESCRIPTIONS['branching_ratio'])
    acceptance: Optional[Scalar] = Field(default=None, alias='Acceptance', description=DESCRIPTIONS['acceptance'])
    correction: Optional[Scalar] = Field(default=None, alias='Correction', description=DESCRIPTIONS['correction'])

    import_items: List[str] = Field(default_factory=list, alias='ImportItems',
                                    description=DESCRIPTIONS['import_items'])

    _has_category_lumi: PrivateAttr[bool] = False
    
    # Smart cache for duplicate checking: { (domain, name, process, whereto) }
    _syst_cache: Set[Tuple[str, str, Optional[str], str]] = PrivateAttr(default_factory=set)

    @model_validator(mode='before')
    @classmethod
    def validate_sample_imports(cls, data: Any) -> Any:
        return resolve_model_import(data, ['import_items', 'ImportItems'])

    @field_validator('norm_factors', 'shape_factors', mode='before')
    @classmethod
    def validate_sample_factors(cls, v: Union[List, None], info: ValidationInfo) -> List:
        if isinstance(v, list):
            validated = []
            for v_i in v:
                if isinstance(v_i, str):
                    validated.append({'name': v_i, 'correlate': False})
                else:
                    validated.append(v_i)
            return validated
        return v or []

    def reset_settings(self) -> None:
        """
        Recursively reset settings for this sample and its children.
        """
        self._has_category_lumi = False
        
        for systematic in self.systematics:
            systematic.reset_settings()        

    def _on_add_systematics(self, systematic: Systematic) -> None:
        """Callback to sync systematic state when added to the sample."""
        # 1. Set raw domain (Sample uses its own name)
        systematic.set_raw_domain(self.name)
        
        # 2. Check for duplicates using smart cache
        cache_key = (systematic.domain, systematic.name, systematic.process, systematic.whereto)
        
        if cache_key in self._syst_cache:
            raise RuntimeError(
                f'Duplicated systematic in sample "{self.name}":\n'
                f'  Name: {systematic.name}\n'
                f'  Domain: {systematic.domain}\n'
                f'  Process: {systematic.process}\n'
                f'  WhereTo: {systematic.whereto}'
            )
        self._syst_cache.add(cache_key)

        # 3. Sync Workspace settings (if attached)
        workspace = self.get_workspace()
        if workspace:
            workspace.sync(systematic)

    def _on_remove_systematics(self, systematic: Systematic) -> None:
        """Callback to clean up cache when systematic is removed."""
        cache_key = (systematic.domain, systematic.name, systematic.process, systematic.whereto)
        self._syst_cache.discard(cache_key)
        systematic.reset_settings()

    @property
    def has_category_lumi(self) -> bool:
        return self._has_category_lumi

    @property
    def tag_name(self) -> str:
        return self.shared_pdf or self.name

    @property
    def model_name(self) -> str:
        return f"{PDF_PREFIX}{self.tag_name}"

    @property
    def norm_name(self) -> str:
        return f"{YIELD_PREFIX}{self.name}"

    @property
    def syst_domains(self) -> List[str]:
        domains = [domain for domain in self.import_syst]
        if SELF_SYST_DOMAIN_KEYWORD in domains:
            domains = []
        # all the systematics under the process should be included in any case
        if self.name not in domains:
            domains.append(self.name)
        return remove_list_duplicates(domains)

    @property
    def resolved_norm_factors(self) -> List[str]:
        norm_factors = []
        if self.has_category_lumi and self.multiply_lumi:
            norm_factors.append(LUMI_NAME)
        if self.norm is not None:
            norm_factors.append(f"{NORM_PREFIX}_{self.name}[{self.norm}]")
        if self.xsection is not None:
            norm_factors.append(f"{XS_PREFIX}_{self.name}[{self.xsection}]")
        if self.branching_ratio is not None:
            norm_factors.append(f"{BR_PREFIX}_{self.name}[{self.branching_ratio}]")
        if self.selection_eff is not None:
            norm_factors.append(f"{EFFICIENCY_PREFIX}_{self.name}[{self.selection_eff}]")
        if self.acceptance is not None:
            norm_factors.append(f"{ACCEPTANCE_PREFIX}_{self.name}[{self.acceptance}]")
        if self.correction is not None:
            norm_factors.append(f"{CORRECTION_PREFIX}_{self.name}[{self.correction}]")
        
        norm_factors.extend([factor.name for factor in self.norm_factors])
        return norm_factors

    @property
    def resolved_shape_factors(self) -> List[str]:
        return [factor.name for factor in self.shape_factors]

    def get_category(self) -> Optional["Category"]:
        return self.owner

    def get_workspace(self) -> Optional["Workspace"]:
        category = self.get_category()
        if category:
            return category.get_workspace()
        return None

    def get_norm_factor_expr(self, norm_names: List[str]) -> str:
        return f'prod::{self.norm_name}({",".join(norm_names)})'