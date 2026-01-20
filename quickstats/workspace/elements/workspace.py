from __future__ import annotations
import os
from typing import List, Optional, Union, Literal, TYPE_CHECKING

from pydantic import Field, ValidationInfo, field_validator

from quickstats.core.typing import Scalar
from quickstats.utils.common_utils import remove_list_duplicates
from quickstats.utils.string_utils import format_aligned_dict
from quickstats.interface.pydantic.helpers import resolve_field_import
from quickstats.interface.pydantic.containers import PydanticManagedList
from quickstats.workspace.schema import (
    DataStorageType,
    SystematicConvention,
    GEN_ASIMOV_ACTION,
    LUMI_NAME,
    COMBINED_PDF_NAME,
    CATEGORY_STORE_NAME,
    RANGE_NAME_SB_LO,
    RANGE_NAME_SB_HI,
    ASIMOV_ALGO_ROOSTATS,
    ASIMOV_ALGO_QUICKSTATS
)
from .base_element import BaseElement
from .sample import Sample
from .category import Category
from .systematic import Systematic
from .asimov_action import AsimovAction

DESCRIPTIONS = {
    'categories': 'List of analysis category (channel) definitions. If the entry is a string, it is recognized as a json/yaml file from which the category definition is imported.',
    'pois': 'List of parameters of interest in the analysis.',
    'workspace_name': 'Name of the workspace in the output root file.',
    'modelconfig_name': 'Name of the model config in the output root file.',
    'dataset_name': 'Name of the main dataset in the output root file.',
    'output_file': 'Name of the output root file containing the generated workspace.',
    'asimov_actions': 'List of asimov action definitions. Please check the AsimovAction element for more details.',
    'blind': 'Whether the analysis is blinded. The blind region is defined per-category in the category definition.',
    'generate_binned_data': 'Whether to create a binned dataset.',
    'generate_hist_data': 'Whether to generate a datahist.',
    'binned_fit': 'Whether to use the binned dataset for fitting in asimov actions.',
    'scale_lumi': 'Scale the global luminosity by this factor. A negative value disables the scaling.',
    'integrator': 'Integrator for RooAbsReal variables.',
    'data_storage_type': 'Storage type of dataset in the output root file. Please check the DataStorageType setting for more details.',
    'class_decl_import_dir': 'Directory to which the C++ class macros declarations are stored.',
    'class_impl_import_dir': 'Directory to which the C class macros implementations are stored.',
    'use_piecewise_interp': 'Whether to implement systematic based on piecewise interpolation.',
    'syst_convention': 'Convention for the sign of systematic variations.',
    'asimov_algorithm': 'Algorithm used to generate the asimov datasets.',
    'use_beta': 'Whether to implement systematics with a beta multiplicator factor for sign flipping.',
    'use_constvar': 'Whether to implement systematic uncertainty magnitudes with RooConstantVar.',
}


class Workspace(BaseElement):

    categories: PydanticManagedList[Category, 'Workspace'] = Field(
        default_factory=list, alias='Categories',
        description=DESCRIPTIONS['categories'],
        frozen=True
    )
    pois: List[str] = Field(
        default_factory=list, alias='POIs',
        description=DESCRIPTIONS['pois']
    )
    workspace_name: str = Field(
        default='combWS', alias='WorkspaceName',
        description=DESCRIPTIONS['workspace_name']
    )
    modelconfig_name: str = Field(
        default='ModelConfig', alias='ModelConfigName',
        description=DESCRIPTIONS['modelconfig_name']
    )
    dataset_name: str = Field(
        default='combData', alias='DatasetName',
        description=DESCRIPTIONS['dataset_name']
    )
    output_file: Optional[str] = Field(
        default=None, alias='OutputFile',
        description=DESCRIPTIONS['output_file']
    )
    asimov_actions: PydanticManagedList[AsimovAction, 'Workspace'] = Field(
        default_factory=list, alias='AsimovActions',
        description=DESCRIPTIONS['asimov_actions'],
        frozen=True
    )
    blind: bool = Field(
        default=False, alias='Blind',
        description=DESCRIPTIONS['blind']
    )
    generate_binned_data: bool = Field(
        default=True, alias='GenBinnedData',
        description=DESCRIPTIONS['generate_binned_data']
    )
    generate_hist_data: bool = Field(
        default=False, alias='GenHistData',
        description=DESCRIPTIONS['generate_hist_data']
    )
    binned_fit: bool = Field(
        default=False, alias='BinnedFit',
        description=DESCRIPTIONS['binned_fit']
    )
    scale_lumi: Scalar = Field(
        default=-1., alias='ScaleLumi',
        description=DESCRIPTIONS['scale_lumi']
    )
    integrator: Optional[str] = Field(
        default=None, alias='Integrator',
        description=DESCRIPTIONS['integrator']
    )
    data_storage_type: DataStorageType = Field(
        default=DataStorageType.Vector, alias='DataStorageType',
        description=DESCRIPTIONS['data_storage_type']
    )
    class_decl_import_dir: Optional[str] = Field(
        default=None, alias='ClassDeclImportDir',
        description=DESCRIPTIONS['class_decl_import_dir']
    )
    class_impl_import_dir: Optional[str] = Field(
        default=None, alias='ClassImplImportDir',
        description=DESCRIPTIONS['class_impl_import_dir']
    )
    use_piecewise_interp: bool = Field(
        default=True, alias='UsePiecewiseInterp',
        description=DESCRIPTIONS['use_piecewise_interp']
    )
    use_beta: bool = Field(
        default=False, alias='UseBeta',
        description=DESCRIPTIONS['use_beta']
    )
    use_constvar: bool = Field(
        default=True, alias='UseConstVar',
        description=DESCRIPTIONS['use_constvar']
    )    
    syst_convention: SystematicConvention = Field(
        default=SystematicConvention.ADAPTIVE, 
        alias='SystConvention', 
        description=DESCRIPTIONS['syst_convention']
    )
    asimov_algorithm: Literal[ASIMOV_ALGO_ROOSTATS, ASIMOV_ALGO_QUICKSTATS] = Field(
        default=ASIMOV_ALGO_ROOSTATS, 
        alias='AsimovAlgorithm',
        description=DESCRIPTIONS['asimov_algorithm']
    )    

    @field_validator('categories', mode='before')
    @classmethod
    def validate_field_imports(cls, v: List[Union[Category, str]], info: ValidationInfo) -> List[Category]:
        return resolve_field_import(v, info)

    @field_validator('syst_convention', mode='after')
    @classmethod
    def validate_syst_convention(cls, v: Union[str, SystematicConvention], info: ValidationInfo) -> SystematicConvention:
        return SystematicConvention.parse(v)

    def sync(self, element: BaseElement) -> None:
        """
        Centralized synchronization hub.
        
        Pushes global workspace settings (Convention, Beta, Lumi, etc.) 
        to the target element and its children.
        """

        if isinstance(element, Systematic):
            element.update_effective_settings(self.syst_convention, self.use_beta)
            return

        if isinstance(element, Sample):
            for systematic in element.systematics:
                self.sync(systematic)
                
            category = element.get_category()
            if category:
                has_lumi = (category.lumi is not None) and (category.lumi > 0)
                element._has_category_lumi = has_lumi
            return

        if isinstance(element, Category):
            if element.lumi is None:
                element.lumi = 1 if self.scale_lumi > 0 else -1
            
            for systematic in element.systematics:
                self.sync(systematic)
                
            for sample in element.samples:
                self.sync(sample)
            return

    def _on_add_categories(self, category: Category) -> None:
        """Callback when a category is added to the workspace."""
        
        # Duplicate Name Check
        # Count occurrences including the one just added
        count = sum(1 for c in self.categories if c.name == category.name)
        if count > 1:
            raise RuntimeError(f'Duplicated category name: {category.name}')
            
        self.sync(category)

    def _on_remove_categories(self, category: Category) -> None:
        """Callback when a category is removed from the workspace."""
        category.reset_settings()

    @property
    def asimov_names(self) -> List[str]:
        result = []
        for asimov_action in self.asimov_actions:
            if GEN_ASIMOV_ACTION in asimov_action.action:
                result.append(asimov_action.name)
        return result

    @property
    def category_names(self) -> List[str]:
        return [category.name for category in self.categories]

    @property
    def combined_pdf_name(self) -> str:
        return COMBINED_PDF_NAME

    @property
    def category_store_name(self) -> str:
        return CATEGORY_STORE_NAME

    @property
    def binned_dataset_name(self) -> str:
        return f"{self.dataset_name}binned"

    @property
    def datahist_name(self) -> str:
        return f"{self.dataset_name}hist"

    @property
    def fit_range_name(self) -> Optional[str]:
        if self.blind:
            return f"{RANGE_NAME_SB_LO},{RANGE_NAME_SB_HI}"
        return None

    def get_lumi_expr(self, category_name: str) -> Optional[str]:
        category = self.get_category(category_name)
        if category.lumi is not None and category.lumi > 0:
            if self.scale_lumi > 0:
                return f"{LUMI_NAME}[{category.lumi * self.scale_lumi}]"
            else:
                return f"{LUMI_NAME}[{category.lumi}]"
        return None

    @property
    def initial_summary(self) -> str:
        text = ''
        text += '=' * 74 + '\n'
        items = {
            'Workspace name': self.workspace_name,
            'ModelConfig name': self.modelconfig_name,
            'Dataset name': self.dataset_name,
            'Blind analysis': 'True' if self.blind else 'False',
            'Generate hist data': 'True' if self.generate_hist_data else 'False',
            'Scale lumi': str(self.scale_lumi),
            'POIs': ', '.join(self.pois),
            'Categories': ', '.join(self.category_names),
            'Asimov datasets': ', '.join(self.asimov_names)
        }
        text += format_aligned_dict(items, left_margin=2, linebreak=70)
        text += '=' * 74 + '\n'
        return text

    def get_category(self, name: str) -> Category:
        for category in self.categories:
            if category.name == name:
                return category
        raise ValueError(f'No category named "{name}".')

    def get_correlated_terms(self, category_name: str) -> List[str]:
        category = self.get_category(category_name)
        result = []
        result.extend(category.correlate)
        result.extend(self.pois)
        systematics = category.get_systematic_names()
        result.extend(systematics)
        result.append(category.observable_name)
        return remove_list_duplicates(result)

    def translate(self, basedir: Optional[str] = None) -> "Workspace":
        if basedir is None:
            basedir = os.getcwd()
        basedir = os.path.abspath(basedir)
        update = {
            'categories': [category.translate(basedir=basedir) for category in self.categories]
        }
        workspace = self.copy(update=update)
        workspace._translated = True
        return workspace