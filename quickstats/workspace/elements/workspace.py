from typing import List, Optional, Union

from pydantic import Field, ValidationInfo, field_validator, model_validator

from quickstats.core.typing import Scalar
from quickstats.interface.pydantic.helpers import resolve_field_import
from quickstats.workspace.settings import DataStorageType
from .base_element import BaseElement
from .category import Category
from .asimov_action import AsimovAction

DESCRIPTIONS = {
    'categories': 'List of analysis category (channel) definitions. If the entry is a string, it is recognized as a json/yaml file from which the category definition is imported.',
    'pois': 'List of parameters of interest in the analysis.',
    'workspace_name': 'Name of the workspace in the output root file.',
    'modelconfig_name': 'Name of the model config in the output root file.',
    'dataset_name': 'Name of the main dataset in the output root file.',
    'asimov_actions': 'List of asimov action definitions. Please check the AsimovAction element for more details.',
    'binned_dataset': 'Whether to create a binned dataset.',
    'blind': 'Whether the analysis is blinded. The blind region is defined per-category in the category definition.',
    'generate_hist_data': 'Whether to generate a histogram dataset.',
    'scale_lumi': 'Scale the global luminosity by this factor. A negative value disables the scaling.',
    'integrator': 'Integrator for RooAbsReal variables.',
    'data_storage_type': 'Storage type of dataset in the output root file. Please check the DataStorageType setting for more details.',
    'class_decl_import_dir': 'Directory to which the C++ class macros declarations are stored.',
    'class_impl_import_dir': 'Directory to which the C class macros implementations are stored.',
}

class Workspace(BaseElement):
    categories : List[Category] = Field(default_factory=list, alias='Categories',
                                        description=DESCRIPTIONS['categories'])
    pois : List[str] = Field(default_factory=list, alias='POIs',
                             description=DESCRIPTIONS['pois'])
    workspace_name : str = Field(default='combWS', alias='WorkspaceName',
                                 description=DESCRIPTIONS['workspace_name'])
    modelconfig_name : str = Field(default='ModelConfig', alias='ModelConfigName',
                                   description=DESCRIPTIONS['modelconfig_name'])
    dataset_name : str = Field(default='combData', alias='DatasetName',
                              description=DESCRIPTIONS['dataset_name'])
    asimov_actions : List[AsimovAction] = Field(default_factory=list, alias='AsimovActions',
                                                description=DESCRIPTIONS['asimov_actions'])
    binned_dataset : bool = Field(default=False, alias='BinnedDataset',
                                  description=DESCRIPTIONS['binned_dataset'])
    blind : bool = Field(default=False, alias='Blind',
                         description=DESCRIPTIONS['blind'])
    generate_hist_data : bool = Field(default=False, alias='GenHistData',
                                      description=DESCRIPTIONS['generate_hist_data'])
    scale_lumi : Scalar = Field(default=-1., alias='ScaleLumi',
                                description=DESCRIPTIONS['scale_lumi'])
    integrator : Optional[str] = Field(default=None, alias='Integrator',
                                       description=DESCRIPTIONS['integrator'])
    data_storage_type : DataStorageType = Field(default=DataStorageType.Vector, alias='DataStorageType',
                                                description=DESCRIPTIONS['data_storage_type'])
    class_decl_import_dir : Optional[str] = Field(default=None, alias='ClassDeclImportDir',
                                                  description=DESCRIPTIONS['class_decl_import_dir'])
    class_impl_import_dir : Optional[str] = Field(default=None, alias='ClassImplImportDir',
                                                  description=DESCRIPTIONS['class_impl_import_dir'])

    _translated : bool = False
    _compiled : bool = False

    @property
    def translated(self) -> bool:
        return self._translated

    @property
    def compiled(self) -> bool:
        return self._compiled    

    @field_validator('categories', mode='before')
    @classmethod
    def validate_field_imports(cls, v: List[Union[Category, str]], info: ValidationInfo) -> List[Category]:
        return resolve_field_import(v, info)

    @model_validator(mode='after')
    def validate_workspace(self):
        category_names = []
        for category in self.categories:
            if category.name in category_names:
                raise RuntimeError(f'Duplicated category name: {category.name}')
            category_names.append(category.name)
            if category.lumi is None:
                category.lumi = 1 if self.scale_lumi > 0 else -1
            has_lumi = (category.lumi is not None) and (category.lumi > 0)
            for sample in category.samples:
                sample._has_category_lumi = has_lumi
        return self

    def translate(self) -> "Workspace":
        workspace = self.model_copy(deep=False)
        workspace.categories = [category.translate() for category in workspace.categories]
        workspace._translated = True
        return workspace

    def compile(self) -> "Workspace":
        pass