from typing import List, Union, Any

from pydantic import Field, ValidationInfo, model_validator, field_validator

from quickstats.core.typing import Scalar
from quickstats.interface.pydantic.helpers import resolve_field_import, resolve_model_import
from quickstats.workspace.settings import AnalysisType
from .base_element import BaseElement
from .data import CountingData, ASCIIData, HistogramData, NTupleData
from .systematic import Systematic
from .sample import Sample

datatypes = Union[CountingData, ASCIIData, HistogramData, NTupleData]

DESCRIPTIONS = {
    'name': 'Name of category (channel).',
    'type': 'Type of category: "shape" or "counting"',
    'data': 'Dataset definition.',
    'lumi': 'Luminosity.',
    'samples': 'List of sample definitions. If the entry is a string, it is recognized as a json/yaml file from which the sample definition is imported.',
    'systematics': 'List of systematics definitions. If the entry is a string, it is recognized as a json/yaml file from which the systematic definition is imported.',
    'correlate': 'List of correlated terms.',
    'items': 'List of workspace object definitions ((in workspace factory syntax).',
    'import_items': 'List of json/yaml file names from which additional category definitions are defined / appended. This usually applies to "systematics".'
}

class Category(BaseElement):
    name : str = Field(alias='Name', description=DESCRIPTIONS['name'])
    type : AnalysisType = Field(default=AnalysisType.Shape, alias='Type',
                                description=DESCRIPTIONS['type'])
    data : datatypes = Field(alias='Data', description=DESCRIPTIONS['data'], discriminator='type')
    lumi : Scalar = Field(default=1., alias='Lumi', description=DESCRIPTIONS['lumi'])
    samples : List[Sample] = Field(default_factory=list, alias='Samples',
                                   description=DESCRIPTIONS['samples'])
    systematics : List[Systematic] = Field(default_factory=list, alias='Systematics',
                                           description=DESCRIPTIONS['systematics'])
    correlate : List[str] = Field(default_factory=list, alias='Correlate',
                                  description=DESCRIPTIONS['correlate'])
    items : List[str] = Field(default_factory=list, alias='Items',
                              description=DESCRIPTIONS['items'])
    import_items : List[str] = Field(default_factory=list, alias='ImportItems',
                                     description=DESCRIPTIONS['import_items'])

    @model_validator(mode='before')
    @classmethod
    def validate_category_imports(cls, data: Any) -> Any:
        return resolve_model_import(data, ['import_items', 'ImportItems'])

    @model_validator(mode='after')
    def validate_category(self):
        sample_names = []
        for sample in self.samples:
            if sample.name in sample_names:
                raise RuntimeError(f'Duplicated sample name: {sample.name}')
            sample_names.append(sample.name)
        return self

    @field_validator('samples', 'systematics', mode='before')
    @classmethod
    def validate_field_imports(cls, v: List, info: ValidationInfo) -> List:
        return resolve_field_import(v, info)
    