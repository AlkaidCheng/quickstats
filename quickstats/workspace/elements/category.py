from typing import List, Union, Any, Optional

from pydantic import Field, ValidationInfo, model_validator, field_validator

from quickstats.core.typing import Scalar
from quickstats.interface.pydantic.helpers import resolve_field_import, resolve_model_import
from quickstats.workspace.settings import AnalysisType
from quickstats.workspace.translation import extract_observable_name, translate_special_keywords
from .base_element import BaseElement
from .data import CountingData, ASCIIData, HistogramData, NTupleData
from .systematic import Systematic
from .sample import Sample

datatypes = Union[CountingData, ASCIIData, HistogramData, NTupleData]

DESCRIPTIONS = {
    'name': 'Name of category (channel).',
    'type': 'Type of category: "shape" or "counting"',
    'data': 'Dataset definition.',
    'lumi': 'Luminosity. ',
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
    lumi : Optional[Scalar] = Field(default=None, alias='Lumi', description=DESCRIPTIONS['lumi'])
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

    _correlate_items : List[str]
    
    _translated : bool = False
    _compiled : bool = False

    @property
    def translated(self) -> bool:
        return self._translated

    @property
    def compiled(self) -> bool:
        return self._compiled

    @model_validator(mode='before')
    @classmethod
    def validate_category_imports(cls, data: Any) -> Any:
        return resolve_model_import(data, ['import_items', 'ImportItems'])

    @model_validator(mode='after')
    def validate_category(self):
        sample_names = []
        has_lumi = (self.lumi is not None) and (self.lumi > 0)
        for sample in self.samples:
            sample._has_category_lumi = has_lumi
            if sample.name in sample_names:
                raise RuntimeError(f'Duplicated sample name: {sample.name}')
            sample_names.append(sample.name)
        
        return self

    @field_validator('samples', 'systematics', mode='before')
    @classmethod
    def validate_field_imports(cls, v: List, info: ValidationInfo) -> List:
        return resolve_field_import(v, info)

    def translate(self) -> "Category":
        category = self.model_copy(deep=True)
        resolvers = {
            'category': category.name,
            'observable': extract_observable_name(category.data.observable),
        }
        translated_samples = []
        for sample in category.samples:
            process = translate_special_keywords(sample.name, **resolvers)
            sample_json = sample.model_dump_json()
            translated_sample_json = translate_special_keywords(sample_json, **resolvers, process=process)
            translated_sample = Sample.parse_raw(translated_sample_json)
            translated_samples.append(translated_sample)
        category_json = category.model_dump_json()
        translated_category_json = translate_special_keywords(category_json, **resolvers)
        translated_category = Category.parse_raw(translated_category_json)
        translated_category._translated = True
        return translated_category
            
        