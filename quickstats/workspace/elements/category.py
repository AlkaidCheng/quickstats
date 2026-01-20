from __future__ import annotations
import os
import json
from functools import cached_property
from typing import List, Optional, Dict, Tuple, Any, TYPE_CHECKING, Set
from collections import defaultdict

from pydantic import Field, ValidationInfo, model_validator, field_validator, PrivateAttr

from quickstats.core.typing import Scalar
from quickstats.core.datatypes import Owned
from quickstats.utils.common_utils import remove_duplicates
from quickstats.interface.pydantic.helpers import resolve_field_import, resolve_model_import
from quickstats.interface.pydantic.containers import PydanticManagedList
from quickstats.workspace.schema import (
    AnalysisType,
    COMMON_SYST_DOMAIN_NAME,
    COMMON_SYST_DOMAIN_KEYWORD,
    RESPONSE_KEYWORD,
    RESPONSE_PREFIX,
    COUNTING_MODEL,
    LUMI_NAME,
    SUM_PDF_NAME,
    FINAL_PDF_NAME,
    SystematicType,
    ConstraintType
)
from quickstats.workspace.translation import (
    get_object_name_type,
    translate_special_keywords,
    item_has_dependent
)
from .base_element import BaseElement
from .data import DataType
from .systematic import Systematic
from .systematic_domain import SystematicDomain
from .sample import Sample

if TYPE_CHECKING:
    from .workspace import Workspace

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


class Category(BaseElement, Owned['Workspace']):

    name: str = Field(alias='Name', description=DESCRIPTIONS['name'])
    type: AnalysisType = Field(default=AnalysisType.Shape, alias='Type',
                               description=DESCRIPTIONS['type'])
    data: DataType = Field(alias='Data', description=DESCRIPTIONS['data'], discriminator='type')
    lumi: Optional[Scalar] = Field(default=None, alias='Lumi', description=DESCRIPTIONS['lumi'])
    
    samples: PydanticManagedList[Sample, 'Category'] = Field(
        default_factory=list, alias='Samples', description=DESCRIPTIONS['samples'],
        frozen=True
    )
    
    systematics: PydanticManagedList[Systematic, 'Category'] = Field(
        default_factory=list, alias='Systematics', description=DESCRIPTIONS['systematics'],
        frozen=True
    )
    
    correlate: List[str] = Field(default_factory=list, alias='Correlate',
                                 description=DESCRIPTIONS['correlate'])
    items: List[str] = Field(default_factory=list, alias='Items',
                             description=DESCRIPTIONS['items'])
    import_items: List[str] = Field(default_factory=list, alias='ImportItems',
                                    description=DESCRIPTIONS['import_items'])

    # Smart cache for duplicate checking: { (domain, name, process, whereto) }
    _syst_cache: Set[Tuple[str, str, Optional[str], str]] = PrivateAttr(default_factory=set)

    @model_validator(mode='before')
    @classmethod
    def validate_category_imports(cls, data: Any) -> Any:
        return resolve_model_import(data, ['import_items', 'ImportItems'])

    def _invalidate_domain_cache(self) -> None:
        self.__dict__.pop('systematic_domains', None)

    def reset_settings(self) -> None:
        """
        Recursively reset settings for this category and its children.
        """
        for sample in self.samples:
            sample.reset_settings()
            
        for systematic in self.systematics:
            systematic.reset_settings()

    def _on_add_samples(self, sample: Sample) -> None:
        """Callback to sync sample state when added to the category."""
        # Check duplicate sample names
        count = sum(1 for s in self.samples if s.name == sample.name)
        if count > 1:
            raise RuntimeError(f'Duplicated sample name: {sample.name}')

        has_lumi = (self.lumi is not None) and (self.lumi > 0)
        sample._has_category_lumi = has_lumi

        if self.is_counting and sample.model.type != COUNTING_MODEL:
            raise RuntimeError(
                f'Category "{self.name}" is marked as counting analysis but '
                f'the sample "{sample.name}" has model type "{sample.model.type}".'
            )

        workspace = self.get_workspace()
        if workspace:
            workspace.sync(sample)
            
        self._invalidate_domain_cache()

    def _on_remove_samples(self, sample: Sample) -> None:
        """Callback when sample is removed."""
        sample.reset_settings()
        self._invalidate_domain_cache()

    def _on_add_systematics(self, systematic: Systematic) -> None:
        """Callback to sync systematic state when added to the category."""
        # 1. Set raw domain (Category uses COMMON domain)
        systematic.set_raw_domain(COMMON_SYST_DOMAIN_NAME)
        
        # 2. Check for duplicates using smart cache
        cache_key = (systematic.domain, systematic.name, systematic.process, systematic.whereto)
        
        if cache_key in self._syst_cache:
            raise RuntimeError(
                f'Duplicated systematic in category "{self.name}":\n'
                f'  Name: {systematic.name}\n'
                f'  Domain: {systematic.domain}\n'
                f'  Process: {systematic.process}\n'
                f'  WhereTo: {systematic.whereto}'
            )
        self._syst_cache.add(cache_key)

        workspace = self.get_workspace()
        if workspace:
            workspace.sync(systematic)
            
        self._invalidate_domain_cache()

    def _on_remove_systematics(self, systematic: Systematic) -> None:
        """Callback to clean up cache when systematic is removed."""
        systematic.reset_settings()
        cache_key = (systematic.domain, systematic.name, systematic.process, systematic.whereto)
        self._syst_cache.discard(cache_key)        
        self._invalidate_domain_cache()

    @property
    def is_counting(self) -> bool:
        return self.type == AnalysisType.Counting

    @property
    def observable_name(self) -> str:
        return get_object_name_type(self.data.observable)[0]

    @property
    def sum_pdf_name(self) -> str:
        return f"{SUM_PDF_NAME}_{self.name}"
        
    @property
    def final_pdf_name(self) -> str:
        return f"{FINAL_PDF_NAME}_{self.name}"

    @property
    def resolved_correlate_terms(self) -> List[str]:
        result = []
        result.extend(self.correlate)
        for sample in self.samples:
            for factor in sample.norm_factors:
                if factor.correlate:
                    result.append(get_object_name_type(factor.name)[0])
            for factor in sample.shape_factors:
                if factor.correlate:
                    result.append(get_object_name_type(factor.name)[0])
        return result
        
    @property
    def item_priority_map(self) -> Dict[str, List[str]]:
        result = {
            'high_priority': [],
            'low_priority': []
        }
        buffer_items = []
        for item in self.items:
            if (RESPONSE_KEYWORD in item) or (RESPONSE_PREFIX in item):
                result['low_priority'].append(item)
            else:
                buffer_items.append(item)
        for item in buffer_items:
            if item_has_dependent(item, result['low_priority']):
                result['low_priority'].append(item)
            else:
                result['high_priority'].append(item)
        return result

    @cached_property
    def systematic_domains(self) -> List[SystematicDomain]:
        buffer = defaultdict(list)
        
        for systematic in self.get_systematics():
            buffer[systematic.domain].append(systematic)
            
        result = []
        for domain, systematics in buffer.items():
            sd = SystematicDomain(name=domain, systematics=systematics)
            sd.set_owner(self)
            result.append(sd)
        return result

    @property
    def response_function_map(self) -> Dict[str, str]:
        result = {}
        for systematic_domain in self.systematic_domains:
            if not systematic_domain.is_shape:
                result[systematic_domain.name] = systematic_domain.response_name
        return result

    @property
    def sum_pdf_expr(self) -> str:
        components = [f"{sample.norm_name}*{sample.model_name}" for sample in self.samples]
        return f'SUM::{SUM_PDF_NAME}({",".join(components)})'
        
    @property
    def lumi_expr(self) -> Optional[str]:
        workspace = self.get_workspace()
        if self.lumi > 0:
            if workspace and workspace.scale_lumi > 0:
                return f"{LUMI_NAME}[{self.lumi * workspace.scale_lumi}]"
            else:
                return f"{LUMI_NAME}[{self.lumi}]"
        return None
    
    def _translate_data(self, basedir: str) -> None:
        if 'filename' in type(self.data).model_fields:
            self.data.filename = os.path.join(basedir, self.data.filename)
        self.data._translated = True

    def _translate_model(self, basedir: str) -> None:
        for sample in self.samples:
            if 'filename' in type(sample.model).model_fields:
                sample.model.filename = os.path.join(basedir, sample.model.filename)
            sample.model._translated = True

    def translate(self, basedir: Optional[str] = None) -> "Category":
        """
        Creates a fully resolved and validated copy of the Category.

        This method performs the following operations:
        1. Serializes the current object to a dictionary to detach it from the current workspace.
        2. Iterates through all samples to resolve sample-specific keywords (e.g., ':process:').
        3. Resolves category-level keywords (e.g., ':category:', ':observable:') across the entire object.
        4. Re-validates and re-hydrates the object graph to ensure strict type safety and correct ownership wiring.
        5. Converts all file paths to absolute paths based on the provided `basedir`.

        Parameters
        ----------
        basedir : Optional[str]
            The base directory for resolving relative file paths. Defaults to the current working directory.

        Returns
        -------
        Category
            A new, independent Category instance with all keywords resolved and paths synchronized.
        """
        
        if basedir is None:
            basedir = os.getcwd()
        basedir = os.path.abspath(basedir)

        # Serialize to dict to work with raw data structure
        cat_data = self.model_dump(by_alias=True)
        
        resolvers = {
            'category': self.name,
            'observable': get_object_name_type(self.data.observable)[0],
        }

        # Resolve sample-specific keywords (:process:)
        raw_samples = cat_data.get('Samples', [])
        translated_samples = []

        for sample_dict in raw_samples:
            sample_name = sample_dict.get('Name', '')
            process = translate_special_keywords(sample_name, **resolvers)
            
            # Serialize specific sample to string for regex replacement
            sample_json = json.dumps(sample_dict)
            translated_sample_json = translate_special_keywords(
                sample_json, **resolvers, process=process
            )
            translated_samples.append(json.loads(translated_sample_json))

        cat_data['Samples'] = translated_samples

        # Resolve global keywords (:category:, :observable:) and re-hydrate
        cat_json = json.dumps(cat_data)
        final_json = translate_special_keywords(cat_json, **resolvers)
        
        translated_category = Category.model_validate_json(final_json)

        # Finalize file paths
        translated_category._translate_data(basedir=basedir)
        translated_category._translate_model(basedir=basedir)
        translated_category._translated = True

        return translated_category

    def get_workspace(self) -> Optional["Workspace"]:
        return self.owner

    def get_sample(self, name: str) -> Sample:
        try:
            return next(sample for sample in self.samples if sample.name == name)
        except StopIteration:
            raise ValueError(f'No sample named "{name}".')

    def get_systematics(
        self,
        sample_names: Optional[List[str]] = None,
        syst_types: Optional[List[str]] = None,
        constr_types: Optional[List[str]] = None
    ) -> List[Systematic]:
        
        valid_syst_types = {SystematicType.parse(s) for s in syst_types} if syst_types else None
        valid_constr_types = {ConstraintType.parse(c) for c in constr_types} if constr_types else None

        def is_valid(syst: Systematic) -> bool:
            if valid_syst_types and syst.syst_type not in valid_syst_types:
                return False
            if valid_constr_types and syst.constr_type not in valid_constr_types:
                return False
            return True

        target_samples = remove_duplicates(sample_names) if sample_names is not None else None
        result = []

        # 1. Global Systematics
        for systematic in self.systematics:
            if (target_samples is None or systematic.process in target_samples) and is_valid(systematic):
                result.append(systematic)

        # 2. Sample-specific Systematics
        samples_to_scan = []
        if target_samples is None:
            samples_to_scan = self.samples
        else:
            for name in target_samples:
                if name == COMMON_SYST_DOMAIN_KEYWORD:
                    result.extend([s for s in self.get_common_systematics() if is_valid(s)])
                else:
                    samples_to_scan.append(self.get_sample(name))

        for sample in samples_to_scan:
            result.extend(s for s in sample.systematics if is_valid(s))
    
        return result

    def get_systematic_names(
        self,
        sample_names: Optional[List[str]] = None,
        syst_types: Optional[List[str]] = None,
        constr_types: Optional[List[str]] = None
    ) -> List[str]:
        systematics = self.get_systematics(
            sample_names=sample_names,
            syst_types=syst_types,
            constr_types=constr_types
        )
        return remove_duplicates([syst.name for syst in systematics])

    def get_common_systematics(self) -> List[Systematic]:
        return [syst for syst in self.systematics if syst.is_common_domain]

    def get_final_pdf_expr(self, constr_names: Optional[List[str]] = None) -> str:
        """
        Constructs the final PDF expression string.
        
        Parameters
        ----------
        constr_names : Optional[List[str]]
            List of constraint PDF names to include in the product.
            If None, inferred automatically from the systematics defined in the category.
        """
        if constr_names is None:
            # Infer unique constraint names from all systematics in the category
            # Systematic.constr_name ensures consistent naming (e.g. constr__NPName)
            constr_names = sorted(list({syst.constr_name for syst in self.get_systematics()}))
            
        pdf_components = [self.sum_pdf_name] + constr_names
        pdf_str = ",".join(pdf_components)
        return f"PROD::{self.final_pdf_name}({pdf_str})"