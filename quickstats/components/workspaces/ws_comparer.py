import os
import re
import json
import time
from typing import Optional, Union, List, Dict

import numpy as np

import ROOT
from ROOT.RooPrintable import (kName, kClassName, kValue, kArgs, kExtras, kAddress,
                               kTitle, kCollectionHeader, kSingleLine)

import quickstats
from quickstats import semistaticmethod, Timer
from quickstats.components import AbstractObject, ExtendedModel
from quickstats.utils.io import Verbosity
from quickstats.utils.root_utils import load_macro, get_macro_dir
from quickstats.maths.numerics import is_float, pretty_value
from quickstats.components.basics import WSVariables
from quickstats.utils.general_enum import GeneralEnum
from quickstats.interface.root.roofit_extension import get_str_data

class WSItemType(GeneralEnum):
    
    PDF      = (0, kClassName|kName|kArgs , kSingleLine)
    FUNCTION = (1, kClassName|kName|kArgs , kSingleLine)
    VARIABLE = (2, kName|kValue|kExtras   , kSingleLine)
    OTHER    = (3, 0                      , kSingleLine)
    
    def __init__(self, enum_id:int, default_content:int, default_style:int):
        self.enum_id         = enum_id
        self.default_content = default_content
        self.default_style   = default_style
    
class WSItem(GeneralEnum):
    
    WORKSPACE                        = (0,  WSItemType.OTHER, 'Workspace', None)
    CATEGORY                         = (1,  WSItemType.OTHER, 'Categories', None)
    SNAPSHOT                         = (2,  WSItemType.OTHER, 'Snapshots', None)
    DATASET                          = (3,  WSItemType.OTHER, 'Datasets', None)
    PDF                              = (4,  WSItemType.PDF, 'Pdfs', None)
    FUNCTION                         = (5,  WSItemType.FUNCTION, 'Functions', None)
    POI                              = (6,  WSItemType.VARIABLE, 'POIs', WSVariables.POIS)
    NUISANCE_PARAMETER               = (7,  WSItemType.VARIABLE, 'Nuisance Parameters', WSVariables.NUISANCE_PARAMETERS)
    GLOBAL_OBSERVABLE                = (8,  WSItemType.VARIABLE, 'Global Observables', WSVariables.GLOBAL_OBSERVABLES)    
    CONSTRAINED_NUISANCE_PARAMETER   = (9,  WSItemType.VARIABLE, 'Constrained Nuisance Parameters',
                                        WSVariables.CONSTRAINED_NUISANCE_PARAMETERS)
    UNCONSTRAINED_NUISANCE_PARAMETER = (10, WSItemType.VARIABLE, 'Unconstrained Nuisance Parameters',
                                        WSVariables.UNCONSTRAINED_NUISANCE_PARAMETERS)
    CONSTRAINT                       = (11, WSItemType.VARIABLE, 'Constraints', WSVariables.CONSTRAINTS)
    AUXILIARY                        = (12, WSItemType.VARIABLE, 'Auxiliary Variables', WSVariables.AUXILIARY)
    NON_CONSTRAINT_VARIABLE          = (13, WSItemType.VARIABLE, 'Non-constraint Variables', WSVariables.NON_CONSTRAINT_VARIABLES)
    
    def __init__(self, enum_id:int, item_type:WSItemType, title:str, var_repr:Optional[WSVariables]):
        self.enum_id   = enum_id
        self.item_type = item_type
        self.title     = title
        self.var_repr  = var_repr
            
class ComparisonData:

    def __init__(self, title:str="", name_only:bool=False):
        self.title = title
        self.name_only = name_only
        import pandas as pd
        self.df_1 = pd.DataFrame({"name":[], "class":[], "definition":[]})
        self.df_2 = pd.DataFrame({"name":[], "class":[], "definition":[]})
        self.df_merge = None
        
    def set_title(self, title:str):
        self.title = title
        
    def add_single(self, name_1:Optional[str]=None, name_2:Optional[str]=None,
                   definition_1:str="", definition_2:str="",
                   class_1:str="", class_2:str=""):
        import pandas as pd
        if name_1 is not None:
            df_1 = pd.DataFrame.from_records([{"name": name_1, "class": "", "definition": definition_1}])
            self.df_1 = pd.concat([self.df_1, df_1], ignore_index=True)
        if name_2 is not None:
            df_2 = pd.DataFrame.from_records([{"name": name_2, "class": "", "definition": definition_2}])
            self.df_2 = pd.concat([self.df_2, df_2], ignore_index=True)
        
    def add(self, df_1:Optional["pandas.DataFrame"]=None, df_2:Optional["pandas.DataFrame"]=None):
        import pandas as pd
        if df_1 is not None:
            self.df_1 = pd.concat([self.df_1, df_1], ignore_index=True)
        if df_2 is not None:
            self.df_2 = pd.concat([self.df_2, df_2], ignore_index=True)
    
    def process(self):
        df_merge = self.df_1.merge(self.df_2, on="name", how='outer', indicator=True, sort=True,
                                   suffixes=('_left', '_right'), validate="one_to_one")
        df_merge['same_definition'] = df_merge['definition_left'] == df_merge['definition_right']
        self.df_merge = df_merge
        
    def get_df(self, name_selection:str="both", same_definition:bool=False):
        if self.df_merge is None:
            self.process()
        if name_selection == "both":
            df = self.df_merge[self.df_merge['_merge'] == "both"]
            if same_definition:
                df = df[df['same_definition'] == True]
        elif name_selection == "left":
            df = self.df_merge[self.df_merge['_merge'] == "left_only"]
        elif name_selection == "right":
            df = self.df_merge[self.df_merge['_merge'] == "right_only"]
        else:
            raise ValueError('invalid name selection (choose from "left", "right" or "both")')
        return df
    
    def get_print(self):
        pass


class WSComparer(AbstractObject):
    
    kDefaultItems = [WSItem.WORKSPACE, WSItem.CATEGORY, WSItem.DATASET, WSItem.POI,
                     WSItem.NUISANCE_PARAMETER, WSItem.GLOBAL_OBSERVABLE,
                     WSItem.AUXILIARY, WSItem.PDF, WSItem.FUNCTION]

    def __init__(self, ws_path_1:Optional[str]=None, ws_path_2:Optional[str]=None,
                 compare_definition:bool=True, deduce_renaming:bool=True,
                 verbosity:Optional[Union[int, str]]="INFO"):
        
        super().__init__(verbosity=verbosity)
        
        if (ws_path_1 is not None) and (ws_path_2 is not None):
            self.set_targets(ws_path_1, ws_path_2)
        else:
            self.model_1 = None
            self.model_2 = None
            
        self.item_contents = {
            WSItemType.PDF      : WSItemType.PDF.default_content,
            WSItemType.FUNCTION : WSItemType.FUNCTION.default_content,
            WSItemType.VARIABLE : WSItemType.VARIABLE.default_content
        }
        self.item_styles = {
            WSItemType.PDF      : WSItemType.PDF.default_style,
            WSItemType.FUNCTION : WSItemType.FUNCTION.default_style,
            WSItemType.VARIABLE : WSItemType.VARIABLE.default_style,
        }
        
        self.compare_definition = compare_definition
        self.deduce_renaming = deduce_renaming
        self.data = {}
        
    def set_targets(self, ws_path_1:str, ws_path_2:str):
        self.stdout.info(f"INFO: Initializing targets...")
        with Timer() as t:
            self.model_1 = ExtendedModel(ws_path_1, data_name=None, verbosity="WARNING")
        self.stdout.info(f'INFO: Loaded workspace (left) from "{ws_path_1}". Time taken: {t.interval:.3f}s.')
        with Timer() as t:
            self.model_2 = ExtendedModel(ws_path_2, data_name=None, verbosity="WARNING")
        self.stdout.info(f'INFO: Loaded workspace (right) from "{ws_path_2}". Time taken: {t.interval:.3f}s.')
        
    def compare(self, items:Optional[List[str]]=None,
                compare_expr:bool=True):
        pass
        
    def set_item_content(self, item_type:Union[str, WSItemType], content:int):
        item_type = WSItemType.parse(item_type)
        self.item_contents[item_type] = content
        
    def set_item_style(self, item_type:Union[str, WSItemType], style:int):
        item_type = WSItemType.parse(item_type)
        self.item_styles[item_type] = style

    def _get_workspace_data(self):
        data = ComparisonData(name_only=True)
        ws_name_1 = self.model_1.workspace.GetName()
        ws_name_2 = self.model_2.workspace.GetName()
        data.add_single(name_1=ws_name_1, name_2=ws_name_2)
        return data
    
    def _get_category_data(self):
        data = ComparisonData(name_only=not self.compare_definition)
        category_map_1 = self.model_1.get_category_map()
        category_map_2 = self.model_2.get_category_map()
        for category in category_map_1:
            category_map = category_map_1[category]
            definition = self.model_1._format_category_summary(category, category_map)
            data.add_single(name_1=category, definition_1=definition)
        for category in category_map_2:
            category_map = category_map_2[category]
            definition = self.model_2._format_category_summary(category, category_map)
            data.add_single(name_2=category, definition_2=definition)
        return data
    
    def _get_snapshot_data(self):
        data = ComparisonData(name_only=True)
        if (quickstats.root_version >= (6, 26, 0)):
            snapshots_1 = self.model_1.workspace.getSnapshots()
            snapshots_2 = self.model_2.workspace.getSnapshots()
            for snapshot in snapshots_1:
                data.add_single(name_1=snapshot.GetName())
            for snapshot in snapshots_2:
                data.add_single(name_2=snapshot.GetName())
        else:
            self.stdout.warning("WARNING: Snapshot listing is only available after ROOT 6.26/00")
        return data
    
    def _get_dataset_data(self):
        data = ComparisonData(name_only=True)
        datasets_1 = self.model_1.workspace.allData()
        datasets_2 = self.model_2.workspace.allData()
        for dataset in datasets_1:
            data.add_single(name_1=dataset.GetName())
        for dataset in datasets_2:
            data.add_single(name_2=dataset.GetName())
        return data
    
    def _get_pdf_data(self):
        components_1 = self.model_1.workspace.allPdfs()
        components_2 = self.model_2.workspace.allPdfs()
        content = self.item_contents[WSItemType.PDF]
        style   = self.item_styles[WSItemType.PDF]
        return self._get_argset_data(components_1, components_2, content, style)
    
    def _get_function_data(self):
        components_1 = self.model_1.workspace.allFunctions()
        components_2 = self.model_2.workspace.allFunctions()
        content = self.item_contents[WSItemType.FUNCTION]
        style   = self.item_styles[WSItemType.FUNCTION]
        return self._get_argset_data(components_1, components_2, content, style)
    
    def _get_variable_data(self, variable:WSVariables):
        components_1 = self.model_1.get_variables(variable)
        components_2 = self.model_2.get_variables(variable)
        content = self.item_contents[WSItemType.VARIABLE]
        style   = self.item_styles[WSItemType.VARIABLE]
        return self._get_argset_data(components_1, components_2, content, style)
    
    def _get_argset_data(self, components_1:ROOT.RooArgSet, components_2:ROOT.RooArgSet,
                         content:int=-1, style:int=-1):
        data_1 = get_str_data(components_1, fill_classes=True,
                              fill_definitions=self.compare_definition,
                              content=content, style=style, fmt="dataframe")
        data_2 = get_str_data(components_2, fill_classes=True,
                              fill_definitions=self.compare_definition,
                              content=content, style=style, fmt="dataframe")
        data = ComparisonData(name_only=not self.compare_definition)
        data.add(data_1, data_2)
        return data
    
    def get_item_data(self, item:Union[str, WSItem]):
        item = WSItem.parse(item)
        title = item.title
        self.stdout.info(f'INFO: Retrieving information for the item: "{title}"')
        if item == WSItem.WORKSPACE:
            data = self._get_workspace_data()
        elif item == WSItem.CATEGORY:
            data = self._get_category_data()
        elif item == WSItem.SNAPSHOT:
            data = self._get_snapshot_data()
        elif item == WSItem.DATASET:
            data = self._get_dataset_data()
        elif item == WSItem.PDF:
            data = self._get_pdf_data()
        elif item == WSItem.FUNCTION:
            data = self._get_function_data()
        elif item.item_type == WSItemType.VARIABLE:
            data = self._get_variable_data(item.var_repr)
        else:
            raise RuntimeError(f"unsupported item type: {item}")
        data.set_title(item.title)
        data.process()
        return data
    
    def clear_data(self):
        self.data = {}
        
    @classmethod
    def from_json(cls, filename:str):
        with open(filename, "r") as infile:
            json_data = json.load(infile)
        instance = cls()
        for key, data in json_data.items():
            instance.data[key] = pd.DataFrame(data)
        return instance
    
    def load_data(self, items:Optional[List[str]]=None):
        self.clear_data()
        if items is None:
            items = list(self.kDefaultItems)
        if not isinstance(items, list):
            items = list(items)
        self.stdout.info("INFO: Loading workspace information...")
        with Timer() as t:
            for item in items:
                item_name = item.name.lower()
                self.data[item_name] = self.get_item_data(item)
        self.stdout.info(f"INFO: All queried data have been successfully loaded. Time taken: {t.interval:.3f}s.")
    
    def save_data(self, filename:str):
        json_data = {}
        for key, data in self.data.items():
            if data.df_merge is None:
                data.process()
            json_data[key] = data.df_merge.to_dict('records')
        with open(filename, "w") as outfile:
            json.dump(json_data, outfile, indent=2)