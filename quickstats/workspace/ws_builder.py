from typing import Dict, Any, Optional, List, Union
import os
import json
import yaml

from quickstats import AbstractObject, PathManager
from quickstats.maths.numerics import is_float, pretty_value
from quickstats.utils.string_utils import split_str
from quickstats.workspace.settings import (
    DATA_SOURCE_COUNTING,
    DATA_SOURCE_ASCII,
    DATA_SOURCE_HISTOGRAM,
    DATA_SOURCE_NTUPLE,
    CATEGORY_KEYWORD,
    USERDEF_MODEL,
    EXTERNAL_MODEL,
    HISTOGRAM_MODEL,
    SELF_SYST_DOMAIN_KEYWORD,
    SampleFactorType
)
from quickstats.workspace.elements import Workspace
from .xml_ws_reader import XMLWSReader

class WSBuilder(AbstractObject):

    def __init__(self, config:Optional[Dict[str, Any]]=None,
                 basedir:Optional[str]=None,
                 verbosity: Optional[Union[int, str]] = "INFO"):
        super().__init__(verbosity=verbosity)
        self.path_manager = PathManager()
        self.set_basedir(basedir)
        self.load(config)

    @classmethod
    def read_xml(cls, filename:str, basedir:Optional[str]=None, **kwargs):
        reader = XMLWSReader(verbosity=verbosity)
        config = reader.read_xml_file(filename, basedir=basedir)
        return cls(config, basedir=basedir, **kwargs)

    def set_basedir(self, basedir:Optional[str]=None):
        if basedir is None:
            basedir = os.getcwd()
        self.path_manager.set_base_path(basedir)   

    def load(self, config:Optional[Dict[str, Any]]=None):
        if config is None:
            config = {}
        self.config = Workspace(**config)