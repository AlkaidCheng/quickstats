from typing import Optional, Union, List, Dict
import numpy as np

from quickstats import semistaticmethod
from quickstats.core.typing import ArrayLike
from .TObject import TObject
from .TFile import TFile
from .RooDataSet import RooDataSet
from .TH1 import TH1

class TChain(TObject):
    
    def __init__(self, source: Optional[Union[str, List[str], Dict[str, str]]] = None,
                 default_treename: str=None):
        super().__init__(source=source, default_treename=default_treename)
        
    @staticmethod
    def _from_specs(specs:Dict[str, str]):
        import ROOT
        chain = ROOT.TChain()
        for filename, treename in specs.items():
            chain.AddFile(filename, ROOT.TTree.kMaxEntries, treename)
        return chain

    @staticmethod
    def _get_specs(source: Optional[Union[str, List[str], Dict[str, str]]] = None,
                   default_treename: str = None):
        if source is None:
            return {}
        def get_filename_treename(name:str):
            attributes = TChain.parse_tree_filename(name)
            filename = attributes['filename']
            treename = attributes['treename'] or default_treename or TFile._get_main_treename(filename)
            return filename, treename
                
        specs = {}
        if isinstance(source, str):
            source = [source]
        if isinstance(source, list):
            for name in source:
                filename, treename = get_filename_treename(name)
                specs[filename] = treename
        elif isinstance(source, dict):
            specs = source.copy()
        else:
            raise TypeError(f'unsupported source type: {type(source)}')
        return specs
        
    def initialize(self, source: Optional[Union[str, List[str], Dict[str, str]]] = None,
                   default_treename: str = None):
        specs = self._get_specs(source=source, default_treename=default_treename)
        tree = self._from_specs(specs)
        self.obj = tree
        self.default_treename = default_treename

    def add(self, source: Union[str, List[str], Dict[str, str]]):
        specs = self._get_specs(specs)
        chain = self.obj
        for filename, treename in specs.items():
            chain.AddFile(filename, ROOT.TTree.kMaxEntries, treename)

    def get_entries(self, selection:Optional[str]=None):
        if selection:
            return self.obj.GetEntries(sel)
        return self.obj.GetEntries()

    def get_dataset(self, observable:Union[str, "ROOT.RooRealVar"], weight:Optional[str]=None,
                    selection:Optional[str]=None, name:Optional[str]=None, title:Optional[str]=None):
        import ROOT
        variables = ROOT.RooArgSet()
        if isinstance(observable, ROOT.RooRealVar):
            variables.add(observable)
        elif isinstance(observable, str):
            observable = ROOT.RooRealVar(observable, observable, 0)
            variables.add(observable)
        else:
            raise ValueError('`observable` must be either a str or a RooRealVar object')

        columns = [variables.first().GetName()]
        if (weight is not None):
            weight_var = ROOT.RooRealVar(weight, weight, 1)
            variables.add(weight_var)
            columns.append(weight)

        rdf = ROOT.RDataFrame(self.obj)
        if selection is not None:
            rdf = rdf.Filter(selection)
        arrays = rdf.AsNumpy(columns)

        dataset = RooDataSet.from_numpy(arrays, variables,
                                        name=name,
                                        title=title,
                                        weight_name=weight)
        return dataset

    def get_histo1d(self, observable:str, weight:Optional[str]=None,
                    bins:ArrayLike=10,
                    bin_range:ArrayLike=None,
                    selection:Optional[str]=None,
                    name:Optional[str]=None,
                    title:Optional[str]=None):
        import ROOT
        rdf = ROOT.RDataFrame(self.obj)
        if selection is not None:
            rdf = rdf.Filter(selection)
        name = name or observable
        title = title or name
        histo_model = TH1.create_model(bins=bins, bin_range=bin_range,
                                       name=name, title=title)
        if weight is None:
            histo1d = rdf.Histo1D(histo_model, observable)
        else:
            histo1d = rdf.Histo1D(histo_model, observable, weight)
        return histo1d.GetValue()    

    def get_column_names(self):
        return [leaf.GetName() for leaf in self.obj.GetListOfLeaves()]

    # taken from https://root.cern/doc/master/classTChain.html#a98aec49da3a78d4298b7c40d5c1d79bb
    @semistaticmethod
    def parse_tree_filename(self, name:str):
        import ROOT
        url = ROOT.TUrl(name, True)
        if url.GetProtocol() != "file":
            filename = url.GetUrl()
        else:
            filename = url.GetFileAndOptions()
        query = None
        treename = None
        suffix = None
        fn = url.GetFile()
        # extract query
        options = url.GetOptions()
        if options and (len(options) > 0):
            query = f"?{options}"
        # extract treename
        anchor = url.GetAnchor()
        if anchor and (anchor[0] != '\0'):
            # support "?#tree_name" and "?query#tree_name"
            if (query or ("?#" in name)):
                if '=' in anchor:
                    query += '#'
                    query += anchor
                else:
                    treename = anchor
            else:
                # the anchor is part of the file name
                fn = url.GetFileAndOptions()
        suffix = url.GetFileAndOptions()
        # get options from suffix by removing the file name
        index = suffix.index(fn)
        if index != -1:
            suffix = suffix[:index] + suffix[index + len(fn):]
        # remove the options suffix from the original file name
        index = filename.index(suffix)
        if index != -1:
            filename = filename[:index] + filename[index + len(suffix):]
        
        # special case: [...]file.root/treename
        index = filename.rfind(".root")
        if index != -1:
            slash_index = filename.rfind('/')
            if (slash_index != -1) and (slash_index >= (index + len(".root"))):
                treename = filename[slash_index + 1:]
                filename = filename[:slash_index]
                suffix = f"/{treename}" + suffix
        results = {
            "filename": filename,
            "treename": treename,
            "query": query,
            "suffix": suffix
        }
        return results