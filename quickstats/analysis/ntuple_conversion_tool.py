from typing import Union, List, Optional, Dict
from itertools import repeat
import os
import sys

import numpy as np
import pandas as pd

from quickstats import semistaticmethod, AbstractObject
from quickstats.utils.common_utils import execute_multi_tasks, combine_dict
from quickstats.analysis import AnalysisBase

class NTupleConversionTool(AnalysisBase):
    
    DEFAULT_COLUMNS = {}
    
    def __init__(self, analysis_config_path:str,
                 ntuple_dir:Optional[str]=None,
                 array_dir:Optional[str]=None,
                 verbosity:Optional[Union[int, str]]="INFO"):
        super().__init__(analysis_config_path=analysis_config_path,
                         ntuple_dir=ntuple_dir,
                         array_dir=array_dir,
                         verbosity=verbosity)
    
    @staticmethod
    def remove_csv(sample:str, outdir:str):
        paths = [
            os.path.join(outdir, f"{sample}.csv"),
            os.path.join(outdir, f"{sample}_train.csv"),
            os.path.join(outdir, f"{sample}_val.csv"),
            os.path.join(outdir, f"{sample}_test.csv")
        ]
        for path in paths:
            if os.path.exists(path):
                os.remove(path)

    @semistaticmethod
    def _save(self, df, sample:str, outdir:str, fmt:str="csv"):
        if not os.path.exists(outdir):
            os.makedirs(outdir)
        outpath = os.path.join(outdir, f"{filename}.csv")
        if fmt == "csv":
            if not os.path.exists(outpath):
                df.to_csv(outpath, mode = 'a', index = False)
                self.stdout.info(f'INFO: Saving data arrays as "{outpath}"')
            else:
                df.to_csv(outpath, mode = 'a', index = False, header = False)
        elif fmt == "npz":
        elif fmt == "h5":
                      
    
    @semistaticmethod
    def _postprocess(self, df, **kwargs):
        return df

    @semistaticmethod
    def _convert(self, filename:str, sample:str, treename:str,
                 outdir:str, columns:Optional[Dict]=None,
                 apply_columns:Optional[Dict]=None,
                 drop_columns:Optional[List]=None,
                 fmt:str="csv",
                 chunksize:int=100000,
                 library:str="quickstats",
                 kwargs:Optional[Dict]=None):
        
        columns = combine_dict(self.DEFAULT_COLUMNS, columns)

        self.stdout.info(f'INFO: Processing file "{filename}"')

        #NTupleProcessTool.remove_csv(sample, outdir)
        
        if library == "quickstats":
            # does not support chunksize
            from quickstats.utils.data_conversion import root2dataframe
            df = root2dataframe(filename, treename, columns=columns,
                                remove_non_standard_types=False,
                                library="root")
            df_iter = [df]
        elif library == "root_pandas":
            import root_pandas
            _columns = ["noexpand:" + k for k in columns.values()]
            df_iter = root_pandas.read_root(filename, 
                                            key=treename,
                                            columns=_columns,
                                            chunksize=chunksize)
        else:
            raise RuntimeError(f"invalid library: {library}")
                               
        for df in df_iter:
            
            if len(df) == 0: 
                continue            
            
            if library == "root_pandas":
                df.columns = list(columns)
                df.reset_index(drop=True, inplace=True)
                
                # Fix some columns which are just arrays of length 1
                for col in df.columns:
                    if df[col].dtype == 'object' and df[col].iloc[0].size == 1: df[col] = df[col].str[0]
            
            if apply_params is not None:
                for key, value in apply_params.items():
                    result = df.apply(lambda x: value(x), axis=1)
                    df[list(key)] = df.apply(lambda x: value(x), axis=1)
            
            df = self._postprocess(df, **kwargs)
            
            if drop_params is not None:
                df = df.drop(drop_params, axis=1)

            self._save(df, sample, outdir=outdir, fmt=fmt)
                 
    def convert_ntuples(self, samples:List[str]=None,
                        columns:Optional[Union[List, Dict]]=None,
                        apply_params:Optional[Dict]=None,
                        drop_params:Optional[List]=None,
                        fmt:str="csv",
                        library:str="quickstats",
                        chunksize:int=100000,
                        parallel:int=0,
                        **kwargs):
        
        samples = self.get_validated_samples(samples)
        
        self.path_manager.makedirs(["array"])
            
        fnames = []
        weight_scales = []
        for sample in samples:
            fname = self.get_file("ntuple_sample", sample=sample)
            weight_scale = self.weight_scales.get(sample, None)
            weight_scales.append(weight_scale)
            fnames.append(fname)
        
        array_dir = self.get_directory("array")
        args = (fnames, samples, repeat(self.treename), repeat(array_dir),
                repeat(columns), repeat(apply_params), repeat(drop_params),
                repeat(fmt), repeat(library), repeat(chunksize), repeat(kwargs))
        
        if library == "quickstats":
            import ROOT
            if ROOT.IsImplicitMTEnabled():
                ROOT.DisableImplicitMT()
            if parallel != 0:
                parallel = 0
                sys.stdout.write("INFO: Disabling multi-processing when using ROOT backend\n")
                
        execute_multi_tasks(self._convert, *args, parallel=parallel)