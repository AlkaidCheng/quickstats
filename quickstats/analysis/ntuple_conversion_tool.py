from typing import Union, List, Optional, Dict
from itertools import repeat
import os
import sys

import numpy as np
import pandas as pd

from quickstats import semistaticmethod, AbstractObject
from quickstats.utils.common_utils import execute_multi_tasks
from .analysis_base import AnalysisBase

class NTupleConversionTool(AbstractObject):
    def __init__(self, ntuple_dir:str, outdir:str,
                 verbosity:Optional[Union[int, str]]="INFO"):
        super().__init__(verbosity=verbosity)
        
    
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
                
    @staticmethod
    def save_df(df, filename:str, outdir:str="arrays"):
        if not os.path.exists(outdir):
            os.makedirs(outdir, exist_ok=True)
        outpath = os.path.join(outdir, f"{filename}.csv")
        if not os.path.exists(outpath):
            df.to_csv(outpath, mode = 'a', index = False)
            print(f"INFO: Saving data arrays as \"{outpath}\"")
        else:
            df.to_csv(outpath, mode = 'a', index = False, header = False)

    @semistaticmethod
    def to_csv(self, filename:str, sample:str, treename:str,
               outdir:str, weight_scale:float=1,
               csv_params:Optional[Dict]=None,
               chunksize:int=100000,
               apply_params:Optional[Dict]=None,
               drop_params:Optional[List]=None,
               library:str="quickstats"):
        
        if csv_params is None:
            csv_params = {**CSV_PARAMS}

        sys.stdout.write(f"INFO: Processing file {filename}\n")

        NTupleProcessTool.remove_csv(sample, outdir)
        
        if library == "quickstats":
            # does not support chunksize
            from quickstats.utils.data_conversion import root2dataframe
            df = root2dataframe(filename, treename, columns=csv_params,
                                remove_non_standard_types=False,
                                library="root")
            df_iter = [df]
        elif library == "root_pandas":
            import root_pandas
            columns = ["noexpand:" + k for k in csv_params.values()]
            df_iter = root_pandas.read_root(filename, 
                                            key=treename,
                                            columns=columns, 
                                            chunksize=chunksize)
        else:
            raise RuntimeError(f"invalid library: {library}")
                               
        for df in df_iter:
            
            if len(df) == 0: 
                continue            
            
            if library == "root_pandas":
                df.columns = list(csv_params)
                df.reset_index(drop=True, inplace=True)
                
                # Fix some columns which are just arrays of length 1
                for col in df.columns:
                    if df[col].dtype == 'object' and df[col].iloc[0].size == 1: df[col] = df[col].str[0]
            
            if apply_params is not None:
                for key, value in apply_params.items():
                    result = df.apply(lambda x: value(x), axis=1)
                    df[list(key)] = df.apply(lambda x: value(x), axis=1)
            #df['single_topness'] = df.apply(lambda x: getTopness(x), axis = 1)

            # Get more jet variables
            max_jet = 4
            jet_pt   = np.array([zero_pad(df['jet_pt'][i][indices], max_jet) for i, indices in enumerate(df['jet_index'])]) 
            jet_eta  = np.array([zero_pad(df['jet_eta'][i][indices], max_jet) for i, indices in enumerate(df['jet_index'])]) 
            jet_phi  = np.array([zero_pad(df['jet_phi'][i][indices], max_jet) for i, indices in enumerate(df['jet_index'])]) 
            jet_E    = np.array([zero_pad(df['jet_E'][i][indices], max_jet) for i, indices in enumerate(df['jet_index'])]) 
            jet_btag = np.array([zero_pad(df['jet_btag'][i][indices], max_jet) for i, indices in enumerate(df['jet_index'])])
            
            if max_jet > 2:
                for i in range(2, max_jet):
                    jet_name = f"jet{i+1}"
                    df[f'{jet_name}_pt']   = jet_pt[:, i]
                    df[f'{jet_name}_eta']  = jet_eta[:, i]
                    df[f'{jet_name}_phi']  = jet_phi[:, i]
                    df[f'{jet_name}_E']  = jet_E[:, i]
                    df[f'{jet_name}_btag'] = jet_btag[:, i]
                    bjet_mask = (df[f'{jet_name}_btag'] != 0) & (df[f'{jet_name}_btag'] >= - 1)
                    df.loc[bjet_mask, f'{jet_name}_btag']  = 6 - df[bjet_mask][f'{jet_name}_btag']
                    df.loc[~bjet_mask, f'{jet_name}_btag'] = -9
                    
            # Rotate all phi angles according to photon 1 phi
            df['temp'] = df['photon1_phi']
            for col in df.columns:
                if ('phi' in col and 'jet_phi' != col):
                    if 'jet' not in col:
                        df[col] = df.apply(lambda x: remainder(x[col] - x['temp'], tau), axis = 1)
                    else:
                        pt_col = col.replace("phi", "pt")
                        df[col] = df.apply(lambda x: remainder(x[col] - x['temp'], tau) if x[pt_col] != 0 else 0, axis = 1)
            df = df.drop('temp', axis = 1)

            df = df.drop('jet_pt', axis = 1)
            df = df.drop('jet_eta', axis = 1)
            df = df.drop('jet_phi', axis = 1)
            df = df.drop('jet_E', axis = 1)
            df = df.drop('jet_btag', axis = 1)
            df = df.drop('jet_index', axis = 1)
            
            if drop_params is not None:
                df = df.drop(drop_params, axis=1)

            # rescale the weight
            if weight_scale != None:
                df['weight'] = weight_scale * df['weight']

            # Save variables as csv
            NTupleProcessTool.save_df(df, sample, outdir=outdir)
                 
    def convert_ntuples(self, samples:List[str]=None,
                        columns:Optional[Union[List, Dict]]=None,
                        chunksize:int=100000,
                        apply_params:Optional[Dict]=None,
                        drop_params:Optional[List]=None,
                        library:str="quickstats",
                        parallel:int=0):
        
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
                weight_scales, repeat(csv_params), repeat(chunksize),
                repeat(apply_params), repeat(drop_params))
        if library == "quickstats":
            import ROOT
            if ROOT.IsImplicitMTEnabled():
                ROOT.DisableImplicitMT()
            if parallel != 0:
                parallel = 0
                sys.stdout.write("INFO: Disabling multi-processing when using ROOT backend\n")
        execute_multi_tasks(self.to_csv, *args, parallel=parallel)