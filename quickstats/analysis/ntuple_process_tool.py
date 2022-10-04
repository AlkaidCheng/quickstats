from typing import Optional, List, Dict, Union
import os
import glob
import json

from quickstats import AbstractObject

class NTupleProcessTool(AbstractObject):
    """ Tool for processing root ntuples
    """
    def __init__(self, sample_config:str, outdir:str='output',
                 processor_config:Optional[str]=None,
                 processor_flags:Optional[List[str]]=None,
                 use_template:bool=False,
                 multithread:bool=True,
                 verbosity:Optional[Union[int, str]]="INFO"):
        
        super().__init__(verbosity=verbosity)
        self.outdir = outdir
        self.use_template = use_template

        self.load_sample_config(sample_config)
        
        self.processor = None        
        if processor_config is not None:
            self.load_processor_config(processor_config,
                                       multithread=multithread)
            
        if processor_flags is not None:
            self.processor_flags = list(processor_flags)
        else:
            self.processor_flags = []
        
    def load_sample_config(self, config_path:str):
        with open(config_path, 'r') as f:
            self.sample_config = json.load(f)
        self.all_samples = list(self.sample_config['sample_name'])
        if 'merge_sample' in self.sample_config:
            self.all_merged_samples = list(self.sample_config['merge_sample'])
        else:
            self.all_merged_samples = list(self.all_samples)
        
    def load_processor_config(self, config_path:str, multithread:bool=True):
        from quickstats.components.processors import RooProcessor
        self.processor = RooProcessor(config_path, use_template=self.use_template,
                                      multithread=multithread,
                                      verbosity=self.verbosity)
        
    def get_validated_samples(self, samples:Optional[List[str]]=None, merged:bool=False):
        if merged:
            ref_samples = self.all_merged_samples
        else:
            ref_samples = self.all_samples
            
        if samples is not None:
            for sample in samples:
                if sample not in ref_samples:
                    raise RuntimeError(f'no information concerning the sample "{sample}" '
                                       f'is specified in the sample config file')
        else:
            samples = ref_samples
        return samples
    
    def _prerun_process(self, sample_config:Dict, processor):
        pass

    def process_samples(self, samples:Optional[List[str]]=None,
                        sample_types:Optional[List[str]]=None):
        if self.processor is None:
            raise RuntimeError("processor not initialized (probably missing a processor config)")
        processor     = self.processor
        samples       = self.get_validated_samples(samples)
        sample_dir    = self.mxaod_config['sample_dir']
        sample_subdir = self.mxaod_config.get('sample_subdir', {})
        sample_specs  = self.mxaod_config['sample_name']
        if not os.path.exists(self.outdir):
            os.makedirs(self.outdir)
        for sample in samples:
            processor.set_flags(self.processor_flags)
            for sample_type in sample_specs[sample]:
                if (sample_types is not None) and (sample_type not in sample_types):
                    continue
                sample_path = os.path.join(sample_dir, sample_subdir.get(sample_type, ''), 
                                           sample_specs[sample][sample_type])
                if os.path.isdir(sample_path):
                    all_files = glob.glob(os.path.join(sample_path, "*.root"))
                else:
                    all_files = glob.glob(sample_path)
                if len(all_files) == 0:
                    raise RuntimeError(f"no matching samples found for {sample_path}")
                sample_config = {
                    "name": sample,
                    "path": sample_path,
                    "type": sample_type
                }
                self._prerun_process(sample_config, processor)
                processor.global_variables['sample'] = sample
                processor.global_variables['outdir'] = self.outdir
                processor.run(sample_path)
    
    def get_sample_outpath(self, sample_config:Dict, sample_dir:str):
        sample_name = sample_config["name"]
        sample_type = sample_config["type"]
        return os.path.join(sample_dir, f"{sample_name}_{sample_type}.root")
    
    def get_merged_sample_outpath(self, sample_config:Dict, sample_dir:str):
        sample_name = sample_config["name"]
        return os.path.join(sample_dir, f"{sample_name}.root")
    
    def hadd_samples(self, samples:Optional[List[str]]=None, subdirs:Optional[List[str]]=None):
        samples = self.get_validated_samples(samples)
        sample_specs = self.sample_config['sample_name']
        if 'merge_sample' in self.sample_config:
            merged_sample_specs = self.sample_config['merge_sample']
        else:
            merged_sample_specs = {sample: [sample] for sample in samples}
        if subdirs is None:
            subdirs = [""]
        for subdir in subdirs:
            sample_subdir = os.path.join(self.outdir, subdir)
            for sample in merged_sample_specs:
                # only merge what is requested
                if sample not in samples:
                    continue
                subsamples = merged_sample_specs[sample]
                files = []
                unhandled_samples = []
                for subsample in subsamples:
                    # merge n-tuples from different mc campaigns / data years
                    for sample_type in sample_specs[subsample]:
                        sample_config = {
                            "name": subsample,
                            "type": sample_type
                        }
                        file = self.get_sample_outpath(sample_config, sample_subdir)
                        if not os.path.exists(file):
                            raise FileNotFoundError(f'missing ntuple file "{file}"')
                        files.append(file)
                sample_config = {"name": sample}
                merged_ntuple_file = self.get_merged_sample_outpath(sample_config, sample_subdir)
                self.stdout.info(f'INFO: Merging ntuples for the sample "{sample}"')
                self._merge_ntuples_with_hadd(ntuple_files, merged_ntuple_file)  
    
    def _merge_ntuples_with_hadd(self, fnames:List[str], outname:str):
        hadd_cmd = "hadd -f {} {}".format(outname, " ".join(fnames))
        os.system(hadd_cmd)