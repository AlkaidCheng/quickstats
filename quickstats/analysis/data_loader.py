from typing import List, Dict, Union, Optional
import os
import copy

import pandas as pd
import numpy as np

from quickstats import semistaticmethod, DescriptiveEnum, ConfigComponent, ConfigParser, DataClassObject
from .analysis_base import AnalysisBase
from .data_processing import fix_negative_weights, shuffle_arrays, get_class_label_encodings



class DatasetSplitMethod(DescriptiveEnum):
    KFOLD  = (0, "select event using the k-fold method")
    CUSTOM = (1, "select event using event number modularity")
    INDEX  = (2, "select event using from a given set of indices")
    MANUAL = (3, "select event using a custom function")
    
DatasetSplitConfig = {
    DatasetSplitMethod.KFOLD: {
        "datasets": ConfigComponent(dtypes=["LIST[STR]", "NONE"], default=None,
                                    description="dataset(s) that should be used in kfold splitting; if none, the "
                                                "full dataset will be used"),
        "index_variable": ConfigComponent(dtypes=["STR", "NONE"], default=None,
                                          description="the variable used for indexing (to keep track of "
                                                      "train/val events in each fold); if none, "
                                                      "no indices will be saved"),
        "n_splits": ConfigComponent(dtypes="INT", required=True,
                                    description="number of splits (= number of folds); one of the split "
                                                "will be used for validation and the rest for training "
                                                "with each fold rotating the splits")
    },
    DatasetSplitMethod.CUSTOM: {
        "datasets": {
            "train": ConfigComponent(dtypes="LIST[STR]", required=True,
                                     description="dataset(s) that should be used as the train dataset"),
            "validation": ConfigComponent(dtypes=["LIST[STR]", "NONE"], default=None,
                                          description="dataset(s) that should be used as the validation dataset; "
                                                      "if none, no validation dataset will be loaded"),
            "test": ConfigComponent(dtypes=["LIST[STR]", "NONE"], default=None,
                                    description="dataset(s) that should be used as the test dataset; "
                                                "if none, no test dataset will be loaded"),
        }    
    },
    DatasetSplitMethod.INDEX: {
        "indices":{
            "train": ConfigComponent(dtypes="DICT", required=True,
                                     description="a dictionary containing that maps the sample to the corresponding "
                                                 "selection indices for the train dataset in the form "
                                                 "{<sample_name>: <array of index values>}"),
            "validation": ConfigComponent(dtypes=["DICT", "NONE"], default=None,
                                          description="a dictionary containing that maps the sample to the corresponding "
                                                      "selection indices for the validation dataset in the form "
                                                      "{<sample_name>: <array of index values>}; if none, no validation "
                                                      "dataset will be loaded"),
            "test": ConfigComponent(dtypes=["DICT", "NONE"], default=None,
                                    description="a dictionary containing that maps the sample to the corresponding "
                                                "selection indices for the test dataset in the form "
                                                "{<sample_name>: <array of index values>}; if none, no test "
                                                "dataset will be loaded"),
        },
        "index_variable": ConfigComponent(dtypes="STR", required=True,
                                          description="the variable used for indexing")
    },
    DatasetSplitMethod.MANUAL: {
        "datasets": ConfigComponent(dtypes=["LIST[STR]", "NONE"], default=None,
                                    description="dataset(s) that should be used in the manual splitting; if none, the "
                                                "full dataset will be used"),
        "func": ConfigComponent(dtypes="ANY", required=True,
                                description="A callable with signature (x, y, weight, **kwargs) -> "
                                            "{<dataset_name>: (x, y, weight)}"),
        "extra_variables": ConfigComponent(dtypes="LIST[STR]", default=[],
                                           description="extra variables needed for the manual split method")     
    }
}

@dataclass
class SampleTransformation(DataClassObject):
    normalize_weight = False

@dataclass
class DatasetTransformation(DataClassObject):
    rescale_weight_by_mean = False
    negative_weight_mode = 0
    shuffle = False
    random_state = None
    
class KFoldSplit    

class DataTransformer(AbstractObject):
    
    def __init__(self, sample_weight_scales:Optional[Dict]=None,
                 sample_transformation:Optional[Dict]=None,
                 dataset_transformation:Optional[Dict]=None):
        self.set_sample_weight_scales(sample_weight_scales)
        self.sample_transformation  = SampleTransformation.from_dict(sample_transformation)
        self.dataset_transformation = DatasetTransformation.from_dict(dataset_transformation)
    
    @semistaticmethod
    def make_copy(self, x:pd.DataFrame, y:pd.DataFrame,
                  weight:Optional[pd.DataFrame]=None,
        x_copy = x.copy()
        y_copy = y.copy()
        if weight is not None:
            weight_copy = weight.copy()
        else:
            weight_copy = None
        return x_copy, y_copy, weight_copy
    
    def transform_sample_data(self, x:pd.DataFrame, y:pd.DataFrame,
                              weight:Optional[pd.DataFrame]=None,
                              sample:Optional[str]=None,
                              **kwargs):
        x, y, weight = self.make_copy(x, y, weight)
        if weight is not None:
            if self.sample_transformation.normalize_weight:
                weight["weight"] = weight["weight"] / weight["weight"].sum()
            if sample in self.sample_weight_scales:
                weight_scale = self.sample_weight_scales[sample]
                weight["weight"] = weight["weight"] * weight_scale
        return x, y, weight
    
    def transform_dataset_data(self, , x:pd.DataFrame, y:pd.DataFrame,
                               weight:Optional[pd.DataFrame]=None,
                               **kwargs):
        x, y, weight = self.make_copy(x, y, weight)      
        if weight is not None:
            if self.dataset_transformation.scale_weight_by_mean:
                weight["weight"] = weight["weight"] / weight['weight'].mean()
            mode = self.dataset_transformation.negative_weight_mode
            fix_negative_weights(weight, mode=mode, weight_col="weight")
        if self.dataset_transformation.shuffle:
            random_state = self.dataset_transformation.random_state
            if weight is None:
                x, y = shuffle_arrays(x, y, random_state=random_state)
            else:
                x, y, weight = shuffle_arrays(x, y, weight, random_state=random_state)
        return x, y, weight
    
    def transform_and_merge(self, sample_data:Dict, **kwargs):
        transformed_data = {}
        sample_has_weight = []
        for sample, data in sample_data.items():
            x, y, weight = self.transform_sample_data(**data, sample=sample, **kwargs)
            transformed_data[sample] = {"x": x, "y": y, "weight": weight}
            sample_has_weight.append(weight is not None)
        # concatenate samples
        x      = pd.concat([dataset[sample]["x"] for sample in transformed_data], ignore_index=True)
        y      = pd.concat([dataset[sample]["y"] for sample in transformed_data], ignore_index=True)
        if any(dataset[sample]["weight"] is None for sample in transformed_data):
            weight = None
        else:
            weight = pd.concat([dataset[sample]["weight"] for sample in samples], ignore_index=True)          
        x, y, weight = self.transform_dataset_data(x, y, weight, **kwargs)
        return x, y, weight
                  
    def set_sample_weight_scales(sample_weight_scales:Optional[Dict]=None):
        if sample_weight_scales is None:
            self.sample_weight_scales = {}
        else:
            self.sample_weight_scales = sample_weight_scales

class DataLoader(AnalysisBase):
    
    REQUIRED_CONFIG_COMPONENTS = ["paths:arrays", "paths:model",
                                  "samples:*", "kinematic_regions:*",
                                  "variables:*", "training:*", "channels:*",
                                  "names:weight", "names:event_number"]
    
    DEFAULT_DATASET_SPLITTING = {
        "method": "kfold",
        "options": {
            "datasets": None,
            "index_variable": None,
            "n_splits": 5,
            "shuffle": False,
            "random_state": None
        }
    }
    
    def __init__(self, analysis_config:Union[Dict, str],
                 array_dir:Optional[str]=None,
                 model_dir:Optional[str]=None,
                 verbosity:Optional[Union[int, str]]="INFO",
                 **kwargs):
        super().__init__(analysis_config=analysis_config,
                         array_dir=array_dir,
                         model_dir=model_dir,
                         verbosity=verbosity,
                         **kwargs)
        self.initialize_data_transformer()
        
    def initialize_data_transformer(self):
        train_config = self.config["training"]
        sample_transformation  = train_config.get("sample_transformation", {})
        dataset_transformation = train_config.get("dataset_transformation", {})
        data_transformer = DataTransformer(sample_transformation=sample_transformation,
                                           dataset_transformation=dataset_transformation)
        self.data_transformer = data_transformer

    def _format_selection(self, samples:List[str],
                          old_selection:Optional[Union[Dict, str]]=None,
                          new_selection:Optional[Union[Dict, str]]=None):
        if old_selection is None:
            selection = {sample: None for sample in samples}
        elif isinstance(old_selection, str):
            selection = {sample: old_selection for sample in samples}
        elif isinstance(old_selection, dict):
            selection = {sample: old_selection.get(sample, None) for sample in samples}
        else:
            raise ValueError("invalid selection format")
        if new_selection is None:
            return selection
        if isinstance(new_selection, str):
            for sample in samples:
                if selection[sample] is None:
                    selection[sample] = new_selection
                else:
                    selection[sample] = f"({selection['sample']}) and ({new_selection})"                    
        elif isinstance(new_selection, dict):
            for sample, sample_new_selection in new_selection.items():
                if sample not in samples:
                    continue
                if selection[sample] is None:
                    selection[sample] = sample_new_selection
                else:
                    selection[sample] = f"({selection['sample']}) and ({sample_new_selection})"
        return selection 
    
    def _get_required_datasets(self, split_method:Union[str, DatasetSplitMethod],
                               split_options:Dict):
        split_method = DatasetSplitMethod.parse(split_method)
        if split_method in [DatasetSplitMethod.KFOLD, DatasetSplitMethod.MANUAL]:
            if ("datasets" in split_options) and (split_options["datasets"] is not None):
                return list(split_options["datasets"])
            return None
        elif split_method == DatasetSplitMethod.CUSTOM:
            datasets = list(split_options["datasets"]["train"])
            if ("validation" in split_options["datasets"]) and (split_options["datasets"]["validation"] is not None):
                datasets.extend(split_options["datasets"]["validation"])
            if ("test" in split_options["datasets"]) and (split_options["datasets"]["test"] is not None):
                datasets.extend(split_options["datasets"]["test"])
            return datasets
        return None

    @semistaticmethod
    def _read_data_from_file(self, filename:str, key:Optional[str]=None,
                             columns:Optional[List[str]]=None,
                             selection:Optional[str]=None) -> pd.DataFrame:
        """
            Load array data from a file (csv or h5).
            
            Arguments:
                filename: string
                    Path to the input data (only csv or h5 formats are allowed).
                selection: (optional) str
                    Selection applied to the input data (via pandas.DataFrame.query)
        """        
        extension = os.path.splitext(filename)[-1]
        if extension not in [".csv", ".h5"]:
            raise RuntimeError(f'unsupported data format "{extension.strip(".")}"; allowed '
                               'formats are: csv, h5')
        if extension == ".csv":
            df = pd.read_csv(filename, usecols=columns)
        else:
            df = pd.read_hdf(filename, key=key, columns=columns)
        if selection not in [None, "1", 1]:
            df = df.query(selection).reset_index(drop=True)
        return df

    def get_sample_df(self, sample:str, key:Optional[str]=None,
                       columns:Optional[List[str]]=None,
                       selection:Optional[str]=None,
                       kinematic_region:Optional[str]=None)->pd.DataFrame:
        if kinematic_region is not None:
            sample_path = self.get_file("train_sample", sample=sample,
                                        subdirectory=kinematic_region)
        else:
            sample_path = self.get_file("train_sample", sample=sample)
        self.stdout.info(f'INFO: Loading inputs for the sample "{sample}" from "{sample_path}"')
        df = self._read_data_from_file(sample_path, key=key, columns=columns, selection=selection)
        return df
    
    def get_sample_dfs(self, samples:List[str], key:Optional[str]=None,
                       columns:Optional[List[str]]=None,
                       selection:Optional[Union[Dict, str]]=None,
                       kinematic_region:Optional[str]=None)->pd.DataFrame:
        dfs = {}
        selection = self._format_selection(samples, selection)
        for sample in samples:
            sample_selection = selection.get(sample, None)
            df = self.get_sample_df(sample=sample, key=key,
                                    columns=columns,
                                    selection=sample_selection,
                                    kinematic_region=kinematic_region)
            dfs[sample] = df
        return dfs
    
    def get_datasets(self, samples:List[str], train_variables:List[str],
                     class_label_map:Dict,
                     dataset_names:Optional[List[str]]=None,
                     key:Optional[str]=None, 
                     weight_variable:Optional[str]=None,
                     selection_variables:Optional[List[str]]=None,
                     selection:Optional[Union[Dict, str]]=None,
                     kinematic_region:Optional[str]=None):
        for sample in samples:
            if sample not in class_label_map:
                raise RuntimeError(f'missing class label definition for the sample "{sample}"')
        columns = list(train_variables)
        if weight_variable is not None:
            columns.append(weight_variable)
        if selection_variables is not None:
            columns.extend(selection_variables)
        sample_dfs_map = {}
        if dataset_names is not None:
            dataset_selections = {}
            additional_columns = set()
            try:
                spec = self.config["training"]["datasets"]["specification"]
            except:
                spec = {}            
            for dataset_name in list(set(dataset_names)):
                if dataset_name not in spec:
                    raise RuntimeError(f'missing specification for the dataset "{dataset_name}" in '
                                       'analysis config')
                if 'selection' not in spec[dataset_name]:
                    raise RuntimeError(f'missing definition for selection of the dataset "{dataset_name}" '
                                       'in analysis config')
                dataset_selections[dataset_name] = spec[dataset_name]['selection']
                if ('variables' in spec[dataset_name]) and (spec[dataset_name]['variables'] is not None):
                    additional_columns |= set(spec[dataset_name]['variables'])
            columns = list(set(columns).union(additional_columns))
            sample_dfs = self.get_sample_dfs(samples, key=key, columns=columns,
                                             selection=selection,
                                             kinematic_region=kinematic_region)

            for dataset_name in dataset_selections:
                sample_dfs_map[dataset_name] = {}
                selection = dataset_selections[dataset_name]
                for sample, sample_df in sample_dfs.items():
                    sample_dfs_map[dataset_name][sample] = sample_df.query(selection).reset_index(drop=True)
        else:
            sample_dfs_map[None] = self.get_sample_dfs(samples, key=key, columns=columns,
                                                       selection=selection,
                                                       kinematic_region=kinematic_region)

        datasets = {}
        for dataset_name, sample_dfs in sample_dfs_map.items():
            datasets[dataset_name] = {}
            for sample, sample_df in sample_dfs.items():
                data_size = len(sample_df)
                class_label = class_label_map[sample]
                datasets[dataset_name][sample] = {
                    "x": sample_df[train_variables].reset_index(drop=True),
                    "y": pd.DataFrame(np.full((data_size,), class_label), columns=['true_label'])
                }
                if weight_variable is None:
                    datasets[dataset_name][sample]["weight"] = None
                else:
                    datasets[dataset_name][sample]["weight"] = sample_df[[weight_variable]].reset_index(drop=True)
        return datasets
    
    def get_combined_dataset(self, datasets:List):
        combined_dataset = {}
        for dataset in datasets:
            for sample in dataset:
                if sample not in combined_dataset:
                    combined_dataset[sample] = dataset[sample]
                    continue
                combined_dataset[sample]["x"] = pd.concat([combined_dataset[sample]["x"], dataset[sample]["x"]],
                                                           ignore_index=True)
                combined_dataset[sample]["y"] = pd.concat([combined_dataset[sample]["y"], dataset[sample]["y"]],
                                                           ignore_index=True)
                if dataset[sample]["weight"] is None:
                    continue
                combined_dataset[sample]["weight"] = pd.concat([combined_dataset[sample]["weight"], dataset[sample]["weight"]],
                                                               ignore_index=True)
        return combined_dataset
    
    def _get_train_val_test_dataset_map(self, train:List[str], validation:Optional[List[str]]=None,
                                        test:Optional[List[str]]=None):
        dataset_names_map = {}
        dataset_names = []
        dataset_names_map["train"] = list(train)
        dataset_names.extend(dataset_names_map["train"])
        if validation is not None:
            dataset_names_map["val"] = list(validation)
            dataset_names.extend(dataset_names_map["val"])
        if test is not None:
            dataset_names_map["test"] = list(test)
            dataset_names.extend(dataset_names_map["test"])
        return dataset_names_map, dataset_names
    
    def _get_train_data_custom_method(self, split_options:Dict,
                                      **dataset_kwargs):
        dataset_names_map, dataset_names = self._get_train_val_test_dataset_map(**split_options["datasets"])
        datasets = self.get_datasets(dataset_names=dataset_names, **dataset_kwargs)
        train_data = {}
        for dataset_type, dataset_names in dataset_names_map.items():
            subdatasets = [datasets[dataset_name] for dataset_name in dataset_names]
            combined_dataset = self.get_combined_dataset(subdatasets)
            x, y, weight, = self.data_transformer.transform_and_merge(combined_dataset)
            train_data[f"x_{dataset_type}"] = x
            train_data[f"y_{dataset_type}"] = y
            train_data[f"weight_{dataset_type}"] = weight
        return train_data
        
    def _get_train_data_kfold_method(self, split_options:Dict,
                                     **dataset_kwargs):
        from sklearn.model_selection import KFold
        n_splits = split_options["n_splits"]
        if ("datasets" in split_options) and (split_options["datasets"] is not None):
            dataset_names = list(split_options["datasets"])
        else:
            dataset_names = None
        train_variables = dataset_kwargs["train_variables"]
        if "index_variable" in split_options:
            index_variable = split_options["index_variable"]
            if index_variable not in train_variables:
                dataset_kwargs["train_variables"] = list(train_variables)
                dataset_kwargs["train_variables"].append(index_variable)
        else:
            index_variable = None
        dataset = self.get_datasets(dataset_names=dataset_names, **dataset_kwargs)
        dataset = self.get_combined_dataset(list(dataset.values()))
        kfolds = {}
        kfold_splits = {}
        for sample in dataset:
            kfolds[sample] = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
            kfold_splits[sample] = kfolds[sample].split(dataset[sample]["x"])
        for _ in range(n_splits):
            train_dataset = {}
            val_dataset = {}
            train_var_index = {}
            val_var_index = {}
            for sample in dataset:
                train_index, val_index = next(kfold_splits[sample])
                for index, dataset_i, var_index in [(train_index, train_dataset, train_var_index),
                                                    (val_index, val_dataset, val_var_index)]:
                    dataset_i[sample] = {
                        "x": dataset[sample]["x"].loc[index],
                        "y": dataset[sample]["y"].loc[index]
                    }
                    if dataset[sample]["weight"] is not None:
                        dataset_i[sample]["weight"] = dataset[sample]["weight"].loc[index]
                    if index_variable is not None:
                        var_index[sample] = dataset_i[sample]["x"][index_variable].values
                        dataset_i[sample]["x"].drop(columns=index_variable, inplace=True)
            train_data = {}
            for dataset_type, dataset_i, var_index in [("train", train_dataset, train_var_index),
                                                       ("val", val_dataset, val_var_index)]:
                x, y, weight = self.data_transformer.transform_and_merge(dataset_i)
                train_data[f"x_{dataset_type}"] = x
                train_data[f"y_{dataset_type}"] = y
                train_data[f"weight_{dataset_type}"] = weight
                if index_variable is not None:
                    train_data[f"index_{dataset_type}"] = var_index
            yield train_data

    def _get_train_data_index_method(self, split_options:Dict,
                                     **dataset_kwargs):
        train_variables = dataset_kwargs["train_variables"]
        weight_variable = dataset_kwargs["weight_variable"]
        index_variable = split_options["index_variable"]
        if index_variable not in dataset_kwargs["train_variables"]:
            dataset_kwargs["train_variables"] = list(train_variables)
            dataset_kwargs["train_variables"].append(index_variable)
        # index method use the full dataset by default
        dataset = self.get_datasets(dataset_names=None, **dataset_kwargs)[None]
        sample_dfs = {}
        concat_kwargs = {
            "axis": 1,
            "sort": False,
            "copy": False
        }
        for sample in dataset:
            x, y, weight = dataset[sample]["x"], dataset[sample]["y"], dataset[sample]["weight"]
            if weight_variable is None:
                sample_dfs[sample] = pd.concat([x, y], **concat_kwargs)
            else:
                sample_dfs[sample] = pd.concat([x, y, weight], **concat_kwargs)
            sample_dfs[sample].set_index(index_variable, inplace=True)
        dataset_indices = {}
        dataset_indices["train"] = split_options["indices"]["train"]
        if "validation" in split_options["indices"]:
            dataset_indices["val"] = split_options["indices"]["validation"]
        if "test" in split_options["indices"]:
            dataset_indices["test"] = split_options["indices"]["test"]
        train_data = {}
        for dataset_type, indices in dataset_indices.items():
            dataset_i = {}
            unique_indices = {}
            for sample, sample_df in sample_dfs.items():
                sample_indices = indices.get(sample, None)
                if sample_indices is None:
                    raise RuntimeError(f'missing event indices for the sample "{sample}" when selecting events '
                                       f'for the "{dataset_type}" dataset')
                # need to make sure the event indices are unique to avoid further duplication
                sample_indices = np.unique(sample_indices)
                unique_indices[sample] = sample_indices
                try:
                    # note: reset_index will create a copy of the dataframe
                    df_selected = sample_df.loc[sample_indices].reset_index()
                except:                
                    raise RuntimeError(f'failed to select events from the given indices for '
                                       f'the sample "{sample}" for the "{dataset_type}" dataset')
                # make sure all data are copied so any subsequent transformation only act on the copy
                dataset_i[sample] = {
                    "x": df_selected[train_variables]
                    "y": df_selected[["true_label"]]
                }
                if weight_variable is not None:
                    dataset_i[sample]["weight"] = df_selected[["weight"]]
            x, y, weight = self.data_transformer.transform_and_merge(dataset_i)
            train_data[f"x_{dataset_type}"] = x
            train_data[f"y_{dataset_type}"] = y
            train_data[f"weight_{dataset_type}"] = weight
            train_data[f"index_{dataset_type}"] = unique_indices
        return train_data
        
    def _get_train_data_manual_method(self, split_options:Dict,
                                      **dataset_kwargs):
        split_func = split_options["func"]
        extra_variables = split_options.get("extra_variables", [])
        if ("datasets" in split_options) and (split_options["datasets"] is not None):
            dataset_names = list(split_options["datasets"])
        else:
            dataset_names = None
        train_variables = dataset_kwargs["train_variables"]
        extra_variables = [v for v in extra_variables if v not in train_variables]
        if extra_variables:
            dataset_kwargs["train_variables"] = list(train_variables)
            dataset_kwargs["train_variables"].extend(extra_variables)
        dataset = self.get_datasets(dataset_names=dataset_names, **dataset_kwargs)
        dataset = self.get_combined_dataset(list(dataset.values()))
        splitted_dataset = {}
        for sample in dataset:
            x, y, weight = dataset[sample]["x"], dataset[sample]["y"], dataset[sample]["weight"]
            splitted_sample_dataset = split_func(x, y, weight, sample=sample)
            for dataset_type in splitted_sample_dataset:
                if dataset_type not in splitted_dataset:
                    splitted_dataset[dataset_type] = {}
                splitted_dataset[dataset_type][sample] = splitted_sample_dataset[dataset_type]
                for key, df in splitted_dataset[dataset_type][sample].items():
                    splitted_dataset[dataset_type][sample][key] = df.reset_index(drop=True)
                splitted_dataset[dataset_type][sample]["x"].drop(columns=extra_variables, inplace=True)
        train_data = {}
        for dataset_type, dataset_i in splitted_dataset.items():
            x, y, weight = self.data_transformer.transform_and_merge(dataset_i)
            train_data[f"x_{dataset_type}"] = x
            train_data[f"y_{dataset_type}"] = y
            train_data[f"weight_{dataset_type}"] = weight
        return train_data
    
    def get_train_data(self, samples:List[str], train_variables:List[str],
                       class_label_map:Dict,
                       weight_variable:Optional[str]=None,
                       selection_variables:Optional[List[str]]=None,
                       selection:Optional[Union[Dict, str]]=None,
                       kinematic_region:Optional[str]=None,
                       sample_transformation:Optional[Dict]=None,
                       dataset_transformation:Optional[Dict]=None,
                       dataset_splitting:Optional[Dict]=None):
        if dataset_splitting is None:
            dataste_splitting = copy.deepcopy(self.DEFAULT_DATASET_SPLITTING)
        split_method  = dataset_splitting["split_method"]
        split_options = dataset_splitting["split_options"]
        kwargs = {
            "samples": samples,
            "train_variables": train_variables,
            "class_label_map": class_label_map,
            "weight_variable": weight_variable,
            "selection_variables": selection_variables,
            "selection": selection,
            "sample_transformation": sample_transformation,
            "dataset_transformation": dataset_transformation,
            "kinematic_region": kinematic_region
        }
        split_method = DatasetSplitMethod.parse(split_method)
        config_parser =  ConfigParser(DatasetSplitConfig[split_method],
                                      verbosity=self.stdout.verbosity)
        config_parser.parse_config(split_options)
        if split_method == DatasetSplitMethod.CUSTOM:
            split_func = self._get_train_data_custom_method
        elif split_method == DatasetSplitMethod.KFOLD:
            split_func = self._get_train_data_kfold_method
        elif split_method == DatasetSplitMethod.INDEX:
            split_func = self._get_train_data_index_method
        elif split_method == DatasetSplitMethod.MANUAL:
            split_func = self._get_train_data_manual_method
        else:
            raise RuntimeError(f'unknown dataset split method "{split_method}"')
        return split_func(split_options=split_options, **kwargs)
                                  
    def get_class_label_map(self, class_labels:Dict):
        labels = list(class_labels.keys())
        encodings = get_class_label_encodings(labels)
        class_label_map = {}
        for label, samples in class_labels.items():
            resolved_samples = self.resolve_samples(samples)
            for sample in resolved_samples:
                if sample in class_label_map:
                    raise RuntimeError(f'multiple class label found for the sample "{sample}"')
                class_label_map[sample] = encodings[label]
        return class_label_map                                  
    
    def get_channel_train_data(self, channel:str, scale_factors:Optional[Dict]=None,
                               dataset_splitting:Optional[Dict]=None,
                               custom_indices:Optional[Dict]=None,
                               index_variable:Optional[str]=None):
        if channel not in self.all_channels:
            raise ValueError(f"unknown channel: {channel}")
            
        channel_config  = self.config["channels"][channel]
        training_config = self.config["training"]
        class_labels = channel_config['class_labels']
        class_label_map = self.get_class_label_map(class_labels)
        
        if scale_factors is None:
            scale_factors = channel_config['SF']
        self.data_transformer.set_sample_weight_scales(scale_factors)
        
        if dataset_splitting is None:
            dataset_splitting = {
                 "split_method": training_config["datasets"]["split_method"],
                "split_options": copy.deepcopy(training_config["datasets"]["split_options"])
            }
        if custom_indices is not None:
            if index_variable is None:
                if "event_number" not in self.config["names"]:
                    raise RuntimeError('the config component "names:event_number" must be defined when '
                                       'using the "index" split method')
                index_variable = self.config["names"]["event_number"]
            dataset_splitting = {"split_method": 'index',
                                 "split_options":{
                                     **dataset_splitting["split_options"],
                                     "indices": custom_indices,
                                     "index_variable":index_variable}}
        kwargs = {
            "samples"                : self.resolve_samples(channel_config['train_samples']),
            "train_variables"        : self.resolve_variables(channel_config['train_variables']),
            "class_label_map"        : class_label_map,
            "weight_variable"        : self.config['names'].get("weight", None),
            "selection"              : channel_config.get('selection', None),
            "selection_variables"    : channel_config.get('selection_variables', None),
            "kinematic_region"       : channel_config.get('kinematic_region', None),
            "sample_transformation"  : sample_transformation,
            "dataset_transformation" : dataset_transformation,
            "dataset_splitting"      : dataset_splitting
        }
        return self.get_train_data(**kwargs)
        
    def print_channel_summary(self, channels:Optional[Union[List[str],str]]=None):
        if channels is None:
            channels = self.all_channels
        elif isinstance(channels, str):
            channels = [channels]
        for channel in channels:
            if channel not in self.all_channels:
                raise ValueError(f"unknwon channel: {channel}")
            selection = self.config['channels'][channel]['selection']
            train_samples = self.config['channels'][channel]['train_samples']
            test_samples = self.config['channels'][channel]['test_samples']
            train_variables = self.config['channels'][channel]['train_variables']
            class_labels = self.config['channels'][channel]['class_labels']
            train_samples = self.resolve_samples(train_samples)
            test_samples = self.resolve_samples(test_samples)
            train_variables = self.resolve_variables(train_variables)
            scale_factors = self.config['channels'][channel]['SF']
            self.stdout.info("=============================== CHANNEL SUMMARY ===============================")
            self.stdout.info("Channel Name: ".rjust(20) + f"{channel}")
            self.stdout.info("Channel Selection: ".rjust(20) + f"{selection}")
            self.stdout.info("*******************************************************************************")
            self.stdout.info("Train Samples: ".rjust(20) + ", ".join(train_samples))
            self.stdout.info("Test Samples: ".rjust(20) + ", ".join(test_samples))
            self.stdout.info("*******************************************************************************")
            self.stdout.info("Class Labels: ".rjust(20))
            for label in class_labels:
                samples = self.resolve_samples(class_labels[label])
                self.stdout.info(f"\t{label}: " + ", ".join(samples))
            self.stdout.info("*******************************************************************************")
            self.stdout.info("Train Variables: ".rjust(20) + ", ".join(train_variables))
            self.stdout.info("*******************************************************************************")
            self.stdout.info("Scale Factors: ".rjust(20) + str(scale_factors))
            self.stdout.info("*******************************************************************************")
            self.stdout.info("")