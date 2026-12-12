from typing import Optional, Union
from collections.abc import Iterator

import numpy as np

import quickstats
from quickstats import semistaticmethod, DescriptiveEnum, cached_import
from quickstats.utils.sys_utils import parse_bytes
from .TObject import TObject
from .TChain import TChain
from .TFile import TFile

class RDataFrameBackend(DescriptiveEnum):
    DEFAULT = (0, "Default backend")
    SPARK = (1, "Spark backend")
    DASK = (2, "Dask backend")

def _row_nbytes(sample: dict[str, "np.ndarray"]) -> int:
    """Total bytes used by a single-row ``AsNumpy`` sample.

    For object-dtype columns (typically variable-length branches such
    as ``RVec``), descend into each element and sum its ``nbytes``
    instead of counting only the pointer table.
    """
    total = 0
    for array in sample.values():
        if array.dtype == object:
            for item in array.flat:
                if hasattr(item, "nbytes"):
                    total += int(item.nbytes)
                elif hasattr(item, "__len__"):
                    total += len(item) * 8
                else:
                    total += 8
        else:
            total += int(array.nbytes)
    return total

class RDataFrame(TObject):

    @property
    def rdf(self):
        return self.obj

    def __init__(self, *args, verbosity:Optional[Union[int, str]]="INFO", **kwargs):
        super().__init__(verbosity=verbosity, **kwargs)
        ROOT = cached_import("ROOT")
        if not args:
            self.obj = None
        elif (len(args) == 1) and isinstance(args[0], ROOT.RDataFrame):
            self.obj = args[0]
        else:
            self.obj = ROOT.RDataFrame(*args)

    @semistaticmethod
    def create_spec(self, source:Union[dict, list[str], str],
                    global_range:Optional[list]=None,
                    sample_metadata:Optional[dict]=None,
                    select_samples:Optional[list[str]]=None,
                    default_sample:str="sample",
                    default_treename:Optional[str]=None):
        if isinstance(source, dict):
            spec = source.copy()
        else:
            spec = {"samples": {default_sample: {"trees": [], "files": []}}}
            if isinstance(source, str):
                source = [source]
            for source_i in source:
                info = TChain.parse_tree_filename(source_i)
                filename, treename = info['filename'], info['treename']
                if treename is None:
                    treename = default_treename
                spec['samples'][default_sample]['trees'].append(treename)
                spec['samples'][default_sample]['files'].append(filename)
        if sample_metadata is None:
            sample_metadata = {}
        if select_samples is not None:
            spec['samples'] = {sample:sample_spec for sample, sample_spec in spec['samples'].items() \
                               if sample in select_samples}
        for sample, sample_spec in spec['samples'].items():
            if 'trees' not in sample_spec:
                sample_spec['trees'] = [default_treename] * len(sample_spec['files'])
            else:
                sample_spec['trees'] = [treename if treename is not None else default_treename \
                                        for treename in sample_spec['trees']]
            if any(treename is None for treename in sample_spec['trees']):
                raise ValueError("found file with unspecified treename")
            if sample in sample_metadata:
                sample_spec['metadata'] = sample_metadata[sample]
        if (global_range is not None):
            spec["samples"]["range"] = global_range
        return spec

    @semistaticmethod
    def _get_spec_files_and_trees(self, spec:dict):
        files = []
        trees = []
        for sample, sample_spec in spec['samples'].items():
            files.extend(sample_spec['files'])
            trees.extend(sample_spec['trees'])
        return files, trees

    @semistaticmethod
    def _requires_unsafe_tchain(self, files):
        from quickstats.utils.root_utils import get_cachedir
        return  (any(TFile._requires_protocol(file) for file in files) and \
                 (get_cachedir() is not None))

    @semistaticmethod
    def get_chain_from_spec(self, spec:dict, multithread_safe:bool=True):
        ROOT = cached_import("ROOT")
        files, trees = self._get_spec_files_and_trees(spec)
        # this is just to fix a bug where RDataFrame custom TChain
        # does not support remote file caching
        # https://github.com/root-project/root/issues/15028
        if ((not multithread_safe) and self._requires_unsafe_tchain(files)):
            chain = ROOT.TChain()
        else:
            try:
                chain = ROOT.Internal.TreeUtils.MakeChainForMT()
            except Exception:
                chain = ROOT.TChain("", "", ROOT.TChain.kWithoutGlobalRegistration)
                chain.ResetBit(ROOT.TObject.kMustCleanup)
        for (file, tree) in zip(files, trees):
            chain.AddFile(file, ROOT.TTree.kMaxEntries, tree)
        # NB: Might leak memory!
        ROOT.SetOwnership(chain, False)
        return chain

    @semistaticmethod
    def _parse_backend(self, backend:Optional[Union[str, RDataFrameBackend]]=None):
        if not backend:
            backend = RDataFrameBackend.DEFAULT
        else:
            backend = RDataFrameBackend.parse(backend)
        return backend

    @semistaticmethod
    def _get_kernel(self, backend:Optional[str]=None):
        ROOT = cached_import("ROOT")
        backend = self._parse_backend(backend)
        if backend == RDataFrameBackend.DEFAULT:
            return ROOT.RDataFrame
        elif backend == RDataFrameBackend.SPARK:
            return ROOT.RDF.Experimental.Distributed.Spark.RDataFrame
        elif backend == RDataFrameBackend.DASK:
            return ROOT.RDF.Experimental.Distributed.Dask.RDataFrame

    @semistaticmethod
    def get_dataset_spec(self, spec:dict):
        ROOT = cached_import("ROOT")
        ds_spec = ROOT.RDF.Experimental.RDatasetSpec()
        for sample, sample_spec in spec['samples'].items():
            treenames = sample_spec['trees']
            filenames = sample_spec['files']
            if 'metadata' in sample_spec:
                metadata = ROOT.RDF.Experimental.RMetaData()
                for key, value in sample_spec['metadata'].items():
                    metadata.Add(key, value)
                sample = ROOT.RDF.Experimental.RSample(sample, treenames, filenames, metadata)
            else:
                sample = ROOT.RDF.Experimental.RSample(sample, treenames, filenames)
            ds_spec.AddSample(sample)
        if "range" in spec['samples']:
            global_range = spec['samples']['range']
            ds_spec.WithGlobalRange(tuple(global_range))
        return ds_spec

    @semistaticmethod
    def _awkward_array(self, rdf, columns:Optional[list[str]]=None, **kwargs):
        if columns is None:
            columns = list(rdf.GetColumnNames())
        import awkward as ak
        array = ak.from_rdataframe(rdf, columns=columns, **kwargs)
        return array

    def awkward_array(self, columns:Optional[list[str]]=None, **kwargs):
        rdf = self.rdf
        if rdf is None:
            RuntimeError('RDataFrame instance not initialized')
        return self._awkward_array(rdf, columns=columns, **kwargs)

    @semistaticmethod
    def from_files(self, *filenames_chain,
                   treename:Optional[str]=None,
                   columns:Optional[list[str]]=None,
                   backend:Optional[str]=None,
                   backend_options:Optional[dict]=None,
                   multithread_safe=True):
        """
        Create RDataFrame instance from a list of input files.

        It considers the generic case of files with different treenames.
        """
        if not filenames_chain:
            raise ValueError('No files specified')
        backend = self._parse_backend(backend)
        has_friends = len(filenames_chain) > 1
        specs = []
        for filenames in filenames_chain:
            spec = self.create_spec(filenames, default_treename=treename)
            specs.append(spec)

        files, trees = self._get_spec_files_and_trees(spec)

        # RDatasetSpec needs ROOT 6.28; the version condition always holds from
        # ROOT_MIN_VERSION.
        if (not has_friends) and (backend == RDataFrameBackend.DEFAULT) and \
            (quickstats.root_version >= (6, 28, 0)):
            spec = specs[0]
            files, trees = self._get_spec_files_and_trees(spec)
            if (not self._requires_unsafe_tchain(files)):
                dataset_spec = self.get_dataset_spec(spec)
                return self.from_dataset_spec(dataset_spec, backend=backend,
                                              backend_options=backend_options)
        kernel = self._get_kernel(backend)
        if not has_friends:
            # do not require TChain
            if len(set(trees)) == 1:
                args: tuple = (trees[0], files)
            else:
                chain = self.get_chain_from_spec(spec, multithread_safe=multithread_safe)
                args = (chain,)
        else:
            main_chain = None
            for spec in specs:
                chain = self.get_chain_from_spec(spec, multithread_safe=multithread_safe)
                if main_chain is None:
                    main_chain = chain
                else:
                    main_chain.AddFriend(chain)
            args = (main_chain,)
        if columns is not None:
            args += (columns,)
        if backend_options is None:
            backend_options = {}
        return kernel(*args, **backend_options)

    @semistaticmethod
    def from_dataset_spec(self, dataset_spec, backend:Optional[str]=None,
                          backend_options:Optional[dict]=None):
        backend_type = self._parse_backend(backend)
        if backend_type != RDataFrameBackend.DEFAULT:
            self.stdout.warning("Creating RDataFrame from DatasetSpec is not supported " +\
                               f"with the {backend_type.name} backend. Fall back to default " +\
                                "backend")
            backend_type = RDataFrameBackend.DEFAULT
        if backend_options is None:
            backend_options = {}
        kernel = self._get_kernel(backend_type)
        return kernel(dataset_spec, **backend_options)

    @staticmethod
    def _resolve_columns(rdf,
                         columns:Optional[list[str]]=None,
                         exclude:Optional[list[str]]=None,
                         mode:str="ALL"):
        from quickstats.utils.common_utils import filter_by_wildcards, remove_duplicates
        from quickstats.utils.data_conversion import (root_datatypes, get_rdf_column_type,
                                                      ConversionMode, reduce_vector_types)
        all_columns = list([str(col) for col in rdf.GetColumnNames()])

        if columns is None:
            columns = list(all_columns)
        if exclude is None:
            exclude = []

        selected_columns = filter_by_wildcards(all_columns, columns)
        selected_columns = filter_by_wildcards(selected_columns, exclude, exclusion=True)
        selected_columns = remove_duplicates(selected_columns)

        conversion_mode = ConversionMode.parse(mode)
        if conversion_mode in [ConversionMode.REMOVE_NON_STANDARD_TYPE,
                               ConversionMode.REMOVE_NON_ARRAY_TYPE]:
            column_types = np.array([get_rdf_column_type(rdf, col) for col in selected_columns])
            if conversion_mode == ConversionMode.REMOVE_NON_ARRAY_TYPE:
                column_types = reduce_vector_types(column_types)
            new_columns = list(np.array(selected_columns)[np.where(np.isin(column_types, root_datatypes))])
            removed_columns = list(np.setdiff1d(selected_columns, new_columns))
            selected_columns = new_columns
        else:
            removed_columns = []
        # cast from numpy str to python str
        selected_columns = [str(col) for col in selected_columns]
        removed_columns = [str(col) for col in removed_columns]
        return selected_columns, removed_columns

    def resolve_columns(self,
                        columns:Optional[list[str]]=None,
                        exclude:Optional[list[str]]=None,
                        mode:str="ALL"):
        return self._resolve_columns(self.rdf, columns=columns, exclude=exclude, mode=mode)

    @staticmethod
    def as_numpy_batches(
        rdf: "ROOT.RDF.RNode",
        *,
        batch_size: Optional[Union[int, str]] = None,
        columns: Optional[list[str]] = None,
        drop_remainder: bool = False,
    ) -> Iterator[dict[str, "np.ndarray"]]:
        """Stream an RDataFrame to NumPy one batch at a time.

        With ``batch_size=None`` (the default), yields a single batch
        containing every row -- equivalent to a plain ``rdf.AsNumpy()``.
        With an ``int``, yields batches of that many rows. With a ``str``
        like ``"100 MB"``, the row count per batch is derived from a
        single-row sample so each batch stays under the requested byte
        budget. If the source has no rows, an empty dict is yielded once.

        Parameters
        ----------
        rdf : ROOT.RDF.RNode
            Source RDataFrame (or any RNode).
        batch_size : int, str, or None, optional
            Per-batch size. ``None`` (default) yields all rows in one
            batch. An ``int`` is the number of rows per batch. A ``str``
            is a data-size limit; see :func:`parse_data_size` for the
            accepted formats.
        columns : list[str] or None, optional
            Columns to materialise. ``None`` (default) means every column
            reported by ``rdf.GetColumnNames()``.
        drop_remainder : bool, optional
            If True, the final batch is dropped when ``total_rows %
            rows_per_batch != 0``. Has no effect when ``batch_size is
            None``. Defaults to False.

        Yields
        ------
        dict[str, np.ndarray]
            One batch per iteration, in the ``{column: array}`` form
            ``RDataFrame.AsNumpy()`` returns. ``{}`` is yielded once when
            the source has zero rows.

        Raises
        ------
        ValueError
            If ``batch_size`` is a non-positive int, an unparsable str, or
            the column list resolves to empty.
        TypeError
            If ``batch_size`` is not int, str, or None.

        Notes
        -----
        The byte budget from a ``str`` ``batch_size`` is best-effort: the
        row-size estimate uses ``np.ndarray.nbytes`` plus a fallback walk
        over object-dtype columns. Variable-length branches (RVec/vector)
        can still exceed the estimate when later rows are larger than the
        first -- size conservatively.

        Each batch triggers a fresh RDataFrame event loop. ``Range()`` is
        incompatible with ``ROOT.EnableImplicitMT()``; disable IMT before
        iterating with a non-None ``batch_size``.
        """
        if columns is None:
            columns = [str(name) for name in rdf.GetColumnNames()]
        if not columns:
            raise ValueError("No columns to read")

        max_bytes: int | None = None
        if batch_size is None:
            pass
        elif isinstance(batch_size, str):
            max_bytes = parse_bytes(batch_size)
        elif isinstance(batch_size, int) and not isinstance(batch_size, bool):
            if batch_size <= 0:
                raise ValueError(f"batch_size must be positive; got {batch_size}")
        else:
            raise TypeError(
                f"batch_size must be int, str, or None; got {type(batch_size).__name__}"
            )

        if batch_size is None:
            full = rdf.AsNumpy(columns=columns)
            first = next(iter(full.values()), None)
            yield full if first is not None and len(first) > 0 else {}
            return

        total_rows = rdf.Count().GetValue()
        if total_rows == 0:
            yield {}
            return

        if max_bytes is not None:
            sample = rdf.Range(0, 1).AsNumpy(columns=columns)
            bytes_per_row = _row_nbytes(sample)
            if bytes_per_row <= 0:
                raise ValueError("Could not estimate bytes per row from sample")
            rows_per_batch = max(1, max_bytes // bytes_per_row)
        else:
            rows_per_batch = int(batch_size)

        for start in range(0, total_rows, rows_per_batch):
            end = min(start + rows_per_batch, total_rows)
            if drop_remainder and end - start < rows_per_batch:
                break
            yield rdf.Range(start, end).AsNumpy(columns=columns)
