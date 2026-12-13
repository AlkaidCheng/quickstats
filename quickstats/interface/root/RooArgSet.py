from collections.abc import Iterator
from contextlib import ExitStack
from typing import Optional

import numpy as np

import cppyy

from quickstats import cached_import
from quickstats.concepts import RealVariableSet
from quickstats.interface.cppyy.vectorize import array_to_vec
from .RooRealVar import RooRealVar
from .helper import preserve_ownership, take_ownership

class RooArgSet:

    @staticmethod
    def from_list(args:list["ROOT.RooAbsArg"]):
        ROOT = cached_import("ROOT")
        return ROOT.RooArgSet(*args)

    @staticmethod
    def from_RealVariableSet(data: RealVariableSet):
        if not isinstance(data, RealVariableSet):
            raise TypeError('`data` must be an instance of RealVariableSet')
        args = [RooRealVar(variable).new() for variable in data.components.values()]
        return RooArgSet.from_list(args)

    @staticmethod
    def sort(argset:"ROOT.RooArgSet"):
        argset.sort()
        return argset

    @staticmethod
    def iter_args(argset: "ROOT.RooArgSet") -> Iterator["ROOT.RooAbsArg"]:
        """Yield borrowed arguments without creating a C++ iterator.

        Keep the arguments alive and the set membership fixed during traversal.
        """
        # Iterating argset.get() can leave type lookup buffers in Cling on every fit.
        for index in range(argset.getSize()):
            yield argset[index]

    @staticmethod
    def get_single(argset: "ROOT.RooArgSet") -> "ROOT.RooAbsArg":
        """Return the sole argument without changing its ownership.

        Parameters
        ----------
        argset : ROOT.RooArgSet
            Set containing exactly one argument.

        Returns
        -------
        ROOT.RooAbsArg
            The original argument. Keep its owner alive while using it.

        Raises
        ------
        ValueError
            If the set is empty or contains more than one argument.
        """
        size = argset.getSize()
        if size != 1:
            raise ValueError(f"Expected exactly one argument, found {size}.")
        return argset.first()

    @staticmethod
    def add_snapshot(target: "ROOT.RooArgSet", source: "ROOT.RooArgSet") -> None:
        """Add a deep snapshot to a borrowing set, keeping existing names.

        Parameters
        ----------
        target : ROOT.RooArgSet
            Python-owned set that borrows its members. Keep this proxy alive
            while using the copies. It retains each contributing snapshot.
        source : ROOT.RooArgSet
            Arguments to copy along with their dependencies.

        Raises
        ------
        ValueError
            If Python does not own the target or the target owns its members.
        """
        if not target.__python_owns__ or target.isOwning():
            raise ValueError("target must be Python-owned and borrow its members")
        if source.getSize() == 0:
            return

        snapshot = take_ownership(source.snapshot())
        if not hasattr(target, "_snapshot_owners"):
            target._snapshot_owners = []
        size = target.getSize()
        target._snapshot_owners.append(snapshot)
        try:
            target.add(snapshot, True)
        finally:
            # A partial insertion still borrows members from the snapshot.
            if target.getSize() == size:
                target._snapshot_owners.pop()

    def get_boundary_parameters(argset:"ROOT.RooArgSet"):
        return cppyy.gbl.RooFitUtils.GetBoundaryParameters(argset)

    def rename_with_suffix(argset:"ROOT.RooArgSet", suffix:str) -> None:
        cppyy.gbl.RooFitUtils.ArgSet.RenameWithSuffix(argset, suffix)

    def select_by_prefixes(argset:"ROOT.RooArgSet", prefixes:list[str]):
        return cppyy.gbl.RooFitUtils.ArgSet.SelectByPrefixes(argset, prefixes)

    def select_by_class(argset:"ROOT.RooArgSet", classname:str):
        return cppyy.gbl.RooFitUtils.ArgSet.SelectByClass(argset, classname)

    def exclude_by_class(argset:"ROOT.RooArgSet", classname:str):
        return cppyy.gbl.RooFitUtils.ArgSet.ExcludeByClass(argset, classname)

    def select_dependent_parameters(argset:"ROOT.RooArgSet", source:"ROOT.RooAbsArg"):
        return cppyy.gbl.RooFitUtils.ArgSet.SelectDependentParameters(argset, source)

    def get_set_difference(argset1:"ROOT.RooArgSet", argset2:"ROOT.RooArgSet"):
        return cppyy.gbl.RooFitUtils.ArgSet.GetSetDifference(argset1, argset2)

    def set_constant_state(argset:"ROOT.RooArgSet", value:bool=True):
        argset.setAttribAll('Constant', value)

    @staticmethod
    def remove_constant_parameters(argset: "ROOT.RooArgSet") -> None:
        """Remove constant parameters in place and retain the set's owner.

        Parameters
        ----------
        argset : ROOT.RooArgSet
            Set to filter. The remaining parameters keep their original values.

        Returns
        -------
        None
            The supplied set contains only floating parameters.
        """
        ROOT = cached_import("ROOT")
        with preserve_ownership(argset):
            ROOT.RooStats.RemoveConstantParameters(argset)

    def select_by_constant_state(argset:"ROOT.RooArgSet", value:bool=True):
        return take_ownership(argset.selectByAttrib('Constant', value))

    def get_parameters_close_to_min(argset:"ROOT.RooArgSet", threshold:float=0.1):
        return cppyy.gbl.RooFitUtils.GetParametersCloseToMin(argset, threshold)

    def get_parameters_close_to_max(argset:"ROOT.RooArgSet", threshold:float=0.1):
        return cppyy.gbl.RooFitUtils.GetParametersCloseToMax(argset, threshold)

    def get_parameters_close_to_boundary(argset:"ROOT.RooArgSet", threshold:float=0.1):
        return cppyy.gbl.RooFitUtils.GetParametersCloseToBoundary(argset, threshold)

    def expand_parameters_range(argset:"ROOT.RooArgSet", threshold:float=0.1,
                                expand_min:bool=True, expand_max:bool=True,
                                orig_argset_at_min:Optional["ROOT.RooArgSet"]=None,
                                new_argset_at_min:Optional["ROOT.RooArgSet"]=None,
                                orig_argset_at_max:Optional["ROOT.RooArgSet"]=None,
                                new_argset_at_max:Optional["ROOT.RooArgSet"]=None,):
        """Expand parameter ranges and record snapshots in the supplied sets.

        Parameters
        ----------
        argset : ROOT.RooArgSet
            Parameters whose ranges may change in place.
        threshold : float, optional
            Fraction of the range considered close to a bound.
        expand_min, expand_max : bool, optional
            Enable expansion at the lower and upper bounds, respectively.
        orig_argset_at_min, new_argset_at_min : ROOT.RooArgSet, optional
            Sets for snapshots before and after lower-bound expansion.
        orig_argset_at_max, new_argset_at_max : ROOT.RooArgSet, optional
            Sets for snapshots before and after upper-bound expansion.

        Notes
        -----
        Each output set must be empty or own its members. It owns the clones
        it receives. The caller retains ownership of the sets.
        """
        outputs = (
            orig_argset_at_min, new_argset_at_min,
            orig_argset_at_max, new_argset_at_max,
        )
        with ExitStack() as stack:
            for output in outputs:
                if output is not None:
                    stack.enter_context(preserve_ownership(output))
            cppyy.gbl.RooFitUtils.ExpandParametersRange(
                argset, threshold, expand_min, expand_max,
                *(output if output is not None else cppyy.nullptr for output in outputs),
            )

    def set_category_indices(argset:"ROOT.RooArgSet", indices:np.ndarray):
        return cppyy.gbl.RooFitUtils.ArgSet.SetCategoryIndices(argset, array_to_vec(indices))

    def save_data_as_txt(argset:"ROOT.RooArgSet", filename:str, precision:int=7):
        return cppyy.gbl.RooFitUtils.ArgSet.SaveDataAsTxt(argset, filename, precision)
