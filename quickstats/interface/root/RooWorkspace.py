from collections.abc import Iterator
from typing import Union

from quickstats import semistaticmethod, AbstractObject, cached_import

from .RooArgSet import RooArgSet


class RooWorkspace(AbstractObject):

    @staticmethod
    def read_from_file(file: "ROOT.TFile", name: str) -> "ROOT.RooWorkspace":
        """Read a Python-owned workspace from a freshly opened ROOT file."""
        ROOT = cached_import("ROOT")
        workspace = file.Get(name)
        if not isinstance(workspace, ROOT.RooWorkspace) or not workspace:
            raise RuntimeError(f'Failed to load workspace "{name}" from "{file.GetName()}"')
        # TFile.Get leaves a newly read RooWorkspace without an owner.
        ROOT.SetOwnership(workspace, True)
        return workspace

    @staticmethod
    def create_model_config(
        ws: "ROOT.RooWorkspace", name: str
    ) -> "ROOT.RooStats.ModelConfig":
        """Return a new configuration that keeps the workspace proxy alive.

        The native workspace keeps its original owner.
        """
        ROOT = cached_import("ROOT")
        # On ROOT 6.34 the pointer constructor disowns ws. SetWS takes a reference.
        config = ROOT.RooStats.ModelConfig(name)
        config.SetWS(ws)
        # The configuration can outlive the builder that created the workspace.
        config._workspace_ref = ws
        return config

    @staticmethod
    def iter_snapshots(ws: "ROOT.RooWorkspace") -> Iterator["ROOT.RooArgSet"]:
        """Yield borrowed snapshots in workspace order."""
        # The PyROOT iterator can keep the list and its workspace alive on ROOT 6.34.
        snapshots = ws.getSnapshots()
        for index in range(snapshots.GetSize()):
            yield snapshots.At(index)

    @staticmethod
    def iter_components(
        ws: "ROOT.RooWorkspace", class_name: str, *, exact: bool = False
    ) -> Iterator["ROOT.RooAbsArg"]:
        """Yield matching components, including subclasses unless exact is set."""
        # Filter in C++ so only matching components need Python proxies.
        selected = RooArgSet.select_by_class(ws.components(), class_name)
        # On ROOT 6.34, iterating a RooArgSet directly can keep its proxy alive.
        for index in range(selected.size()):
            component = selected[index]
            if not exact or component.ClassName() == class_name:
                yield component

    @semistaticmethod
    def create_argset_from_var_names(self, ws:"ROOT.RooWorkspace", var_names:Union[str, list[str]],
                                     strict:bool=False) -> "ROOT.RooArgSet":
        if isinstance(var_names, str):
            var_names = [var_names]
        ROOT = cached_import('ROOT')
        result = ROOT.RooArgSet()
        for var_name in var_names:
            var = ws.var(var_name)
            if not var:
                if strict:
                    raise RuntimeError(f'The variable "{var_name}" is not defined in the workspace "{ws.GetName()}".')
                continue
            result.add(var)
        return result
