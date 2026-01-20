"""
Management classes for RooArgSets used in workspace construction.
Handles the grouping of observables, POIs, nuisance parameters, and global observables.
"""
from typing import Dict, Optional, TYPE_CHECKING

from quickstats import cached_import
from quickstats.workspace.schema import (
    OBS_SET,
    POI_SET,
    NUIS_SET,
    GLOB_SET,
    CONSTR_SET
)

if TYPE_CHECKING:
    import ROOT

class SystArgSets:
    """
    Container for systematic-related argument sets (Constraints, NPs, Global Observables).
    """
    
    def __init__(self):
        ROOT = cached_import('ROOT')
        self.constr_set = ROOT.RooArgSet()
        self.nuis_set = ROOT.RooArgSet()
        self.glob_set = ROOT.RooArgSet()
 
    def add(
        self, 
        constr: "ROOT.RooAbsPdf", 
        nuis: "ROOT.RooRealVar", 
        glob: "ROOT.RooRealVar"
    ) -> None:
        """
        Adds a single systematic triplet (Constraint, NP, Global Observable) to the sets.

        Parameters
        ----------
        constr : ROOT.RooAbsPdf
            The constraint PDF.
        nuis : ROOT.RooRealVar
            The nuisance parameter variable.
        glob : ROOT.RooRealVar
            The global observable variable.

        Raises
        ------
        RuntimeError
            If any of the input pointers are null.
        """
        if not constr:
            raise RuntimeError('Failed to add constraint pdf: null pointer found')
        if not nuis:
            raise RuntimeError('Failed to add nuisance parameter: null pointer found')
        if not glob:
            raise RuntimeError('Failed to add global observable: null pointer found')
            
        self.constr_set.add(constr, True)
        self.nuis_set.add(nuis, True)
        self.glob_set.add(glob, True)

    def merge(self, other: "SystArgSets") -> None:
        """
        Merges another SystArgSets instance into this one.
        """
        self.constr_set.add(other.constr_set, True)
        self.nuis_set.add(other.nuis_set, True)
        self.glob_set.add(other.glob_set, True)


class CoreArgSets:
    """
    Container for core workspace argument sets (Observables, POIs, NPs, Globs, Constraints).
    Provides methods to initialize from an existing workspace and configure ModelConfig.
    """
    
    def __init__(self):
        ROOT = cached_import('ROOT')
        self.obs_set = ROOT.RooArgSet()
        self.poi_set = ROOT.RooArgSet()
        self.nuis_set = ROOT.RooArgSet()
        self.glob_set = ROOT.RooArgSet()
        self.constr_set = ROOT.RooArgSet()
        
    @property
    def obs_set_name(self) -> str:
        return OBS_SET

    @property
    def poi_set_name(self) -> str:
        return POI_SET

    @property
    def nuis_set_name(self) -> str:
        return NUIS_SET

    @property
    def glob_set_name(self) -> str:
        return GLOB_SET

    @property
    def constr_set_name(self) -> str:
        return CONSTR_SET

    @property
    def named_map(self) -> Dict[str, "ROOT.RooArgSet"]:
        """Returns a dictionary mapping standard set names to their RooArgSet objects."""
        return {
            self.obs_set_name: self.obs_set,
            self.poi_set_name: self.poi_set,
            self.nuis_set_name: self.nuis_set,
            self.glob_set_name: self.glob_set,
            self.constr_set_name: self.constr_set
        }

    @classmethod
    def from_workspace(cls, ws: "ROOT.RooWorkspace") -> "CoreArgSets":
        """
        Factory method to create CoreArgSets from an existing RooWorkspace.
        
        Parameters
        ----------
        ws : ROOT.RooWorkspace
            The source workspace.

        Returns
        -------
        CoreArgSets
            Initialized instance with sets retrieved from the workspace.

        Raises
        ------
        RuntimeError
            If required sets (Observables) are missing or null.
        """
        from quickstats.interface.cppyy import is_null_ptr
        
        argsets = cls()
        
        # Helper to safely retrieve and validate sets
        def get_set(name: str, required: bool = False) -> Optional["ROOT.RooArgSet"]:
            arg_set = ws.set(name)
            if not arg_set and (required or is_null_ptr(arg_set)):
                raise RuntimeError(f'Argument set "{name}" not defined in workspace "{ws.GetName()}".')
            return arg_set

        argsets.obs_set = get_set(OBS_SET, required=True)
        argsets.poi_set = get_set(POI_SET)
        argsets.nuis_set = get_set(NUIS_SET)
        argsets.glob_set = get_set(GLOB_SET)
        
        return argsets

    def sanity_check(self) -> None:
        """
        Verifies the integrity of the argument sets.
        Currently checks that the observable set is not empty.
        """
        if self.obs_set.getSize() == 0:
            raise RuntimeError('Observable set not initialized (size is 0).')

    def add_syst_argsets(self, syst_argsets: SystArgSets) -> None:
        """
        Merges systematic argument sets (NPs, Globs, Constraints) into the core sets.
        """
        self.nuis_set.add(syst_argsets.nuis_set, True)
        self.glob_set.add(syst_argsets.glob_set, True)
        self.constr_set.add(syst_argsets.constr_set, True)

    def merge(self, other: "CoreArgSets") -> None:
        """
        Merges another CoreArgSets instance into this one.
        """
        self.obs_set.add(other.obs_set, True)
        self.poi_set.add(other.poi_set, True)
        self.nuis_set.add(other.nuis_set, True)
        self.glob_set.add(other.glob_set, True)
        self.constr_set.add(other.constr_set, True)

    def set_modelconfig(self, mc: "ROOT.RooStats.ModelConfig") -> None:
        """
        Configures a ModelConfig object with the managed argument sets.

        Parameters
        ----------
        mc : ROOT.RooStats.ModelConfig
            The ModelConfig object to configure.
        """
        mapping = self.named_map
        
        mc.SetObservables(mapping[self.obs_set_name])
        mc.SetParametersOfInterest(mapping[self.poi_set_name])
        mc.SetNuisanceParameters(mapping[self.nuis_set_name])
        mc.SetGlobalObservables(mapping[self.glob_set_name])