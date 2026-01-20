from typing import Dict, Any, Optional, List, Union, TYPE_CHECKING
import os

import quickstats
from quickstats import AbstractObject, cached_import
from quickstats.utils.root_utils import load_macro, get_macro_TClass
from quickstats.utils.common_utils import set_unlimited_stacksize
from quickstats.workspace.translation import get_object_name_type

if TYPE_CHECKING:
    import ROOT

class WSBase(AbstractObject):
    """
    Base class for Workspace Builders, providing low-level wrappers for 
    interacting with ROOT RooWorkspaces and managing the environment.
    """

    def __init__(
        self, 
        unlimited_stack: bool = True,
        verbosity: Optional[Union[int, str]] = "INFO"
    ):
        super().__init__(verbosity=verbosity)
        self.custom_classes: Dict[str, Any] = {}
        
        if unlimited_stack:
            set_unlimited_stacksize()
            self.stdout.info("Set stack size to unlimited.")

    @staticmethod
    def suppress_roofit_message() -> None:
        """
        Configures RooMsgService to suppress non-critical RooFit log messages.
        """
        ROOT = cached_import('ROOT')
        msg_service = ROOT.RooMsgService.instance()
        
        # Remove standard info streams
        msg_service.getStream(1).removeTopic(ROOT.RooFit.NumIntegration)
        msg_service.getStream(1).removeTopic(ROOT.RooFit.Fitting)
        msg_service.getStream(1).removeTopic(ROOT.RooFit.Minimization)
        msg_service.getStream(1).removeTopic(ROOT.RooFit.InputArguments)
        msg_service.getStream(1).removeTopic(ROOT.RooFit.Eval)
        
        # Set global kill level
        msg_service.setGlobalKillBelow(ROOT.RooFit.ERROR)

    def load_extension(self) -> None:
        """
        Loads standard workspace extensions (C++ macros) defined in quickstats.
        """
        ROOT = cached_import('ROOT')
        extensions = quickstats.get_workspace_extensions()
        
        for extension in extensions:
            result = load_macro(extension)
            
            # Verify loading success
            if result is not None and hasattr(ROOT, extension):
                self.stdout.info(f'Loaded extension module "{extension}"')
                
            # Attempt to cache the TClass for debugging/introspection
            try:
                cls = get_macro_TClass(extension)
                self.custom_classes[extension] = cls
            except Exception:
                continue

    def import_object(
        self, 
        ws: "ROOT.RooWorkspace", 
        obj: Any, 
        *args: Any, 
        silent: bool = True
    ) -> None:
        """
        Imports a ROOT object into the workspace.

        Parameters
        ----------
        ws : ROOT.RooWorkspace
            Target workspace.
        obj : Any
            The object to import (RooAbsArg, RooAbsData, etc.).
        *args : Any
            Additional arguments passed to the import command (e.g., RenameConflictNodes).
        silent : bool, optional
            If True, adds RooFit.Silence() to arguments to suppress output.
        """
        ROOT = cached_import('ROOT')
        
        # getattr is used because 'import' is a reserved keyword in Python
        importer = getattr(ws, "import")
        
        if silent:
            importer(obj, *args, ROOT.RooFit.Silence())
        else:
            importer(obj, *args)
    
    def import_expression(
        self, 
        ws: "ROOT.RooWorkspace", 
        object_expr: str,
        check_defined: bool = False
    ) -> str:
        """
        Processes a factory expression or retrieves an existing object.

        Parameters
        ----------
        ws : ROOT.RooWorkspace
            Target workspace.
        object_expr : str
            Factory string (e.g., "Gaussian::sig(x, m, s)") or variable name.
        check_defined : bool, optional
            If True, checks if the object already exists before attempting creation.

        Returns
        -------
        str
            The name of the object.
        """
        object_name, object_type = get_object_name_type(object_expr)

        # Case 1: Expression is just a name ("x") -> Look it up
        if object_type == "defined":
            if not ws.arg(object_name):
                raise RuntimeError(f'Object "{object_name}" does not exist in workspace.')
            return object_name

        # Case 2: Expression is a factory command ("Gaussian::x(...)")
        if check_defined and ws.arg(object_name):
            self.stdout.debug(f'Object "{object_name}" already exists. Skipping creation.')
            return object_name

        self.stdout.debug(f'Generating {object_type}: {object_expr}')
        
        # Execute factory command
        status = ws.factory(object_expr)
        
        # ws.factory returns NULL pointer on failure
        if not status:
            raise RuntimeError(f'Object creation failed for expression: "{object_expr}"')
            
        return object_name

    def import_const_variable(
        self, 
        ws: "ROOT.RooWorkspace", 
        name: str,
        value: float, 
        reuse: bool = True
    ) -> str:
        """
        Creates or updates a RooConstVar (constant variable) in the workspace.

        Parameters
        ----------
        ws : ROOT.RooWorkspace
            Target workspace.
        name : str
            Name of the constant variable.
        value : float
            Numeric value.
        reuse : bool, optional
            If True, recycles conflict nodes if the variable exists. 
            If False, raises error on duplicate.

        Returns
        -------
        str
            The name of the created variable.
        """
        if not reuse and ws.arg(name):
            raise RuntimeError(
                f'RooConstVar "{name}" already exists in the workspace (value={value}). '
                'Set reuse=True to overwrite/recycle.'
            )
            
        ROOT = cached_import('ROOT')
        const_var = ROOT.RooConstVar(name, name, value)
        
        if reuse:
            getattr(ws, "import")(const_var, ROOT.RooFit.RecycleConflictNodes())
        else:
            getattr(ws, "import")(const_var)

        self.stdout.debug(f'Created RooConstVar "{name}" with value {value}')
        return name

    def import_expressions(
        self, 
        ws: "ROOT.RooWorkspace",
        object_expr_list: List[str],
        check_defined: bool = False
    ) -> List[str]:
        """
        Batch processes a list of factory expressions.

        Parameters
        ----------
        ws : ROOT.RooWorkspace
            Target workspace.
        object_expr_list : List[str]
            List of factory strings.
        check_defined : bool, optional
            If True, checks existence before creation.

        Returns
        -------
        List[str]
            List of names of the processed objects.
        """
        return [
            self.import_expression(ws, expr, check_defined=check_defined)
            for expr in object_expr_list
        ]