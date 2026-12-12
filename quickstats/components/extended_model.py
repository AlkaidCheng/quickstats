##################################################################################################
# Based on https://gitlab.cern.ch/atlas-physics/stat/tools/StatisticsTools
# Author: Alkaid Cheng
# Email: chi.lung.cheng@cern.ch
##################################################################################################

import os
import math
from typing import Any, Optional, Union
from collections.abc import Sequence, Callable
from dataclasses import field

import numpy as np

import quickstats
from quickstats import (
    AbstractObject,
    DescriptiveEnum,
    semistaticmethod,
    cached_import,
    switch_verbosity
)
from quickstats.core import mappings as mp
from quickstats.concepts import Histogram1D, Range
from quickstats.maths.numerics import (
    pretty_value,
    get_rmin_rmax
)
from quickstats.maths.histograms import bin_center_to_bin_edge
from quickstats.maths.histograms import CONFIG as histogram_config
from quickstats.parsers import RooParamSetupParser
from quickstats.utils.root_utils import load_macro, close_read_cache
from quickstats.utils import roofit_utils
from quickstats.utils.common_utils import (
        str_list_filter,
        filter_by_wildcards,
        in_notebook
)
from quickstats.utils.string_utils import (
    split_str,
    unique_string,
    partial_format
)
from quickstats.interface.cppyy import addressof, is_null_ptr
from quickstats.interface.root import (
    RooDataSet,
    RooArgSet,
    RooMsgService,
    RooAbsPdf,
    RooAbsArg,
    roofit_extension as rf_ext
)
from quickstats.interface.root.roofit_extension import get_str_data
from quickstats.components.basics import WSArgument, SetValueMode, ConstraintType
from .extended_minimizer import ExtendedMinimizer
from .discrete_nuisance import DiscreteNuisance
from .schemes import WorkspaceNamingScheme
from quickstats import enhanced_dataclass


def _iterate_ws_components(ws: "ROOT.RooWorkspace"):
    """Yield the workspace components by index rather than with the Python iterator.

    ws.components() is a reference into the workspace, so its proxy holds a lifeline to the
    workspace. Iterating it in Python stores the begin/end iterators on that proxy, a reference
    cycle the garbage collector cannot break; the proxy, and with it the whole workspace, would
    then never be freed.
    """
    components = ws.components()
    for i in range(components.size()):
        yield components[i]


class RestoreState(DescriptiveEnum):

    ALL_VAR = (0, 'Restore state of all variables.')
    GLOBS_ONLY = (1, 'Restore state of global observables only.')
    NONE = (2, 'Keep current state of all variables.')

@enhanced_dataclass
class ExtendedModelConfig:

    source : Any = field(
        metadata={
            'description': 'Name of the workspace file or a RooWorkspace instance.'
        }
    )

    ws_name : Optional[str] = field(
        default=None,
        metadata={
            'description': 'Name of model config in the workspace. If None, auto-detect from workspace.'
        }
    )

    mc_name : Optional[str] = field(
        default=None,
        metadata={
            'description': 'Name of model config in the workspace. If None, first ModelConfig object is used.'
        }
    )

    data_name : Optional[str] = field(
        default=None,
        metadata={
            'description': 'Name of main dataset in the workspace. If None, first dataset is used.'
        }
    )

    initial_snapshots : Optional[Union[list[str], str]] = field(
        default=None,
        metadata={
            'description': 'Name(s) of snapshot to load when initializing model. '
            'Multiple snapshots are separated by commas (or use list of strings).'
        }
    )

    discrete_nuisance : bool = field(
        default=True,
        metadata={
            'description': 'Enable treatment of discrete nuisance from CMS.'
        }
    )

    binned_likelihood : bool = field(
        default=True,
        metadata={
            'description': '(Deprecated) Set `BinnedLikelihood` attribute for RooRealSumPdf components.'
        }
    )

    tag_as_measurement : Optional[str] = field(
        default=None,
        metadata={
            'description': '(Deprecated) Set `MAIN_MEASUREMENT` attribute for RooAddPdf components with names starting with the given tag.'
        }
    )

    tag_as_no_cache_and_track : Optional[str] = field(
        default=None,
        metadata={
            'description': '(Deprecated) Set `NOCacheAndTrack` attribute for RooAbdPdf components with names starting with the given tag.'
        }
    )

class ExtendedModel(AbstractObject):

    _DEFAULT_CONSTR_CLS_ = [
        "RooGaussian", "RooLognormal", "RooGamma", "RooPoisson", "RooBifurGauss"
    ]

    def __init__(
        self,
        filename: str,
        ws_name: Optional[str] = None,
        mc_name: Optional[str] = None,
        data_name: Optional[str] = "combData",
        snapshot_name: Optional[Union[list[str], str]] = None,
        binned_likelihood: bool = True,
        tag_as_measurement: Optional[str] = None,
        tag_as_no_cache_and_track: Optional[str] = None,
        discrete_nuisance: bool = True,
        load_extension: bool = True,
        minimizer: "ExtendedMinimizer" = None,
        verbosity: Optional[Union[int, str]] = "INFO"
    ) -> None:
        """
        Initialize the ExtendedModel.

        Parameters
        ----------
        filename : str
            Name of the ROOT file or workspace.
        ws_name : Optional[str]
            Workspace name (if not provided, it will be determined automatically).
        mc_name : Optional[str]
            Model config name.
        data_name : Optional[str], optional
            Dataset name, by default "combData".
        snapshot_name : Optional[Union[List[str], str]], optional
            Initial snapshot(s) name.
        binned_likelihood : bool, optional
            Flag for binned likelihood, by default True.
        tag_as_measurement : Optional[str], optional
            Tag to use for measurement.
        discrete_nuisance : bool, optional
            Whether to use discrete nuisance, by default True.
        load_extension : bool, optional
            Whether to load extension, by default True.
        minimizer : ExtendedMinimizer, optional
            Minimizer instance.
        verbosity : Optional[Union[int, str]], optional
            Verbosity level.
        """
        super().__init__(verbosity=verbosity)

        self.set_minimizer(minimizer)

        self.config = ExtendedModelConfig(
            source=filename,
            ws_name=ws_name,
            mc_name=mc_name,
            data_name=data_name,
            initial_snapshots=snapshot_name,
            binned_likelihood=binned_likelihood,
            tag_as_measurement=tag_as_measurement,
            tag_as_no_cache_and_track=tag_as_no_cache_and_track,
            discrete_nuisance=discrete_nuisance
        )

        self.naming_scheme = WorkspaceNamingScheme()

        quickstats.load_corelib()
        if load_extension:
            self.load_extension()
        self.initialize()

    @property
    def file(self) -> Optional[str]:
        """Name of the ROOT file used to initialize the model."""
        return self._file

    @property
    def workspace(self) -> "ROOT.RooWorkspace":
        return self._workspace

    @property
    def model_config(self) -> "ROOT.RooStats.ModelConfig":
        return self._model_config

    @property
    def model_configs(self) -> dict[str, "ROOT.RooStats.ModelConfig"]:
        return self._model_configs

    @property
    def pdf(self) -> "ROOT.RooAbsPdf":
        """Return the main model pdf."""
        return self._pdf

    @property
    def category_pdfs(self) -> dict[str, "ROOT.RooAbsPdf"]:
        """Return a map of category pdfs."""
        return self._category_pdfs

    @property
    def category_observables(self) -> dict[str, "ROOT.RooArgSet"]:
        """Return a map of category observables."""
        return self._category_observables

    @property
    def data(self) -> "ROOT.RooDataSet":
        """Return the main dataset."""
        return self._data

    @property
    def nuisance_parameters(self) -> "ROOT.RooArgSet":
        """Return the nuisance parameters."""
        return self._nuisance_parameters

    @property
    def global_observables(self) -> "ROOT.RooArgSet":
        """Return the global observables."""
        return self._global_observables

    @property
    def pois(self) -> "ROOT.RooArgSet":
        """Return the parameters of interest."""
        return self._pois

    @property
    def observables(self) -> "ROOT.RooArgSet":
        """Return the observables."""
        return self._observables

    @property
    def discrete_nuisance(self) -> "ROOT.RooArgSet":
        """Return the discrete nuisance."""
        return self._discrete_nuisance

    @property
    def category(self) -> "ROOT.RooCategory":
        """Return the category."""
        return self._category

    @property
    def floating_auxiliary_variables(self) -> "ROOT.RooArgSet":
        """Return the floating auxiliary variables."""
        return self._floating_auxiliary_variables

    @property
    def minimizer(self) -> "ExtendedMinimizer":
        """Return the minimizer."""
        return self._minimizer

    @semistaticmethod
    def load_extension(self) -> None:
        """Load ROOT extensions from the workspace."""
        ROOT = cached_import("ROOT")
        extensions = quickstats.get_workspace_extensions()
        for extension in extensions:
            result = load_macro(extension)
            if (result is not None) and hasattr(ROOT, extension):
                self.stdout.info(f'Loaded extension module "{extension}"')

    @semistaticmethod
    def activate_binned_likelihood(self, ws: "ROOT.RooWorkspace") -> None:
        """
        Activate binned likelihood for applicable components.

        Parameters
        ----------
        ws : ROOT.RooWorkspace
            The workspace.
        """
        ROOT = cached_import("ROOT")
        for component in _iterate_ws_components(ws):
            try:
                # A pdf is binned if it has attribute "BinnedLikelihood" and it is a RooRealSumPdf (or derived class).
                flag = component.IsA().InheritsFrom(ROOT.RooRealSumPdf.Class())
            except Exception:
                flag = component.ClassName() == "RooRealSumPdf"
            if flag:
                component.setAttribute('BinnedLikelihood')
                self.stdout.info(f'Activated binned likelihood attribute for {component.GetName()}')
        return None

    @semistaticmethod
    def set_measurement(self, ws: "ROOT.RooWorkspace", condition: Any) -> None:
        """
        Set the main measurement attribute on components that meet a condition.

        Parameters
        ----------
        ws : ROOT.RooWorkspace
            The workspace.
        condition : Any
            A callable to decide if a component should be tagged.
        """
        ROOT = cached_import("ROOT")
        for component in _iterate_ws_components(ws):
            name = component.GetName()
            try:
                flag = component.IsA() == ROOT.RooAddPdf.Class()
            except Exception:
                flag = component.ClassName() == "RooAddPdf"
            if flag and condition(name):
                component.setAttribute('MAIN_MEASUREMENT')
                self.stdout.info(f'Activated main measurement attribute for {name}')
        return None

    @semistaticmethod
    def deactivate_lv2_const_optimization(self, ws: "ROOT.RooWorkspace", condition: Any) -> None:
        """
        Deactivate level 2 constant term optimization for specified pdfs.

        Parameters
        ----------
        ws : ROOT.RooWorkspace
            The workspace.
        condition : Any
            A callable that returns True for names to be deactivated.
        """
        ROOT = cached_import("ROOT")
        self.stdout.info('Deactivating level 2 constant term optimization for specified pdfs')
        for component in _iterate_ws_components(ws):
            name = component.GetName()
            if component.InheritsFrom(ROOT.RooAbsPdf.Class()) and condition(name):
                component.setAttribute("NOCacheAndTrack")
                self.stdout.info(f'Deactivated level 2 constant term optimization for {name}')

    def initialize(self) -> None:
        """
        Initialize the model by loading the workspace, model config, PDF, dataset,
        nuisance parameters, observables, and more.
        """
        ROOT = cached_import("ROOT")

        source = self.config.source
        ws_name = self.config.ws_name
        mc_name = self.config.mc_name
        chosen_by_default = False
        if isinstance(source, str):
            if not os.path.exists(source):
                raise FileNotFoundError(f'workspace file "{source}" does not exist')
            self.stdout.info(f'Opening file "{source}"')
            file = ROOT.TFile(source)
            if not file:
                raise RuntimeError(f"Something went wrong while loading the root file: {source}")
            # remove read cache
            close_read_cache(file)
            # load workspace
            if ws_name is None:
                ws_names = [
                    i.GetName()
                    for i in file.GetListOfKeys()
                    if i.GetClassName() == 'RooWorkspace'
                ]
                if not ws_names:
                    raise RuntimeError(f"No workspaces found in the root file: {source}")
                if len(ws_names) > 1:
                    self.stdout.warning(
                        "Found multiple workspace instances from the root file: "
                        f"{source}. Available workspaces are \"{','.join(ws_names)}\". "
                        "Will choose the first one by default"
                    )
                    chosen_by_default = True
                ws_name = ws_names[0]
            ws = file.Get(ws_name)
            # TFile::Get hands over an object nobody owns: let Python delete the workspace
            # with the model instead of leaking it.
            if ws:
                ROOT.SetOwnership(ws, True)
        elif isinstance(source, ROOT.RooWorkspace):
            file = None
            ws = source
        else:
            raise ValueError("Invalid type for `source`")
        if not ws:
            raise RuntimeError(f'Failed to load workspace "{ws_name}"')
        ws_name = ws.GetName()
        self.config.ws_name = ws_name
        self.stdout.info(f'Loaded workspace "{ws_name}"')


        model_configs = {obj.GetName(): obj for obj in ws.allGenericObjects() if 'ModelConfig' in obj.ClassName()}
        # load model config
        if mc_name is None:
            if not model_configs:
                raise RuntimeError(f'no ModelConfig instance found in the workspace "{ws_name}"')
            if len(model_configs) > 1:
                mc_names_str = ', '.join(model_configs.keys())
                self.stdout.warning(
                    f"Found multiple ModelConfig instances in the workspace \"{ws_name}\" "
                    f"Available ModelConfigs are {mc_names_str}. Will choose the first one by default."
                )
                chosen_by_default = True
            mc_name = list(model_configs.keys())[0]

        model_config = ws.obj(mc_name)
        self.mc_name = mc_name
        if not model_config:
            raise RuntimeError(f'failed to load model config "{mc_name}"')
        model_config_ws = model_config.GetWS()
        if not model_config_ws:
            model_config.SetWS(ws)
            self.stdout.info(f'Attached model config "{mc_name}" to the workspace "{ws_name}"')
        elif addressof(model_config_ws) != addressof(ws):
            message = (
                f'model config "{mc_name}" is attached to the workspace '
                f'"{model_config_ws.GetName()}", but the model uses the workspace "{ws_name}"'
            )
            if chosen_by_default:
                message += (
                    "; the workspace or model config was chosen by default among several, "
                    "so specify both explicitly"
                )
            raise RuntimeError(message)
        self.stdout.info(f'Loaded model config "{mc_name}"')

        if self.config.binned_likelihood:
            self.activate_binned_likelihood(ws)

        if self.config.tag_as_measurement:
            self.set_measurement(
                ws,
                condition=lambda name: name.startswith(self.config.tag_as_measurement)
            )

        if self.config.tag_as_no_cache_and_track:
            self.deactivate_lv2_const_optimization(
                ws,
                condition=lambda name: name.startswith(self.config.tag_as_no_cache_and_track)
            )

        # load pdf
        pdf = model_config.GetPdf()
        if not pdf:
            raise RuntimeError('Failed to load pdf')
        self.stdout.info(f'Loaded model pdf "{pdf.GetName()}" from model config')

        # load dataset
        data_name = self.config.data_name
        if data_name is None:
            data_names = [i.GetName() for i in ws.allData()]
            if not data_names:
                raise RuntimeError(f"no datasets found in the workspace: {ws_name}")
            data_name = data_names[0]
        data = ws.data(data_name)
        # in case there is a bug in hash map
        if not data:
            data = [i for i in ws.allData() if i.GetName() == data_name]
            if not data:
                raise RuntimeError(f'failed to load dataset "{data_name}"')
            data = data[0]
        data_name = data.GetName()
        self.config.data_name = data_name
        self.stdout.info(f'Loaded dataset "{data_name}" from workspace')

        # load nuisance parameters
        nuisance_parameters = model_config.GetNuisanceParameters()
        if (not nuisance_parameters) and is_null_ptr(nuisance_parameters):
            self.stdout.warning(
                "No nuisance parameters found in the workspace. An empty set will be loaded by default."
            )
            nuisance_parameters = ROOT.RooArgSet()
            model_config.SetNuisanceParameters(nuisance_parameters)
        else:
            self.stdout.info('Loaded nuisance parameters from model config')

        # Load global observables
        global_observables = model_config.GetGlobalObservables()
        if (not global_observables) and is_null_ptr(global_observables):
            self.stdout.warning(
                "No global observables found in the workspace. An empty set will be loaded by default."
            )
            global_observables = ROOT.RooArgSet()
        else:
            self.stdout.info('Loaded global observables from model config')

        # Load POIs
        pois = model_config.GetParametersOfInterest()
        if (not pois) and is_null_ptr(pois):
            raise RuntimeError('Failed to load parameters of interest')
        self.stdout.info('Loaded parameters of interest from model config')

        # Load observables
        observables = model_config.GetObservables()
        if not observables:
            raise RuntimeError('Failed to load observables')
        self.stdout.info('Loaded observables from model config')

        # get categories in case pdf is RooSimultaneous
        if pdf.InheritsFrom('RooSimultaneous'):
            category = pdf.indexCat()
            category_pdfs: Optional[dict[str, "ROOT.RooAbsPdf"]] = {}
            category_observables: Optional[dict[str, "ROOT.RooArgSet"]] = {}
            for index_label in category:
                label = index_label.first
                category_pdfs[label] = pdf.getPdf(label)
                category_observables[label] = category_pdfs[label].getObservables(observables)
        else:
            category = None
            category_pdfs = None
            category_observables = None

        # check channel masks (for RooSimultaneousOpt)
        if (pdf.InheritsFrom("RooSimultaneousOpt") or hasattr(pdf, 'channelMasks')):
            channel_masks = pdf.channelMasks()
            n_channel_masks = len(channel_masks)
            if n_channel_masks > 0:
                active_masks = [m for m in channel_masks if m.getVal() > 0]
                n_active_masks = len(active_masks)
                self.stdout.info(f'{n_active_masks} out of {n_channel_masks} channels masked')
                if self.stdout.verbosity <= "INFO":
                    self.stdout.info('Channel masks:')
                    channel_masks.Print()

        self._file = file
        self._workspace = ws
        self._model_config = model_config
        self._model_configs = model_configs
        self._pdf = pdf
        self._category_pdfs = category_pdfs
        self._category_observables = category_observables
        self._data = data
        self._nuisance_parameters = nuisance_parameters
        self._global_observables = global_observables
        self._pois = pois
        self._observables = observables
        self._category = category
        self._floating_auxiliary_variables = None
        self._deprecated_datasets = set()

        self.last_fit_status = None

        # parse initial snapshots
        initial_snapshots = self.config.initial_snapshots
        if initial_snapshots is None:
            initial_snapshots = []
        elif isinstance(initial_snapshots, str):
            initial_snapshots = split_str(initial_snapshots, sep=',', remove_empty=True)
        elif isinstance(initial_snapshots, list):
            initial_snapshots = list(initial_snapshots)
        else:
            raise ValueError('"initial_snapshots" must be string or list of strings')
        self.config.initial_snapshots = initial_snapshots
        # load snapshots
        self.load_snapshots(initial_snapshots)

        # discrete nuisance
        if self.config.discrete_nuisance:
            self._discrete_nuisance = DiscreteNuisance(ws, pdf, verbosity=self.stdout.verbosity)
        else:
            self._discrete_nuisance = DiscreteNuisance(verbosity=self.stdout.verbosity)

        RooMsgService.remove_topics()
        return None

    def set_minimizer(self, minimizer: Optional["ExtendedMinimizer"]) -> None:
        """Set the minimizer."""
        self._minimizer = minimizer

    def set_parameters(
        self,
        param_setup: Optional[Union[str, Sequence, dict]] = None,
        params: Optional["ROOT.RooArgSet"] = None,
        mode: Union[str, SetValueMode] = SetValueMode.UNCHANGED,
        strict: bool = False
    ) -> list["ROOT.RooRealVar"]:
        """
        Sets parameters based on a given setup configuration.

        Parameters
        ----------
        param_setup : dict, sequence, or str, optional
            The setup configuration specifying how parameters should be set up.
        params : ROOT.RooArgSet, optional
            The input parameter set. If not specified, all workspace variables will be included.
        mode : str or SetValueMode, default SetValueMode.UNCHANGED
            The mode for setting the value.
        strict : bool, optional
            Require the parameter to be defined in the given set; if not, issue a warning.

        Returns
        -------
        List["ROOT.RooRealVar"]
            List of modified parameters.
        """
        ROOT = cached_import("ROOT")
        if params is None:
            params = self.workspace.allVars()
        elif isinstance(params, ROOT.RooRealVar):
            params = ROOT.RooArgSet(params)
        if isinstance(param_setup, str):
            param_setup_expr = param_setup
            param_setup = RooParamSetupParser.parse_expr(param_setup_expr)
        else:
            param_setup_expr = None
        param_setup = RooParamSetupParser.parse(params, param_setup, strict_match=False)
        params_names = [param.GetName() for param in params]
        modified_parameters = []
        for param_name in param_setup:
            # resolve variable set
            if param_name.startswith("<") and param_name.endswith(">"):
                params_to_modify = self.get_variables(param_name.strip("<>"))
            else:
                params_to_modify = filter_by_wildcards(params_names, param_name)
                if not params_to_modify:
                    if not strict:
                        param = self.workspace.obj(param_name)
                        if param:
                            params_to_modify = [param]
                        else:
                            self.stdout.warning(
                                f'Parameter "{param_name}" does not exist. No modification will be made.',
                                "red"
                            )
                    else:
                        self.stdout.warning(
                            f'Parameter "{param_name}" does not belong to the given parameter set. '
                            "No modification will be made.",
                            "red"
                        )
            for param in params_to_modify:
                if isinstance(param, str):
                    param = params[param]
                self.set_parameter_attributes(param, param_setup[param_name], mode=mode)
                modified_parameters.append(param)
        if not modified_parameters:
            if param_setup_expr is not None:
                self.stdout.warning(
                    f"No parameters are modified from the given expression: {param_setup_expr}",
                    "red"
                )
            else:
                self.stdout.warning(
                    f"No parameters are modified from the given setup: {param_setup}",
                    "red"
                )
        return modified_parameters

    def fix_parameters(
        self,
        param_setup_expr: Optional[str] = None,
        source: Optional["ROOT.RooArgSet"] = None
    ) -> list["ROOT.RooRealVar"]:
        """Fix parameters according to the provided setup."""
        return self.set_parameters(param_setup_expr, source, mode=SetValueMode.FIX)

    def profile_parameters(
        self,
        param_setup_expr: Optional[str] = None,
        source: Optional["ROOT.RooArgSet"] = None
    ) -> list["ROOT.RooRealVar"]:
        """Profile parameters according to the provided setup."""
        return self.set_parameters(param_setup_expr, source, mode=SetValueMode.FREE)

    # Alias for profile_parameters
    float_parameters = profile_parameters

    def set_parameter_attributes(
        self,
        param: "ROOT.RooRealVar",
        value: Union[float, int, Sequence],
        mode: Union[str, SetValueMode] = SetValueMode.UNCHANGED
    ) -> None:
        """
        Set a parameter with the given attributes and mode.

        Parameters
        ----------
        param : ROOT.RooRealVar
            The parameter to be set.
        value : float, int or sequence
            The value(s) for the parameter.
        mode : str or SetValueMode, optional
            The constant state mode.

        Returns
        -------
        None
        """
        ROOT = cached_import("ROOT")
        mode = SetValueMode.parse(mode)
        name = param.GetName()

        # for non-variable objects, only fix or free them
        if not isinstance(param, ROOT.RooRealVar):
            if mode == SetValueMode.FIX:
                param.setConstant(1)
                self.stdout.info(f'Fixed object "{name}" as constant.')
            elif mode == SetValueMode.FREE:
                param.setConstant(0)
                self.stdout.info(f'Float object "{name}".')
            return None

        setup = {
            'vnom': None,
            'vmin': None,
            'vmax': None,
            'verr': None,
            'const': mode.const_state
        }
        if isinstance(value, (float, int)):
            setup['vnom'] = value
        elif isinstance(value, (list, tuple)):
            nargs = len(value)
            if nargs == 4:
                setup['vnom'], setup['vmin'], setup['vmax'], setup['verr'] = value
            elif nargs == 3:
                setup['vnom'], setup['vmin'], setup['vmax'] = value
            elif nargs == 2:
                setup['vmin'], setup['vmax'] = value
            elif nargs == 1:
                setup['vnom'] = value[0]
            else:
                raise ValueError(f'invalid parameter setup: {value}')
        elif value is None:
            pass
        else:
            raise ValueError(f'invalid type for parameter setup: {type(value)}')

        RooAbsArg.set_parameter_attributes(param, **setup)

        # display summary of modification to the parameter
        error_str = f'+/- {param.getError()} ' if setup['verr'] is not None else ''
        if mode == SetValueMode.FIX:
            self.stdout.info(
                f'Fixed parameter "{name}" at value {param.getVal()} {error_str}'
                f'[{param.getMin()}, {param.getMax()}]'
            )
        elif mode == SetValueMode.FREE:
            self.stdout.info(
                f'Float parameter "{name}" at value {param.getVal()} {error_str}'
                f'[{param.getMin()}, {param.getMax()}]'
            )
        else:
            state_str = "C" if param.isConstant() else "F"
            self.stdout.info(
                f'Set parameter "{name}" at value {param.getVal()} {error_str}'
                f'[{param.getMin()}, {param.getMax()}] {state_str}'
            )

    def get_var(self, name: str) -> "ROOT.RooRealVar":
        """
        Retrieve a variable from the workspace by name.

        Parameters
        ----------
        name : str
            Name of the variable.

        Returns
        -------
        ROOT.RooRealVar
            The retrieved variable.

        Raises
        ------
        ValueError
            If the variable is not found.
        """
        variable = self.workspace.var(name)
        if not variable:
            raise ValueError(f'Variable "{name}" not found in the workspace')
        return variable

    def get_obj(self, name: str) -> Any:
        """
        Retrieve an object from the workspace by name.

        Parameters
        ----------
        name : str
            Name of the object.

        Returns
        -------
        Any
            The retrieved object.

        Raises
        ------
        ValueError
            If the object is not found.
        """
        obj = self.workspace.obj(name)
        if not obj:
            raise ValueError(f'Object "{name}" not found in the workspace')
        return obj

    def get_category_observables(
        self, allow_multi: bool = False
    ) -> dict[str, Union["ROOT.RooRealVar", list["ROOT.RooRealVar"]]]:
        """
        Get observables for each category.

        Parameters
        ----------
        allow_multi : bool, optional
            Whether to allow multiple observables per category, by default False.

        Returns
        -------
        Dict[str, Union[ROOT.RooRealVar, List[ROOT.RooRealVar]]]
            Dictionary mapping category names to observable(s).

        Raises
        ------
        RuntimeError
            If a category with multiple observables is found and allow_multi is False.
        """
        result: dict[str, Union["ROOT.RooRealVar", list["ROOT.RooRealVar"]]] = {}
        category_map = self.get_category_map()
        for category in category_map:
            observables = list(category_map[category]['observables'].keys())
            if (not allow_multi) and (len(observables) > 1):
                raise RuntimeError('Multi-observable category is not supported')
            observable_vars = []
            for observable in observables:
                observable_var = self.observables.find(observable)
                if not observable_var:
                    raise RuntimeError(f'Failed to retrieve observable: "{observable}"')
                observable_vars.append(observable_var)
            result[category] = observable_vars[0] if len(observable_vars) == 1 else observable_vars
        return result

    def has_discrete_nuisance(self) -> bool:
        """Return True if discrete nuisance exists."""
        return self.discrete_nuisance.has_discrete_nuisance()

    @staticmethod
    def randomize_globs(pdf: "ROOT.RooAbsPdf", globs: "ROOT.RooArgSet", seed: int) -> None:
        """
        Randomize values of global observables (for generating pseudo-experiments).

        Parameters
        ----------
        pdf : ROOT.RooAbsPdf
            The probability density function.
        globs : ROOT.RooArgSet
            Global observables.
        seed : int
            Random seed (if >= 0, sets reproducibility).
        """
        ROOT = cached_import("ROOT")
        if seed >= 0:
            ROOT.RooRandom.randomGenerator().SetSeed(seed)
        pseudo_globs = pdf.generateSimGlobal(globs, 1)
        pdf_vars = pdf.getVariables()
        pdf_vars.assignValueOnly(pseudo_globs.get(0))

    def get_all_constraints(
        self, pdf: Optional["ROOT.RooAbsPdf"] = None, cache: bool = True
    ) -> "ROOT.RooArgSet":
        """
        Retrieve all constraints for the PDF.

        Parameters
        ----------
        pdf : Optional[ROOT.RooAbsPdf], optional
            The PDF to use; if None, self.pdf is used.
        cache : bool, optional
            Whether to use cached constraints, by default True.

        Returns
        -------
        ROOT.RooArgSet
            A set of all constraints.
        """
        ROOT = cached_import("ROOT")
        if pdf is None:
            pdf = self.pdf
        all_constraints = ROOT.RooArgSet()
        obs_str = ":".join([obs.GetName() for obs in self.observables])
        cache_name = f"CACHE_CONSTR_OF_PDF_{self.pdf.GetName()}_FOR_OBS_{obs_str}"
        constr_cache = self.workspace.set(cache_name)
        if constr_cache and cache:
            all_constraints.add(constr_cache)
        else:
            obs = self.observables.Clone()
            nuis = self.nuisance_parameters.Clone()
            all_constraints = pdf.getAllConstraints(obs, nuis, ROOT.kFALSE)
            if pdf.ClassName() == "RooSimultaneousOpt":
                extra_constraints = ROOT.RooArgSet(pdf.extraConstraints())
                for extra_constraint in extra_constraints:
                    components = extra_constraint.getComponents()
                    components.remove(extra_constraint)
                    all_constraints.add(components)
            if not constr_cache and cache:
                self.workspace.defineSet(cache_name, all_constraints)
        return all_constraints

    def unfold_constraints(
        self,
        constr_cls: Optional[list[str]] = None,
        recursion_limit: int = 50,
        strip_disconnected: bool = False
    ) -> "ROOT.RooArgSet":
        """
        Unfold constraints with given options.

        Parameters
        ----------
        constr_cls : Optional[List[str]], optional
            Constraint classes to consider.
        recursion_limit : int, optional
            Maximum recursion, by default 50.
        strip_disconnected : bool, optional
            Whether to remove disconnected constraints, by default False.

        Returns
        -------
        ROOT.RooArgSet
            Unfolded constraints.
        """
        constraints = self.get_all_constraints()
        nuisance_parameters_tmp = self.nuisance_parameters.Clone()
        unfolded_constraints = rf_ext.unfold_constraints(
            constraints,
            self.observables,
            nuisance_parameters_tmp,
            constraint_cls=constr_cls,
            recursion_limit=recursion_limit,
            strip_disconnected=strip_disconnected
        )
        return unfolded_constraints

    def pair_constraints(
        self,
        fmt: str = "list",
        to_str: bool = False,
        sort: bool = True,
        base_component: bool = False,
        constraint_type: Optional[ConstraintType] = None
    ) -> Any:
        """
        Pair constraints.

        Parameters
        ----------
        fmt : str, optional
            Format string, by default "list".
        to_str : bool, optional
            Convert output to string, by default False.
        sort : bool, optional
            Whether to sort constraints, by default True.
        base_component : bool, optional
            Whether to use base component matching, by default False.
        constraint_type : Optional[ConstraintType], optional
            Filter by constraint type, by default None.

        Returns
        -------
        Any
            Paired constraints.
        """
        ROOT = cached_import("ROOT")
        constraint_pdfs = self.unfold_constraints()
        if constraint_type is not None:
            constraint_type = ConstraintType.parse(constraint_type)
            constraint_pdfs = [
                pdf for pdf in constraint_pdfs if pdf.InheritsFrom(constraint_type.classname)
            ]
            constraint_pdfs = ROOT.RooArgSet(*constraint_pdfs)
        if base_component:
            return rf_ext.pair_constraints_base_component(
                constraint_pdfs,
                self.nuisance_parameters,
                self.global_observables,
                fmt=fmt,
                sort=sort,
                to_str=to_str
            )
        return rf_ext.pair_constraints(
            constraint_pdfs,
            self.nuisance_parameters,
            self.global_observables,
            fmt=fmt,
            sort=sort,
            to_str=to_str
        )

    def get_constrained_nuisance_parameters(
        self, fmt: str = 'list', constraint_type: Optional[ConstraintType] = None
    ) -> Any:
        """
        Get the list of constrained nuisance parameters instances.

        Parameters
        ----------
        fmt : (optional) str, default = "list"
            Output format.
        constraint_type : Optional[ConstraintType]
            Constraint type filter, by default None.

        Returns
        -------
        ROOT.RooArgSet
            Constrained nuisance parameters.
        """
        _, constrained_nuis, _ = self.pair_constraints(fmt=fmt, constraint_type=constraint_type)
        return constrained_nuis

    def get_unconstrained_nuisance_parameters(
        self, constrained_nuis: Optional["ROOT.RooArgSet"] = None
    ) -> list["ROOT.RooRealVar"]:
        """
        Get the list of unconstrained nuisance parameters instances.

        Parameters
        ----------
        constrained_nuis : Optional[ROOT.RooArgSet], optional
            Already isolated constrained nuisance parameters, by default None.

        Returns
        -------
        List[ROOT.RooArgSet]
            Unconstrained nuisance parameters.
        """
        if constrained_nuis is None:
            constrained_nuis = self.get_constrained_nuisance_parameters()
        unconstrained_nuis = list(set(self.nuisance_parameters) - set(constrained_nuis))
        return unconstrained_nuis

    def set_constrained_nuisance_parameters_to_nominal(self, set_constant: bool = False) -> None:
        """
        Set constrained nuisance parameters to their nominal values.

        Parameters
        ----------
        set_constant : bool, optional
            If True, fix the parameters as constant, by default False.
        """
        constrain_pdf, constrained_nuis, _ = self.pair_constraints(fmt="argset", sort=False)
        for pdf, nuis in zip(constrain_pdf, constrained_nuis):
            pdf_class = pdf.ClassName()
            if pdf_class in ["RooGaussian", "RooBifurGauss"]:
                nuis.setVal(0)
            elif pdf_class == "RooPoisson":
                nuis.setVal(1)
            else:
                raise RuntimeError(
                    f'constraint term "{pdf.GetName()}" has unsupported type "{pdf_class}"'
                )
        if set_constant:
            constrained_nuis.setAttribAll('Constant', True)

    def inspect_constrained_nuisance_parameter(self, nuis: "ROOT.RooArgSet", constraints: "ROOT.RooArgSet") -> tuple[float, Optional[str], float]:
        """
        Inspect a constrained nuisance parameter.

        Parameters
        ----------
        nuis :  ROOT.RooArgSet
            The nuisance parameter.
        constraints :  ROOT.RooArgSet
            Constraints to inspect against.

        Returns
        -------
        Tuple[float, Optional[str], float]
            prefit_variation, constraint_type, nuip_nom.
        """
        ROOT = cached_import("ROOT")
        nuis_name = nuis.GetName()
        self.stdout.info(f'INFO: On nuisance parameter {nuis_name}')
        nuip_nom = 0.0
        prefit_variation = 1.0
        constraint_type = None
        for constraint in constraints:
            constr_name = constraint.GetName()
            if constraint.dependsOn(nuis):
                constraint_type = 'unknown'
                for glob_obs in self.global_observables:
                    if constraint.dependsOn(glob_obs):
                        nuip_nom = glob_obs.getVal()
                        if constraint.IsA() == ROOT.RooGaussian.Class():
                            constraint_type = 'gaus'
                            old_sigma_value = 1.0
                            found_sigma = ROOT.kFALSE
                            for server in constraint.servers():
                                if (server != glob_obs) and (server != nuis):
                                    old_sigma_value = server.getVal()
                                    found_sigma = ROOT.kTRUE
                            if math.isclose(old_sigma_value, 1.0, abs_tol=0.001):
                                old_sigma_value = 1.0
                            if not found_sigma:
                                self.stdout.info(f'Sigma for pdf {constr_name} not found. Using 1.0.')
                            else:
                                self.stdout.info(f'Using {old_sigma_value} for sigma of pdf {constr_name}')
                            prefit_variation = old_sigma_value
                        elif constraint.IsA() == ROOT.RooPoisson.Class():
                            constraint_type = 'pois'
                            tau = glob_obs.getVal()
                            self.stdout.info(f'Found tau {constr_name} of pdf')
                            prefit_variation = 1. / math.sqrt(tau)
                            self.stdout.info(f'Prefit variation is {prefit_variation}')
                            nuip_nom = 1.0
                            self.stdout.info(f"Assume that {nuip_nom} is nominal value of the nuisance parameter")
        return prefit_variation, constraint_type, nuip_nom

    def set_obs_range(
        self,
        name: str,
        rmin: float,
        rmax: float,
        index: int = 0,
        categories: Optional[list[str]] = None
    ) -> None:
        obs_range = Range(rmin, rmax)
        category_map = self.get_category_map()
        if categories is None:
            categories = list(category_map)
        for category in categories:
            obs_names = list(category_map[category]['observables'])
            obs_name = obs_names[index]
            obs = self.workspace.var(obs_name)
            range_name = f'{name}_{category}'
            obs.setRange(range_name, obs_range.min, obs_range.max)
            self.stdout.info(
                f'Defined range for the observable "{obs_name}": '
                f'{range_name} [{obs_range.min}, {obs_range.max}]'
            )

    def create_blind_range(self, blind_range: list[float], categories: Optional[list[str]] = None) -> None:
        """
        Create blind ranges for observables.

        Parameters
        ----------
        blind_range : List[float]
            A list of the form [xmin, xmax].
        categories : Optional[List[str]], optional
            Categories to apply the blinding; if None, all categories are used.
        """
        if len(blind_range) != 2:
            raise ValueError("invalid format for blind range, must be list of the form [xmin, xmax]")
        range_name_SBLo = self.naming_scheme.SidebandLoRange
        range_name_Blind = self.naming_scheme.BlindRange
        range_name_SBHi = self.naming_scheme.SidebandHiRange
        padding = max([len(range_name_SBLo), len(range_name_Blind), len(range_name_SBHi)]) + 2
        blind_min, blind_max = blind_range
        category_map = self.get_category_map()
        if categories is None:
            categories = list(category_map)
        for category in categories:
            obs_name = list(category_map[category]['observables'])[0]
            obs = self.workspace.var(obs_name)
            obs_range = obs.getRange()
            obs_min = obs_range.first
            obs_max = obs_range.second
            if (blind_max <= blind_min) or (blind_max > obs_max) or (blind_min < obs_min):
                raise ValueError(f"invalid blinding range provided: min={blind_min}, max={blind_max}")
            _range_name_SBLo = f"{range_name_SBLo}_{category}"
            _range_name_Blind = f"{range_name_Blind}_{category}"
            _range_name_SBHi = f"{range_name_SBHi}_{category}"
            obs.setRange(_range_name_SBLo, obs_min, blind_min)
            obs.setRange(_range_name_Blind, blind_min, blind_max)
            obs.setRange(_range_name_SBHi, blind_max, obs_max)
            cat_padding = padding + len(category)
            self.stdout.info(f"The following ranges are defined for the observable \"{obs_name}\"")
            self.stdout.info(f"\t{_range_name_SBLo.ljust(cat_padding)}: [{obs_min}, {blind_min}]", bare=True)
            self.stdout.info(f"\t{_range_name_Blind.ljust(cat_padding)}: [{blind_min}, {blind_max}]", bare=True)
            self.stdout.info(f"\t{_range_name_SBHi.ljust(cat_padding)}: [{blind_max}, {obs_max}]", bare=True)
        return None

    def get_sideband_range_name(self) -> str:
        """
        Get sideband range name to be used in RooAbsPdf.createNLL(..., Range(<range_name>)).

        Returns
        -------
        str
            Comma-separated sideband range names.
        """
        return f"{self.naming_scheme.SidebandLoRange},{self.naming_scheme.SidebandHiRange}"

    def get_blind_range_name(self) -> str:
        """
        Get blind range name that are excluded from the fit range of the observable.

        Returns
        -------
        str
            Blind range name.
        """
        return self.naming_scheme.BlindRange

    def get_blind_range(self) -> dict[str, list[float]]:
        """
        Get the blind ranges for observables in each category.

        Returns
        -------
        Dict[str, List[float]]
            Dictionary mapping observable names to blind range [min, max].
        """
        category_map = self.get_category_map()
        blind_range_name = self.get_blind_range_name()
        blind_range: dict[str, list[float]] = {}
        for category in category_map:
            obs_name = category_map[category]['observable']
            obs = self.workspace.var(obs_name)
            _blind_range_name = f"{blind_range_name}_{category}"
            dummy_range = obs.getRange(_blind_range_name)
            dummy_min = dummy_range.first
            dummy_max = dummy_range.second
            obs_range = obs.getRange()
            obs_min = obs_range.first
            obs_max = obs_range.second
            if (dummy_min == obs_min) and (dummy_max == obs_max):
                continue
            blind_range[obs_name] = [dummy_min, dummy_max]
        return blind_range

    def remove_blind_range(self, categories: Optional[list[str]] = None) -> None:
        """
        Remove blinding ranges from the observables.

        Parameters
        ----------
        categories : Optional[List[str]], optional
            Categories to remove blinding from; if None, all categories are used.
        """
        category_map = self.get_category_map()
        if categories is None:
            categories = list(category_map)
        range_name_SBLo = self.naming_scheme.SidebandLoRange
        range_name_Blind = self.naming_scheme.BlindRange
        range_name_SBHi = self.naming_scheme.SidebandHiRange
        blind_range = self.get_blind_range()
        for category in categories:
            obs_name = category_map[category]['observable']
            if obs_name not in blind_range:
                continue
            obs = self.workspace.var(obs_name)
            obs_range = obs.getRange()
            obs_min = obs_range.first
            obs_max = obs_range.second
            obs.setRange(range_name_SBLo, obs_min, obs_max)
            obs.setRange(range_name_Blind, obs_min, obs_max)
            obs.setRange(range_name_SBHi, obs_min, obs_max)
            self.stdout.info(
                f"The following ranges are removed from the observable \"{obs_name}\":"
            )
            self.stdout.info(f"\t{range_name_SBLo}, {range_name_Blind}, {range_name_SBHi}", bare=True)

    def get_poi(
        self,
        expr: Optional[Union[str, list[str], "ROOT.RooRealVar", "ROOT.RooArgSet"]] = None,
        strict: bool = False
    ) -> Union["ROOT.RooRealVar", "ROOT.RooArgSet"]:
        """
        Get POI variable(s) by name.

        Parameters
        ----------
        expr : Optional[Union[str, List[str], ROOT.RooRealVar, ROOT.RooArgSet]], optional
            Expression for the POI(s). If None, the first POI defined in the model config is returned.
        strict : bool, optional
            Require the variable to be defined in the POI list; otherwise, raise an error.

        Returns
        -------
        ROOT.RooRealVar or ROOT.RooArgSet
            The POI or POIs.
        """
        ROOT = cached_import("ROOT")
        if expr is None:
            poi = self.pois.first()
            self.stdout.info(
                f'POI name not specified. The first POI "{poi.GetName()}" is used by default.'
            )
            return poi
        single_poi = False
        if isinstance(expr, str):
            poi_names = [expr]
            single_poi = True
        elif isinstance(expr, ROOT.RooRealVar):
            poi_names = [expr.GetName()]
            single_poi = True
        elif isinstance(expr, ROOT.RooArgSet):
            poi_names = [arg.GetName() for arg in expr]
        else:
            poi_names = list(expr)
        pois = ROOT.RooArgSet()
        for name in poi_names:
            poi = self.workspace.var(name)
            if not poi:
                raise RuntimeError(f'workspace does not contain the variable "{name}"')
            if strict and (poi not in self.pois):
                raise RuntimeError(f'workspace variable "{name}" is not part of the POIs')
            pois.add(poi)
        if single_poi:
            return pois.first()
        return pois

    def match_globs(self) -> None:
        """
        Match the values of nuisance parameters and the corresponding global observables.
        """
        _, components, globs = self.pair_constraints(fmt="argset", base_component=True, sort=True)
        for component, glob in zip(components, globs):
            glob.setVal(component.getVal())
            self.stdout.debug(f"set glob {glob.GetName()} to val {glob.getVal()}")

    def generate_asimov(
        self,
        poi_name: Optional[str] = None,
        poi_val: Optional[float] = None,
        poi_profile: Optional[float] = None,
        do_fit: bool = True,
        modify_globs: bool = True,
        do_import: bool = True,
        overwrite: bool = False,
        remove_non_positive_bins: bool = False,
        asimov_name: Optional[str] = None,
        asimov_snapshot: Optional[str] = None,
        channel_asimov_name: Optional[str] = None,
        dataset: Optional["ROOT.RooDataSet"] = None,
        constraint_option: int = 0,
        restore_states: Union[int, RestoreState] = RestoreState.ALL_VAR,
        minimizer_options: Optional[dict] = None,
        nll_options: Optional[Union[dict, list]] = None,
        snapshot_names: Optional[dict] = None,
        method: str = "baseline"
    ) -> "ROOT.RooDataSet":
        """
            Generate an Asimov dataset for the current model.

            Note:
                Nominal (initial values) snapshots of nuisance parameters and global are saved
                as "nominalNuis" and "nominalGlobs" if not already exist. Conditional snapshots
                are saved as "conditionalNuis_{mu}" and "conditionalGlobs_{mu}" irrespective of
                whether nuisance parameter profiling is performed and whether conditional mle
                is used for the profiling. This is to facilitate the use case of Asymptotic limit
                calculation. The names of these snapshots can be customized via the
                `snapshot_names` option.

            Arguments:
                poi_name: (optional) str, list of str
                    Name of the POI whose value will be changed during Asimov dataset generation.
                    A list of names can be given to retrieve multiple POIs.
                    If None, the first POI defined in the model config will be used.
                poi_val: (Optional) float, list of float
                    Generate asimov dataset with POI(s) set to the specified value(s). If None, POI(s) will be kept
                    at the post-fit value(s) if a fit is performed or the pre-fit value otherwise.
                poi_profile: (Optional) float, list of float
                    Perform nuisance parameter profiling with POI(s) set to the specified value(s).
                    This option is only effective if do_fit is set to True.
                    If None, POI(s) is set floating  (i.e. unconditional maximum likelihood estimate).
                do_fit: bool, default=True
                    Perform nuisance parameter profiling with a fit to the given dataset.
                modify_globs: bool, default=True
                    Match the values of nuisance parameters and the corresponding global observables when
                    generating the asimov data. This is important for making sure the asimov data has the
                    (conditional) minimum NLL.
                constraint_option: int, default=0
                    Customize the target of nuisance parameters involved in the profiling.
                    Case 0: All nuisance parameters are allowed to float;
                    Case 1: Constrained nuisance parameters are fixed to 0. Unconstrained nuisance
                            parameters are allowed to float.
                restore_states: int or RestoreState, default = RestoreState.ALL_VAR
                    Restore variable states at the end of asimov data generation.
                    Case 0 or RestoreState.ALL_VAR : All variable states will be restored.
                    Case 1 or RestoreState.GLOBS_ONLY : Only global observable states will be restored.
                    Case 2 OR RestoreState.NONE : All variable states are left as is.
                do_import: bool, default=True
                    Import the generated asimov data to the current workspace.
                overwrite: bool, default=False
                    Overwrite existing dataset with the same name. The original dataset will be renamed.
                asimov_name: (Optional) str
                    Name of the generated asimov dataset. If None, defaults to "asimovData_{mu}" where
                    `{mu}` will be replaced by the value of `poi_val`. Other keywords are: `{mu_cond}`
                    which is the value of `poi_profile`. If multiple POIs are defined, `{mu}`
                    will be replaced by `<poi_name_i>_<mu_i>_<poi_name_j>_<mu_j>...` and similarly for
                    `{mu_cond}`
                asimov_snapshot: (Optional) str
                    Name of the snapshot taken right after asimov data generation. If None, no snapshot
                    will be saved.
                dataset: (Optional) ROOT.RooDataSet
                    Dataset based on which the negative log likelihood (NLL) is created for nuisance parameter
                    profiling. If None, default to self.data.
                minimizer_options: (Optional) dict
                    Options for minimization during nuisance parameter profiling. If None, defaults to
                    ExtendedMinimizer._DEFAULT_MINIMIZER_OPTION_
                nll_options: (Optional) dict, list
                    Options for NLL creation during nuisance parameter profiling. If None, defaults to
                    ExtendedMinimizer._DEFAULT_NLL_OPTION_
                snapshot_names: (Optional) dict
                    A dictionary containing a map of the snapshot type and the snapshot names. The default
                    namings are stored in self.naming_scheme
                method: str, default = "baseline"
                    Method for generating asimov dataset from main pdf (Choose between "baseline" and "legacy").

        Returns
        -------
        ROOT.RooDataSet
            The generated Asimov dataset.
        """
        ROOT = cached_import("ROOT")
        ws = self.workspace
        all_globs = self.global_observables
        all_nuis = self.nuisance_parameters

        namings = self.naming_scheme.copy()
        if snapshot_names is not None:
            namings.update(**snapshot_names)
        if asimov_name is not None:
            namings.ConditionalAsimov = asimov_name
            namings.NominalAsimov = asimov_name
        if channel_asimov_name is not None:
            namings.ChannelAsimov = channel_asimov_name

        if poi_name is None:
            poi_set = None
        else:
            poi_set = self.get_poi(poi_name)

        poi_const_state: dict[Any, bool] = {}
        if poi_set is not None:
            if isinstance(poi_set, ROOT.RooRealVar):
                poi_const_state[poi_set] = poi_set.isConstant()
            else:
                for poi in poi_set:
                    poi_const_state[poi] = poi.isConstant()

        mutable_vars = self.get_variables(WSArgument.MUTABLE)
        self.save_snapshot(namings.NominalVars, mutable_vars)
        if not ws.getSnapshot(namings.NominalGlobs):
            self.save_snapshot(namings.NominalGlobs, all_globs)
        if not ws.getSnapshot(namings.NominalNuis):
            self.save_snapshot(namings.NominalNuis, all_nuis)

        if do_fit:
            if dataset is None:
                dataset = self.data
            if self.minimizer is None:
                minimizer = self.minimizer_cls(
                    pdf=self.pdf,
                    data=dataset,
                    minimizer_options=minimizer_options
                )
                if constraint_option == 0:
                    pass
                elif constraint_option == 1:
                    self.set_constrained_nuisance_parameters_to_nominal()
                else:
                    raise ValueError(f"unsupported constraint option: {constraint_option}")
                if isinstance(nll_options, dict):
                    minimizer.configure_nll(**nll_options)
                elif isinstance(nll_options, list):
                    minimizer.set_nll_commands(nll_options)
                else:
                    raise ValueError("unsupported nll options format")
            else:
                self.minimizer.set_pdf(self.pdf)
                self.minimizer.set_data(dataset)
                minimizer = self.minimizer

            if poi_set is not None:
                self.minimizer.set_poi(poi_set)
                uncond_fit = poi_profile is None
                poi_profile = RooParamSetupParser.parse(poi_set, poi_profile, fill_missing=True)
                if uncond_fit:
                    self.set_parameters(poi_profile, poi_set, mode=SetValueMode.FREE)
                else:
                    self.set_parameters(poi_profile, poi_set, mode=SetValueMode.FIX)
            status = minimizer.minimize()
            self.last_fit_status = status
        else:
            poi_profile = RooParamSetupParser.parse(poi_set, poi_profile, fill_missing=True)

        if poi_set is not None:
            poi_val = RooParamSetupParser.parse(poi_set, poi_val)
            self.set_parameters(poi_val, poi_set)

        for poi, const_state in poi_const_state.items():
            poi.setConstant(const_state)

        if modify_globs:
            self.match_globs()

        def format_mu_str(poi_setup: Any) -> str:
            npoi = len(poi_setup)
            assert npoi > 0
            if npoi == 1:
                return pretty_value(list(poi_setup.values())[0])
            components = []
            for poi_name, value in poi_setup.items():
                components.append(f"{poi_name}_{pretty_value(value)}")
            return "_".join(components)

        if poi_set is not None:
            if do_fit:
                self.save_snapshot(
                    namings.ConditionalGlobs.format(mu=format_mu_str(poi_profile)),
                    all_globs
                )
                self.save_snapshot(
                    namings.ConditionalNuis.format(mu=format_mu_str(poi_profile)),
                    all_nuis
                )
            else:
                self.save_snapshot(
                    namings.ConditionalGlobs.format(mu=format_mu_str(poi_val)),
                    all_globs
                )
                self.save_snapshot(
                    namings.ConditionalNuis.format(mu=format_mu_str(poi_val)),
                    all_nuis
                )
            asimov_data_name = namings.ConditionalAsimov.format(
                mu=format_mu_str(poi_val),
                mu_cond=format_mu_str(poi_profile)
            )
        else:
            asimov_data_name = namings.NominalAsimov

        weight_name = self.naming_scheme.Weight
        with switch_verbosity(RooAbsPdf.stdout, self.stdout.verbosity):
            asimov_data = RooAbsPdf.get_asimov_dataset(
                self.pdf,
                self.observables,
                weight_name=weight_name,
                dataset_name=asimov_data_name,
                method=method,
                remove_non_positive_bins=remove_non_positive_bins,
            )

        if do_import:
            if ws.data(asimov_data_name):
                if overwrite:
                    replaced_name = f"{asimov_data_name}_{unique_string()}"
                    self.rename_dataset({asimov_data_name : replaced_name})
                    self._deprecated_datasets.add(replaced_name)
                else:
                    self.stdout.warning(
                        f"Dataset with name {asimov_data_name} already exists in the workspace. "
                        "The newly generated dataset will not overwrite the original dataset. "
                        "Use `overwrite=True` to bypass this restriction."
                    )
            ws.Import(asimov_data)
            self.stdout.info(f'Generated Asimov Dataset "{asimov_data_name}" with {method} method')

        if asimov_snapshot is not None:
            snapshot_name = asimov_snapshot.format(
                mu=format_mu_str(poi_val),
                mu_cond=format_mu_str(poi_profile)
            )
            self.save_snapshot(snapshot_name, mutable_vars)

        restore_states = RestoreState.parse(restore_states)
        if restore_states == RestoreState.ALL_VAR:
            self.load_snapshot(namings.NominalVars)
        elif restore_states == RestoreState.GLOBS_ONLY:
            self.load_snapshot(namings.NominalGlobs)
        elif restore_states == RestoreState.NONE:
            pass
        else:
            raise ValueError(f'Unsupported restore state option "{restore_states}"')

        return asimov_data

    def generate_observed_toys(
        self,
        dataset: Optional["ROOT.RooDataSet"] = None,
        n_toys: int = 1,
        seed: Optional[int] = None,
        event_seed: Optional[dict] = None,
        add_ghost: bool = True,
        do_import: bool = True,
        name: str = "toyObsData_{index}"
    ) -> list["ROOT.RooDataSet"]:
        """
        Generate observed toy datasets.

        Parameters
        ----------
        dataset : Optional[ROOT.RooDataSet], optional
            The dataset to use; if None, self.data is used.
        n_toys : int, optional
            Number of toy datasets to generate, by default 1.
        seed : Optional[int], optional
            Seed for randomization.
        event_seed : Optional[Dict], optional
            Event seeds.
        add_ghost : bool, optional
            Whether to add ghost events, by default True.
        do_import : bool, optional
            Whether to import the toy into the workspace, by default True.
        name : str, optional
            Name format for the toy datasets.

        Returns
        -------
        List[ROOT.RooDataSet]
            List of generated toy datasets.
        """
        if dataset is None:
            dataset = self.data
        interface = RooDataSet(dataset)
        generator = interface.generate_toy_dataset(
            n_toys, seed=seed, add_ghost=add_ghost, event_seed=event_seed, name_fmt=name
        )
        toys = []
        for toy in generator:
            if do_import:
                self.workspace.Import(toy)
            toys.append(toy)
        return toys

    def generate_toys(
        self,
        n_toys: int = 1,
        seed: Union[int, list[int]] = 0,
        binned: bool = True,
        randomize_globs: bool = True,
        do_import: bool = True,
        name: str = "toyData_{index}_seed_{seed}"
    ) -> list["ROOT.RooDataSet"]:
        """
        Generate toy datasets.

        Parameters
        ----------
        n_toys : int, optional
            Number of toy datasets, by default 1.
        seed : Union[int, List[int]], optional
            Seed(s) for randomization; if not 0, must be a list of length n_toys.
        binned : bool, optional
            Whether to generate binned datasets, by default True.
        randomize_globs : bool, optional
            Whether to randomize global observables, by default True.
        do_import : bool, optional
            Whether to import the toy into the workspace, by default True.
        name : str, optional
            Name format for the toy datasets.

        Returns
        -------
        List[ROOT.RooDataSet]
            List of generated toy datasets.
        """
        ROOT = cached_import("ROOT")
        if n_toys > 1:
            if seed == 0:
                seeds = [0] * n_toys
            elif (not isinstance(seed, (list, np.ndarray, range))) or (len(seed) != n_toys):
                raise ValueError("seed must be a list of size n_toys if seed != 0")
            else:
                seeds = seed
        else:
            seeds = [seed] if isinstance(seed, int) else list(seed)

        ws = self.workspace
        self.workspace.saveSnapshot("tmp", self.workspace.allVars())

        if binned:
            if self.pdf.InheritsFrom("RooSimultaneous"):
                index_cat = self.pdf.indexCat()
                for cat in index_cat:
                    pdf_i = self.pdf.getPdf(cat.first)
                    pdf_i.setAttribute("GenerateToys::Binned")
            else:
                self.pdf.setAttribute("GenerateToys::Binned")

        toys = []
        args = [self.observables, ROOT.RooFit.Extended(), ROOT.RooFit.AutoBinned(True)]
        if binned:
            args.append(ROOT.RooFit.GenBinned("GenerateToys::Binned"))

        for i in range(n_toys):
            if randomize_globs:
                self.randomize_globs(self.pdf, self.global_observables, seeds[i])
            toy = self.pdf.generate(*args)
            toy_name = name.format(seed=seeds[i], index=i)
            toy.SetName(toy_name)
            if do_import:
                if ws.data(toy_name):
                    raise RuntimeError(f"attempt to overwrite existing dataset `{toy_name}`")
                getattr(ws, "import")(toy)
                self.stdout.info(f'Generated toy dataset "{toy_name}"')
            toys.append(toy)

        ws.loadSnapshot("tmp")
        return toys

    def save(
        self,
        filename: str,
        recreate: bool = True,
        rebuild: bool = True,
        float_all_nuis: bool = False,
        remove_fixed_nuis: bool = False,
        keep_snapshots: Optional[list[str]] = None,
        keep_datasets: Optional[list[str]] = None
    ) -> None:
        """
        Save the current workspace as a ROOT file.

        Parameters
        ----------
        filename : str
            Name of the output ROOT file.
        recreate : bool, optional
            Recreate the output file if exists, by default True.
        rebuild : bool, optional
            Rebuild the workspace from scratch, by default True.
        keep_snapshots : Optional[List[str]], optional
            Snapshots to keep. If None, all snapshots are kept.
        keep_datasets : Optional[List[str]], optional
            Datasets to keep. If None, all datasets are kept.
        """
        if rebuild:
            from quickstats.components.workspaces import XMLWSModifier
            config = {"data_name": None}
            if keep_snapshots is not None:
                config["snapshot_list"] = keep_snapshots
            else:
                # getSnapshots needs ROOT 6.26; the warning branch serves older ROOT,
                # below ROOT_MIN_VERSION.
                if (quickstats.root_version >= (6, 26, 0)):
                    config["snapshot_list"] = [i.GetName() for i in self.workspace.getSnapshots()]
                else:
                    self.stdout.warning(
                        "Saving of snapshots not supported with ROOT version < 6.26.0. "
                        "No snapshots will be saved in the rebuilt workspace."
                    )
                    config["snapshot_list"] = []

            if keep_datasets is not None:
                config["dataset_list"] = keep_datasets
            elif len(self._deprecated_datasets):
                config["dataset_list"] = [d.GetName() for d in self.workspace.allData()
                                          if d.GetName() not in self._deprecated_datasets]

            modifier = XMLWSModifier(config, verbosity="WARNING")
            modifier.create_modified_workspace(
                self.workspace,
                filename,
                import_class_code=False,
                float_all_nuis=float_all_nuis,
                remove_fixed_nuis=remove_fixed_nuis,
                recreate=recreate
            )
        else:
            self.workspace.writeToFile(filename, recreate)

    @semistaticmethod
    def load_ws(
        self, filename: str, ws_name: Optional[str] = None, mc_name: Optional[str] = None
    ) -> tuple[str, "ROOT.RooWorkspace", "ROOT.RooStats.ModelConfig"]:
        """
        Load a workspace from a ROOT file.

        Parameters
        ----------
        filename : str
            Name of the ROOT file.
        ws_name : Optional[str], optional
            Workspace name, by default None.
        mc_name : Optional[str], optional
            Model config name, by default None.

        Returns
        -------
        Tuple[str, ROOT.RooWorkspace, ROOT.RooStats.ModelConfig]
            Tuple of (file, workspace, model_config).

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        RuntimeError
            If loading the workspace or model config fails.
        """
        ROOT = cached_import("ROOT")
        if not os.path.exists(filename):
            raise FileNotFoundError(f'workspace file {filename} does not exist')
        file = ROOT.TFile(filename)
        if not file:
            raise RuntimeError(f"Something went wrong while loading the root file: {filename}")
        if ws_name is None:
            ws_names = [
                i.GetName() for i in file.GetListOfKeys() if i.GetClassName() == 'RooWorkspace'
            ]
            if not ws_names:
                raise RuntimeError(f"No workspaces found in the root file: {filename}")
            if len(ws_names) > 1:
                self.stdout.warning(
                    "Found multiple workspace instances from the root file: {}. Available workspaces"
                    " are \"{}\". Will choose the first one by default".format(filename, ','.join(ws_names))
                )
            ws_name = ws_names[0]
        ws = file.Get(ws_name)
        if not ws:
            raise RuntimeError(f'Failed to load workspace: "{ws_name}"')
        if mc_name is None:
            mc_names = [
                i.GetName() for i in ws.allGenericObjects() if 'ModelConfig' in i.ClassName()
            ]
            if not mc_names:
                raise RuntimeError(f"no ModelConfig object found in the workspace: {ws_name}")
            if len(mc_names) > 1:
                self.stdout.warning(
                    "Found multiple ModelConfig instances from the workspace: {}. Available ModelConfigs are \"{}\". "
                    "Will choose the first one by default".format(ws_name, ','.join(mc_names))
                )
            mc_name = mc_names[0]
        mc = ws.obj(mc_name)
        if not mc:
            raise RuntimeError(f'failed to load model config "{mc_name}"')
        return file, ws, mc

    def get_category_map(self, pdf: Optional["ROOT.RooAbsPdf"] = None) -> dict[str, "ROOT.RooAbsPdf"]:
        """
        Get a mapping of categories to their associated properties.

        Parameters
        ----------
        pdf : Optional[ROOT.RooAbsPdf], optional
            The PDF to use; if None, self.pdf is used.

        Returns
        -------
        Dict[str, ROOT.RooAbsPdf]
            Dictionary with category mapping.

        Raises
        ------
        ValueError
            If the provided PDF is not a simultaneous PDF.
        """
        ROOT = cached_import("ROOT")
        if pdf is None:
            pdf = self.pdf
        if not isinstance(pdf, ROOT.RooSimultaneous):
            raise ValueError("input pdf is not a simultaneous pdf")
        category_map: dict[str, "ROOT.RooAbsPdf"] = {}
        index_cat = pdf.indexCat()
        for cat_data in index_cat:
            cat_label = cat_data.first
            cat_index = cat_data.second
            pdf_cat = pdf.getPdf(cat_label)
            observables = pdf_cat.getObservables(self.observables)
            category_map[cat_label] = {
                'index': cat_index,
                'pdf': pdf_cat.GetName(),
                'observables': {}
            }
            for observable in observables:
                obs_name = observable.GetName()
                bin_range = observable.getRange()
                category_map[cat_label]['observables'][obs_name] = {
                    'bin_range': (bin_range.first, bin_range.second),
                    'bins': observable.getBins()
                }
        return category_map

    def get_categories(self) -> list[str]:
        """Return a list of category names."""
        return list(self.get_category_map())

    def _get_new_binnings(self, bins: Optional[Union[dict, int]] = None) -> dict[str, Any]:
        """
        Compute new binnings for categories.

        Parameters
        ----------
        bins : Optional[Union[Dict, int]], optional
            New binning configuration.

        Returns
        -------
        Dict[str, Any]
            New binnings.
        """
        category_map = self.get_category_map()
        binnings: dict[str, Any] = {}
        for category in category_map:
            if len(category_map[category]['observables']) > 1:
                raise RuntimeError('rebinning of multi-observable category is not supported')
            orig_binnings = next(iter(category_map[category]['observables'].values()))
            binnings[category] = {}
            bin_range = orig_binnings['bin_range']
            if bins is None:
                _bins = orig_binnings['bins']
            elif isinstance(bins, dict):
                _bins = bins.get(category, None)
                if _bins is None:
                    raise RuntimeError(f"binning not specified for the category \"{category}\"")
            elif isinstance(bins, int):
                _bins = bins
            else:
                raise RuntimeError(f"invalid binning format: {bins}")
            bin_width = round((bin_range[1] - bin_range[0]) / _bins, 8)
            binnings[category]['bin_range'] = bin_range
            binnings[category]['bins'] = _bins
            binnings[category]['bin_width'] = bin_width
        return binnings

    def get_category_pdf_distribution(
        self,
        category: str,
        nbins: Optional[int] = None,
        bin_range: Optional[tuple[float]] = None,
        scale_by_expected: bool = True,
        scale_factor: float = 1.0
    ) -> Any:
        """
        Get the PDF distribution for a specific category.

        Parameters
        ----------
        category : str
            Category name.
        nbins : Optional[int], optional
            Number of bins.
        bin_range : Optional[Tuple[float]], optional
            Range for binning.
        scale_by_expected : bool
            If True and the pdf is extended, multiply all bin
            contents by the expected number of events within the
            binning range.
        scale_factor : float, optional
            Weight scale factor. Defaults to 1.

        Returns
        -------
        Any
            Distribution for the given category.
        """
        pdf_cat = self.pdf.getPdf(category)
        distribution = RooAbsPdf.get_distribution_1d(
            pdf_cat, self.observables, nbins=nbins, bin_range=bin_range, scale_factor=scale_factor
        )
        return distribution

    def get_category_pdf_distributions(
        self,
        categories: Optional[list[str]] = None,
        nbins: Optional[Union[dict[str, int], int]] = None,
        bin_range: Optional[Union[dict[str, tuple[float]], tuple[float]]] = None,
        scale_by_expected: bool = True,
        scale_factors: Union[float, dict[str, float]] = 1.0,
        merge: bool = False
    ) -> Any:
        """
        Get the PDF distributions for multiple categories.

        Parameters
        ----------
        categories : Optional[List[str]], optional
            List of category names.
        nbins : Optional[Union[Dict[str, int], int]], optional
            Number of bins per category.
        bin_range : Optional[Union[Dict[str, Tuple[float]], Tuple[float]]], optional
            Binning range per category.
        scale_by_expected : bool
            If True and the pdf is extended, multiply all bin
            contents by the expected number of events within the
            binning range.
        scale_factors : Optional[Union[float, Dict[str, float]]], optional
            Weight scales per category or for all categories. Defaults to 1.
        merge : bool, optional
            Whether to merge distributions, by default False.

        Returns
        -------
        Any
            PDF distributions.

        Raises
        ------
        ValueError
            If merge is True and categories is an empty list.
        """
        if categories is None:
            categories = list(self.get_category_map())
        if not isinstance(scale_factors, dict):
            scale_factors = {category: scale_factors for category in categories}
        if not isinstance(nbins, dict):
            nbins = {category: nbins for category in categories}
        if not isinstance(bin_range, dict):
            bin_range = {category: bin_range for category in categories}
        distributions: dict[str, Any] = {}
        for category in categories:
            scale_factor = scale_factors.get(category, 1.0)
            if scale_factor is None:
                scale_factor = 1.0
            nbins_cat = nbins.get(category, None)
            bin_range_cat = bin_range.get(category, None)
            distributions[category] = self.get_category_pdf_distribution(
                category=category,
                nbins=nbins_cat,
                bin_range=bin_range_cat,
                scale_by_expected=scale_by_expected,
                scale_factor=scale_factor
            )
        if merge:
            return RooDataSet._get_merged_distribution(distributions)
        return distributions

    def _parse_dataset(self, dataset:Optional[Union[str, "ROOT.RooDataSet"]]=None):
        ROOT = cached_import("ROOT")
        if dataset is None:
            dataset = self.data
        elif isinstance(dataset, str):
            dataset_name = dataset
            dataset = self.workspace.data(dataset_name)
            if not dataset:
                raise ValueError(f'Workspace does not contain the dataset "{dataset_name}"')
        if not isinstance(dataset, ROOT.RooDataSet):
            raise ValueError(f"invalid dataset format: {dataset}")
        return dataset

    def get_category_dataset_distribution(self, category:str,
                                          dataset:Optional[Union[str, "ROOT.RooDataSet"]]=None,
                                          remove_ghost:bool=True,
                                          nbins:Optional[int]=None,
                                          bin_range:Optional[tuple[float]]=None,
                                          weight_scale:Optional[float]=None):
        distributions = self.get_category_dataset_distributions([category],
                                                                dataset=dataset,
                                                                remove_ghost=remove_ghost,
                                                                nbins=nbins,
                                                                bin_range=bin_range,
                                                                weight_scales=weight_scale)
        return distributions[category]

    def get_category_dataset_distributions(self, categories:Optional[list[str]]=None,
                                           dataset:Optional[Union[str, "ROOT.RooDataSet"]]=None,
                                           remove_ghost:bool=True,
                                           nbins:Optional[Union[dict[str, int], int]]=None,
                                           bin_range:Optional[Union[dict[str, tuple[float]], tuple[float]]]=None,
                                           weight_scales:Optional[Union[float, dict[str, float]]]=None,
                                           merge:bool=False):
        if categories is None:
            categories = list(self.get_category_map())
        dataset = self._parse_dataset(dataset)
        rds = RooDataSet(dataset)
        distributions = rds.get_category_distributions(categories=categories,
                                                       nbins=nbins,
                                                       bin_range=bin_range,
                                                       include_error=True,
                                                       weight_scales=weight_scales,
                                                       remove_ghost=remove_ghost,
                                                       merge=merge)
        return distributions

    def get_collected_distributions(
        self,
        categories: Optional[list[str]] = None,
        current_distribution: bool = True,
        datasets: Optional[Union[list[str], list["ROOT.RooDataSet"]]] = None,
        snapshots: Optional[list[str]] = None,
        nbins: Optional[Union[dict[str, int], int]] = None,
        nbins_pdf: Optional[Union[dict[str, int], int]] = None,
        bin_range: Optional[Union[dict[str, tuple[float]], tuple[float]]] = None,
        remove_ghost: bool = True,
        merge: bool = False
    ) -> dict[str, Any]:
        """
        Collect distributions from datasets and snapshots.

        Parameters
        ----------
        categories : Optional[List[str]], optional
            List of category names.
        current_distribution : bool, optional
            Whether to include the current distribution, by default True.
        datasets : Optional[Union[List[str], List[ROOT.RooDataSet]]], optional
            List of dataset names or objects.
        snapshots : Optional[List[str]], optional
            List of snapshot names.
        nbins : Optional[Union[Dict[str, int], int]], optional
            Binning for datasets.
        nbins_pdf : Optional[Union[Dict[str, int], int]], optional
            Binning for PDF distributions.
        bin_range : Optional[Union[Dict[str, Tuple[float]], Tuple[float]]], optional
            Binning range.
        remove_ghost : bool, optional
            Whether to remove ghost events, by default True.
        merge : bool, optional
            Whether to merge distributions, by default False.

        Returns
        -------
        Dict[str, Any]
            Collected distributions.
        """
        if categories is None:
            categories = list(self.get_category_map())
        collected_distributions: dict[str, Any] = {"merged": {}} if merge else {category: {} for category in categories}
        if datasets is None:
            datasets = []
        for dataset in datasets:
            dataset = self._parse_dataset(dataset)
            dataset_name = dataset.GetName()
            distributions = self.get_category_dataset_distributions(
                categories, dataset=dataset, remove_ghost=remove_ghost,
                nbins=nbins, bin_range=bin_range, weight_scales=None, merge=merge
            )
            if merge:
                distributions = {"merged": distributions}
            for category in distributions:
                collected_distributions[category][dataset_name] = distributions[category]
        if snapshots is None:
            snapshots = []
        if "tmp" in snapshots:
            raise ValueError('The "tmp" snapshot is reserved. Please use another name.')
        self.workspace.saveSnapshot("tmp", self.workspace.allVars())
        if current_distribution:
            snapshots = ["tmp"] + snapshots
        for snapshot in snapshots:
            try:
                exist = self.workspace.loadSnapshot(snapshot)
                if not exist:
                    raise RuntimeError(f'Snapshot "{snapshot}" not found in workspace')
                distributions_main = self.get_category_pdf_distributions(
                    categories, nbins=nbins_pdf, bin_range=bin_range, merge=merge
                )
                if merge:
                    distributions_main = {"merged": distributions_main}
                if nbins == nbins_pdf:
                    distributions_alt = distributions_main
                else:
                    distributions_alt = self.get_category_pdf_distributions(
                        categories, nbins=nbins, bin_range=bin_range, merge=merge
                    )
                    if merge:
                        distributions_alt = {"merged": distributions_alt}
                key = "current" if snapshot == "tmp" else snapshot
                for category, distribution in distributions_main.items():
                    collected_distributions[category][key] = distribution
                for category, distribution in distributions_alt.items():
                    collected_distributions[category][f"{key}_binned"] = distribution
            finally:
                self.workspace.loadSnapshot("tmp")
        return collected_distributions

    def get_collected_histograms(
        self,
        categories: Optional[list[str]] = None,
        current_distribution: bool = True,
        datasets: Optional[Union[list[str], list["ROOT.RooDataSet"]]] = None,
        snapshots: Optional[list[str]] = None,
        nbins: Optional[Union[dict[str, int], int]] = None,
        nbins_pdf: Optional[Union[dict[str, int], int]] = None,
        bin_range: Optional[Union[dict[str, tuple[float]], tuple[float]]] = None,
        remove_ghost: bool = True,
        merge: bool = False
    ) -> dict[str, Any]:
        """
        Convert collected distributions into histograms.

        Parameters
        ----------
        categories : Optional[List[str]], optional
            Categories to process.
        current_distribution : bool, optional
            Whether to include the current distribution, by default True.
        datasets : Optional[Union[List[str], List[ROOT.RooDataSet]]], optional
            Datasets to use.
        snapshots : Optional[List[str]], optional
            Snapshots to include.
        nbins : Optional[Union[Dict[str, int], int]], optional
            Binning for distributions.
        nbins_pdf : Optional[Union[Dict[str, int], int]], optional
            Binning for PDF distributions.
        bin_range : Optional[Union[Dict[str, Tuple[float]], Tuple[float]]], optional
            Range for binning.
        remove_ghost : bool, optional
            Whether to remove ghost events, by default True.
        merge : bool, optional
            Whether to merge distributions, by default False.

        Returns
        -------
        Dict[str, Any]
            Dictionary of histograms by category.
        """
        collected_distributions = self.get_collected_distributions(
            categories=categories,
            current_distribution=current_distribution,
            datasets=datasets,
            snapshots=snapshots,
            nbins=nbins,
            nbins_pdf=nbins_pdf,
            bin_range=bin_range,
            remove_ghost=remove_ghost,
            merge=merge
        )
        ghost_weight = None if remove_ghost else histogram_config.ghost_weight
        pdf_targets = []
        if current_distribution:
            pdf_targets.append('current')
        if snapshots:
            pdf_targets.extend(snapshots)
        collected_histograms: dict[str, Any] = {}
        for category, distributions in collected_distributions.items():
            if not distributions:
                continue
            histograms = {}
            for key, distribution in distributions.items():
                bin_edges = bin_center_to_bin_edge(distribution['x'])
                bin_content = distribution['y']
                histogram = Histogram1D(
                    bin_content=bin_content,
                    bin_edges=bin_edges,
                    ghost_weight=ghost_weight
                )
                histograms[key] = histogram
            for target in pdf_targets:
                binned_target = f'{target}_binned'
                if target in histograms and binned_target in histograms:
                    histograms[target].reweight(histograms[binned_target], inplace=True)
            collected_histograms[category] = histograms
        return collected_histograms

    def plot_distributions(
        self,
        categories: Optional[list[str]] = None,
        current_distribution: bool = True,
        datasets: Optional[list[Union[str, "ROOT.RooDataSet"]]] = None,
        snapshots: Optional[list[str]] = None,
        nbins: Optional[Union[dict[str, int], int]] = None,
        nbins_pdf: Optional[Union[dict[str, int], int]] = None,
        bin_range: Optional[Union[dict[str, tuple[float]], tuple[float]]] = None,
        hide: Optional[Union[tuple[float, float], Callable, dict[str, Union[tuple[float, float], Callable]]]] = None,
        analytic: bool = True,
        merge: bool = False,
        discriminant: Optional[str] = None,
        unit: Optional[str] = None,
        category_label_map: Optional[dict] = None,
        init_options: Optional[dict] = None,
        draw_options: Optional[dict] = None,
        save_as: Optional[str] = None
    ) -> dict[str, Any]:
        """
        Plot distributions using DataModelingPlot.

        Parameters
        ----------
        categories : Optional[List[str]], optional
            Categories to plot.
        current_distribution : bool, optional
            Whether to include current distribution, by default True.
        datasets : Optional[List[Union[str, ROOT.RooDataSet]]], optional
            Datasets to plot.
        snapshots : Optional[List[str]], optional
            Snapshots to plot.
        nbins : Optional[Union[Dict[str, int], int]], optional
            Binning for datasets.
        nbins_pdf : Optional[Union[Dict[str, int], int]], optional
            Binning for PDF distributions.
        bin_range : Optional[Union[Dict[str, Tuple[float]], Tuple[float]]], optional
            Range for binning.
        analytic : bool, optional
            Whether to use analytic modeling, by default True.
        merge : bool, optional
            Whether to merge distributions, by default False.
        discriminant : Optional[str], optional
            Discriminant label.
        unit : Optional[str], optional
            Unit for display.
        category_label_map : Optional[Dict], optional
            Mapping from category to label.
        init_options : Optional[Dict], optional
            Initial plotting options.
        draw_options : Optional[Dict], optional
            Drawing options.
        save_as : Optional[str], optional
            If provided, save plots as a PDF file with this name.

        Returns
        -------
        Dict[str, Any]
            Dictionary mapping categories to plotter objects.
        """
        from quickstats.plots import DataModelingPlot

        category_map = self.get_category_map()
        collected_histograms = self.get_collected_histograms(
            categories=categories,
            current_distribution=current_distribution,
            datasets=datasets,
            snapshots=snapshots,
            nbins=nbins,
            nbins_pdf=nbins_pdf,
            bin_range=bin_range,
            merge=merge
        )

        draw_options = draw_options or {}
        init_options = init_options or {}
        category_label_map = category_label_map or {}

        pdf_targets = []
        if current_distribution:
            pdf_targets.append('current')
        if snapshots:
            pdf_targets.extend(snapshots)
        binned_pdf_targets = [f'{target}_binned' for target in pdf_targets]

        if save_as is not None:
            from matplotlib.backends.backend_pdf import PdfPages
            pdf = PdfPages(save_as)
        else:
            pdf = None

        hide_map = hide or {}
        if not isinstance(hide_map, dict):
            hide_map = {}
            for category in collected_histograms:
                hide_map[category] = hide

        plotters: dict[str, Any] = {}
        for i, (category, histograms) in enumerate(collected_histograms.items()):
            if not histograms:
                continue
            init_options_i = mp.concat((init_options,), copy=True)
            draw_options_i = mp.concat((draw_options,), copy=True)

            init_options_i['analytic_model'] = analytic
            init_options_i['figure_index'] = i
            analysis_label_options = init_options_i.pop('analysis_label_options', None)
            if isinstance(analysis_label_options, dict):
                options = analysis_label_options
                if 'extra_text' in options:
                    options['extra_text'] = options['extra_text'].format(category=category_label_map.get(category, category))
            hide_i = hide_map.get(category, None)
            if hide_i is not None:
                for histogram in histograms.values():
                    histogram.mask(hide_i)
            plotter = DataModelingPlot(histograms, **init_options_i)
            if analysis_label_options is not None:
                plotter.set_analysis_label(analysis_label_options)

            if merge:
                obs_name = 'Observable'
            else:
                observables = category_map[category]['observables']
                if len(observables) > 1:
                    raise RuntimeError('multi-observable category is not supported')
                obs_name = next(iter(observables))
            xlabel = discriminant or obs_name or 'Observable'
            category_label = category_label_map.get(category, category)
            draw_options_i.setdefault('xlabel', partial_format(xlabel, category=category_label))

            if unit is not None:
                draw_options_i['unit'] = unit

            pdf_targets_i = [target for target in histograms.keys() if target in pdf_targets]
            data_targets_i = [
                target for target in histograms.keys()
                if target not in pdf_targets and target not in binned_pdf_targets
            ]
            primary_target = [target for target in histograms.keys() if target not in binned_pdf_targets][0]
            draw_options_i['primary_target'] = primary_target
            plotter.draw(
                data_targets=data_targets_i,
                model_targets=pdf_targets_i,
                **draw_options_i,
            )
            if pdf is not None:
                pdf.savefig(bbox_inches="tight")
            if in_notebook():
                import matplotlib.pyplot as plt
                plt.show()

            plotters[category] = plotter

        if pdf is not None:
            pdf.close()

        return plotters

    def _load_floating_auxiliary_variables(self) -> None:
        """Load auxiliary variables that are not constant."""
        aux_vars = self.get_variables(WSArgument.AUXILIARY)
        floating_aux_vars = RooArgSet.from_list([v for v in aux_vars if not v.isConstant()])
        self._floating_auxiliary_variables = floating_aux_vars

    def get_variables(self, variable_type: Union[str, WSArgument], sort: bool = True) -> "ROOT.RooArgSet":
        """
        Retrieve workspace variables by type.

        Parameters
        ----------
        variable_type : Union[str, WSArgument]
            Type of variable to retrieve.
        sort : bool, optional
            Whether to sort the variables, by default True.

        Returns
        -------
        ROOT.RooArgSet
            The requested variable collection.

        Raises
        ------
        ValueError
            If the variable type is not recognized or does not contain RooRealVar members.
        """
        ROOT = cached_import("ROOT")
        resolved_vtype = WSArgument.parse(variable_type)
        if not resolved_vtype.is_variable:
            raise ValueError(
                f"the collection \"{variable_type}\" does not contain members of the type \"RooRealVar\""
            )
        if resolved_vtype == WSArgument.VARIABLE:
            variables = ROOT.RooArgSet(self.workspace.allVars())
            if self.has_discrete_nuisance():
                variables.add(self.discrete_nuisance.multipdf_cats)
        elif resolved_vtype == WSArgument.OBSERVABLE:
            if isinstance(self.pdf, ROOT.RooSimultaneous):
                variables = self.observables.Clone()
                cat = self.pdf.indexCat()
                variables.remove(cat)
            else:
                variables = ROOT.RooArgSet(self.observables)
        elif resolved_vtype == WSArgument.POI:
            variables = ROOT.RooArgSet(self.pois)
        elif resolved_vtype == WSArgument.GLOBAL_OBSERVABLE:
            variables = ROOT.RooArgSet(self.global_observables)
        elif resolved_vtype == WSArgument.NUISANCE_PARAMETER:
            variables = ROOT.RooArgSet(self.nuisance_parameters)
        elif resolved_vtype == WSArgument.CONSTRAINED_NUISANCE_PARAMETER:
            variables = RooArgSet.from_list(self.get_constrained_nuisance_parameters())
        elif resolved_vtype == WSArgument.GAUSSIAN_CONSTRAINT_NP:
            variables = RooArgSet.from_list(self.get_constrained_nuisance_parameters(constraint_type=ConstraintType.GAUSSIAN))
        elif resolved_vtype == WSArgument.POISSON_CONSTRAINT_NP:
            variables = RooArgSet.from_list(self.get_constrained_nuisance_parameters(constraint_type=ConstraintType.POISSON))
        elif resolved_vtype == WSArgument.UNCONSTRAINED_NUISANCE_PARAMETER:
            variables = RooArgSet.from_list(self.get_unconstrained_nuisance_parameters())
        elif resolved_vtype == WSArgument.CONSTRAINT:
            nuis_list, glob_list, pdf_list = self.pair_constraints(sort=sort)
            return (
                RooArgSet.from_list(nuis_list),
                RooArgSet.from_list(glob_list),
                RooArgSet.from_list(pdf_list)
            )
        elif resolved_vtype == WSArgument.AUXILIARY:
            variables = self.get_variables(WSArgument.VARIABLE)
            pois = self.get_variables(WSArgument.POI)
            nuisance_parameters = self.get_variables(WSArgument.NUISANCE_PARAMETER)
            global_observables = self.get_variables(WSArgument.GLOBAL_OBSERVABLE)
            observables = self.get_variables(WSArgument.OBSERVABLE)
            variables.remove(pois)
            variables.remove(nuisance_parameters)
            variables.remove(global_observables)
            variables.remove(observables)
        elif resolved_vtype == WSArgument.CORE:
            variables = ROOT.RooArgSet()
            variables.add(self.nuisance_parameters)
            variables.add(self.global_observables)
            variables.add(self.pois)
        elif resolved_vtype == WSArgument.MUTABLE:
            variables = self.get_variables(WSArgument.CORE)
            if self.floating_auxiliary_variables is None:
                self._load_floating_auxiliary_variables()
            variables.add(self.floating_auxiliary_variables)
            if self.has_discrete_nuisance():
                variables.add(self.discrete_nuisance.multipdf_cats)
        else:
            raise ValueError(f"unknown variable type \"{variable_type}\"")
        if sort:
            return RooArgSet.sort(variables)
        return variables

    def get_default_printable_content(self) -> dict[str, int]:
        """Return default printable content for PDFs and functions."""
        ROOT = cached_import("ROOT")
        content = (
            ROOT.RooPrintable.kClassName
            | ROOT.RooPrintable.kName
            | ROOT.RooPrintable.kArgs
        )
        default_content = {
            WSArgument.PDF: content,
            WSArgument.FUNCTION: content
        }
        return default_content

    def as_dataframe(
        self,
        attribute: Union[str, WSArgument, "ROOT.RooArgSet"],
        asym_error: bool = False,
        content: Optional[int] = None
    ) -> "pd.DataFrame":
        """
        View workspace attribute in the form of a dataframe.

        Parameters
        ----------
        attribute : Union[str, WSArgument, ROOT.RooArgSet]
            The attribute to display.
        asym_error : bool, optional
            Whether to display asymmetric error, by default False.
        content : Optional[int], optional
            Content specification for display.

        Returns
        -------
        DataFrame
            A pandas DataFrame representation.
        """
        ROOT = cached_import("ROOT")
        if isinstance(attribute, ROOT.RooArgSet):
            collection = attribute
        else:
            resolved_attribute = WSArgument.parse(attribute)
            if resolved_attribute.is_variable:
                collection = self.get_variables(resolved_attribute)
            elif resolved_attribute == WSArgument.CONSTRAINT:
                data = self.pair_constraints(to_str=True, fmt="dict")
                import pandas as pd
                df = pd.DataFrame(data).rename(
                    columns={'pdf': 'constraint pdf',
                             'nuis': 'nuisance parameters',
                             'globs': 'global observables'}
                )
                return df
            elif resolved_attribute in [WSArgument.PDF, WSArgument.FUNCTION]:
                default_content = self.get_default_printable_content()
                if resolved_attribute == WSArgument.PDF:
                    if content is None:
                        content = default_content[WSArgument.PDF]
                    collection = self.workspace.allPdfs()
                elif resolved_attribute == WSArgument.FUNCTION:
                    if content is None:
                        content = default_content[WSArgument.FUNCTION]
                    collection = self.workspace.allFunctions()
                else:
                    raise RuntimeError("unexpected error")
                df_1 = get_str_data(collection, fill_classes=True,
                                    fill_definitions=True, content=content,
                                    style=ROOT.RooPrintable.kSingleLine, fmt="dataframe")
                df_2 = roofit_utils.variable_collection_to_dataframe(collection)
                df = df_1.merge(df_2, on="name", how='outer', sort=True, validate="one_to_one")
                return df
            else:
                raise ValueError(f"Unsupported workspace attribute: {attribute}")
        df = roofit_utils.variable_collection_to_dataframe(collection, asym_error=asym_error)
        return df

    def rename_dataset(self, rename_map: dict) -> None:
        """
        Rename datasets in the workspace.

        Parameters
        ----------
        rename_map : Dict
            Mapping from old dataset names to new dataset names.
        """
        for old_name, new_name in rename_map.items():
            if old_name == new_name:
                continue
            dataset = self.workspace.data(old_name)
            if not dataset:
                raise RuntimeError(f'Dataset "{old_name}" not found in the workspace')
            check_dataset = self.workspace.data(new_name)
            if check_dataset:
                raise RuntimeError(
                    f'Cannot rename dataset from "{old_name}" to "{new_name}": '
                    f'dataset "{new_name}" already exists in the workspace'
                )
            dataset.SetName(new_name)
            self.stdout.info(
                f'Renamed dataset "{old_name}" to "{new_name}".'
            )

    @staticmethod
    def _format_category_summary(category_name: str, category_map: dict) -> str:
        """
        Format a summary string for a category.

        Parameters
        ----------
        category_name : str
            Name of the category.
        category_map : Dict
            Dictionary containing category details.

        Returns
        -------
        str
            Formatted summary string.
        """
        all_names = []
        all_ranges = []
        all_bins = []
        for obs_name in category_map['observables']:
            all_names.append(obs_name)
            bin_range = category_map['observables'][obs_name]['bin_range']
            rmin, rmax = get_rmin_rmax(bin_range)
            all_ranges.append(f'[{rmin}, {rmax}]')
            bins = category_map['observables'][obs_name]['bins']
            all_bins.append(f'{bins}')
        if len(all_names) == 1:
            summary_str = (
                f"{category_name} (observable = {all_names[0]}, range = {all_ranges[0]}, bins = {all_bins[0]})"
            )
        else:
            summary_str = (
                f"{category_name} (observables = ({', '.join(all_names)}), "
                f"ranges = ({', '.join(all_ranges)}), "
                f"bins = ({', '.join(all_bins)}))"
            )
        return summary_str

    @staticmethod
    def _format_multipdf_summary(multipdf: Any, multipdf_cat: Any) -> str:
        """
        Format a summary string for a multipdf.

        Parameters
        ----------
        multipdf : Any
            The multipdf object.
        multipdf_cat : Any
            The multipdf category.

        Returns
        -------
        str
            Formatted summary string.
        """
        multipdf_name = multipdf.GetName()
        category_name = multipdf_cat.GetName()
        num_cat = len(multipdf_cat)
        summary_str = f"{multipdf_name} (index_cat = {category_name}, num_pdfs = {num_cat})"
        return summary_str

    @staticmethod
    def _format_variable_summary(variables: "ROOT.RooArgSet", indent: str = '') -> str:
        """
        Format a summary string for a set of variables.

        Parameters
        ----------
        variables : ROOT.RooArgSet
            Collection of variables.
        indent : str, optional
            Indentation for formatting, by default ''.

        Returns
        -------
        str
            Formatted summary string.
        """
        data = [roofit_utils.get_variable_attributes(variable) for variable in variables]
        data = sorted(data, key=lambda d: d['name'])
        summary_str = ''
        for d in data:
            name, value, vmin, vmax = d['name'], d['value'], d['min'], d['max']
            const_str = "C" if d['is_constant'] else "F"
            summary_str += f"{indent}{name} = {value} [{vmin}, {vmax}] {const_str}\n"
        return summary_str

    def print_summary(
        self,
        items: Optional[list] = None,
        suppress_print: bool = False,
        detailed: bool = True,
        include_patterns: Optional[list] = None,
        exclude_patterns: Optional[list] = None,
        save_as: Optional[str] = None
    ) -> None:
        """
        Print a summary of various workspace items.

        Parameters
        ----------
        items : Optional[List], optional
            List of items to include in the summary.
        suppress_print : bool, optional
            If True, do not print to stdout, by default False.
        detailed : bool, optional
            Whether to include detailed information, by default True.
        include_patterns : Optional[List], optional
            Patterns to include.
        exclude_patterns : Optional[List], optional
            Patterns to exclude.
        save_as : Optional[str], optional
            Filename to save the summary.
        """
        ROOT = cached_import("ROOT")
        if items is None:
            items = [
                'workspace', 'dataset', 'snapshot', 'category',
                'poi', 'detailed_nuisance_parameter', 'multipdf'
            ]
        summary_str = ""
        if 'workspace' in items:
            summary_str += "Workspace:\n"
            summary_str += f"\t{self.workspace.GetName()}\n"
        if 'dataset' in items:
            datasets = self.workspace.allData()
            summary_str += f"Datasets ({len(datasets)}):\n"
            summary_str += "".join([f"\t{ds.GetName()}\n" for ds in datasets])
        if 'snapshot' in items:
            # getSnapshots needs ROOT 6.26; the warning branch serves older ROOT,
            # below ROOT_MIN_VERSION.
            if quickstats.root_version >= (6, 26, 0):
                snapshots = self.workspace.getSnapshots()
                summary_str += f"Snapshots ({len(snapshots)}):\n"
                summary_str += "".join([f"\t{snap.GetName()}\n" for snap in snapshots])
            else:
                self.stdout.warning("Snapshot listing is only available after ROOT 6.26/00")
        if 'category' in items:
            if isinstance(self.pdf, ROOT.RooSimultaneous):
                category_map = self.get_category_map()
                n_cat = len(category_map)
                summary_str += f"Categories ({n_cat}):\n"
                for category in category_map:
                    summary_str += "\t" + self._format_category_summary(category, category_map[category]) + "\n"
        if 'multipdf' in items:
            multipdf_cats = self.discrete_nuisance.multipdf_cats
            multipdfs = self.discrete_nuisance.multipdfs
            n_multipdf = len(multipdfs)
            summary_str += f"MultiPdfs ({n_multipdf}):\n"
            for multipdf, multipdf_cat in zip(multipdfs, multipdf_cats):
                summary_str += "\t" + self._format_multipdf_summary(multipdf, multipdf_cat) + "\n"
        param_strs = []
        param_sets = []
        if 'poi' in items:
            pois = self.pois
            param_strs.append('POIs')
            param_sets.append(pois)
        if 'detailed_nuisance_parameter' in items:
            constrained_nps = self.get_constrained_nuisance_parameters()
            unconstrained_nps = self.get_unconstrained_nuisance_parameters(constrained_nps)
            param_strs += ['Constrained NPs', 'Unconstrained NPs']
            param_sets += [constrained_nps, unconstrained_nps]
        elif 'nuisance_parameter' in items:
            param_strs += ['NPs']
            param_sets += [self.nuisance_parameters]
        if 'global_observable' in items:
            param_strs += ['Global Observables']
            param_sets += [self.global_observables]
        if 'auxiliary' in items:
            param_strs += ['Auxiliary Parameters']
            param_sets += [self.get_variables('auxiliary')]
        for pstr, pset in zip(param_strs, param_sets):
            summary_str += f"{pstr} ({len(pset)}):\n"
            param_names = [p.GetName() for p in pset]
            param_names_to_include = param_names.copy()
            if include_patterns is not None:
                param_names_to_include = str_list_filter(param_names_to_include, include_patterns, inclusive=True)
            if exclude_patterns is not None:
                param_names_to_include = str_list_filter(param_names_to_include, exclude_patterns, inclusive=False)
            param_index = np.isin(param_names, param_names_to_include).nonzero()
            pset = np.array(pset)[param_index]
            data = [roofit_utils.get_variable_attributes(p) for p in pset]
            data = sorted(data, key=lambda d: d['name'])
            if detailed:
                for d in data:
                    name = d['name']
                    value = d['value']
                    vmin = d['min']
                    vmax = d['max']
                    const_str = "C" if d['is_constant'] else "F"
                    summary_str += f"\t{name} = {value} [{vmin}, {vmax}] {const_str}\n"
            else:
                for d in data:
                    name = d['name']
                    summary_str += f"\t{name}\n"
        if not suppress_print:
            self.stdout.info(summary_str, bare=True)
        if save_as is not None:
            with open(save_as, "w") as f:
                f.write(summary_str)

    def compare_snapshots(self, ss1: Union[str, "ROOT.RooArgSet"], ss2: Union[str, "ROOT.RooArgSet"]) -> None:
        """
        Compare two snapshots and print a summary.

        Parameters
        ----------
        ss1 : Union[str, ROOT.RooArgSet]
            The first snapshot.
        ss2 : Union[str, ROOT.RooArgSet]
            The second snapshot.
        """
        ROOT = cached_import("ROOT")
        snapshots = {}
        for label, ss in [("left", ss1), ("right", ss2)]:
            if isinstance(ss, str):
                if not self.workspace.getSnapshot(ss):
                    raise ValueError(f'workspace does not contain a snapshot named "{ss}"')
                ss = self.workspace.getSnapshot(ss)
            if not isinstance(ss, ROOT.RooArgSet):
                raise TypeError('dataset must be an instance of RooDataSet')
            snapshots[label] = ss
        from quickstats.components.workspaces import ComparisonData, WSItemType
        from quickstats.interface.root.roofit_extension import get_str_data
        data = ComparisonData("Snapshots", True, False)
        content = WSItemType.VARIABLE.default_content
        style = WSItemType.VARIABLE.default_style
        data_1 = get_str_data(snapshots["left"], fill_classes=False,
                              fill_definitions=True,
                              content=content, style=style, fmt="dataframe")
        data_2 = get_str_data(snapshots["right"], fill_classes=False,
                              fill_definitions=True,
                              content=content, style=style, fmt="dataframe")
        data.add(data_1, data_2)
        data.process()
        summary_str = data.get_summary_str(visibility=0b01011, indent="    ")
        self.stdout.info(summary_str, bare=True)

    def get_systematics_variations(
        self,
        filter_name: Optional[str] = None,
        filter_client: Optional[str] = None,
        fmt: str = "pandas"
    ) -> Any:
        """
        Get systematic variations.

        Parameters
        ----------
        filter_name : Optional[str], optional
            Filter for systematics name.
        filter_client : Optional[str], optional
            Filter for client.
        fmt : str, optional
            Output format, by default "pandas".

        Returns
        -------
        Any
            Systematics variations.
        """
        constr_pdfs, constr_nuis, _ = self.pair_constraints()
        syst_variations = roofit_utils.get_systematics_variations(
            constr_nuis, constr_pdfs,
            filter_name=filter_name,
            filter_client=filter_client,
            fmt=fmt
        )
        return syst_variations

    def get_gaussian_constraint_attributes(self, fmt: str = "pandas") -> Any:
        """
        Get Gaussian constraint attributes.

        Parameters
        ----------
        fmt : str, optional
            Output format, by default "pandas".

        Returns
        -------
        Any
            Gaussian constraint attributes.
        """
        constr_pdfs, _, _ = self.pair_constraints()
        constr_attributes = roofit_utils.get_gaussian_pdf_attributes(constr_pdfs, fmt=fmt)
        return constr_attributes

    def get_poisson_constraint_attributes(self, fmt: str = "pandas") -> Any:
        """
        Get Poisson constraint attributes.

        Parameters
        ----------
        fmt : str, optional
            Output format, by default "pandas".

        Returns
        -------
        Any
            Poisson constraint attributes.
        """
        constr_pdfs, _, _ = self.pair_constraints()
        constr_attributes = roofit_utils.get_poisson_pdf_attributes(constr_pdfs, fmt=fmt)
        return constr_attributes

    def get_category_pdf(self, category: str) -> "ROOT.RooAbsPdf":
        """
        Retrieve the PDF for a given category.

        Parameters
        ----------
        category : str
            The category name.

        Returns
        -------
        ROOT.RooAbsPdf
            The PDF for the category.

        Raises
        ------
        RuntimeError
            If the category is not found.
        """
        pdf_cat = self.pdf.getPdf(category)
        if not pdf_cat:
            raise RuntimeError(f'{category} is not a valid category in the workspace')
        return pdf_cat

    def get_category_expected_events_over_range(
        self, category: str, range: list[float], normalize: bool = False
    ) -> float:
        """
        Get the expected number of events for a category over a specified range.

        Parameters
        ----------
        category : str
            Category name.
        range : List[float]
            Range as [min, max].
        normalize : bool, optional
            Whether to normalize, by default False.

        Returns
        -------
        float
            Expected events.
        """
        pdf_cat = self.get_category_pdf(category)
        rmin, rmax = get_rmin_rmax(range)
        expected_events = RooAbsPdf.get_expected_events_over_range(
            pdf_cat, self.observables, rmin, rmax, normalize=normalize
        )
        return expected_events

    def has_snapshot(self, snapshot_name: str) -> bool:
        """
        Check if a snapshot exist in the workspace.

        ----------
        snapshot_name : Optional[str], optional
            Snapshot name.

        Returns
        -------
        bool
            True if the given snapshot exist in the workspace.
        """
        snapshot = self.workspace.getSnapshot(snapshot_name)
        if (not snapshot) and ('0x(nil)' in snapshot.__repr__()):
            return False
        return True

    def load_snapshots(self, snapshot_names: list[str]) -> None:
        """
        Load multiple snapshots.

        Parameters
        ----------
        snapshot_names : List[str]
            List of snapshot names.
        """
        for snapshot_name in snapshot_names:
            self.load_snapshot(snapshot_name)

    def load_snapshot(self, snapshot_name: Optional[str] = None) -> None:
        """
        Load a snapshot from the workspace.

        Parameters
        ----------
        snapshot_name : Optional[str], optional
            Snapshot name.
        """
        if snapshot_name is not None:
            snapshot = self.workspace.getSnapshot(snapshot_name)
            if (not snapshot) and ('0x(nil)' in snapshot.__repr__()):
                self.stdout.warning(f'Failed to load snapshot "{snapshot_name}" (snapshot does not exist)')
            else:
                self.workspace.loadSnapshot(snapshot_name)
                self.stdout.info(f'Loaded snapshot "{snapshot_name}"')

    def save_snapshot(
        self,
        snapshot_name: Optional[str] = None,
        variables: Optional[Union["ROOT.RooArgSet", str, WSArgument]] = None
    ) -> None:
        """
        Save a snapshot of variables in the workspace.

        Parameters
        ----------
        snapshot_name : Optional[str], optional
            Name for the snapshot.
        variables : Optional[Union[ROOT.RooArgSet, str, WSArgument]], optional
            Variables to include in the snapshot; if None, all variables are saved.
        """
        if snapshot_name is not None:
            if variables is None:
                self.workspace.saveSnapshot(snapshot_name, self.workspace.allVars())
            else:
                if isinstance(variables, (str, WSArgument)):
                    variables = self.get_variables(variables)
                self.workspace.saveSnapshot(snapshot_name, variables)
            self.stdout.info(f'Saved snapshot "{snapshot_name}"')
