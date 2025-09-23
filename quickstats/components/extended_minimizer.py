##################################################################################################
# Based on https://gitlab.cern.ch/atlas-physics/stat/tools/StatisticsTools by Stefan Gadatsch
# Author: Alkaid Cheng
# Email: chi.lung.cheng@cern.ch
##################################################################################################
from __future__ import annotations

import math
from dataclasses import field
from typing import Any, Dict, List, Optional, Union, Tuple

import cppyy
import numpy as np

import quickstats
from quickstats import AbstractObject, DescriptiveEnum, enhanced_dataclass, timer, cached_import, root_version
from quickstats.core.typing import BoolOrInt, Numeric
from quickstats.core.type_validation import check_type
from quickstats.interface.root import RooArgSet
from quickstats.utils.common_utils import combine_dict
from quickstats.utils.string_utils import split_str

from .caching_nll_wrapper import CachingNLLWrapper
from .discrete_nuisance import DiscreteNuisance

class RetryPolicy(DescriptiveEnum):
    """Enumeration for the retry policy in case of a failed fit."""
    NORETRY = (0, 'Do not retry')
    DYNAMIC_STRATEGY = (1, 'Update strategy dynamically')
    DYNAMIC_EPS = (2, 'Update eps dynamically')
    DYNAMIC_EPS_CONSERVATIVE = (3, 'Update eps dynamically until succeeds with the initial one')

class DiscreteBackend(DescriptiveEnum):
    """Enumeration for the backend handling discrete nuisance parameters."""
    NONE = (0, 'Do not consider any discrete nuisance.')
    CMS = (1, 'Treat discrete nuisance based on the CMS framework.')
    ROOFIT = (2, 'Treat discrete nuisance based on the RooFit framework.')

@enhanced_dataclass
class MinimizerConfig:
    """Configuration settings for the RooFit minimizer."""
    minimizer_type: str = field(
        default='Minuit2',
        metadata={'description': 'The minimization package to use.'}
    )
    minimizer_algo: str = field(
        default='Migrad',
        metadata={'description': 'The minimization algorithm to use.'}
    )
    strategy: int = field(
        default=1,
        metadata={'description': 'Minimization strategy. Speed = 0, Balance = 1, Robustness = 2.'}
    )
    optimize: int = field(
        default=2,
        metadata={
            'description': 'Perform constant term optimization. If > 1, also do tracking optimization.'
        }
    )
    verbose: BoolOrInt = field(
        default=0,
        metadata={'description': 'Flag to control if verbose output is printed.'}
    )
    timer: BoolOrInt = field(
        default=0,
        metadata={'description': 'Time CPU and wall clock consumption of fit steps.'}
    )
    hesse: BoolOrInt = field(
        default=0,
        metadata={'description': 'Flag to control if HESSE is run after MIGRAD.'}
    )
    minos: BoolOrInt = field(
        default=0,
        metadata={'description': 'Flag to control if MINOS is run after HESSE.'}
    )
    scan: BoolOrInt = field(
        default=0,
        metadata={'description': '(Deprecated) Perform a sigma scan.'}
    )
    improve: BoolOrInt = field(
        default=0,
        metadata={'description': 'Flag to control if IMPROVE is run before HESSE.'}
    )
    num_ee: int = field(
        default=5,
        metadata={'description': 'Number of evaluation errors to be printed.'}
    )
    do_ee_wall: BoolOrInt = field(
        default=1,
        metadata={
            'description': 'Return a very high value to the fitter if parameters are in disallowed regions (e.g. PDF is negative).'
        }
    )
    minimizer_offset: BoolOrInt = field(
        default=1,
        metadata={'description': 'Enable internal likelihood offsetting for enhanced numeric precision.'}
    )
    retry: BoolOrInt = field(
        default=1,
        metadata={'description': 'Retry minimization if a fit has an error status.'}
    )
    retry_policy: int = field(
        default=1,
        metadata={'description': 'Policy for how the retry minimization is performed. See RetryPolicy.'}
    )
    eigen: BoolOrInt = field(
        default=0,
        metadata={'description': 'Perform eigenvalue analysis after a fit.'}
    )
    reuse_minimizer: BoolOrInt = field(
        default=0,
        metadata={'description': 'Reuse the minimizer instance after a fit.'}
    )
    reuse_nll: BoolOrInt = field(
        default=0,
        metadata={'description': 'Reuse the NLL variable after a fit.'}
    )
    eps: Numeric = field(
        default=1.0,
        metadata={'description': 'Change MINUIT epsilon. A smaller value means stricter convergence.'}
    )
    max_calls: int = field(
        default=-1,
        metadata={'description': 'Max function calls. If < 0, defaults to 500 * num_params.'}
    )
    max_iters: int = field(
        default=-1,
        metadata={'description': 'Max MINUIT iterations. If < 0, defaults to 500 * num_params.'}
    )
    n_sigma: int = field(
        default=1,
        metadata={'description': '(Deprecated) Number of sigma to find during a sigma scan.'}
    )
    precision: Numeric = field(
        default=0.001,
        metadata={'description': '(Deprecated) Precision for the sigma finding algorithm.'}
    )
    print_level: int = field(
        default=-1,
        metadata={'description': 'Minuit print level (-1 to 3). -1 suppresses RooFit messages.'}
    )
    error_level: int = field(
        default=-1,
        metadata={'description': 'Level for MINUIT error analysis. Disabled if < 0.'}
    )
    prefit_hesse: BoolOrInt = field(
        default=0,
        metadata={'description': 'Perform HESSE before minimization. Resets NLL zero point.'}
    )
    postfit_hesse: BoolOrInt = field(
        default=0,
        metadata={'description': 'Perform HESSE after minimization. Resets NLL zero point.'}
    )
    check_boundary: BoolOrInt = field(
        default=1,
        metadata={'description': 'Check if any fit parameters are at boundary values after fit.'}
    )
    minuit2_storage_level: int = field(
        default=0,
        metadata={'description': 'Storage level of Minuit2. 1=store all states, 0=store first/last.'}
    )
    prefit_eps: Numeric = field(
        default=0,
        metadata={'description': 'Minuit epsilon to use in the prefit step.'}
    )
    prefit_strategy: int = field(
        default=0,
        metadata={'description': 'Minimization strategy to use in the prefit step.'}
    )
    retry_eps_ratio: Numeric = field(
        default=10,
        metadata={'description': 'Minuit epsilon scale factor after a retry.'}
    )
    retry_from_initial: BoolOrInt = field(
        default=0,
        metadata={'description': 'Whether to restore initial parameter state after a retry.'}
    )
    set_zero_point: BoolOrInt = field(
        default=1,
        metadata={'description': '(CMS framework) Set NLL reference point to zero during minimization.'}
    )
    discrete_min_tol: Numeric = field(
        default=0.001,
        metadata={'description': '(Discrete Nuisance) Tolerance in discrete minimization.'}
    )
    do_discrete_iteration: BoolOrInt = field(
        default=1,
        metadata={'description': '(Discrete Nuisance) Whether to perform discrete minimization.'}
    )
    freeze_disassociated_params: BoolOrInt = field(
        default=1,
        metadata={'description': '(Discrete Nuisance) Freeze disassociated params during discrete minimization.'}
    )
    do_short_combination: BoolOrInt = field(
        default=1,
        metadata={'description': '(Discrete Nuisance) Use short combination for discrete minimization.'}
    )
    max_short_combination_iteration: int = field(
        default=15,
        metadata={'description': '(Discrete Nuisance) Max short combination iterations.'}
    )
    multimin_hide_constants: BoolOrInt = field(
        default=1,
        metadata={'description': '(Discrete Nuisance) Hide constants during multiple minimization.'}
    )
    multimin_mask_constraints: BoolOrInt = field(
        default=1,
        metadata={'description': '(Discrete Nuisance) Mask constraints during multiple minimization.'}
    )
    multimin_mask_channels: BoolOrInt = field(
        default=2,
        metadata={
            'description': '(Discrete Nuisance) Mask channels during multiple minimization (2=extended).'
        }
    )

@enhanced_dataclass
class NLLConfig:
    """Configuration settings for the Negative Log-Likelihood (NLL) creation."""
    num_cpu: int = field(
        default=1,
        metadata={'description': 'Number of CPUs to use during minimization.'}
    )
    offset: BoolOrInt = field(
        default=True,
        metadata={'description': 'Whether to enable NLL offsetting.'}
    )
    batch_mode: BoolOrInt = field(
        default=False,
        metadata={'description': 'Enable batched NLL evaluation.'}
    )
    int_bin_precision: Numeric = field(
        default=-1,
        metadata={'description': 'Precision of bin integration for binned fits. Deactivated if < 0.'}
    )
    eval_backend: str = field(
        default='cpu',
        metadata={
            'description': '(ROOT 6.32+) Likelihood evaluation backend: "cpu", "cuda", "legacy", "codegen", "codegen_no_grad".'
        }
    )

def configure_default_minimizer_options(
    minimizer_type: str = "Minuit2",
    minimizer_algo: str = "Migrad",
    strategy: int = 0,
    print_level: int = -1,
    minuit2_storage_level: int = 0,
) -> None:
    """Configures ROOT's global default minimizer options.

    Parameters
    ----------
    minimizer_type : str
        The default minimizer library to use.
    minimizer_algo : str
        The default minimization algorithm.
    strategy : int
        The default minimization strategy level.
    print_level : int
        The default minimizer output verbosity level.
    minuit2_storage_level : int
        The storage level for Minuit2.
    """
    ROOT = cached_import("ROOT")
    minimizer_options = ROOT.Math.MinimizerOptions

    minimizer_options.SetDefaultMinimizer(minimizer_type, minimizer_algo)
    minimizer_options.SetDefaultStrategy(strategy)
    minimizer_options.SetDefaultPrintLevel(print_level)
    
    if print_level < 0:
        ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.FATAL)

    if minimizer_type == "Minuit2":
        minuit2_opts = minimizer_options.Default("Minuit2")
        minuit2_opts.SetValue("StorageLevel", minuit2_storage_level)

class ExtendedMinimizer(AbstractObject):
    """A high-level wrapper around RooFit's minimization tools.

    Attributes
    ----------
    pdf : ROOT.RooAbsPdf
        The PDF for the fit.
    data : ROOT.RooAbsData
        The dataset to be fitted.
    poi : ROOT.RooArgSet
        The parameters of interest.
    config : MinimizerConfig
        Configuration object for minimizer settings.
    """
    
    _SCAN_EXCLUDE_CONFIG_ = ['scan', 'minos', 'save']
    
    _NLL_COMMANDS_ = ['NumCPU', 'Constrain', 'CloneData', 'GlobalObservables', 
                      'GlobalObservablesTag', 'OffsetLikelihood', 'Offset']

    _DEFAULT_MINIMIZER_OPTION_ = {
        'minimizer_type': 'Minuit2',
        'minimizer_algo': 'Migrad',        
        'optimize': 2,
        'verbose': 0,
        'save': 0,
        'timer': 0,
        'hesse': 0,
        'minos': 0,
        'scan': 0,
        'improve': 0,
        'num_ee': 5,
        'do_ee_wall': 1,
        'minimizer_offset': 1,
        'retry': 1,
        'retry_policy': 1,
        'eigen': 0,
        'reuse_minimizer': 0,
        'reuse_nll': 0,
        'eps': 1.0,
        'max_calls': -1,
        'max_iters': -1,
        'n_sigma': 1,
        'precision': 0.001,
        'strategy': 1,
        'print_level': -1,
        'error_level': -1,
        # extra configs
        'check_boundary': 1,
        'prefit_hesse': 0,
        'postfit_hesse': 0,
        'minuit2_storage_level': 0,
        'prefit_eps': 0,
        'prefit_strategy': 0,
        'retry_eps_ratio': 10,
        'retry_from_initial': 0,
        # cms dedicated configs
        'set_zero_point': 1, # change the reference point of the NLL to be zero during minimization
        # discrete nuisance configs
        'discrete_min_tol': 0.001,
        'do_discrete_iteration': 1,
        'freeze_disassociated_params': 1,
        'do_short_combination': 1,
        'max_short_combination_iteration': 15,
        'multimin_hide_constants': 1,
        'multimin_mask_constraints': 1,
        'multimin_mask_channels': 2
    }
    
    _DEFAULT_NLL_OPTION_ = {
        'num_cpu': 1,
        'offset': True,
        'batch_mode': False,
        'int_bin_precision': -1
    }

    _DEFAULT_RUNTIMEDEF_ = {
        "OPTIMIZE_BOUNDS": 1,
        "ADDNLL_RECURSIVE": 1,
        "ADDNLL_GAUSSNLL": 1,
        "ADDNLL_HISTNLL": 1,
        "ADDNLL_CBNLL": 1,
        "TMCSO_AdaptivePseudoAsimov": 1,
        "ADDNLL_ROOREALSUM_FACTOR": 1,
        "ADDNLL_ROOREALSUM_NONORM": 1,
        "ADDNLL_ROOREALSUM_BASICINT": 1,
        "ADDNLL_ROOREALSUM_KEEPZEROS": 1,
        "ADDNLL_PRODNLL": 1,
        "ADDNLL_HFNLL": 1,
        "ADDNLL_HISTFUNCNLL": 1,
        "ADDNLL_ROOREALSUM_CHEAPPROD": 1,
        "REMOVE_CONSTANT_ZERO_POINT": 1,
        "SILENT_CACHENLL": 1,
        "FAST_VERTICAL_MORPH": 1,
        "MINIMIZER_no_analytic": 0,
    }    
    
    def __init__(
        self,
        pdf: Optional["ROOT.RooAbsPdf"] = None,
        data: Optional["ROOT.RooAbsData"] = None,
        poi: Optional["ROOT.RooArgSet"] = None,
        minimizer_options: Optional[Dict] = None,
        runtimedef_expr: Optional[str] = None,
        discrete_nuisance: Optional[DiscreteNuisance] = None,
        verbosity: Union[int, str] = "INFO",
    ):
        """

        Parameters
        ----------
        pdf : "ROOT.RooAbsPdf", optional
            The PDF model for creating the NLL.
        data : "ROOT.RooAbsData", optional
            The dataset to fit.
        poi : "ROOT.RooArgSet", optional
            Parameters of interest.
        minimizer_options : dict, optional
            A dictionary of options to configure the minimizer.
        runtimedef_expr : str, optional
            Expression for CMS-specific runtime definitions.
        discrete_nuisance : DiscreteNuisance, optional
            Handler for discrete nuisance parameters.
        verbosity : int or str
            Logging verbosity level.
        """
        super().__init__(verbosity=verbosity)

        self.clear_output()

        self.set_config(minimizer_options)
        self.set_pdf(pdf)
        self.set_data(data)
        self.set_poi(poi)
        self.configure_default_minimizer_options()

        self.scan_options = {}
        self.nll_commands = {}

        # CMS specific implementations
        self.set_discrete_nuisance(discrete_nuisance)
        self.caching_nll = CachingNLLWrapper(verbosity=self.stdout.verbosity)
        self.set_pois_for_auto_bounds()
        self.set_pois_for_max_bounds()
        self.init_cms_runtimedef_map(runtimedef_expr)

        self.discrete_backend = DiscreteBackend.NONE
        if self.pdf.InheritsFrom("RooSimultaneousOpt") and self.has_discrete_nuisance():
            self.discrete_backend = DiscreteBackend.CMS
        elif self.has_discrete_nuisance():
            self.discrete_backend = DiscreteBackend.ROOFIT
        
        self.stdout.info('Created ExtendedMinimizer instance.')

    @property
    def config(self) -> MinimizerConfig:
        """The minimizer configuration object."""
        return self._config

    @property
    def data(self) -> "ROOT.RooAbsData":
        """The dataset used for fitting."""
        return self._data

    @property
    def pdf(self) -> "ROOT.RooAbsPdf":
        """The probability density function model."""
        return self._pdf

    @property
    def discrete_nuisance(self) -> DiscreteNuisance:
        """The handler for discrete nuisance parameters."""
        return self._discrete_nuisance

    @property
    def poi(self) -> "ROOT.RooArgSet":
        """The set of parameters of interest."""
        return self._poi

    @property
    def auto_bounds_pois(self) -> "ROOT.RooArgSet":
        """Parameters of interest with automatically expanding bounds."""
        return self._auto_bounds_pois

    @property
    def max_bounds_pois(self) -> "ROOT.RooArgSet":
        """Parameters of interest with automatically expanding maximum bounds."""
        return self._max_bounds_pois
    
    @property
    def cms_runtimedef(self) -> Optional["cppyy.gbl.namespace"]:
        """The CMS-specific runtime definition namespace."""
        return getattr(cppyy.gbl, "runtimedef", None)

    def set_config(
        self, config: Optional[Union[MinimizerConfig, Dict[str, Any]]] = None
    ) -> None:
        """Sets the minimizer configuration.

        Parameters
        ----------
        config : MinimizerConfig or dict, optional
            The configuration to apply. Can be a MinimizerConfig object or a dict.
        """
        if config is None:
            config = MinimizerConfig()
        elif isinstance(config, dict):
            config = MinimizerConfig(**config)
        check_type(config, MinimizerConfig, raise_error=True)
        self._config = config

    def set_pdf(self, pdf: "ROOT.RooAbsPdf") -> None:
        """Sets the PDF for the fit.

        Parameters
        ----------
        pdf : ROOT.RooAbsPdf
            The PDF model.
        """
        ROOT = cached_import("ROOT")
        check_type(pdf, ROOT.RooAbsPdf, raise_error=True)
        self._pdf = pdf
        self.nll = None
        self.minimizer = None

    def set_data(self, data: "ROOT.RooAbsData") -> None:
        """Sets the dataset for the fit.

        Parameters
        ----------
        data : ROOT.RooAbsData
            The dataset.
        """
        ROOT = cached_import("ROOT")
        check_type(data, ROOT.RooAbsData, raise_error=True)
        self._data = data
        self.nll = None
        self.minimizer = None

    def set_poi(
        self, pois: Optional[Union["ROOT.RooRealVar", "ROOT.RooArgSet"]] = None
    ) -> None:
        """Sets the parameters of interest.

        Parameters
        ----------
        pois : ROOT.RooRealVar or ROOT.RooArgSet, optional
            The parameter(s) of interest. If None, an empty set is created.
        """
        if pois is None:
            ROOT = cached_import("ROOT")
            pois = ROOT.RooArgSet()
        self._poi = pois

    def set_discrete_nuisance(
        self, discrete_nuisance: Optional[DiscreteNuisance] = None
    ) -> None:
        """Sets the discrete nuisance parameter handler.

        Parameters
        ----------
        discrete_nuisance : DiscreteNuisance, optional
            The discrete nuisance handler. If None, a default one is created.
        """
        if discrete_nuisance is None:
            discrete_nuisance = DiscreteNuisance()
        check_type(discrete_nuisance, DiscreteNuisance, raise_error=True)
        self._discrete_nuisance = discrete_nuisance

    def set_pois_for_auto_bounds(
        self, pois: Optional["ROOT.RooArgSet"] = None
    ) -> None:
        """Defines POIs whose bounds should be automatically expanded.

        Parameters
        ----------
        pois : "ROOT.RooArgSet", optional
            A set of parameters to monitor for boundary proximity.
        """
        self._auto_bounds_pois = pois

    def set_pois_for_max_bounds(
        self, pois: Optional["ROOT.RooArgSet"] = None
    ) -> None:
        """Defines POIs whose upper bounds should be automatically expanded.

        Parameters
        ----------
        pois : "ROOT.RooArgSet", optional
            A set of parameters whose upper bounds are monitored.
        """
        self._max_bounds_pois = pois

    def configure_default_minimizer_options(self) -> None:
        """Applies default minimizer options from the current configuration."""
        configure_default_minimizer_options(
            minimizer_type=self.config.minimizer_type,
            minimizer_algo=self.config.minimizer_algo,
            strategy=self.config.strategy,
            print_level=self.config.print_level,
            minuit2_storage_level=self.config.minuit2_storage_level
        )

    def clear_output(self) -> None:
        """Resets all fit output variables to their initial states."""
        self.minimizer = None
        self.nll = None
        self.nom_nll = None
        self.min_nll = None
        self.fit_result = None
        self.status = None

        ROOT = cached_import("ROOT")
        self.minos_set = ROOT.RooArgSet()
        self.cond_set = ROOT.RooArgSet()
        self.scan_set = ROOT.RooArgSet()

        self.Hessian_matrix = None
        self.eigen_values = ROOT.TVectorD()
        self.eigen_vectors = ROOT.TMatrixD()
     
    def has_discrete_nuisance(self) -> bool:
        """Checks if discrete nuisance parameters are defined.

        Returns
        -------
        bool
            True if discrete nuisances are present, False otherwise.
        """
        return self.discrete_nuisance.has_discrete_nuisance()

    def set_cms_runtimedef_map(self, data: Dict[str, int]) -> None:
        """Sets multiple CMS runtime definitions from a dictionary.

        Parameters
        ----------
        data : dict
            A dictionary mapping definition names to integer values (flags).

        Raises
        ------
        RuntimeError
            If the 'runtimedef' namespace is not available in ROOT.
        """
        cms_runtimedef = self.cms_runtimedef
        if cms_runtimedef is None:
            raise RuntimeError(
                'Failed to set CMS runtime defines: namespace "runtimedef" is undefined.'
            )
        for name, value in data.items():
            cms_runtimedef.set(name, value)
            self.stdout.info(f'Set CMS runtimedef "{name}" = {value}')

    def set_cms_runtimedef(self, name: str, value: int) -> None:
        """Sets a single CMS runtime definition.

        Parameters
        ----------
        name : str
            The name of the definition.
        value : int
            The integer value to set.
        """
        if self.cms_runtimedef is not None:
            self.set_cms_runtimedef_map({name: value})

    def get_cms_runtimedef(self, name: str, default: int = 0) -> int:
        """Gets the value of a CMS runtime definition.

        Parameters
        ----------
        name : str
            The name of the definition.
        default : int
            The value to return if the definition is not found.

        Returns
        -------
        int
            The value of the runtime definition.
        """
        cms_runtimedef = self.cms_runtimedef
        is_defined = (
            cms_runtimedef is not None and
            cms_runtimedef.definesByString_.find(name)
            != cms_runtimedef.definesByString_.end()
        )
        if not is_defined:
            return default
        return int(cms_runtimedef.definesByString_[name])

    def init_cms_runtimedef_map(
        self,
        expr: Optional[Union[str, Dict]] = None,
        ignore_if_not_applicable: bool = True
    ) -> None:
        """Initializes CMS runtime definitions from a string or dictionary.

        Parameters
        ----------
        expr : str or dict, optional
            A comma-separated string (e.g., "DEF1=1,DEF2=0") or a dictionary.
        ignore_if_not_applicable : bool
            If True, does not raise an error if 'runtimedef' namespace is missing.
        """
        cms_runtimedef = self.cms_runtimedef
        if cms_runtimedef is None:
            if not ignore_if_not_applicable:
                raise RuntimeError(
                    'Failed to set CMS runtime defines: namespace "cms_runtimedef" is undefined.'
                )
            return

        cms_runtimedef_map = combine_dict(self._DEFAULT_RUNTIMEDEF_)
        if isinstance(expr, str):
            tokens = split_str(expr, sep=',', remove_empty=True)
            for token in tokens:
                name_value = split_str(token, sep='=')
                if (len(name_value) != 2) or (not name_value[1].isdigit()):
                    raise ValueError(
                        f'Invalid token in CMS runtimedef expression: "{token}"'
                    )
                name, value = str(name_value[0]), int(name_value[1])
                cms_runtimedef_map[name] = value
        elif isinstance(expr, dict):
            cms_runtimedef_map = combine_dict(cms_runtimedef_map, expr)
        elif expr is not None:
            raise ValueError(f'Invalid CMS runtimedef expression: "{expr}"')

        self.set_cms_runtimedef_map(cms_runtimedef_map)

    def configure(self, **kwargs: Any) -> None:
        """Configures the minimizer with various options.

        Parameters
        ----------
        **kwargs
            Keyword arguments for configuration. Special keys include 'minos_set',
            'cond_set', 'scan_set', and 'nll_commands'. Other keys update
            the main minimizer config.
        """
        minos_set = kwargs.pop('minos_set', None)
        cond_set = kwargs.pop('cond_set', None)
        scan_set = kwargs.pop('scan_set', None)
        if minos_set is not None:
            self.minos_set = minos_set
        if cond_set is not None:
            self.cond_set = cond_set
        if scan_set is not None:
            self.scan_set = scan_set

        # configure nll commands
        nll_commands = kwargs.pop('nll_commands', [])
        if nll_commands:
            self.set_nll_commands(nll_commands)

        # configure minimizer settings
        self.config.update(**kwargs)

        # (deprecated) for sigma finding algorithm
        self.scan_options = {
            k: v for k, v in kwargs.items() if k not in self._SCAN_EXCLUDE_CONFIG_
        }

    def configure_nll(
        self,
        constrain: Optional["ROOT.RooArgSet"] = None,
        global_observables: Optional["ROOT.RooArgSet"] = None,
        conditional_observables: Optional["ROOT.RooArgSet"] = None,
        update: bool = False,
        **kwargs: Any
    ) -> None:
        """Configures options for creating the NLL.

        Parameters
        ----------
        constrain : "ROOT.RooArgSet", optional
            Set of nuisance parameters to constrain.
        global_observables : "ROOT.RooArgSet", optional
            Set of global observables.
        conditional_observables : "ROOT.RooArgSet", optional
            Set of conditional observables.
        update : bool
            If True, update existing commands instead of replacing them.
        **kwargs
            Additional keyword arguments for NLL creation, like 'range'.
        """
        command_map = self.create_nll_commands(
            constrain=constrain,
            global_observables=global_observables,
            conditional_observables=conditional_observables,
            **kwargs
        )
        if update:
            self.nll_commands.update(command_map)
        else:
            self.nll_commands = command_map

        if not kwargs.get('range'):
            self.nll_commands.pop("RangeWithName", None)
        if not kwargs.get('split_range'):
            self.nll_commands.pop("SplitRange", None)

        self.nll = None

    def set_nll_commands(self, nll_commands: List["ROOT.RooCmdArg"]) -> None:
        """Sets the NLL creation commands from a list.

        Parameters
        ----------
        nll_commands : list of "ROOT.RooCmdArg"
            A list of RooFit command arguments for NLL creation.
        """
        command_map = {cmd.GetName(): cmd for cmd in nll_commands}
        self.nll_commands = command_map

    def create_nll_commands(
        self,
        constrain: Optional["ROOT.RooArgSet"] = None,
        global_observables: Optional["ROOT.RooArgSet"] = None,
        conditional_observables: Optional["ROOT.RooArgSet"] = None,
        **kwargs: Any
    ) -> Dict[str, "ROOT.RooCmdArg"]:
        """Creates a dictionary of RooFit commands for NLL construction.

        Parameters
        ----------
        constrain : "ROOT.RooArgSet", optional
            Parameters to constrain.
        global_observables : "ROOT.RooArgSet", optional
            Global observables.
        conditional_observables : "ROOT.RooArgSet", optional
            Conditional observables.
        **kwargs
            Additional options like 'num_cpu', 'offset', 'range', etc.

        Returns
        -------
        dict
            A dictionary mapping command names to RooCmdArg objects.
        """
        ROOT = cached_import("ROOT")
        commands = []
        if 'num_cpu' in kwargs:
            commands.append(ROOT.RooFit.NumCPU(kwargs['num_cpu'], 3))
        if 'offset' in kwargs:
            commands.append(ROOT.RooFit.Offset(kwargs['offset']))
        if kwargs.get('range'):
            commands.append(ROOT.RooFit.Range(kwargs['range']))
        if kwargs.get('split_range'):
            commands.append(ROOT.RooFit.SplitRange())
        if 'batch_mode' in kwargs and hasattr(ROOT.RooFit, "BatchMode"):
            commands.append(ROOT.RooFit.BatchMode(kwargs['batch_mode']))
        if ('eval_backend' in kwargs and hasattr(ROOT.RooFit, "EvalBackend")
                and root_version >= (6, 30, 0)):
            commands.append(ROOT.RooFit.EvalBackend(kwargs['eval_backend']))
        if ('int_bin_precision' in kwargs and hasattr(ROOT.RooFit,
                                                     "IntegrateBins")):
            commands.append(
                ROOT.RooFit.IntegrateBins(kwargs['int_bin_precision']))
        if constrain is not None:
            commands.append(ROOT.RooFit.Constrain(constrain))
            #self.stdout.warning("WARNING: Use of `Constrain` option from createNLL is not recommended", "red")
        if global_observables is not None:
            commands.append(ROOT.RooFit.GlobalObservables(global_observables))
        if conditional_observables is not None:
            commands.append(
                ROOT.RooFit.ConditionalObservables(conditional_observables))

        return {cmd.GetName(): cmd for cmd in commands}

    def create_nll(
        self,
        nll_commands: Optional[List["ROOT.RooCmdArg"]] = None,
        dataset: Optional["ROOT.RooAbsData"] = None
    ) -> "ROOT.RooAbsReal":
        """Creates the Negative Log-Likelihood (NLL) variable.

        Parameters
        ----------
        nll_commands : list of "ROOT.RooCmdArg", optional
            A list of RooFit commands to use. If None, uses stored commands.
        dataset : "ROOT.RooAbsData", optional
            The dataset to use. If None, uses the stored dataset.

        Returns
        -------
        "ROOT.RooAbsReal"
            The NLL variable.
        """
        if self.nll and self.config.reuse_nll:
            return self.nll

        if self.pdf is None:
            raise RuntimeError('Failed to create NLL: PDF not initialized.')
        if dataset is None:
            if not self.data:
                raise RuntimeError('Failed to create NLL: data not initialized.')
            dataset = self.data

        ROOT = cached_import("ROOT")
        if nll_commands is None:
            nll_commands = list(self.nll_commands.values())

        for command in nll_commands:
            if command.GetName() == "RangeWithName":
                range_name = command.getString(0)
                self.stdout.info(
                    f'Using the range "{range_name}" for NLL calculation.')

        processed_commands = self._process_nll_commands(dataset, nll_commands)

        if root_version >= (6, 26, 0):
            nll_command_list = ROOT.RooLinkedList()
            for command in processed_commands:
                nll_command_list.Add(command)
            if (self.pdf.InheritsFrom("RooSimultaneousOpt") and root_version >= (6, 30, 0)):
                self.stdout.info("Using createNLLImpl for RooSimultaneousOpt")
                nll = self.pdf.createNLLImpl(dataset, nll_command_list)
            else:
                nll = self.pdf.createNLL(dataset, nll_command_list)
        else:
            nll = self.pdf.createNLL(dataset, *processed_commands)

        if not nll.GetName():
            nll_name = f"nll_{self.pdf.GetName()}_{dataset.GetName()}"
            nll.SetName(nll_name)

        # fix memory leak
        ROOT.SetOwnership(nll, True)
        self.nll = nll
        return nll

    def _process_nll_commands(
        self,
        dataset: "ROOT.RooAbsData",
        nll_commands: List["ROOT.RooCmdArg"]
    ) -> List["ROOT.RooCmdArg"]:
        """Internal helper to process NLL commands for backward compatibility.

        Parameters
        ----------
        dataset : "ROOT.RooAbsData"
            The dataset being used.
        nll_commands : list of "ROOT.RooCmdArg"
            The list of commands to process.

        Returns
        -------
        list of "ROOT.RooCmdArg"
            The processed list of commands.
        """
        nll_command_map = {cmd.GetName(): cmd for cmd in nll_commands}

        if root_version >= (6, 26, 0):
            # Fix range bug in older ROOT versions
            if root_version < (6, 28, 0):
                use_named_range = 'RangeWithName' in nll_command_map
                use_split_range = 'SplitRange' in nll_command_map
                ROOT = cached_import("ROOT")
                if (use_named_range and use_split_range and
                        isinstance(self.pdf, ROOT.RooSimultaneous)):
                    named_ranges = split_str(
                        nll_command_map['RangeWithName'].getString(0), sep=',')
                    index_cat = self.pdf.indexCat()
                    for named_range in named_ranges:
                        for i in range(index_cat.size()):
                            index_cat.setIndex(i)
                            cat_label = index_cat.getLabel()
                            pdf_cat = self.pdf.getPdf(cat_label)
                            observable = pdf_cat.getObservables(
                                dataset).first()
                            range_name = f"{named_range}_{cat_label}"
                            if observable.hasRange(range_name):
                                value_range = observable.getRange(range_name)
                                observable.setRange(
                                    named_range, value_range[0], value_range[1])
                    nll_command_map.pop('SplitRange')
                    self.stdout.warning(
                        "Renamed observable ranges to fix a bug in ROOT.")
            return list(nll_command_map.values())

        if len(nll_command_map) <= 6:
            return list(nll_command_map.values())

        # For ROOT < 6.26, createNLL only accepts up to 6 arguments
        removable_names = ['NumCPU', 'IntegrateBins']
        removed_names = []
        for name in removable_names:
            if name in nll_command_map:
                nll_command_map.pop(name)
                removed_names.append(name)
            if len(nll_command_map) <= 6:
                self.stdout.warning(
                    f'Max number (6) of NLL commands reached for this ROOT version. '
                    f'Removed commands: {", ".join(removed_names)}.'
                )
                return list(nll_command_map.values())

        raise RuntimeError(
            'Due to a bug in ROOT < 6.26, createNLL cannot have more than 6 arguments. '
            f'Please consider removing some commands from: {list(nll_command_map.keys())}'
        )

    def create_minimizer(self) -> None:
        """Creates and configures a RooMinimizer instance."""
        ROOT = cached_import("ROOT")
        if not self.nll:
            raise RuntimeError('NLL not initialized.')

        self.caching_nll.set_nll(self.nll)
        self.caching_nll.set_hide_categories(True)

        if self.minimizer is None or not self.config.reuse_minimizer:
            self.configure_default_minimizer_options() # TODO: remove
            self.minimizer = ROOT.RooMinimizer(self.nll)
            self.minimizer.setMinimizerType(self.config.minimizer_type)
            self.minimizer.setStrategy(self.config.strategy)
            self.minimizer.setEps(self.config.eps)
            self.minimizer.setOffsetting(self.config.minimizer_offset)
            self.minimizer.optimizeConst(self.config.optimize)
            self.minimizer.setEvalErrorWall(self.config.do_ee_wall)
            self.minimizer.setPrintEvalErrors(self.config.num_ee)
            self.minimizer.setVerbose(self.config.verbose)
            self.minimizer.setPrintLevel(self.config.print_level)
            if self.config.error_level >= 0:
                self.minimizer.setErrorLevel(self.config.error_level)
            self.minimizer.setProfile(self.config.timer)

            num_params = self.pdf.getVariables().getSize()
            if self.config.max_calls > 0:
                self.minimizer.setMaxFunctionCalls(self.config.max_calls)
            else:
                self.minimizer.setMaxFunctionCalls(5000 * num_params)

            if self.config.max_iters > 0:
                self.minimizer.setMaxIterations(self.config.max_iters)

        self.caching_nll.set_hide_categories(False)

    def set_fit_range(self, name: Optional[str],
                      split_range: bool = True) -> None:
        """Sets the named range for the fit.

        Parameters
        ----------
        name : str, optional
            The name of the range to use. If None, the range is unset.
        split_range : bool
            Whether to use the SplitRange option for simultaneous fits.
        """
        ROOT = cached_import("ROOT")
        self.nll = None
        if name:
            self.nll_commands["RangeWithName"] = ROOT.RooFit.Range(name)
        else:
            self.nll_commands.pop("RangeWithName", None)

        if split_range:
            self.nll_commands['SplitRange'] = ROOT.RooFit.SplitRange()
        else:
            self.nll_commands.pop("SplitRange", None)

    def unset_fit_range(self) -> None:
        """Removes any named range constraints from the fit."""
        self.set_fit_range(None, False)

    def expand_poi_bounds(self, threshold: float = 0.1) -> bool:
        """Expands POI bounds if the fit result is close to a boundary.

        Parameters
        ----------
        threshold : float
            The fractional distance from the boundary to trigger an expansion.

        Returns
        -------
        bool
            True if any parameter bounds were expanded.
        """
        ROOT = cached_import("ROOT")
        if not self.auto_bounds_pois and not self.max_bounds_pois:
            return False

        expanded_bounds = False
        pois_to_check = [
            ('max', self.max_bounds_pois),
            ('both', self.auto_bounds_pois)
        ]

        for bound_type, pois in pois_to_check:
            if not pois:
                continue

            orig_pois_at_min, new_pois_at_min = ROOT.RooArgSet(), ROOT.RooArgSet()
            orig_pois_at_max, new_pois_at_max = ROOT.RooArgSet(), ROOT.RooArgSet()

            expand_min = (bound_type == 'both')
            expand_max = True
            RooArgSet.expand_parameters_range(
                pois, threshold, expand_max, expand_min,
                orig_pois_at_min, new_pois_at_min,
                orig_pois_at_max, new_pois_at_max
            )

            threshold_pc = threshold * 100
            for orig_poi, new_poi in zip(orig_pois_at_min, new_pois_at_min):
                expanded_bounds = True
                self.stdout.info(
                    f"Parameter {orig_poi.GetName()} value {orig_poi.getVal()} is within "
                    f"{threshold_pc}% of low boundary {orig_poi.getMin()}. Enlarging range "
                    f"to [{new_poi.getMin()}, {new_poi.getMax()}]."
                )
            for orig_poi, new_poi in zip(orig_pois_at_max, new_pois_at_max):
                expanded_bounds = True
                self.stdout.info(
                    f"Parameter {orig_poi.GetName()} value {orig_poi.getVal()} is within "
                    f"{threshold_pc}% of high boundary {orig_poi.getMax()}. Enlarging range "
                    f"to [{new_poi.getMin()}, {new_poi.getMax()}]."
                )
        return expanded_bounds

    def check_param_boundary(self) -> None:
        """Checks if any floating parameters are near their boundaries after a fit."""
        ROOT = cached_import("ROOT")
        if not self.nll:
            self.stdout.warning('Failed to check boundary: NLL not set.')
            return

        nll_params = self.nll.getParameters(self.data.get())
        if self.poi:
            nll_params.remove(self.poi)
        ROOT.RooStats.RemoveConstantParameters(nll_params)
        nll_params = RooArgSet.select_by_class(nll_params, 'RooRealVar')
        boundary_params = RooArgSet.get_boundary_parameters(nll_params)

        if boundary_params:
            self.stdout.warning(
                'Found parameters near boundary (within 1 sigma) after fit:')
            for param in boundary_params:
                self.stdout.warning(
                    f"  Parameter = {param.GetName()}, Value = {param.getVal():.4f}, "
                    f"Range = [{param.getMin():.4f}, {param.getMax():.4f}], "
                    f"Error = [{param.getErrorLo():.4f}, {param.getErrorHi():.4f}]",
                    bare=True
                )

    def get_nll_val(self) -> float:
        """Calculates the current NLL value, including corrections.

        Returns
        -------
        float
            The total NLL value.
        """
        if not self.nll:
            return float('nan')
        correction = 0.0
        if self.discrete_backend == DiscreteBackend.ROOFIT:
            for mp in self.discrete_nuisance.multipdfs:
                correction += mp.getCorrection()
        return self.nll.getVal() + correction

    def get_floating_nll_params(self) -> "ROOT.RooArgSet":
        """Returns the set of floating parameters in the NLL.

        Returns
        -------
        "ROOT.RooArgSet"
            A set of non-constant parameters.
        """
        ROOT = cached_import("ROOT")
        if not self.nll:
            raise RuntimeError('NLL not initialized.')
        nll_params = self.nll.getParameters(self.data.get())
        ROOT.RooStats.RemoveConstantParameters(nll_params)
        return nll_params

    def print_floating_nll_params(self) -> None:
        """Prints the names and values of all floating parameters in the NLL."""
        nll_params = self.get_floating_nll_params()
        self.stdout.info("Floating parameters in NLL:")
        for param in nll_params:
            if param.InheritsFrom('RooRealVar'):
                self.stdout.info(f"  {param.GetName()}: {param.getVal()}")
            elif param.InheritsFrom('RooCategory'):
                self.stdout.info(
                    f"  {param.GetName()}: {param.getCurrentIndex()}")
            else:
                self.stdout.info(f"  {param.GetName()}")

    def save_fit_result(self) -> None:
        """Saves the RooFitResult from the last minimization."""
        ROOT = cached_import("ROOT")
        if not self.minimizer:
            self.stdout.warning('Failed to save fit result: minimizer not set.')
            return
        fit_result = self.minimizer.save()
        if fit_result:
            ROOT.SetOwnership(fit_result, True)
        self.fit_result = fit_result
        
    def minimize(
        self,
        nll: Optional["ROOT.RooAbsReal"] = None,
        cascade: bool = True,
        **kwargs: Any
    ) -> int:
        """Performs the minimization (fit).

        This is the main entry point for running a fit. It handles configuration,
        NLL creation, choice of minimization strategy, and post-fit calculations
        like HESSE and MINOS.

        Parameters
        ----------
        nll : "ROOT.RooAbsReal", optional
            An existing NLL object to use. If None, a new one is created.
        cascade : bool
            Flag to enable cascade minimization.
        **kwargs
            Additional configuration options passed to `self.configure`.

        Returns
        -------
        int
            The final status code of the minimization.
        """

        self.configure(**kwargs)

        if self.discrete_backend == DiscreteBackend.ROOFIT:
            self.config.optimize = 0
            self.stdout.info(
                'Set optimize to 0 for RooFit PDF with discrete nuisances.')
  
        self.nll = nll or self.create_nll()
        self.nom_nll = self.get_nll_val()
        self.min_nll = None
        self.discrete_nuisance.set_freeze_flag(
            self.config.freeze_disassociated_params)
            
        if self.cond_set:
            nll_variables = self.nll.getVariables()
            selected_variables = nll_variables.selectCommon(self.cond_set)
            selected_variables.assignValueOnly(self.cond_set)
            RooArgSet.set_constant_state(selected_variables, True)

        self.create_minimizer()

        status = 0
        nll_variables = self.nll.getVariables()
        perform_minimization = RooArgSet.select_by_constant_state(
            nll_variables, False)

        if not perform_minimization:
            self.stdout.info('No floating parameters found. Skipping minimization.')
            self.min_nll = self.get_nll_val()
        else:
            self.discrete_nuisance.freeze_discrete_params(True)

            # Actual minimization is done here
            if (self.has_discrete_nuisance() and
                    self.config.do_discrete_iteration):
                status = self.discrete_minimize(cascade=cascade)
            else:
                status = self.robust_minimize(cascade=cascade)

            if self.config.improve:
                self.minimizer.improve()
            if self.config.hesse:
                self.minimizer.hesse()
            if self.config.eigen:
                self.eigen_analysis()
            if self.config.minos:
                if self.minos_set.size() > 0:
                    self.minimizer.minos(self.minos_set)
                else:
                    self.minimizer.minos()

            self.discrete_nuisance.freeze_discrete_params(False)

            if self.config.check_boundary:
                self.check_param_boundary()

            self.min_nll = self.get_nll_val()

            if self.config.scan:
                self.find_sigma()
            if self.minimizer is not None:
                self.save_fit_result()
            if self.cond_set:
                nll_variables = self.nll.getVariables()
                selected_variables = nll_variables.selectCommon(self.cond_set)
                selected_variables.assign(self.cond_set)

        if not self.config.reuse_minimizer:
            self.minimizer = None

        self.status = status
        return status

    def robust_minimize(self, cascade: bool = True) -> int:
        """Performs a robust minimization with customized retry strategy.

        Parameters
        ----------
        cascade : bool
            If True, enables the retry logic on failure.

        Returns
        -------
        int
            The final fit status.
        """
        self.stdout.debug('Begin robust minimization.')
        minimizer_type = self.config.minimizer_type
        minimizer_algo = self.config.minimizer_algo

        if self.get_cms_runtimedef("MINIMIZER_no_analytic", 1) == 0:
            successful_analytic = self.caching_nll.set_analytic_barlow_beeston(
                True)
            if successful_analytic:
                self.stdout.info(
                    "Remaking minimizer for analytic Barlow-Beeston in CachingNLL.")
                self.minimizer = None
        else:
            self.caching_nll.set_analytic_barlow_beeston(False)

        if self.minimizer is None:
            self.create_minimizer()

        if self.config.prefit_eps > 0:
            self.stdout.info('Begin prefit minimization.')
            self.minimizer.setStrategy(self.config.prefit_strategy)
            self.minimizer.setEps(self.config.prefit_eps)
            self.single_minimize(minimizer_type, minimizer_algo)
            self.minimizer.setStrategy(self.config.strategy)
            self.minimizer.setEps(self.config.eps)

        def require_cascade(fit_status: int) -> bool:
            return cascade and (fit_status not in [0, 1])

        status = self.single_minimize(minimizer_type, minimizer_algo)
        expanded_pois = self.expand_poi_bounds()

        retry_policy = RetryPolicy.parse(self.config.retry_policy)
        retries_left = self.config.retry if retry_policy != RetryPolicy.NORETRY else 0

        initial_snapshot = None
        if self.config.retry_from_initial:
            initial_params_all = self.nll.getParameters(self.data.get())
            initial_snapshot = initial_params_all.snapshot()
            self.stdout.info("Saved initial parameter snapshot for retries.")

        eps = self.config.eps
        strategy = self.config.strategy

        while (retries_left > 0 and (require_cascade(status) or expanded_pois or
                                     (eps != self.config.eps and
                                      retry_policy == RetryPolicy.DYNAMIC_EPS_CONSERVATIVE))):
            retries_left -= 1
            last_status = status
            self.stdout.warning(
                f'Fit failed with status={status}, eps={eps}, strategy={strategy}.')

            if not expanded_pois:
                if retry_policy in [RetryPolicy.DYNAMIC_EPS,
                                    RetryPolicy.DYNAMIC_EPS_CONSERVATIVE]:
                    eps_ratio = self.config.retry_eps_ratio
                    eps *= eps_ratio if require_cascade(status) else 1 / eps_ratio
                elif retry_policy == RetryPolicy.DYNAMIC_STRATEGY and strategy < 2:
                    strategy += 1

            self.stdout.info(
                f'Retrying with eps={eps} and strategy={strategy}.')
            self.minimizer.setEps(eps)
            self.minimizer.setStrategy(strategy)

            if initial_snapshot is not None:
                self.stdout.info("Restoring initial parameter snapshot.")
                initial_params_all.assign(initial_snapshot)

            status = self.single_minimize(minimizer_type, minimizer_algo)
            expanded_pois = self.expand_poi_bounds()

            if not require_cascade(last_status) and require_cascade(
                    status) and retries_left > 1:
                retries_left = 1

        if status not in [0, 1]:
            self.stdout.error(f'Fit failed with final status = {status}.')

        self.minimizer.setStrategy(self.config.strategy)
        self.minimizer.setEps(self.config.eps)
        self.caching_nll.set_analytic_barlow_beeston(False)
        return status

    def single_minimize(self, minimizer_type: str, minimizer_algo: str) -> int:
        """Performs a single minimization cycle.

        Parameters
        ----------
        minimizer_type : str
            The minimizer type (e.g., 'Minuit2').
        minimizer_algo : str
            The algorithm to use (e.g., 'Migrad').

        Returns
        -------
        int
            The status of this minimization attempt.
        """
        self.stdout.debug('Begin single minimization.')
        if self.minimizer is None:
            self.create_minimizer()

        self.discrete_nuisance.freeze_discrete_params(True)
        if self.config.set_zero_point:
            self.caching_nll.set_nll(self.nll)
        else:
            self.caching_nll.set_nll()

        self.caching_nll.set_zero_point()
        if self.config.prefit_hesse:
            self.minimizer.hesse()
            self.caching_nll.update_zero_point()

        status = self.minimizer.minimize(minimizer_type, minimizer_algo)

        if self.config.postfit_hesse:
            self.caching_nll.update_zero_point()
            self.minimizer.hesse()

        self.caching_nll.clear_zero_point()
        self.discrete_nuisance.freeze_discrete_params(False)
        return status

    def discrete_minimize(self, cascade: bool = True) -> int:
        """Minimization involving discrete nuisances.

        Parameters
        ----------
        cascade : bool
            Whether to use robust minimization for sub-fits.

        Returns
        -------
        int
            The final fit status.
        """
        status = 0
        if self.config.do_short_combination:
            self.stdout.info(
                'Begin discrete minimization with short combinations.')
            with timer() as t_total:
                status = self.robust_minimize(cascade=cascade)
                self.min_nll = self.get_nll_val()
                prev_nll = self.min_nll
            self.stdout.info(
                f'First overall minimization finished in {t_total.interval:.3f} s.')

            with timer() as t_iter:
                max_iter = self.config.max_short_combination_iteration
                min_tol = self.config.discrete_min_tol
                num_iteration = 0
                for i in range(max_iter):
                    num_iteration = i + 1
                    self.stdout.info(f'Current iteration: {num_iteration}')
                    status = self.iterative_minimize(cascade=cascade)
                    delta_nll = abs(prev_nll - self.min_nll)
                    self.stdout.info(
                        f'Prev NLL={prev_nll:.4f}, Min NLL={self.min_nll:.4f}, Delta NLL={delta_nll:.4f}')
                    if delta_nll < min_tol:
                        self.stdout.info(
                            f'Delta NLL is within tolerance of {min_tol}.')
                        break
                    prev_nll = self.min_nll
            self.stdout.info(
                f'Discrete minimization finished in {num_iteration} iterations ({t_iter.interval:.3f} s).')
        else:
            self.stdout.info(
                'Begin discrete minimization with full combinations.')
            with timer() as t_total:
                ROOT = cached_import("ROOT")
                clean_snapshot = ROOT.RooArgSet()
                nll_params = self.nll.getParameters(self.data.get())
                nll_params.remove(self.discrete_nuisance.multipdf_cats)
                nll_params.snapshot(clean_snapshot)

                self.multiple_minimize(
                    mode=0, clean_snapshot=clean_snapshot, cascade=cascade)
                if len(self.discrete_nuisance.multipdfs) > 1:
                    self.multiple_minimize(
                        mode=1, clean_snapshot=clean_snapshot, cascade=cascade)
                    self.multiple_minimize(
                        mode=2, clean_snapshot=clean_snapshot, cascade=cascade)

                if self.discrete_nuisance.freeze_flag:
                    self.discrete_nuisance.freeze_discrete_params(True)
                    status = self.robust_minimize(cascade=cascade)
                    self.discrete_nuisance.freeze_discrete_params(False)
            self.stdout.info(
                f'Discrete minimization finished in {t_total.interval:.3f} s.')

        final_combination = self.discrete_nuisance.get_current_pdf_indices()
        self.stdout.info(f'Final index combination: {list(final_combination)}')
        return status
        
    # taken from https://github.com/cms-analysis/HiggsAnalysis-CombinedLimit/blob/main/src/CascadeMinimizer.cc
    def iterative_minimize(self, cascade: bool = True) -> int:
        """Performs one iteration of discrete nuisance parameter minimization."""
        ROOT = cached_import("ROOT")
        with timer() as t:
            min_tol = self.config.discrete_min_tol
            if self.min_nll is None:
                self.min_nll = self.get_nll_val()
            if abs(self.min_nll - self.get_nll_val()) > min_tol:
                self.robust_minimize(cascade=cascade)

            nll_params_all = self.nll.getParameters(self.data.get())
            all_snapshot = nll_params_all.snapshot()
            pre_min_nll = self.min_nll

            self.discrete_nuisance.freeze_discrete_params(True)

            params_to_freeze = ROOT.RooArgSet(self.discrete_nuisance.all_params)
            params_to_freeze.remove(self.discrete_nuisance.multipdf_params)
            params_to_freeze.add(self.poi)
            ROOT.RooStats.RemoveConstantParameters(params_to_freeze)
            RooArgSet.set_constant_state(params_to_freeze, True)

            nll_params = self.nll.getParameters(self.data.get())
            nll_params.remove(self.discrete_nuisance.multipdf_cats)
            ROOT.RooStats.RemoveConstantParameters(nll_params)
            clean_snapshot = nll_params.snapshot()

            status = 0
            # start from simplest scan, this is the full scan if do_short_combination is off
            new_pdf_index_found = self.multiple_minimize(
                clean_snapshot=clean_snapshot, cascade=cascade, mode=0
            )

            RooArgSet.set_constant_state(params_to_freeze, False)

            if new_pdf_index_found:
                status = self.robust_minimize(cascade=cascade)
                self.min_nll = self.get_nll_val()
            else:
                nll_params_all.assign(all_snapshot)
                self.min_nll = pre_min_nll

            self.discrete_nuisance.freeze_discrete_params(False)
        self.stdout.info(f'Finished iteration in {t.interval:.3f} s.')
        return status
        
    # taken from https://github.com/cms-analysis/HiggsAnalysis-CombinedLimit/blob/main/src/CascadeMinimizer.cc
    def multiple_minimize(
        self,
        clean_snapshot: "ROOT.RooArgSet",
        cascade: bool = True,
        mode: int = 0,
        contributing_indices: Optional[List[np.ndarray]] = None
    ) -> bool:
        """Performs minimization over multiple combinations of discrete parameters."""
        if not self.has_discrete_nuisance():
            raise RuntimeError(
                'multiple_minimize requires discrete nuisances.')

        # Temporarily set fast but less robust fit settings
        minimizer_no_analytic_tmp = self.get_cms_runtimedef(
            "MINIMIZER_no_analytic", 1)
        self.set_cms_runtimedef("MINIMIZER_no_analytic", 1)
        prefit_eps_tmp, self.config.prefit_eps = self.config.prefit_eps, 0
        strategy_tmp, self.config.strategy = self.config.strategy, 0
        self.caching_nll.set_nll(self.nll)

        best_indices = self.discrete_nuisance.get_current_pdf_indices()
        self.stdout.info(f'Current index combination: {list(best_indices)}')
        self.stdout.info(f'Current NLL: {self.get_nll_val()}')

        if mode == 0 or contributing_indices is None:
            contributing_indices = self.discrete_nuisance.create_contributing_indices()

		# keep hold of best fitted parameters
        nll_params = self.nll.getParameters(self.data.get())
        nll_params.remove(self.discrete_nuisance.multipdf_cats)
        nll_params_snapshot = nll_params.snapshot()

        if self.config.multimin_mask_channels:
            self.caching_nll.set_mask_non_discrete_channels(True)
        if self.config.multimin_hide_constants:
            self.caching_nll.set_hide_constants(True)
            if self.config.multimin_mask_constraints:
                self.caching_nll.set_mask_constraints(True)
            self.minimizer = None

        if mode in [0, 1]:
            n_comb = self.discrete_nuisance.get_n_orthogonal_combination()
            self.stdout.info(
                f'Generating {n_comb} orthogonal index combinations.')
            combinations = self.discrete_nuisance.get_orthogonal_combinations()
        else:
            n_comb = self.discrete_nuisance.get_n_orthogonal_combination(
                contributing_indices)
            self.stdout.info(f'Generating {n_comb} index combinations.')
            combinations = self.discrete_nuisance.get_total_combinations(
                contributing_indices)

		# reorder combinations starting from indices closest to the best indices
        combinations = self.discrete_nuisance.reorder_combinations(
            combinations, best_indices)
		# filter combinations that are not contributing
        combinations = self.discrete_nuisance.filter_combinations(
            combinations, contributing_indices)
        self.stdout.info(
            f'Total combinations after filtering: {len(combinations)}')

        mask_channels_ex = (self.config.multimin_mask_channels == 2)
        new_discrete_minimum = False
        # skip the best fit case if already done
        i_start = 1 if mode != 0 else 0
        self.stdout.info(
            f'Begin fast loop minimization of {len(combinations) - i_start} index combinations.')

        with timer() as t:
            max_deviation = 5
            for i, combination in enumerate(combinations[i_start:]):
                changed_index = self.discrete_nuisance.set_category_indices(combination)
                if i > 0:
                    nll_params.assignValueOnly(clean_snapshot)

                if mask_channels_ex:
                    self.discrete_nuisance.fix_non_target_cats(changed_index)
                    self.caching_nll.set_mask_non_discrete_channels(True)

                self.discrete_nuisance.freeze_discrete_params(True)
                self.robust_minimize(cascade=cascade)
                if mask_channels_ex:
                    self.discrete_nuisance.float_all_cats()
                    self.caching_nll.set_mask_non_discrete_channels(False)
                self.discrete_nuisance.freeze_discrete_params(False)

                current_nll = self.get_nll_val()
                delta_nll = current_nll - self.min_nll
                self.stdout.debug(
                    f'Index: {list(combination)}, NLL={current_nll:.4f}, DeltaNLL={delta_nll:.4f}')

                # Found a new minimum
                if delta_nll < 0:
                    self.min_nll = current_nll
                    nll_params_snapshot.assignValueOnly(nll_params)
                    # set the best indices again
                    if not np.array_equal(best_indices, combination):
                        self.stdout.info(
                            f'Found better minimum at {list(combination)}. '
                            f'New NLL={current_nll:.4f}, DeltaNLL={delta_nll:.4f}.')
                        new_discrete_minimum = True
                        best_indices = combination.copy()

                # Pruning strategy: if a combination is much worse, discard it
                if mode == 1 and delta_nll > max_deviation:
                    index_diff = np.where(best_indices != combination)[0]
                    if len(index_diff) == 1:
                        diff_idx = index_diff[0]
                        cat = self.discrete_nuisance.multipdf_cats.at(diff_idx)
                        cat_index = cat.getIndex()
                        if cat_index != best_indices[diff_idx]:
                            contributing_indices[diff_idx][cat_index] = 0
                            pdf_name = self.discrete_nuisance.multipdfs.at(diff_idx).GetName()
                            self.stdout.info(
                                f'Pruning PDF index {cat_index} from multipdf "{pdf_name}" due to large NLL.')

        n_run = len(combinations) - i_start
        time_per_comb = (t.interval / n_run) if n_run > 0 else 0
        self.stdout.info(
            f'Done {n_run} combinations in {t.interval:.3f} s '
            f'({time_per_comb:.4f} s per combination). New minimum? {new_discrete_minimum}')

        self.discrete_nuisance.set_category_indices(best_indices)
        nll_params.assignValueOnly(nll_params_snapshot)

        # Restore original settings
        self.set_cms_runtimedef("MINIMIZER_no_analytic", minimizer_no_analytic_tmp)
        self.config.prefit_eps = prefit_eps_tmp
        self.config.strategy = strategy_tmp
        if self.config.multimin_mask_channels:
            self.caching_nll.set_mask_non_discrete_channels(False)
        if self.config.multimin_hide_constants:
            self.caching_nll.set_hide_constants(False)
            if self.config.multimin_mask_constraints:
                self.caching_nll.set_mask_constraints(False)
            self.minimizer = None

        return new_discrete_minimum
    
    def find_sigma(self) -> None:
        """(Deprecated) Finds the N-sigma uncertainty for parameters."""
        ROOT = cached_import("ROOT")
        if self.scan_set.getSize() == 0:
            attached_set = self.nll.getVariables()
            ROOT.RooStats.RemoveConstantParameters(attached_set)
            self.scan_set = attached_set

        for v in self.scan_set:
            if not v.InheritsFrom("RooRealVar"):
                continue
            variables = self.pdf.getVariables()
            ROOT.RooStats.RemoveConstantParameters(variables)
            variables.add(v, True)
            snapshot = variables.snapshot()

            n_sigma_abs = abs(self.config.n_sigma)
            val = v.getVal()
            err = n_sigma_abs * v.getError()

            min_nll = self.min_nll
            hi = self._find_sigma(min_nll, val + err, val, v,
                                  self.scan_options, n_sigma_abs,
                                  self.config.precision, self.config.eps)
            variables.assign(snapshot)
            lo = self._find_sigma(min_nll, val - err, val, v,
                                  self.scan_options, -n_sigma_abs,
                                  self.config.precision, self.config.eps)
            variables.assign(snapshot)
            self.min_nll = min_nll

            lo_val = lo if not math.isnan(lo) else -1.0 * v.getError()
            hi_val = hi if not math.isnan(hi) else +1.0 * v.getError()
            v.setAsymError(lo_val, hi_val)
            v.Print()

    # _____________________________________________________________________________
    # Find the value of sigma evaluated at a specified nsigma, assuming NLL -2logL is roughly parabolic in par.
    # The precision is specified as a fraction of the error, or based on the Minuit default tolerance.
    # Based on https://svnweb.cern.ch/trac/atlasoff/browser/PhysicsAnalysis/HiggsPhys/HSG3/WWDileptonAnalysisCode/HWWStatisticsCode/trunk/macros/findSigma.C
    # by Aaron Armbruster <aaron.james.armbruster@cern.ch> and adopted by Tim Adye <T.J.Adye@rl.ac.uk>.
    def _find_sigma(
        self, nll_min: float, val_guess: float, val_mle: float,
        par: "ROOT.RooRealVar", scan_options: Dict, n_sigma: float,
        precision: float, fit_tol: float
    ) -> float:
        """(Internal) Iteratively finds the parameter value at a given sigma."""
        ROOT = cached_import("ROOT")
        max_iter = 25
        param_name = par.GetName()
        val_guess = self.use_limits(par, val_guess)
        direction = +1 if n_sigma >= 0.0 else -1
        n_damping = 1
        damping_factor = 1.0
        guess_to_corr = {}
        front_str = f'ExtendedMinimizer::findSigma[{par.GetName()} @ {n_sigma}sigma]'

        if precision <= 0.0:
            tol = fit_tol if fit_tol > 0.0 else 1.0
            eps = 0.001 * tol
            precision = 5.0 * eps / (n_sigma**2)

        temp_options = scan_options.copy()
        snapshot = self.cond_set.snapshot()

        for i in range(max_iter):
            self.stdout.info(f'{front_str} Iter {i + 1}: start at {val_guess:.4f}')
            val_pre = val_guess

            poi_set = ROOT.RooArgSet(par).snapshot()
            poi_set.first().setVal(val_guess)

            scan_options['reuse_nll'] = 1
            scan_options['scan'] = 0

            self.minimize(cond_set=poi_set, **scan_options)

            self.cond_set = snapshot
            scan_options.clear()
            scan_options.update(temp_options)

            nll = self.min_nll
            t_mu = 2.0 * (nll - nll_min)
            sigma_guess = abs(val_guess - val_mle)
            if t_mu > 0.01:
                sigma_guess /= math.sqrt(t_mu)
            else:
                sigma_guess *= 10.0

            corr = damping_factor * (val_pre - val_mle - n_sigma * sigma_guess)

            for guess in guess_to_corr:
                if (abs(guess - val_pre) < direction * val_pre * 0.02):
                    damping_factor *= 0.8
                    self.stdout.info(f'{front_str} Changing damping factor to {damping_factor}', bare=True)
                    n_damping += 1
                    if n_damping > 10:
                        n_damping = 1
                        damping_factor = 1.0
                    corr *= damping_factor
                    break

            val_guess -= corr
            guess_to_corr[val_pre] = corr
            val_guess = self.use_limits(par, val_guess)

            rel_precision = precision * abs(val_guess - val_mle)
            delta = val_guess - val_pre

            self.stdout.info('{} {} {:.3f} (MLE {:.3f}) -> {:.3f} (MLE {:.3f}), '
                             'change {:.3f}, precision {:.3f}, -2lnL {:.4f}, sigma(guess) {:.3f})'.format(
                                 front_str, param_name, val_pre, val_pre - val_mle, val_guess, val_guess - val_mle,
                                 delta, rel_precision, t_mu, sigma_guess), bare=True)
            self.stdout.info('{} NLL:                 {}'.format(front_str, nll), bare=True)
            self.stdout.info('{} delta(NLL):          {}'.format(front_str, nll - nll_min), bare=True)
            self.stdout.info('{} nsigma*sigma(pre):   {}'.format(front_str, abs(val_pre - val_mle)), bare=True)
            self.stdout.info('{} sigma(guess):        {}'.format(front_str, sigma_guess), bare=True)
            self.stdout.info('{} par(guess):          {}'.format(front_str, val_guess + corr), bare=True)
            self.stdout.info('{} best-fit val:        {}'.format(front_str, val_mle), bare=True)
            self.stdout.info('{} tmu:                 {}'.format(front_str, t_mu), bare=True)
            self.stdout.info('{} Precision:           {}'.format(front_str, direction*val_guess*precision), bare=True)
            self.stdout.info('{} Correction:          {}'.format(front_str, -corr), bare=True)
            self.stdout.info('{} nsigma*sigma(guess): {}'.format(front_str, abs(val_guess-val_mle)), bare=True)

            if abs(delta) <= rel_precision:
                break
        else:
            self.stdout.error(
                f'{front_str} failed after {max_iter} iterations.')
            return ROOT.TMath.QuietNaN()

        err = val_guess - val_mle
        self.stdout.info(
            f'{front_str} converged to error={err:.3f} at t_mu={t_mu:.4f} after {i+1} iterations.'
        )
        return err

    def use_limits(self, param: "ROOT.RooRealVar", value: float) -> float:
        """Clamps a value to the defined limits of a RooRealVar.

        Parameters
        ----------
        param : "ROOT.RooRealVar"
            The parameter with defined limits.
        value : float
            The value to clamp.

        Returns
        -------
        float
            The clamped value.
        """
        min_val, max_val = param.getMin(), param.getMax()
        if value < min_val:
            self.stdout.warning(
                f'Parameter {param.GetName()} value {value} limited by minimum at {min_val}.'
            )
            return min_val
        if value > max_val:
            self.stdout.warning(
                f'Parameter {param.GetName()} value {value} limited by maximum at {max_val}.'
            )
            return max_val
        return value
    
    def create_profile(
        self, var: "ROOT.RooRealVar", lo: float, hi: float, nbins: int
    ) -> Tuple["ROOT.TGraph", "ROOT.TGraph"]:
        """Creates a profiled likelihood scan for a given variable.

        Parameters
        ----------
        var : "ROOT.RooRealVar"
            The variable to scan.
        lo : float
            The lower bound of the scan range.
        hi : float
            The upper bound of the scan range.
        nbins : int
            The number of points to scan.

        Returns
        -------
        tuple of "ROOT.TGraph"
            A tuple containing the raw scan graph and a smoothed (spline) graph.
        """
        ROOT = cached_import("ROOT")
        map_poi2nll = {}

        ROOT.Math.MinimizerOptions.SetDefaultPrintLevel(-1)
        ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.FATAL)

        variables = self.pdf.getVariables()
        ROOT.RooStats.RemoveConstantParameters(variables)

        scan_opts = self.scan_options.copy()
        scan_opts['reuse_nll'] = True
        self.minimize(**scan_opts)
        map_poi2nll[var.getVal()] = 2 * self.min_nll
        snapshot = variables.snapshot()

        scan_points = np.linspace(lo, hi, nbins)
        for val in scan_points:
            variables.assign(snapshot)
            var.setVal(val)
            var.setConstant(True)
            self.minimize(**scan_opts)
            map_poi2nll[var.getVal()] = 2 * self.min_nll
            var.setConstant(False)

        variables.assign(snapshot)
        return self.prepare_profile(map_poi2nll, nbins)
    
    def prepare_profile(
        self, map_poi2nll: Dict[float, float], nbins: int
    ) -> tuple["ROOT.TGraph", "ROOT.TGraph"]:
        """Processes scan results into TGraph objects.

        Parameters
        ----------
        map_poi2nll : dict
            A dictionary mapping parameter values to 2*NLL.
        nbins : int
            The number of bins used in the scan.

        Returns
        -------
        tuple of "ROOT.TGraph"
            A tuple containing the raw and spline-interpolated graphs.
        """
        ROOT = cached_import("ROOT")

        valid_points = [
            (poi, nll) for poi, nll in map_poi2nll.items()
            if math.isfinite(nll) and abs(nll) < 1e20
        ]
        if not valid_points:
            raise ValueError("No valid points found in the profile scan.")

        valid_points.sort()
        x, y = zip(*valid_points)
        x, y = np.array(x, dtype=float), np.array(y, dtype=float)

        min_nll_idx = np.argmin(y)
        min_nll = y[min_nll_idx]
        y -= min_nll

        graph = ROOT.TGraph(len(x), x, y)
        graph.SetLineWidth(2)
        graph.SetMarkerStyle(20)

        x_min, x_max = x[0], x[-1]
        x_interp = np.linspace(x_min, x_max, nbins * 10)
        y_interp = np.array([graph.Eval(val, None, "S") for val in x_interp])

        min_interp_nll = np.min(y_interp)
        y_interp -= min_interp_nll

        graph_interp = ROOT.TGraph(len(x_interp), x_interp, y_interp)
        graph_interp.SetLineWidth(2)
        graph_interp.SetMarkerStyle(20)

        return graph, graph_interp

    def eigen_analysis(self) -> None:
        """Performs an eigenvalue analysis of the Hessian matrix from the fit."""
        ROOT = cached_import("ROOT")
        if not self.minimizer:
            self.stdout.warning(
                'Failed to get Hessian matrix: minimizer not set.')
            return

        # Obtain Hessian matrix either from patched Minuit or after inversion
        # TMatrixDSym G = Minuit2::MnHesse::lastHessian()
        last_fit = self.minimizer.lastMinuitFit()
        if not last_fit:
            self.stdout.warning(
                'Failed to get Hessian matrix: no fit performed.')
            return

        self.Hessian_matrix = last_fit.covarianceMatrix().Invert()
        if not isinstance(self.Hessian_matrix, ROOT.TMatrixDSym):
            raise ValueError('Invalid Hessian matrix obtained.')

        n = self.Hessian_matrix.GetNrows()

        # construct reduced Hessian matrix
        Gred = ROOT.TMatrixDSym(n)
        for i in range(n):
            for j in range(n):
                norm = math.sqrt(
                    self.Hessian_matrix(i, i) * self.Hessian_matrix(j, j))
                if norm > 0:
                    Gred[i][j] = self.Hessian_matrix(i, j) / norm

        # perform eigenvalue analysis using ROOT standard tools
        Geigen = ROOT.TMatrixDSymEigen(Gred)
        self.eigen_values = Geigen.GetEigenValues()
        self.eigen_vectors = Geigen.GetEigenVectors()

        self.stdout.info("Eigenvalue analysis results:")
        self.stdout.info("Eigenvalues:")
        self.eigen_values.Print()
        self.stdout.info("Eigenvectors:")
        self.eigen_vectors.Print()