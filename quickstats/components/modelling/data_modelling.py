from typing import List, Optional, Union, Dict, Callable, Tuple, Any
import numpy as np

from quickstats import semistaticmethod, timer, cached_import
from quickstats.core import mappings as mp
from quickstats.core.typing import ArrayType
from quickstats.concepts import (
    Binning,
    RealVariable,
    RealVariableSet,
    Range,
    NamedRanges,
    Histogram1D,
    AnalyticModel,
    ExtendedModel,
    MixtureModel
)
from quickstats.maths.statistics import BinEvalMode
from quickstats.components import ROOTObject
from quickstats.components.modelling import PdfFitTool
from quickstats.interface.root import RooDataSet, RooRealVar
from quickstats.utils.py_utils import get_argnames
from quickstats.utils.common_utils import (
    combine_dict,
    in_notebook
)
from quickstats.utils.roofit_utils import (
    dataset_to_histogram, 
    pdf_to_histogram
)
from .data_source import DataSource
from .predefined_models import (
    get_predefined_model,
    PredefinedModel
)

ParametersType = Union[RealVariableSet, Dict, List, str]

class DataModelling(ROOTObject):
    """
    A unified interface for modeling, fitting, and visualizing data distributions.
    
    This class orchestrates the interaction between high-level model definitions 
    (AnalyticModel), data sources (Arrays/ROOT datasets), and fitting engines (RooFit).
    
    Parameters
    ----------
    model : Union[str, AnalyticModel]
        The statistical model configuration.
        - **String**: Name of a built-in standard model (e.g., "Gaussian", "CrystalBall", "ExpPoly2").
          This creates a model with standard parameter defaults and prefit heuristics.
        - **AnalyticModel**: A custom model instance created by the user (e.g., using `AnalyticModel`,  
          `MixtureModel` or a specific `PredefinedModel` subclass). Use this for full control over 
          parameter ranges, values, and initialization.
    fit_range : Union[ArrayType, Dict[str, ArrayType]]
        The range(s) over which to perform the fit.
        - Tuple: `(min, max)` for a simple range.
        - Dict: `{'name': (min, max)}` for multiple named ranges (e.g. for blinding).
    bin_range : Optional[ArrayType], default=None
        The visualization/binning range `(min, max)`. Required if `fit_range` defines 
        multiple disjoint ranges.
    nbins : Optional[int], default=None
        The number of bins used for the observable variable (affects binned fits and plotting).
    fit_options : Optional[Dict], default=None
        Configuration options passed to the fitting tool (e.g., `{'minos': True}`).
    plot_options : Optional[Dict], default=None
        Configuration options for the output plots (e.g., `{'logy': True}`).
    observable_name : str, default='observable'
        The name of the observable variable in the dataset.
    norm_name : str, default='norm'
        The name of the normalization parameter (yield) when `extended=True`.
    weight_name : Optional[str], default='weight'
        The name of the weight column in the dataset.
    extended : bool, default=False
        If True, ensures the model is an extended PDF. 
        - If the model is already extended (ExtendedModel or extended MixtureModel), it is used as-is.
        - If the model is not extended, it is wrapped in an ExtendedModel with a yield parameter.
    verbosity : str, default='INFO'
        Logging verbosity level.
    """
    
    _DEFAULT_FIT_OPTION_ = {
        'prefit': True,
        'print_level': -1,
        'min_fit': 2,
        'max_fit': 3,
        'minos': False,
        'hesse': True,
        'sumw2': True,
        'asymptotic': False,
        'strategy': 1,
        'range_expand_rate': 1,
        'use_asym_error': False,
        'bin_eval_mode': 'exact',   # how PDF is evaluated per bin for chi2 and histogram
        'chi2_method': 'auto',      # chi2 estimator: auto, bakercousins, pearson, neyman
    }

    _DEFAULT_EVAL_OPTION_ = {
        'bin_range': None,
        'nbins': None
    }
    
    _DEFAULT_PLOT_OPTION_ = {
        'bin_range': None,
        'nbins_data': None,
        'nbins_pdf': 1000,
        'show_comparison': True,
        'show_params': True,
        'show_stats': True,
        'show_fit_error': True,
        'show_bin_error': True,
        'value_fmt': "{:.3g}",
        'stats_list': ["chi2/ndf"],
        'init_options': {
            'label_map': {
                'data' : "MC",
                'pdf'  : "Fit",
                'pdf.masked': "Fit (Masked)"
            }
        },
        'draw_options': {
            'comparison_options':{
                "mode": "difference",
                "ylabel": "MC - Fit",
            }
        },
        'summary_text_option': {
            'x': 0.05,
            'y': 0.9
        },
        'extra_text_option': None,
    }
    
    _DEFAULT_ROOT_CONFIG_ = {
        "SetBatch" : True,
        "TH1Sumw2" : True
    }
    
    _REQUIRE_CONFIG_ = {
        "ROOT"  : True,
        "RooFit": True
    }

    # External PDFs requiring library loading
    _EXTERNAL_PDF_ = ['RooTwoSidedCBShape']
    
    @property
    def fit_options(self) -> Dict[str, Any]:
        return self._fit_options

    @property
    def eval_options(self) -> Dict[str, Any]:
        return self._eval_options

    @property
    def plot_options(self) -> Dict[str, Any]:
        return self._plot_options

    @property
    def model(self) -> Union[AnalyticModel, ExtendedModel]:
        return self._model
        
    @property
    def functional_form(self) -> str:
        return self._model.formula
    
    @property
    def pdf_type(self) -> str:
        return self._model.pdf_type

    @property
    def observable(self) -> RealVariable:
        return self._model.observable
    
    @property
    def parameters(self) -> RealVariableSet:
        return self._model.parameters

    @property
    def norm(self) -> Optional[RealVariable]:
        if isinstance(self._model, ExtendedModel):
            return self._model.normalization
        return None

    @property
    def fit_range(self) -> NamedRanges:
        return self.observable.named_ranges

    @property
    def ranged_fit(self) -> bool:
        subranges = self.observable.named_ranges.to_list()
        return (len(subranges) > 1) or (len(subranges) == 0 and
                 ((subranges[0][0] != self.observable.range.min) or
                 (subranges[0][1] != self.observable.range.max)))

    def __init__(
        self,
        model: Union[str, AnalyticModel],
        fit_range: Union[ArrayType, Dict[str, ArrayType]],
        bin_range: Optional[ArrayType]=None,
        nbins: Optional[int]=None,
        fit_options: Optional[Dict]=None,
        eval_options: Optional[Dict]=None,
        plot_options: Optional[Dict]=None,
        observable_name: str = 'observable',
        norm_name: str = 'norm',
        weight_name: Optional[str]='weight',        
        extended: bool=False,
        verbosity: str='INFO'
    ):
        self._fit_options  = mp.concat((self._DEFAULT_FIT_OPTION_, fit_options), copy=True)
        self._plot_options = mp.concat((self._DEFAULT_PLOT_OPTION_, plot_options), copy=True)
        self._eval_options = mp.concat((self._DEFAULT_EVAL_OPTION_, eval_options), copy=True)
        roofit_config = {
            "MinimizerPrintLevel": self.fit_options.get("print_level", -1)
        }
        super().__init__(
            roofit_config=roofit_config,
            verbosity=verbosity
        )
        self.extended = extended
        self.norm_name = norm_name
        self.weight_name = weight_name
        self.result = None
        
        self.configure_model(model)
        self.configure_observable(
            name=observable_name,
            bin_range=bin_range,
            fit_range=fit_range,
            nbins=nbins
        )

    def _load_required_libraries(self, model: AnalyticModel) -> None:
        """Recursively check and load external libraries for the model."""
        if isinstance(model, ExtendedModel):
            self._load_required_libraries(model.base_model)
        elif isinstance(model, MixtureModel):
            for comp in model.components:
                self._load_required_libraries(comp)
        else:
            if model.pdf_type in self._EXTERNAL_PDF_:
                self.load_extension(model.pdf_type)

    def configure_model(
        self,
        model: Union[str, AnalyticModel]
    ) -> None:
        """
        Configure the internal model instance and load required libraries.
        """
        if isinstance(model, AnalyticModel):
            shape_model = model
        elif isinstance(model, str):
            try:
                shape_model = get_predefined_model(model)
            except ValueError:
                shape_model = AnalyticModel(formula=model)
        else:
            raise TypeError("Model must be a string (name of predefined model) or an AnalyticModel instance.")

        if self.extended:
            if isinstance(shape_model, ExtendedModel):
                self._model = shape_model
            elif isinstance(shape_model, MixtureModel) and shape_model.is_extended:
                self._model = shape_model
            else:
                norm = RealVariable(name=self.norm_name, value=1.0)
                norm.set_constant(False)
                self._model = ExtendedModel(
                    base_model=shape_model,
                    normalization=norm
                )
        else:
            self._model = shape_model

        self._load_required_libraries(self._model)

    def configure_observable(
        self,
        name: str = 'observable',
        fit_range: Optional[Union[ArrayType, Dict[str, ArrayType]]] = None,
        bin_range: Optional[ArrayType] = None,
        nbins: Optional[int] = None
    ):
        if fit_range is None:
            fit_range = (-np.infty, np.infty)
        if not isinstance(fit_range, dict):
            fit_range = {'fitRange': fit_range}
            
        if bin_range is None:
            if len(fit_range) > 1:
                raise ValueError('`bin_range` must be given if multiple fit ranges are defined')
            bin_range = next(iter(fit_range.values()))
            
        observable = RealVariable(
            name=name,
            range=bin_range,
            named_ranges=fit_range,
            nbins=nbins
        )
        self._model.observable = observable
        
    def create_model_pdf(
        self,
        return_components: bool = False
    ) -> Union["ROOT.RooAbsPdf", Dict[str, Any]]:
        """
        Create the ROOT PDF object.

        Parameters
        ----------
        return_components : bool, default=False
            If True, returns a dictionary containing the PDF and all component 
            ROOT objects (observable, parameters, etc).
        """
        obs_root = self.create_observable()

        return self._model.to_root(
            observable=obs_root,
            return_components=return_components
        )

    def create_data_source(
        self,
        data: Union[
            np.ndarray,
            "ROOT.RooDataSet",
            "ROOT.RooDataHist",
            "ROOT.TTree",
            Histogram1D,
            DataSource,
        ],
        weights: Optional[np.ndarray] = None,
    ) -> DataSource:
        ROOT = cached_import("ROOT")

        if isinstance(data, DataSource):
            return data

        kwargs = {
            'observable': self.observable,
            'weight_name': self.weight_name,
            'verbosity': self.stdout.verbosity,
        }

        if isinstance(data, np.ndarray):
            from quickstats.components.modelling import ArrayDataSource
            return ArrayDataSource(data, weights=weights, **kwargs)
        elif isinstance(data, ROOT.RooDataHist):
            from quickstats.components.modelling import RooDataHistDataSource
            return RooDataHistDataSource(data, **kwargs)
        elif isinstance(data, ROOT.RooDataSet):
            from quickstats.components.modelling import RooDataSetDataSource
            return RooDataSetDataSource(data, **kwargs)
        elif isinstance(data, ROOT.TTree):
            from quickstats.components.modelling import TreeDataSource
            return TreeDataSource(data, **kwargs)
        elif isinstance(data, Histogram1D):
            from quickstats.components.modelling import HistogramDataSource
            return HistogramDataSource(data, **kwargs)
        else:
            raise ValueError(f'Unsupported data type: "{type(data).__name__}"')
        
    def fit(
        self,
        data: Union[np.ndarray, "ROOT.RooDataSet", "ROOT.TTree", DataSource],
        weights: Optional[np.ndarray]=None,
        reset_parameters: bool = False
    ):
        with timer() as t:
            data_source = self.create_data_source(data, weights=weights)
            dataset = data_source.as_dataset()
            if dataset.numEntries() == 0:
                raise RuntimeError('No events found in the dataset. Please make sure you have specified the '
                                   'correct fit range and that the input data is not empty.')
            fit_options = combine_dict(self.fit_options)
            do_prefit = fit_options.pop('prefit', True)

            if reset_parameters:
                self.model.restore_snapshot('initial')

            if do_prefit:
                if isinstance(self.model, ExtendedModel):
                    base_model = self.model.base_model
                else:
                    base_model = self.model
                
                if isinstance(base_model, PredefinedModel):
                    base_model.prefit(data_source)

            if self.model.num_floating == 0:
                self.stdout.warning(
                    'Model has no floating parameters. Fit will fail. Make sure to initialize '
                    'model parameters with ranges or use parameters.set_constant(False).'
                )
            
            model_pdf = self.create_model_pdf()
            
            fit_tool = PdfFitTool(model_pdf, dataset, verbosity=self.stdout.verbosity)
            fit_kwargs = {}
            for key in get_argnames(fit_tool.mle_fit):
                if key in fit_options:
                    fit_kwargs[key] = fit_options[key]
            fit_kwargs['fit_range'] = ','.join(self.fit_range.names)
            fit_kwargs['eval_bin_range'] = self.eval_options.get('bin_range', None)
            fit_kwargs['eval_nbins'] = self.eval_options.get('nbins', None)
            fit_kwargs['use_asym_error'] = self.fit_options.get('use_asym_error', True)
            fit_kwargs['bin_eval_mode'] = self.fit_options.get('bin_eval_mode', 'exact')
            fit_kwargs['chi2_method'] = self.fit_options.get('chi2_method', 'auto')
            fit_kwargs['extended'] = self.extended
            fit_result = fit_tool.mle_fit(**fit_kwargs)
            
        if fit_result is not None:
            self.parameters.copy_data(fit_result.parameters)
            
        self.result = fit_result
        self.stdout.info(f"Task finished. Total time taken: {t.interval:.3f}s")
        return fit_result

    def sample_parameters(
        self,
        size: int = 1,
        seed: Optional[int] = None,
        code: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        if not self.result:
            raise RuntimeError('No fit result available. Did you perform a fit?')
        return self.result.randomize_parameters(size=size, seed=seed, code=code, fmt='dict')

    def get_summary(self):
        summary = {
            'configuration': {
                'functional_form': self.functional_form,
                'parameters': self.parameters.data,
                'observable': self.observable.data,
                'fit_options': mp.concat((self.fit_options,), copy=True)
            },
            'fit_result': None if self.result is None else self.result.to_dict()
        }
        return summary

    def create_observable(self):
        return self.observable.to_root()

    def create_observables(self):
        ROOT = cached_import("ROOT")
        return ROOT.RooArgSet(self.create_observable())

    def create_histogram(
        self,
        bin_range: Optional[ArrayType]=None,
        nbins: Optional[int] = None
    ):
        pdf = self.create_model_pdf()
        nbins = nbins or self.observable.nbins
        if not nbins:
            raise ValueError(f'`nbins` must be given when observable binning is not specified')
        bin_range = Range.create(bin_range) if bin_range else self.observable.range
        if not bin_range.is_finite():
            raise ValueError(f'`bin_range` cannot be infinite')
        observables = self.create_observables()
        histogram = pdf_to_histogram(
            pdf,
            observables,
            nbins=nbins,
            bin_range=bin_range
        )
        return histogram

    def create_histogram(
        self,
        bin_range: Optional[ArrayType] = None,
        nbins: Optional[int] = None,
    ) -> Histogram1D:
        from quickstats.interface.root.RooAbsPdf import RooAbsPdf
        from quickstats.concepts.binning import Binning

        pdf = self.create_model_pdf()
        nbins = nbins or self.observable.nbins
        if not nbins:
            raise ValueError("`nbins` must be given when observable binning is not specified")

        bin_range = Range.create(bin_range) if bin_range else self.observable.range
        if not bin_range.is_finite():
            raise ValueError("`bin_range` cannot be infinite")

        obs_root = self.create_observable()
        bin_edges = np.linspace(bin_range.min, bin_range.max, nbins + 1)
        binning = Binning(bin_edges)

        bin_eval_mode = BinEvalMode.parse(
            self.fit_options.get('bin_eval_mode', 'exact')
        )

        return RooAbsPdf.to_histogram1d(
            pdf,
            obs_root,
            bin_edges=bin_edges,
            bin_eval_mode=bin_eval_mode,
            scale_by_expected=self.extended,
            scale_factor=1.0,
        )
        
    def create_plot(
        self,
        data: Union[np.ndarray, "ROOT.RooDataSet", "ROOT.TTree", DataSource],
        weights: Optional[np.ndarray] = None,
        saveas: Optional[str] = None,
    ):
        if not self.result:
            raise RuntimeError('No fit result available. Did you perform a fit?')
        from quickstats.plots import DataModelingPlot
        ROOT = cached_import("ROOT")
        data_source = self.create_data_source(data, weights=weights)
        dataset = data_source.as_dataset()
        pdf = self.create_model_pdf()
        plot_options = mp.concat((self.plot_options,), copy=True)
        if plot_options.get('nbins_data') is None:
            if self.observable.nbins is None:
                raise RuntimeError('`nbins_data` not set in plot options')
            plot_options['nbins_data'] = self.observable.nbins
        if plot_options.get('bin_range') is None:
            obs_range = self.observable.range
            if not obs_range.is_finite():
                raise RuntimeError('`bin_range` not set in plot options')
            plot_options['bin_range'] = (obs_range.min, obs_range.max)
        data_hist = dataset_to_histogram(
            dataset,
            nbins=plot_options['nbins_data'],
            bin_range=plot_options['bin_range'],
            evaluate_error=plot_options['show_bin_error'],
        )
        observables = self.create_observables()
        pdf_hist = self.create_histogram(
            nbins=plot_options['nbins_pdf'],
            bin_range=plot_options['bin_range']
        )
        pdf_hist_data_binning = self.create_histogram(
            nbins=plot_options['nbins_data'],
            bin_range=plot_options['bin_range'],
        )
        subranges = self.observable.named_ranges.to_list()
        pdf_hist.reweight(data_hist, subranges=subranges, inplace=True)
        pdf_hist_data_binning.reweight(data_hist, subranges=subranges, inplace=True)
        if self.ranged_fit:
            def blind_condition(x, y):
                mask = np.full(x.shape, True)
                for subrange in subranges:
                    mask &= ~((x > subrange[0]) & (x < subrange[1]))
                return mask
            data_hist.mask(blind_condition)
            pdf_hist.mask(blind_condition)
            pdf_hist_data_binning.mask(blind_condition)
        data_map = {
            'data': data_hist,
            'pdf': pdf_hist,
            'pdf_data_binning': pdf_hist_data_binning
            
        }
        plotter = DataModelingPlot(
            data_map=data_map,
            analytic_model=True,
            **plot_options['init_options']
        )

        summary_kwargs = {
            "value_fmt" : plot_options["value_fmt"],
            "show_params" : plot_options['show_params'],
            "show_stats" : plot_options["show_stats"],
            "show_fit_error" : plot_options["show_fit_error"],
            "stats_list" : plot_options["stats_list"],
            "show_header": False
        }
        summary_text = self.result.get_summary_text(**summary_kwargs)
        if summary_text:
            options = plot_options.get('summary_text_option', {})
            plotter.add_text(summary_text, **options)
        
        extra_text_option = plot_options.get("extra_text_option", None)
        if extra_text_option is not None:
            if isinstance(extra_text_option, dict):
                plotter.add_text(**extra_text_option)
            elif isinstance(extra_text_option, list):
                for options in extra_text_option:
                    plotter.add_text(**options)
            else:
                raise ValueError('invalid format for the plot option "extra_text_option"')
                
        draw_options = mp.concat((plot_options.get('draw_options'),), copy=True)
        draw_options.setdefault('xlabel', self.observable.name)
        draw_options['primary_target'] = 'data'
        if plot_options['show_comparison']:
            comparison_options = mp.concat((draw_options.get('comparison_options'),), copy=True)
            comparison_options['components'] = [
                {
                    "reference": "pdf_data_binning",
                    "target": "data",
                }
            ]
        else:
            comparison_options = None
        draw_options['comparison_options'] = comparison_options

        axes = plotter.draw(
            data_targets=['data'],
            model_targets=['pdf'],
            **draw_options
        )
        if saveas is not None:
            plotter.figure.savefig(saveas, bbox_inches="tight")
        if in_notebook():
            import matplotlib.pyplot as plt
            plt.show()
        return axes