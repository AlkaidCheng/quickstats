# data_modelling.py
from typing import Any, Dict, List, Optional, Union

import numpy as np

from quickstats import cached_import, semistaticmethod, timer
from quickstats.core import mappings as mp
from quickstats.core.typing import ArrayLike, ArrayType
from quickstats.concepts import (
    AnalyticModel,
    Binning,
    ExtendedModel,
    Histogram1D,
    MixtureModel,
    NamedRanges,
    Range,
    RealVariable,
    RealVariableSet,
)
from quickstats.maths.statistics import BinEvalMode
from quickstats.components import ROOTObject
from quickstats.interface.root import (
    ExtendedMode,
    RooAbsPdf,
    RooDataSet,
    RooRealVar,
)
from quickstats.utils.common_utils import combine_dict, in_notebook
from quickstats.utils.py_utils import get_argnames
from quickstats.utils.roofit_utils import dataset_to_histogram

from .pdf_fit_tool import PdfFitTool
from .data_source import DataSource
from .array_data_source import ArrayDataSource
from .histogram_data_source import HistogramDataSource
from .roodatahist_data_source import RooDataHistDataSource
from .roodataset_data_source import RooDataSetDataSource
from .tree_data_source import TreeDataSource
from .predefined_models import PredefinedModel, get_predefined_model

ParametersType = Union[RealVariableSet, Dict, List, str]


class DataModelling(ROOTObject):
    """A unified interface for modelling, fitting, and visualizing 1-D data distributions.

    Fits a single observable against a parametric PDF using RooFit's
    maximum-likelihood engine.  Orchestrates model construction
    (``AnalyticModel``), data ingestion (arrays, ROOT datasets, histograms),
    and the fitting engine (``PdfFitTool``).

    Parameters
    ----------
    model : str or AnalyticModel
        The statistical model configuration.

        * **String**: name of a built-in predefined model (e.g. ``"Gaussian"``,
          ``"DSCB"``, ``"ExpPoly2"``).  Creates a model with standard parameter
          defaults and prefit heuristics.
        * **AnalyticModel**: a custom model instance (e.g. ``AnalyticModel``,
          ``MixtureModel``, or a specific ``PredefinedModel`` subclass).  Use
          this for full control over parameter ranges, values, and
          initialization.

    fit_range : array-like or dict
        Range(s) over which to perform the fit.

        * ``(min, max)`` tuple for a single range.
        * ``{"name": (min, max)}`` dict for multiple named ranges (e.g. for
          sideband / blinded fits).

    bin_range : array-like, optional
        Visualization and binning range ``(min, max)``.  Required when
        ``fit_range`` defines more than one disjoint range.
    nbins : int, optional
        Number of bins for the observable (affects binned fits and plots).
    fit_options : dict, optional
        Overrides for fitting defaults.  See
        ``_DEFAULT_FIT_OPTION_`` for available keys.
    plot_options : dict, optional
        Overrides for plotting defaults.  See ``_DEFAULT_PLOT_OPTION_`` for
        available keys.
    observable_name : str, optional
        Name of the observable variable in the dataset.  Default is
        ``"observable"``.
    norm_name : str, optional
        Name of the yield parameter when ``extended=True``.  Default is
        ``"norm"``.
    weight_name : str, optional
        Name of the weight column in the dataset.  Default is ``"weight"``.
    extended : bool, optional
        If ``True``, wraps the model in an ``ExtendedModel`` with a floating
        yield parameter named ``norm_name``.  Has no effect when the model is
        already extended (``ExtendedModel`` or ``MixtureModel`` with yields).
        Default is ``False``.
    verbosity : str, optional
        Logging verbosity level.  Default is ``"INFO"``.
    """

    _DEFAULT_FIT_OPTION_: Dict[str, Any] = {
        "prefit": True,
        "print_level": -1,
        "min_fit": 2,
        "max_fit": 3,
        "minos": False,
        "hesse": True,
        "sumw2": True,
        "asymptotic": False,
        "strategy": 1,
        "range_expand_rate": 1,
        "use_asym_error": False,
        "bin_eval_mode": "exact",
        "chi2_method": "auto",
        "chi2_extended": "auto",
        # Binning used for post-fit chi2 evaluation.
        # Ignored when the input data is already a Histogram1D or RooDataHist
        # (the histogram's own binning is always used in those cases).
        "eval_binning": None,
    }

    _DEFAULT_PLOT_OPTION_: Dict[str, Any] = {
        "bin_range": None,
        "nbins_data": None,
        "nbins_pdf": 1000,
        "show_comparison": True,
        "show_params": True,
        "show_stats": True,
        "show_fit_error": True,
        "show_bin_error": True,
        "value_fmt": "{:.3g}",
        "stats_list": ["chi2/ndf"],
        "init_options": {
            "label_map": {
                "data": "Data",
                "pdf": "Model",
                "pdf.masked": "Model (Masked)",
            }
        },
        "draw_options": {
            "comparison_options": {
                "mode": "difference",
                "ylabel": "Data - Model",
            }
        },
        "summary_text_option": {"x": 0.05, "y": 0.9},
        "extra_text_option": None,
    }

    _DEFAULT_ROOT_CONFIG_: Dict[str, Any] = {
        "SetBatch": True,
        "TH1Sumw2": True,
    }

    _REQUIRE_CONFIG_: Dict[str, bool] = {
        "ROOT": True,
        "RooFit": True,
    }

    _EXTERNAL_PDF_: List[str] = ["RooTwoSidedCBShape"]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def fit_options(self) -> Dict[str, Any]:
        return self._fit_options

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
    def extended(self) -> bool:
        return self._extended

    @property
    def ranged_fit(self) -> bool:
        subranges = self.observable.named_ranges.to_list()
        return (len(subranges) > 1) or (
            len(subranges) == 1
            and (
                subranges[0][0] != self.observable.range.min
                or subranges[0][1] != self.observable.range.max
            )
        )

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        model: Union[str, AnalyticModel],
        fit_range: Union[ArrayType, Dict[str, ArrayType]],
        bin_range: Optional[ArrayType] = None,
        nbins: Optional[int] = None,
        fit_options: Optional[Dict] = None,
        plot_options: Optional[Dict] = None,
        observable_name: str = "observable",
        norm_name: str = "norm",
        weight_name: Optional[str] = "weight",
        extended: bool = False,
        verbosity: str = "INFO",
    ) -> None:
        self._fit_options = mp.concat((self._DEFAULT_FIT_OPTION_, fit_options), copy=True)
        self._plot_options = mp.concat((self._DEFAULT_PLOT_OPTION_, plot_options), copy=True)
        roofit_config = {
            "MinimizerPrintLevel": self.fit_options.get("print_level", -1)
        }
        super().__init__(roofit_config=roofit_config, verbosity=verbosity)
        self._extended: bool = extended
        self.norm_name = norm_name
        self.weight_name = weight_name
        self.result: Optional[Any] = None

        self.configure_model(model)
        self.configure_observable(
            name=observable_name,
            bin_range=bin_range,
            fit_range=fit_range,
            nbins=nbins,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _model_is_extended(self) -> bool:
        """Return ``True`` if the model already carries yield parameters."""
        return isinstance(self._model, ExtendedModel) or (
            isinstance(self._model, MixtureModel) and self._model.is_extended
        )

    def _load_required_libraries(self, model: AnalyticModel) -> None:
        """Recursively load external ROOT libraries required by ``model``."""
        if isinstance(model, ExtendedModel):
            self._load_required_libraries(model.base_model)
        elif isinstance(model, MixtureModel):
            for component in model.components:
                self._load_required_libraries(component)
        elif model.pdf_type in self._EXTERNAL_PDF_:
            self.load_extension(model.pdf_type)

    @staticmethod
    def _resolve_binning(
        binning: Optional[Union[ArrayLike, Binning]],
        observable: RealVariable,
    ) -> Binning:
        """Resolve a binning specification to a ``Binning`` object.

        Parameters
        ----------
        binning : array-like, Binning, or None
            Bin edges, a ``Binning`` instance, or ``None``.  When ``None``,
            the observable's own nbins and range are used.
        observable : RealVariable
            The observable, used as a fallback when ``binning`` is ``None``.

        Returns
        -------
        Binning
            The resolved ``Binning`` object.

        Raises
        ------
        ValueError
            If ``binning`` is ``None`` and the observable has no nbins set.
        """
        if binning is None:
            if observable.nbins is None:
                raise ValueError(
                    "`nbins` must be set on the observable when no binning is provided."
                )
            return Binning(bins=observable.nbins, bin_range=observable.range)
        if isinstance(binning, Binning):
            return binning
        return Binning(bins=np.asarray(binning))

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def configure_model(self, model: Union[str, AnalyticModel]) -> None:
        """Build and store the internal model, wrapping as extended if requested.

        Parameters
        ----------
        model : str or AnalyticModel
            Model specification.

        Raises
        ------
        TypeError
            If ``model`` is neither a string nor an ``AnalyticModel``.
        """
        if isinstance(model, str):
            try:
                shape_model = get_predefined_model(model)
            except ValueError:
                shape_model = AnalyticModel(formula=model)
        elif isinstance(model, AnalyticModel):
            shape_model = model
        else:
            raise TypeError(
                "Model must be a string (predefined model name) or an AnalyticModel instance."
            )

        self._model = shape_model
        self._load_required_libraries(self._model)

        if self.extended and not self._model_is_extended():
            norm = RealVariable(name=self.norm_name, value=1.0)
            norm.set_constant(False)
            self._model = ExtendedModel(base_model=shape_model, normalization=norm)

    def configure_observable(
        self,
        name: str = "observable",
        fit_range: Optional[Union[ArrayType, Dict[str, ArrayType]]] = None,
        bin_range: Optional[ArrayType] = None,
        nbins: Optional[int] = None,
    ) -> None:
        """Configure the observable variable on the model.

        Parameters
        ----------
        name : str, optional
            Observable name.  Default is ``"observable"``.
        fit_range : array-like or dict, optional
            Fit range(s).  Defaults to ``(-inf, inf)``.
        bin_range : array-like, optional
            Binning range.  Inferred from ``fit_range`` when omitted and only
            one range is defined.
        nbins : int, optional
            Number of bins.

        Raises
        ------
        ValueError
            If multiple fit ranges are given without an explicit ``bin_range``.
        """
        if fit_range is None:
            fit_range = (-np.inf, np.inf)
        if not isinstance(fit_range, dict):
            fit_range = {"fitRange": fit_range}

        if bin_range is None:
            if len(fit_range) > 1:
                raise ValueError(
                    "`bin_range` must be given when multiple fit ranges are defined."
                )
            bin_range = next(iter(fit_range.values()))

        self._model.observable = RealVariable(
            name=name,
            range=bin_range,
            named_ranges=fit_range,
            nbins=nbins,
        )

    # ------------------------------------------------------------------
    # PDF and data-source creation
    # ------------------------------------------------------------------

    def create_model_pdf(
        self,
        return_components: bool = False,
    ) -> Union["ROOT.RooAbsPdf", Dict[str, Any]]:
        """Create and return the ROOT PDF object.

        Parameters
        ----------
        return_components : bool, optional
            If ``True``, return a dict of all constituent ROOT objects.
            Default is ``False``.

        Returns
        -------
        ROOT.RooAbsPdf or dict
            The PDF, or a component dictionary when ``return_components=True``.
        """
        return self._model.to_root(
            observable=self.create_observable(),
            return_components=return_components,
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
        """Wrap ``data`` in the appropriate ``DataSource`` subclass.

        Parameters
        ----------
        data : array-like, ROOT dataset, Histogram1D, or DataSource
            Input data.  Accepted types:

            * ``np.ndarray``: raw event values → ``ArrayDataSource``.
            * ``ROOT.RooDataHist``: binned ROOT dataset → ``RooDataHistDataSource``.
            * ``ROOT.RooDataSet``: unbinned ROOT dataset → ``RooDataSetDataSource``.
            * ``ROOT.TTree``: ROOT tree → ``TreeDataSource``.
            * ``Histogram1D``: Python histogram → ``HistogramDataSource``.
            * ``DataSource``: returned unchanged.

        weights : np.ndarray, optional
            Event weights; only used when ``data`` is a numpy array.

        Returns
        -------
        DataSource
            The wrapped data source.

        Raises
        ------
        ValueError
            If ``data`` is of an unsupported type.
        """
        if isinstance(data, DataSource):
            return data

        ROOT = cached_import("ROOT")
        kwargs = {
            "observable": self.observable,
            "weight_name": self.weight_name,
            "verbosity": self.stdout.verbosity,
        }

        if isinstance(data, np.ndarray):
            return ArrayDataSource(data, weights=weights, **kwargs)
        if isinstance(data, ROOT.RooDataHist):
            return RooDataHistDataSource(data, **kwargs)
        if isinstance(data, ROOT.RooDataSet):
            return RooDataSetDataSource(data, **kwargs)
        if isinstance(data, ROOT.TTree):
            return TreeDataSource(data, **kwargs)
        if isinstance(data, Histogram1D):
            return HistogramDataSource(data, **kwargs)

        raise ValueError(f'Unsupported data type: "{type(data).__name__}"')

    def create_observable(self) -> "ROOT.RooRealVar":
        """Return the ROOT observable variable."""
        return self.observable.to_root()

    def create_observables(self) -> "ROOT.RooArgSet":
        """Return a ``RooArgSet`` containing the single ROOT observable."""
        ROOT = cached_import("ROOT")
        return ROOT.RooArgSet(self.create_observable())

    def create_histogram(
        self,
        binning: Optional[Union[ArrayLike, Binning]] = None,
    ) -> Histogram1D:
        """Evaluate the fitted PDF over a binning and return a model ``Histogram1D``.

        The returned histogram has ``bin_errors=None`` (model histogram with no
        statistical uncertainty).  Bin evaluation uses the ``bin_eval_mode``
        fit option (default ``"exact"``); normalisation follows ``chi2_extended``
        resolved against the built PDF.

        Parameters
        ----------
        binning : array-like, Binning, or None, optional
            Bin edges or a ``Binning`` instance.  When ``None``, the
            observable's own nbins and range are used.

        Returns
        -------
        Histogram1D
            Model histogram with ``bin_errors=None``.

        Raises
        ------
        ValueError
            If ``binning`` is ``None`` and the observable has no nbins set,
            or if the resolved bin range is infinite.
        """
        pdf = self.create_model_pdf()
        resolved_binning = self._resolve_binning(binning, self.observable)


        obs_root = self.create_observable()
        bin_eval_mode = BinEvalMode.parse(self.fit_options.get("bin_eval_mode", "exact"))
        chi2_extended = ExtendedMode.parse(self.fit_options.get("chi2_extended", "auto"))
        scale_by_expected = RooAbsPdf.resolve_extended_mode(pdf, chi2_extended)

        return RooAbsPdf.to_histogram1d(
            pdf,
            obs_root,
            bin_edges=resolved_binning.bin_edges,
            bin_eval_mode=bin_eval_mode,
            scale_by_expected=scale_by_expected,
            scale_factor=1.0,
        )

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(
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
        reset_parameters: bool = False,
    ) -> Optional[Any]:
        """Fit the model to data.

        Parameters
        ----------
        data : array-like, ROOT dataset, Histogram1D, or DataSource
            Input data in any format accepted by :meth:`create_data_source`.
        weights : np.ndarray, optional
            Event weights; only used when ``data`` is a numpy array.
        reset_parameters : bool, optional
            If ``True``, restore the model to its initial parameter snapshot
            before fitting.  Default is ``False``.

        Returns
        -------
        RooFitResult or None
            The fit result, or ``None`` if the fit failed.

        Raises
        ------
        RuntimeError
            If the dataset is empty after construction.
        """
        with timer() as t:
            data_source = self.create_data_source(data, weights=weights)
            dataset = data_source.as_dataset()

            if dataset.numEntries() == 0:
                raise RuntimeError(
                    "No events found in the dataset. Check the fit range and "
                    "that the input data is not empty."
                )

            fit_options = combine_dict(self.fit_options)
            do_prefit = fit_options.pop("prefit", True)

            if reset_parameters:
                self.model.restore_snapshot("initial")

            if do_prefit:
                base_model = (
                    self.model.base_model
                    if isinstance(self.model, ExtendedModel)
                    else self.model
                )
                if isinstance(base_model, PredefinedModel):
                    base_model.prefit(data_source)

            if self.model.num_floating == 0:
                self.stdout.warning(
                    "Model has no floating parameters. Fit will fail. "
                    "Initialize parameter ranges or call parameters.set_constant(False)."
                )

            model_pdf = self.create_model_pdf()
            fit_tool = PdfFitTool(model_pdf, dataset, verbosity=self.stdout.verbosity)

            fit_kwargs: Dict[str, Any] = {
                key: fit_options[key]
                for key in get_argnames(fit_tool.mle_fit)
                if key in fit_options
            }
            fit_kwargs["fit_range"] = ",".join(self.fit_range.names)
            fit_kwargs["use_asym_error"] = self.fit_options.get("use_asym_error", True)
            fit_kwargs["bin_eval_mode"] = self.fit_options.get("bin_eval_mode", "exact")
            fit_kwargs["chi2_method"] = self.fit_options.get("chi2_method", "auto")
            fit_kwargs["extended"] = self.fit_options.get("chi2_extended", "auto")
            fit_kwargs["eval_binning"] = (
                None
                if isinstance(data_source, (RooDataHistDataSource, HistogramDataSource))
                else self.fit_options.get("eval_binning")
            )

            fit_result = fit_tool.mle_fit(**fit_kwargs)

        if fit_result is not None:
            self.parameters.copy_data(fit_result.parameters)

        self.result = fit_result
        self.stdout.info(f"Task finished. Total time taken: {t.interval:.3f}s")
        return fit_result

    # ------------------------------------------------------------------
    # Post-fit utilities
    # ------------------------------------------------------------------

    def sample_parameters(
        self,
        size: int = 1,
        seed: Optional[int] = None,
        code: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """Sample parameters from the post-fit covariance matrix.

        Parameters
        ----------
        size : int, optional
            Number of samples.  Default is ``1``.
        seed : int, optional
            Random seed.
        code : int, optional
            Covariance matrix code.

        Returns
        -------
        dict[str, np.ndarray]
            Sampled parameter values keyed by parameter name.

        Raises
        ------
        RuntimeError
            If no fit result is available.
        """
        if not self.result:
            raise RuntimeError("No fit result available. Did you perform a fit?")
        return self.result.randomize_parameters(size=size, seed=seed, code=code, fmt="dict")

    def get_summary(self) -> Dict[str, Any]:
        """Return a serialisable summary of the model configuration and fit result."""
        return {
            "configuration": {
                "functional_form": self.functional_form,
                "parameters": self.parameters.data,
                "observable": self.observable.data,
                "fit_options": mp.concat((self.fit_options,), copy=True),
            },
            "fit_result": None if self.result is None else self.result.to_dict(),
        }

    def create_plot(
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
        saveas: Optional[str] = None,
    ):
        """Create and return a data-model comparison plot.

        Parameters
        ----------
        data : array-like, ROOT dataset, Histogram1D, or DataSource
            Input data for the plot.  Any format accepted by
            :meth:`create_data_source` is supported.  When the data source
            already carries its own binning (``Histogram1D`` or
            ``RooDataHist``), the plot binning must be compatible (i.e. a
            coarser rebinning of the source binning); an incompatible
            ``nbins_data`` in ``plot_options`` will raise an error.
        weights : np.ndarray, optional
            Event weights; only used when ``data`` is a numpy array.
        saveas : str, optional
            File path to save the figure.  If ``None``, the figure is not
            saved.

        Returns
        -------
        tuple[matplotlib.axes.Axes, ...]
            Main axes and (if ``show_comparison=True``) comparison axes.

        Raises
        ------
        RuntimeError
            If no fit result is available or required plot options are
            missing.
        ValueError
            If the requested plot binning is incompatible with the binning
            of a ``Histogram1D`` or ``RooDataHist`` data source.
        """
        if not self.result:
            raise RuntimeError("No fit result available. Did you perform a fit?")

        from quickstats.plots import DataModelingPlot

        data_source = self.create_data_source(data, weights=weights)
        plot_options = mp.concat((self.plot_options,), copy=True)

        if plot_options.get("nbins_data") is None:
            if self.observable.nbins is None:
                raise RuntimeError("`nbins_data` not set in plot options.")
            plot_options["nbins_data"] = self.observable.nbins

        if plot_options.get("bin_range") is None:
            obs_range = self.observable.range
            if not obs_range.is_finite():
                raise RuntimeError("`bin_range` not set in plot options.")
            plot_options["bin_range"] = (obs_range.min, obs_range.max)

        # Build the plot binning from nbins_data and bin_range.
        # For unbinned sources this drives histogram creation; for binned
        # sources (RooDataHistDataSource, HistogramDataSource) it triggers
        # automatic rebinning if the binning is compatible.
        plot_binning = Binning(
            bins=plot_options["nbins_data"],
            bin_range=plot_options["bin_range"],
        )

        data_hist = data_source.as_histogram(binning=plot_binning)

        pdf_hist = self.create_histogram(
            binning=Binning(
                bins=plot_options["nbins_pdf"],
                bin_range=plot_options["bin_range"],
            )
        )
        pdf_hist_data_binning = self.create_histogram(
            binning=Binning(
                bins=plot_options["nbins_data"],
                bin_range=plot_options["bin_range"],
            )
        )

        subranges = self.observable.named_ranges.to_list()
        pdf_hist.reweight(data_hist, subranges=subranges, inplace=True)
        pdf_hist_data_binning.reweight(data_hist, subranges=subranges, inplace=True)

        if self.ranged_fit:
            def blind_condition(x, y):
                mask = np.ones(x.shape, dtype=bool)
                for lo, hi in subranges:
                    mask &= ~((x > lo) & (x < hi))
                return mask

            data_hist.mask(blind_condition)
            pdf_hist.mask(blind_condition)
            pdf_hist_data_binning.mask(blind_condition)

        plotter = DataModelingPlot(
            data_map={
                "data": data_hist,
                "pdf": pdf_hist,
                "pdf_data_binning": pdf_hist_data_binning,
            },
            analytic_model=True,
            **plot_options["init_options"],
        )

        summary_text = self.result.get_summary_text(
            value_fmt=plot_options["value_fmt"],
            show_params=plot_options["show_params"],
            show_stats=plot_options["show_stats"],
            show_fit_error=plot_options["show_fit_error"],
            stats_list=plot_options["stats_list"],
            show_header=False,
        )
        if summary_text:
            plotter.add_text(summary_text, **plot_options.get("summary_text_option", {}))

        extra = plot_options.get("extra_text_option")
        if extra is not None:
            if isinstance(extra, dict):
                plotter.add_text(**extra)
            elif isinstance(extra, list):
                for opts in extra:
                    plotter.add_text(**opts)
            else:
                raise ValueError('Invalid format for plot option "extra_text_option".')

        draw_options = mp.concat((plot_options.get("draw_options"),), copy=True)
        draw_options.setdefault("xlabel", self.observable.name)
        draw_options["primary_target"] = "data"

        if plot_options["show_comparison"]:
            comparison_options = mp.concat(
                (draw_options.get("comparison_options"),), copy=True
            )
            comparison_options["components"] = [
                {"reference": "pdf_data_binning", "target": "data"}
            ]
        else:
            comparison_options = None
        draw_options["comparison_options"] = comparison_options

        axes = plotter.draw(
            data_targets=["data"],
            model_targets=["pdf"],
            **draw_options,
        )

        if saveas is not None:
            plotter.figure.savefig(saveas, bbox_inches="tight")
        if in_notebook():
            import matplotlib.pyplot as plt
            plt.show()

        return axes
