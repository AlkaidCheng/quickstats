from typing import Any, Dict, List, Optional, Union, Tuple, Callable

import numpy as np

from quickstats import AbstractObject, cached_import, semistaticmethod, timer
from quickstats.concepts import Binning
from quickstats.concepts.ranges import get_range_gaps
from quickstats.core.typing import ArrayLike
from quickstats.interface.root import (
    RooRealVar, RooAbsPdf, RooDataSet,
    RooDataHist, RooFitResult, ExtendedMode
)
from quickstats.maths.statistics import BinEvalMode, Chi2Method
from quickstats.utils.string_utils import split_str

FitStats = Dict[str, Any]

_DEFAULT_FIT_RANGE_NAME = "fitRange"


class PdfFitTool(AbstractObject):
    """Maximum-likelihood fitter for a PDF against a dataset.

    Supports iterative re-fitting with convergence checking and optional
    fit-range expansion on failure.  Post-fit goodness-of-fit statistics
    (chi-squared, reduced chi-squared, p-value) are computed and attached
    to the returned result.  Both unbinned and binned datasets are accepted.

    Parameters
    ----------
    pdf : ROOT.RooAbsPdf
        The PDF to fit.
    data : ROOT.RooAbsData
        The dataset to fit against.  May be unbinned (``RooDataSet``) or
        binned (``RooDataHist``).
    verbosity : str, optional
        Logging verbosity level.  Default is ``"INFO"``.
    """

    def __init__(
        self,
        pdf: "ROOT.RooAbsPdf",
        data: "ROOT.RooAbsData",
        verbosity: str = "INFO",
    ) -> None:
        super().__init__(verbosity=verbosity)
        self.pdf = pdf
        self.data = data
        self.result: Optional[RooFitResult] = None

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _set_pdf_param_values(
        pdf: "ROOT.RooAbsPdf",
        observable: "ROOT.RooRealVar",
        param_values: Dict[str, float],
    ) -> None:
        """Set all floating parameters of ``pdf`` from a name-to-value mapping.

        Parameters
        ----------
        pdf : ROOT.RooAbsPdf
            The PDF whose parameters are to be updated.
        observable : ROOT.RooRealVar
            Observable used to identify the PDF's parameter set.
        param_values : Dict[str, float]
            Mapping from parameter name to the desired value.

        Raises
        ------
        RuntimeError
            If a parameter name is not present in ``param_values``.
        """
        for param in pdf.getParameters(observable):
            name = param.GetName()
            if name not in param_values:
                raise RuntimeError(f"Missing value for parameter: '{name}'")
            param.setVal(param_values[name])

    # ------------------------------------------------------------------
    # Observable extraction
    # ------------------------------------------------------------------

    def get_observable(self, data: "ROOT.RooAbsData") -> "ROOT.RooRealVar":
        """Return the single observable shared between the PDF and ``data``.

        Parameters
        ----------
        data : ROOT.RooAbsData
            The dataset to inspect.

        Returns
        -------
        ROOT.RooRealVar
            The sole shared observable.

        Raises
        ------
        ValueError
            If the PDF and dataset share zero or more than one observable.
        """
        return RooAbsPdf.get_common_observables(
            self.pdf, data, require_single=True
        ).first()

    @semistaticmethod
    def print_fit_stats(self, fit_stats: FitStats) -> None:
        """Log fit statistics at INFO level.

        Parameters
        ----------
        fit_stats : FitStats
            Dictionary as returned by :meth:`get_fit_stats`.
        """
        self.stdout.info(
            f"chi^2/ndf = {fit_stats['chi2/ndf']}, "
            f"Number of Floating Parameters + Normalization = "
            f"{fit_stats['n_float_params'] + 1}, "
            f"Number of bins = {fit_stats['nbins']}, "
            f"ndf = {fit_stats['ndf']}, "
            f"chi^2 = {fit_stats['chi2']}, "
            f"p_value = {fit_stats['pvalue']}"
        )

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def mle_fit(
        self,
        fit_range: Optional[Union[ArrayLike, str]] = None,
        minos: bool = False,
        hesse: bool = True,
        sumw2: bool = True,
        asymptotic: bool = False,
        strategy: int = 1,
        min_fit: int = 2,
        max_fit: int = 3,
        range_expand_rate: Optional[float] = None,
        print_level: int = -1,
        use_asym_error: bool = True,
        eval_binning: Optional[Union[ArrayLike, Binning]] = None,
        bin_eval_mode: Union[BinEvalMode, str, int] = BinEvalMode.EXACT,
        chi2_method: Union[Chi2Method, str, int] = Chi2Method.AUTO,
        extended: Union[ExtendedMode, str, bool, int] = ExtendedMode.AUTO,
    ) -> Optional[RooFitResult]:
        """Fit the PDF to the dataset by maximising the log-likelihood.
    
        Attempts the fit up to ``max_fit`` times, stopping early once
        convergence is achieved.  When the fit fails and ``range_expand_rate``
        is set, the fit range is symmetrically widened before each subsequent
        attempt.  Post-fit goodness-of-fit statistics (chi-squared, p-value,
        ndf) are computed and stored on the returned result.
    
        Parameters
        ----------
        fit_range : array-like or str, optional
            ``(low, high)`` tuple or comma-separated named range string.
            Defaults to the full observable range.
        minos : bool, optional
            Run MINOS error analysis.  Default is ``False``.
        hesse : bool, optional
            Run HESSE error analysis.  Default is ``True``.
        sumw2 : bool, optional
            Apply SumW2 error correction for weighted datasets.  Ignored when
            ``asymptotic=True``.  Default is ``True``.
        asymptotic : bool, optional
            Use asymptotic error correction.  Takes precedence over ``sumw2``.
            Default is ``False``.
        strategy : int, optional
            Minuit strategy level (0–2).  Default is ``1``.
        min_fit : int, optional
            Minimum number of fit iterations before early stopping on
            convergence.  Default is ``2``.
        max_fit : int, optional
            Maximum number of fit iterations.  Default is ``3``.
        range_expand_rate : float, optional
            Amount by which the fit range is symmetrically expanded on each
            side after a failed iteration.  ``None`` disables expansion.
            Default is ``None``.
        print_level : int, optional
            Minimiser print level (``-1`` silences output).  Default is
            ``-1``.
        use_asym_error : bool, optional
            Use asymmetric parameter errors in the returned result.  Default
            is ``True``.
        eval_binning : array-like, Binning, or None, optional
            Binning used for post-fit goodness-of-fit evaluation.  Ignored
            when the dataset is already binned.  Defaults to the observable's
            current binning when ``None``.
        bin_eval_mode : BinEvalMode, str, or int, optional
            How the PDF is evaluated within each bin for goodness-of-fit
            computation.  Default is ``BinEvalMode.EXACT``.
        chi2_method : Chi2Method, str, or int, optional
            Chi-squared estimator used for goodness-of-fit.  Default is
            ``Chi2Method.AUTO``.
        extended : ExtendedMode, str, bool, or int, optional
            Controls whether the PDF's expected yield or the observed event
            count is used for normalisation in goodness-of-fit computation.
            Default is ``ExtendedMode.AUTO``.
    
        Returns
        -------
        RooFitResult or None
            The fit result containing parameter values, errors, and
            goodness-of-fit statistics, or ``None`` if the fit failed.
        """
        observable = self.get_observable(self.data)
        original_range = RooRealVar.get_range(observable)
        range_name = self._setup_fit_range(observable, fit_range)
    
        self._log_fit_header(observable)
    
        fit_args = self._build_fit_args(
            range_name=range_name,
            print_level=print_level,
            minos=minos,
            hesse=hesse,
            strategy=strategy,
            asymptotic=asymptotic,
            sumw2=sumw2,
        )
    
        fit_results, total_fit_time = self._run_fit_loop(
            fit_args=fit_args,
            use_asym_error=use_asym_error,
            min_fit=min_fit,
            max_fit=max_fit,
            range_name=range_name,
            range_expand_rate=range_expand_rate,
            observable=observable,
        )
    
        observable.setRange(original_range.min, original_range.max)
    
        if not fit_results:
            self.result = None
            return None
    
        final_result = fit_results[-1]
        final_result.set_time(total_fit_time)
    
        if len(fit_results) > 1:
            final_result._prefit_parameters = fit_results[0]._prefit_parameters

        gof_mask = self._build_gof_mask(fit_range, self.get_observable(self.data))
    
        fit_stats = RooAbsPdf.get_gof_stats(
            self.pdf,
            self.data,
            binning=eval_binning,
            n_float_params=final_result.parameters.size,
            bin_eval_mode=bin_eval_mode,
            chi2_method=chi2_method,
            extended=extended,
            mask=gof_mask,
        )
        self.print_fit_stats(fit_stats)
        final_result.set_stats(fit_stats)
    
        self.result = final_result
        return final_result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    
    @staticmethod
    def _build_gof_mask(
        fit_range: Optional[Union[ArrayLike, str]],
        observable: "ROOT.RooRealVar",
    ) -> Optional[Callable]:
        """Return a masking callable that blanks out the gaps between fit ranges.
    
        For a single fit range no masking is needed and ``None`` is returned.
        For a multi-range fit (comma-separated range names), the gaps between
        the individual ranges correspond to blinded / excluded regions that
        should not contribute to the chi-squared.
    
        Parameters
        ----------
        fit_range : array-like, str, or None
            The fit range passed to ``mle_fit``.  A comma-separated string
            signals a multi-range fit.
        observable : ROOT.RooRealVar
            The observable, used to resolve named ranges to numeric bounds.
    
        Returns
        -------
        callable or None
            A mask function ``f(bin_centers, bin_content) -> bool_array``
            that returns ``True`` for bins inside a gap, or ``None`` when
            no masking is required.
        """
        if not isinstance(fit_range, str) or "," not in fit_range:
            return None
            
        range_names = split_str(fit_range, ",")
        mins, maxs = [], []
        for name in range_names:
            if not observable.hasRange(name):
                raise ValueError(
                    f'Observable does not have range named {name}'
                )
            r = observable.getRange(name)
            mins.append(r.first)
            maxs.append(r.second)
    
        gap_lows, gap_highs = get_range_gaps(mins, maxs)

        if len(gap_lows) == 0:
            return None
    
        def _mask_condition(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            masked = np.zeros(len(x), dtype=bool)
            for lo, hi in zip(gap_lows, gap_highs):
                masked |= (x >= lo) & (x <= hi)
            return masked
    
        return _mask_condition

    @staticmethod
    def _setup_fit_range(
        observable: "ROOT.RooRealVar",
        fit_range: Optional[Union[ArrayLike, str]],
    ) -> str:
        """Register the fit range on the observable and return its name."""
        if isinstance(fit_range, str):
            return fit_range
        if fit_range is None:
            fit_range = (observable.getMin(), observable.getMax())
        vmin, vmax = fit_range
        observable.setRange(_DEFAULT_FIT_RANGE_NAME, vmin, vmax)
        return _DEFAULT_FIT_RANGE_NAME

    def _log_fit_header(self, observable: "ROOT.RooRealVar") -> None:
        self.stdout.info("Begin model fitting...")
        self.stdout.info("      Model : ".rjust(20) + self.pdf.GetName(), bare=True)
        self.stdout.info("    Dataset : ".rjust(20) + self.data.GetName(), bare=True)
        self.stdout.info(" Observable : ".rjust(20) + observable.GetName(), bare=True)

    @staticmethod
    def _build_fit_args(
        range_name: str,
        print_level: int,
        minos: bool,
        hesse: bool,
        strategy: int,
        asymptotic: bool,
        sumw2: bool,
    ) -> list:
        ROOT = cached_import("ROOT")
        args = [
            ROOT.RooFit.Range(range_name),
            ROOT.RooFit.PrintLevel(print_level),
            ROOT.RooFit.Minos(minos),
            ROOT.RooFit.Hesse(hesse),
            ROOT.RooFit.Save(),
            ROOT.RooFit.Strategy(strategy),
        ]
        if asymptotic:
            args.append(ROOT.RooFit.AsymptoticError(True))
        elif sumw2:
            args.append(ROOT.RooFit.SumW2Error(True))
        return args

    def _run_fit_loop(
        self,
        fit_args: List,
        use_asym_error: bool,
        min_fit: int,
        max_fit: int,
        range_name: str,
        range_expand_rate: Optional[float],
        observable: "ROOT.RooRealVar",
    ) -> Tuple:
        """Run the iterative fit loop and return ``(results, total_time)``.

        Parameters
        ----------
        fit_args : list
            RooFit command arguments passed to ``fitTo``.
        use_asym_error : bool
            Whether to use asymmetric parameter errors.
        min_fit : int
            Minimum iterations before early stopping.
        max_fit : int
            Maximum iterations.
        range_name : str
            Name of the registered fit range on the observable.
        range_expand_rate : float or None
            Per-iteration range expansion on each side, or ``None``.
        observable : ROOT.RooRealVar
            The observable, used for range expansion.

        Returns
        -------
        tuple[list, float]
            ``(fit_results, total_time)`` where ``fit_results`` is a list
            of :class:`RooFitResult` instances.
        """        
        _STATUS = {True: "SUCCESS", False: "FAIL"}
        fit_results: List[RooFitResult] = []
        total_time = 0.0

        for i in range(1, max_fit + 1):
            with timer() as t:
                root_result = self.pdf.fitTo(self.data, *fit_args)
            if not root_result:
                return [], 0.0

            fit_result = RooFitResult(root_result, use_asym_error=use_asym_error)
            fit_results.append(fit_result)
            total_time += t.interval

            converged = fit_result.is_fit_success()
            self.stdout.info(
                f" Fit iteration {i} : ".rjust(20) + _STATUS[converged], bare=True
            )

            if i >= min_fit:
                if converged:
                    break
                if range_expand_rate is not None and range_name == _DEFAULT_FIT_RANGE_NAME:
                    lo = observable.getRange(_DEFAULT_FIT_RANGE_NAME).first - range_expand_rate
                    hi = observable.getRange(_DEFAULT_FIT_RANGE_NAME).second + range_expand_rate
                    self.stdout.info(
                        f"Fit failed to converge, refitting with "
                        f"expanded fit range [{lo}, {hi}]"
                    )
                    observable.setRange(_DEFAULT_FIT_RANGE_NAME, lo, hi)

        return fit_results, total_time