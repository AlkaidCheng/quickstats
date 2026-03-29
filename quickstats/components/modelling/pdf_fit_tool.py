from typing import Any, Dict, List, Optional, Union

from quickstats import AbstractObject, cached_import, semistaticmethod, timer
from quickstats.core.typing import ArrayLike
from quickstats.concepts import Binning
from quickstats.interface.root import ExtendedMode, RooAbsPdf, RooDataSet, RooFitResult
from quickstats.maths.statistics import BinEvalMode, Chi2Method
from quickstats.utils.string_utils import split_str


FitStats = Dict[str, Any]


class PdfFitTool(AbstractObject):
    """Fit a RooAbsPdf to a dataset using RooFit's maximum-likelihood engine.

    Wraps ``RooAbsPdf.fitTo`` with iterative re-fitting logic, convergence
    checking, and post-fit chi-squared evaluation via
    ``RooAbsPdf.compute_chi2``.

    Parameters
    ----------
    pdf : ROOT.RooAbsPdf
        The PDF to fit.
    data : ROOT.RooAbsData
        The dataset to fit against.  May be a ``RooDataSet`` (unbinned) or
        a ``RooDataHist`` (binned).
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
        self.result: Optional["RooFitResult"] = None

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def is_fit_success(fit_result: "ROOT.RooFitResult") -> bool:
        """Return ``True`` if the fit converged with a valid covariance matrix.

        Parameters
        ----------
        fit_result : ROOT.RooFitResult
            The ROOT fit result to inspect.

        Returns
        -------
        bool
            ``True`` when ``status == 0`` and ``covQual`` is ``-1`` or ``3``.
        """
        return fit_result.status() == 0 and fit_result.covQual() in (-1, 3)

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
            Mapping from parameter name to the desired value.  Every
            parameter returned by ``pdf.getParameters(observable)`` must
            appear as a key.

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
        RuntimeError
            If the PDF and dataset share more than one observable.
        """
        observables = RooAbsPdf.get_observables(self.pdf, data)
        if len(observables) > 1:
            raise RuntimeError("Only single-observable fits are supported.")
        return observables.first()

    # ------------------------------------------------------------------
    # Chi-squared / fit statistics
    # ------------------------------------------------------------------

    @semistaticmethod
    def _get_fit_stats(
        self,
        model: "ROOT.RooAbsPdf",
        data: "ROOT.RooAbsData",
        bin_range: Optional[Union[ArrayLike, str]] = None,
        nbins: Optional[int] = None,
        n_float_params: int = 0,
        bin_eval_mode: Union[BinEvalMode, str, int] = BinEvalMode.EXACT,
        chi2_method: Union[Chi2Method, str, int] = Chi2Method.AUTO,
        extended: bool = False,
    ) -> FitStats:
        """Compute chi-squared goodness-of-fit statistics.

        If ``data`` is a ``RooDataSet``, it is first converted to a
        ``RooDataHist`` over the requested binning before chi-squared
        evaluation.

        Parameters
        ----------
        model : ROOT.RooAbsPdf
            The fitted PDF.
        data : ROOT.RooAbsData
            The dataset used in the fit.
        bin_range : array-like or str, optional
            The ``(low, high)`` range or named range over which to evaluate
            chi-squared.  Defaults to the full observable range.
        nbins : int, optional
            Number of bins for chi-squared evaluation.  Defaults to the
            observable's current bin count.
        n_float_params : int, optional
            Number of floating parameters in the fit, used to compute the
            degrees of freedom.  Default is ``0``.
        bin_eval_mode : BinEvalMode, str, or int, optional
            How the PDF is evaluated within each bin.  Default is
            ``EXACT``.
        chi2_method : Chi2Method, str, or int, optional
            The chi-squared estimator.  Default is ``AUTO``.
        extended : bool, optional
            Whether the PDF is extended (normalisation from
            ``expectedEvents``).  Default is ``False``.

        Returns
        -------
        FitStats
            Dictionary with keys ``nbins``, ``n_float_params``, ``ndf``,
            ``chi2/ndf``, ``chi2``, and ``pvalue``.
        """
        ROOT = cached_import("ROOT")

        observable = self.get_observable(data)
        nbins = nbins or observable.numBins()
        bin_low, bin_high = self._resolve_bin_range(observable, bin_range)

        # ndf: one degree of freedom is consumed by the internal normalisation
        ndf = nbins - (n_float_params + 1)

        if isinstance(data, ROOT.RooDataHist):
            datahist = data
        else:
            binning = Binning(nbins, bin_range=(bin_low, bin_high))
            datahist = RooDataSet.to_RooDataHist(
                data,
                binning=binning
            )

        chi2 = RooAbsPdf.compute_chi2(
            model,
            datahist,
            bin_eval_mode=BinEvalMode.parse(bin_eval_mode),
            extended=ExtendedMode.TRUE if extended else ExtendedMode.FALSE,
            method=Chi2Method.parse(chi2_method),
        )

        chi2_reduced = chi2 / ndf if ndf > 0 else float("nan")
        pvalue = ROOT.TMath.Prob(chi2, ndf) if ndf > 0 else float("nan")

        return {
            "nbins": nbins,
            "n_float_params": n_float_params,
            "ndf": ndf,
            "chi2/ndf": chi2_reduced,
            "chi2": chi2,
            "pvalue": pvalue,
        }

    def get_fit_stats(
        self,
        bin_range: Optional[Union[ArrayLike, str]] = None,
        nbins: Optional[int] = None,
        n_float_params: int = 0,
        bin_eval_mode: Union[BinEvalMode, str, int] = BinEvalMode.EXACT,
        chi2_method: Union[Chi2Method, str, int] = Chi2Method.AUTO,
        extended: bool = False,
    ) -> FitStats:
        """Compute chi-squared goodness-of-fit statistics for the stored PDF and data.

        Parameters
        ----------
        bin_range : array-like or str, optional
            The ``(low, high)`` range or named range over which to evaluate
            chi-squared.  Defaults to the full observable range.
        nbins : int, optional
            Number of bins for chi-squared evaluation.  Defaults to the
            observable's current bin count.
        n_float_params : int, optional
            Number of floating parameters in the fit.  Default is ``0``.
        bin_eval_mode : BinEvalMode, str, or int, optional
            How the PDF is evaluated within each bin.  Default is
            ``EXACT``.
        chi2_method : Chi2Method, str, or int, optional
            The chi-squared estimator.  Default is ``AUTO``.
        extended : bool, optional
            Whether the PDF is extended.  Default is ``False``.

        Returns
        -------
        FitStats
            Dictionary with keys ``nbins``, ``n_float_params``, ``ndf``,
            ``chi2/ndf``, ``chi2``, and ``pvalue``.
        """
        return self._get_fit_stats(
            self.pdf,
            self.data,
            bin_range=bin_range,
            nbins=nbins,
            n_float_params=n_float_params,
            bin_eval_mode=bin_eval_mode,
            chi2_method=chi2_method,
            extended=extended,
        )

    @semistaticmethod
    def print_fit_stats(self, fit_stats: FitStats) -> None:
        """Log the fit statistics at INFO level.

        Parameters
        ----------
        fit_stats : FitStats
            Dictionary as returned by :meth:`get_fit_stats`.
        """
        self.stdout.info(
            f"chi^2/ndf = {fit_stats['chi2/ndf']}, "
            f"Number of Floating Parameters + Normalization = {fit_stats['n_float_params'] + 1}, "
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
        minos: bool = False,
        hesse: bool = True,
        sumw2: bool = True,
        asymptotic: bool = False,
        fit_range: Optional[Union[ArrayLike, str]] = None,
        strategy: int = 1,
        min_fit: int = 2,
        max_fit: int = 3,
        range_expand_rate: Optional[float] = None,
        print_level: int = -1,
        use_asym_error: bool = True,
        eval_bin_range: Optional[Union[ArrayLike, str]] = None,
        eval_nbins: Optional[int] = None,
        bin_eval_mode: Union[BinEvalMode, str, int] = BinEvalMode.EXACT,
        chi2_method: Union[Chi2Method, str, int] = Chi2Method.AUTO,
        extended: bool = False,
    ) -> Optional["RooFitResult"]:
        """Run a maximum-likelihood fit with optional iterative re-fitting.

        Calls ``RooAbsPdf.fitTo`` up to ``max_fit`` times, checking for
        convergence after each attempt.  If convergence is not achieved and
        ``range_expand_rate`` is set, the fit range is symmetrically widened
        before the next attempt.  Post-fit chi-squared statistics are
        computed via :meth:`get_fit_stats` and stored on the result.

        Parameters
        ----------
        minos : bool, optional
            Run MINOS error analysis.  Default is ``False``.
        hesse : bool, optional
            Run HESSE error analysis.  Default is ``True``.
        sumw2 : bool, optional
            Use SumW2 errors (relevant for weighted datasets).  Mutually
            exclusive with ``asymptotic``.  Default is ``True``.
        asymptotic : bool, optional
            Use asymptotic error correction.  Takes precedence over
            ``sumw2`` when both are ``True``.  Default is ``False``.
        fit_range : array-like or str, optional
            The ``(low, high)`` range or comma-separated named range string
            over which to fit.  Defaults to the full observable range.
        strategy : int, optional
            Minuit strategy level (0, 1, or 2).  Default is ``1``.
        min_fit : int, optional
            Minimum number of fit iterations before early stopping.
            Default is ``2``.
        max_fit : int, optional
            Maximum number of fit iterations.  Default is ``3``.
        range_expand_rate : float, optional
            If set and the fit fails, the fit range is expanded by this
            amount on each side before the next attempt.  Default is
            ``None`` (no expansion).
        print_level : int, optional
            Minuit print level (``-1`` silences output).  Default is
            ``-1``.
        use_asym_error : bool, optional
            Use asymmetric parameter errors in the fit result.  Default is
            ``True``.
        eval_bin_range : array-like or str, optional
            Range for post-fit chi-squared evaluation.  Defaults to the
            fit range.
        eval_nbins : int, optional
            Number of bins for post-fit chi-squared evaluation.  Defaults
            to the observable's bin count.
        bin_eval_mode : BinEvalMode, str, or int, optional
            How the PDF is evaluated per bin when computing chi-squared.
            Default is ``EXACT``.
        chi2_method : Chi2Method, str, or int, optional
            Chi-squared estimator for post-fit statistics.  Default is
            ``AUTO``.
        extended : bool, optional
            Whether the PDF is extended.  Default is ``False``.

        Returns
        -------
        RooFitResult or None
            The final fit result, or ``None`` if ``fitTo`` returned a null
            pointer.
        """
        ROOT = cached_import("ROOT")

        observable = self.get_observable(self.data)
        original_range = (observable.getMin(), observable.getMax())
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

        self._register_custom_range(observable, fit_range, range_name)
        observable.setRange(original_range[0], original_range[1])

        if not fit_results:
            self.result = None
            return None

        final_result = fit_results[-1]
        final_result.set_time(total_fit_time)

        if len(fit_results) > 1:
            final_result._prefit_parameters = fit_results[0]._prefit_parameters

        fit_stats = self.get_fit_stats(
            bin_range=eval_bin_range,
            nbins=eval_nbins,
            n_float_params=final_result.parameters.size,
            bin_eval_mode=bin_eval_mode,
            chi2_method=chi2_method,
            extended=extended,
        )
        self.print_fit_stats(fit_stats)
        final_result.set_stats(fit_stats)

        self.result = final_result
        return final_result

    # ------------------------------------------------------------------
    # Private helpers for mle_fit
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_bin_range(
        observable: "ROOT.RooRealVar",
        bin_range: Optional[Union[ArrayLike, str]],
    ) -> tuple:
        """Return ``(bin_low, bin_high)`` from an observable and optional range spec.

        Parameters
        ----------
        observable : ROOT.RooRealVar
            The observable whose range is used as a fallback.
        bin_range : array-like or str, optional
            Either a ``(low, high)`` tuple or a named range on the
            observable.  ``None`` uses the full observable range.

        Returns
        -------
        tuple
            ``(bin_low, bin_high)`` as floats.

        Raises
        ------
        RuntimeError
            If ``bin_range`` is a string and the named range is not defined
            on the observable.
        """
        if bin_range is None:
            return observable.getMin(), observable.getMax()
        if isinstance(bin_range, str):
            if not observable.hasRange(bin_range):
                raise RuntimeError(
                    f'Observable "{observable.GetName()}" has no range '
                    f'named "{bin_range}".'
                )
            obs_range = observable.getRange(bin_range)
            return obs_range.first, obs_range.second
        return bin_range[0], bin_range[1]

    @staticmethod
    def _setup_fit_range(
        observable: "ROOT.RooRealVar",
        fit_range: Optional[Union[ArrayLike, str]],
    ) -> str:
        """Register the fit range on the observable and return its name.

        Parameters
        ----------
        observable : ROOT.RooRealVar
            The observable on which the range is registered.
        fit_range : array-like or str, optional
            ``(low, high)`` tuple, named range string, or ``None`` for the
            full observable range.

        Returns
        -------
        str
            The name of the registered range (``"fitRange"`` for tuple or
            ``None`` inputs; the string itself for named-range inputs).
        """
        if isinstance(fit_range, str):
            return fit_range
        vmin = observable.getMin() if fit_range is None else fit_range[0]
        vmax = observable.getMax() if fit_range is None else fit_range[1]
        observable.setRange("fitRange", vmin, vmax)
        return "fitRange"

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
        fit_args: list,
        use_asym_error: bool,
        min_fit: int,
        max_fit: int,
        range_name: str,
        range_expand_rate: Optional[float],
        observable: "ROOT.RooRealVar",
    ) -> tuple[list, float]:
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
        fit_results: list[RooFitResult] = []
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
                if range_expand_rate is not None and range_name == "fitRange":
                    lo = observable.getRange("fitRange").first  - range_expand_rate
                    hi = observable.getRange("fitRange").second + range_expand_rate
                    self.stdout.info(
                        f"Fit failed to converge, refitting with "
                        f"expanded fit range [{lo}, {hi}]"
                    )
                    observable.setRange("fitRange", lo, hi)

        return fit_results, total_time

    def _register_custom_range(
        self,
        observable: "ROOT.RooRealVar",
        fit_range: Optional[Union[ArrayLike, str]],
        range_name: str,
    ) -> None:
        """Register a persistent copy of the fit range on the observable.

        The NLL object created by ``fitTo`` references the range by name.
        Registering a copy under a stable, unique name ensures the range
        remains available for downstream calculations even after
        ``"fitRange"`` is overwritten.

        Parameters
        ----------
        observable : ROOT.RooRealVar
            The observable on which to register the range.
        fit_range : array-like or str, optional
            The original ``fit_range`` argument passed to ``mle_fit``.
        range_name : str
            The active range name (``"fitRange"`` or a user-supplied string).
        """
        custom_name = f"fit_nll_{self.pdf.GetName()}_{self.data.GetName()}"
        if range_name == "fitRange":
            lo = observable.getRange("fitRange").first
            hi = observable.getRange("fitRange").second
            observable.setRange(custom_name, lo, hi)
        else:
            for sub_name in split_str(fit_range, ","):
                obs_range = observable.getRange(sub_name)
                observable.setRange(
                    f"{custom_name}_{sub_name}",
                    obs_range.first,
                    obs_range.second,
                )