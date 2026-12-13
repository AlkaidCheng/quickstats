import ctypes
import math
from typing import Union

import numpy as np

from quickstats import cached_import
from quickstats.maths.statistics import Chi2Method, BinEvalMode
from .helper import preserve_ownership, take_ownership
from .RooAbsData import DataErrorType, RooAbsData
from .RooAbsPdf import ExtendedMode, RooAbsPdf


def compute_RooAbsReal_chi2(
    pdf: "ROOT.RooAbsPdf",
    data: "ROOT.RooDataHist",
    error_type: Union[DataErrorType, str, int] = DataErrorType.AUTO,
    extended: Union[ExtendedMode, str, int] = ExtendedMode.AUTO
) -> float:
    """
    Computes the chi-squared value directly using RooAbsReal::createChi2.

    This function calculates a Neyman-style estimator: sum((nPdf - nData)^2 / error^2).
    The predicted counts (nPdf) are derived from the PDF value at the bin center.

    Calculation of nPdf:
    nPdf = [PDF value at bin center] * [Norm Factor] * [Bin Width]

    The Norm Factor depends on the extended option:
    - If extended=True: Norm Factor = pdf.expectedEvents(obs), which is the total
      number of events predicted by the model.
    - If extended=False: Norm Factor = data.sumEntries(), which forces the
      model to be normalized to the actual observed data count.

    The error_type determines the variance (denominator) used:
    - Poisson: Uses Garwood Poisson intervals based on nData.
    - SumW2: Uses the square root of the sum of weights squared (sqrt(V)).
    - Expected: Uses the square root of the model prediction (sqrt(nPdf)).

    Parameters
    ----------
    pdf : ROOT.RooAbsPdf
        The probability density function to evaluate.
    data : ROOT.RooDataHist
        The binned dataset to compare against.
    error_type : Union[DataErrorType, str, int], optional
        Determines the variance (denominator) used in the chi-squared sum.
        Supported modes:

        * ``AUTO``: Uses ``SUMW2`` if the dataset is non-Poisson weighted
          (i.e. ``data.isNonPoissonWeighted()``), otherwise ``EXPECTED``.
        * ``POISSON``: Garwood confidence intervals based on the observed
          count ``nData``.
        * ``SUMW2``: Square root of the sum of weights squared,
          ``sqrt(sum(w_i^2))``.
        * ``EXPECTED``: Square root of the model prediction, ``sqrt(nPdf)``.

        Default is ``AUTO``.
    extended : Union[ExtendedMode, str, int], optional
        Controls how the predicted bin count ``nPdf`` is normalised:

        * ``AUTO``: Uses extended mode if the PDF declares itself as
          extendable or required-extended (``CanBeExtended`` or
          ``MustBeExtended``), otherwise shape-only.
        * ``TRUE``: ``nPdf = pdf(x_centre) * pdf.expectedEvents(obs) * bin_width``.
          The model sets the overall normalisation via its yield parameter.
        * ``FALSE``: ``nPdf = pdf(x_centre) * data.sumEntries() * bin_width``.
          The model is forced to integrate to the observed event count.

        Default is ``AUTO``.

    Returns
    -------
    float
        The chi-squared value calculated by the RooFit object.
    """
    ROOT = cached_import("ROOT")
    if not isinstance(data, ROOT.RooDataHist):
        raise TypeError("data must be a RooDataHist")

    resolved_error_type = RooAbsData.resolve_data_error_type(data, error_type)
    resolved_extended_mode = RooAbsPdf.resolve_extended_mode(pdf, extended)
    chi2_obj = take_ownership(
        pdf.createChi2(
            data,
            ROOT.RooFit.DataError(resolved_error_type),
            ROOT.RooFit.Extended(resolved_extended_mode),
        )
    )
    return float(chi2_obj.getVal())


def compute_RooAbsReal_chi2_impl(
    pdf: "ROOT.RooAbsPdf",
    data: "ROOT.RooDataHist",
    error_type: Union[DataErrorType, str, int] = DataErrorType.AUTO,
    extended: Union[ExtendedMode, str, int] = ExtendedMode.AUTO
) -> float:
    """
    Explicit implementation of a Neyman-style binned chi-square.

    This function calculates a Neyman-style estimator: sum((nPdf - nData)^2 / error^2).
    The predicted counts (nPdf) are derived from the PDF value at the bin center.

    Calculation of nPdf:
    nPdf = [PDF value at bin center] * [Norm Factor] * [Bin Width]

    The Norm Factor depends on the extended option:
    - If extended=True: Norm Factor = pdf.expectedEvents(obs), which is the total
      number of events predicted by the model.
    - If extended=False: Norm Factor = data.sumEntries(), which forces the
      model to be normalized to the actual observed data count.

    The error_type determines the variance (denominator) used:
    - Poisson: Uses Garwood Poisson intervals based on nData.
    - SumW2: Uses the square root of the sum of weights squared (sqrt(V)).
    - Expected: Uses the square root of the model prediction (sqrt(nPdf)).

    Parameters
    ----------
    pdf : ROOT.RooAbsPdf
        The probability density function.
    data : ROOT.RooDataHist
        The binned dataset.
    error_type : Union[DataErrorType, str, int], optional
        Determines the variance (denominator) used in the chi-squared sum.
        Supported modes:

        * ``AUTO``: Uses ``SUMW2`` if the dataset is non-Poisson weighted
          (i.e. ``data.isNonPoissonWeighted()``), otherwise ``EXPECTED``.
        * ``POISSON``: Garwood confidence intervals based on the observed
          count ``nData``.
        * ``SUMW2``: Square root of the sum of weights squared,
          ``sqrt(sum(w_i^2))``.
        * ``EXPECTED``: Square root of the model prediction, ``sqrt(nPdf)``.

        Default is ``AUTO``.
    extended : Union[ExtendedMode, str, int], optional
        Controls how the predicted bin count ``nPdf`` is normalised:

        * ``AUTO``: Uses extended mode if the PDF declares itself as
          extendable or required-extended (``CanBeExtended`` or
          ``MustBeExtended``), otherwise shape-only.
        * ``TRUE``: ``nPdf = pdf(x_centre) * pdf.expectedEvents(obs) * bin_width``.
          The model sets the overall normalisation via its yield parameter.
        * ``FALSE``: ``nPdf = pdf(x_centre) * data.sumEntries() * bin_width``.
          The model is forced to integrate to the observed event count.

        Default is ``AUTO``.

    Returns
    -------
    float
        The manually computed chi-squared sum.
    """
    ROOT = cached_import("ROOT")

    resolved_error_type = RooAbsData.resolve_data_error_type(data, error_type)
    resolved_extended_mode = RooAbsPdf.resolve_extended_mode(pdf, extended)

    data_obs = data.get()
    pdf_obs = take_ownership(pdf.getObservables(data_obs))

    x_data = data_obs.first()
    x_pdf = pdf_obs.first()

    n_bins = x_data.getBins()

    if resolved_extended_mode:
        norm_factor = pdf.expectedEvents(data_obs)
    else:
        norm_factor = data.sumEntries()

    total_chi2 = 0.0
    e_int_lo = ctypes.c_double(0)
    e_int_hi = ctypes.c_double(0)

    for i in range(n_bins):
        x_data.setBin(i)
        data.get(i)
        x_pdf.setVal(x_data.getVal())

        n_data = data.weight(data_obs)

        pdf_val = pdf.getVal(data_obs)
        bin_vol = x_data.getBinWidth(i)
        n_pdf = pdf_val * norm_factor * bin_vol

        residual = n_pdf - n_data

        if resolved_error_type == ROOT.RooAbsData.Expected:
            e_int = float(np.sqrt(n_pdf))
        else:
            data.weightError(e_int_lo, e_int_hi, resolved_error_type)
            e_int = float(e_int_hi.value) if residual > 0 else float(e_int_lo.value)

        if e_int > 0:
            total_chi2 += (residual**2) / (e_int**2)

    return total_chi2


def _create_chi2_frame(
    pdf: "ROOT.RooAbsPdf",
    data: "ROOT.RooDataHist",
    error_type: Union[DataErrorType, str, int],
) -> "ROOT.RooPlot":
    ROOT = cached_import("ROOT")
    shared = RooAbsPdf.get_common_observables(pdf, data, require_single=True)
    (observable,) = shared.get()
    errors = RooAbsData.resolve_data_error_type(data, error_type, for_plot=True)

    # Detach the frame so it can be released while the ROOT file is open.
    frame = observable.frame()
    frame.SetDirectory(ROOT.nullptr)
    take_ownership(frame)
    with preserve_ownership(frame):
        data.plotOn(frame, ROOT.RooFit.DataError(errors), ROOT.RooFit.Name("h_data"))
        pdf.plotOn(frame, ROOT.RooFit.Name("p_curve"))
    return frame


def compute_RooCurve_chi2(
    pdf: "ROOT.RooAbsPdf",
    data: "ROOT.RooDataHist",
    error_type: Union[DataErrorType, str, int] = DataErrorType.AUTO,
) -> float:
    """
    Compute the raw chi-squared value from a RooPlot frame using RooCurve::chiSquare.

    Parameters
    ----------
    pdf : ROOT.RooAbsPdf
        The PDF plotted on the frame.
    data : ROOT.RooDataHist
        The data plotted on the frame.
    error_type : Union[DataErrorType, str, int], optional
        Data error type used for plotting. Options are ``AUTO``, ``POISSON``,
        ``SUMW2``, and ``EXPECTED``. Default is ``AUTO``.

    Returns
    -------
    float
        The raw sum of pulls squared.
    """
    frame = _create_chi2_frame(pdf, data, error_type)

    hist = frame.getHist("h_data")
    y_vals = hist.GetY()
    # RooCurve::chiSquare skips bins where the data count is zero; count them
    # here to recover the un-normalized chi-squared from the reduced value.
    n_nonzero_bins = sum(1 for i in range(hist.GetN()) if y_vals[i] != 0)

    return frame.chiSquare("p_curve", "h_data", 0) * n_nonzero_bins


def compute_RooCurve_chi2_impl(
    pdf: "ROOT.RooAbsPdf",
    data: "ROOT.RooDataHist",
    error_type: Union[DataErrorType, str, int] = DataErrorType.AUTO,
) -> float:
    """
    Explicit implementation of the visual chi-squared estimator.

    Unlike the fitter version (``compute_rooabsreal_chi2``), this method
    excludes bins with zero data content and interpolates the model prediction
    over the bin width using the RooCurve, rather than evaluating the PDF
    directly at the bin centre.

    Parameters
    ----------
    pdf : ROOT.RooAbsPdf
        The probability density function.
    data : ROOT.RooDataHist
        The binned dataset.
    error_type : Union[DataErrorType, str, int], optional
        Variance definition for the denominator. Options are ``AUTO``,
        ``POISSON``, ``SUMW2``, and ``EXPECTED``. Default is ``AUTO``.

    Returns
    -------
    float
        The manually computed visual chi-squared sum.
    """
    frame = _create_chi2_frame(pdf, data, error_type)

    curve = frame.getCurve("p_curve")
    hist = frame.getHist("h_data")

    x_start = curve.GetPointX(0)
    x_stop = curve.GetPointX(curve.GetN() - 1)

    x_vals = hist.GetX()
    y_vals = hist.GetY()
    ey_low = hist.GetEYlow()
    ey_high = hist.GetEYhigh()
    ex_low = hist.GetEXlow()
    ex_high = hist.GetEXhigh()

    total_chi2 = 0.0
    for i in range(hist.GetN()):
        xi, yi = x_vals[i], y_vals[i]

        # Skip out-of-range points and empty bins (consistent with RooCurve::chiSquare)
        if xi < x_start or xi > x_stop or yi == 0:
            continue

        # Interpolate the model curve over the bin to get the average predicted value
        bin_low = xi - ex_low[i]
        bin_high = xi + ex_high[i]
        n_pdf_avg = curve.average(bin_low, bin_high)

        residual = yi - n_pdf_avg
        # Choose the error bar on the side of the pull (asymmetric Poisson/SumW2 intervals)
        sigma_eff = ey_low[i] if yi > n_pdf_avg else ey_high[i]

        if sigma_eff > 0:
            total_chi2 += (residual**2) / (sigma_eff**2)

    return total_chi2


def _chi2_method_to_root_option(
    method: Union[str, int, Chi2Method],
    *,
    is_weighted: bool = False,
) -> str:
    """
    Convert a ``Chi2Method`` to the option string accepted by ``TH1::Chisquare``
    and ``TH1::Fit``.

    The Baker-Cousins log-likelihood ratio (``"L"``) is only valid for
    Poisson-distributed (unweighted) data.  When ``is_weighted=True`` the
    ``AUTO`` mode falls back to Pearson (``"P"``), and explicitly requesting
    ``BAKERCOUSINS`` raises ``ValueError``.

    Parameters
    ----------
    method : str, int, or Chi2Method
        The requested chi-squared estimator.
    is_weighted : bool, optional
        Whether the histogram contains weighted entries (i.e.
        ``TH1.GetSumw2N() > 0``).  Defaults to ``False``.

    Returns
    -------
    str
        The ROOT option string: ``"L"`` (Baker-Cousins / log-likelihood),
        ``"P"`` (Pearson), or ``""`` (Neyman).

    Raises
    ------
    ValueError
        If ``BAKERCOUSINS`` is requested for weighted data.
    """
    method = Chi2Method.parse(method)

    if method == Chi2Method.BAKERCOUSINS and is_weighted:
        raise ValueError(
            "Baker-Cousins (log-likelihood) chi-squared is only valid for "
            "Poisson-distributed data and cannot be used with a weighted histogram."
        )

    if method == Chi2Method.AUTO:
        method = Chi2Method.PEARSON if is_weighted else Chi2Method.BAKERCOUSINS

    _OPTION_MAP = {
        Chi2Method.BAKERCOUSINS: "L",
        Chi2Method.PEARSON: "P",
        Chi2Method.NEYMAN: "",
    }
    return _OPTION_MAP[method]


def _bin_eval_mode_to_root_option(
    bin_eval_mode: Union[str, int, BinEvalMode],
) -> str:
    """
    Convert a ``BinEvalMode`` to the option string accepted by
    ``TH1::Chisquare`` and ``TH1::Fit``.

    Parameters
    ----------
    bin_eval_mode : str, int, or BinEvalMode
        The requested bin-evaluation strategy.

    Returns
    -------
    str
        ``"I"`` for exact integral, ``""`` for bin-centre evaluation.

    Raises
    ------
    ValueError
        If ``SIMPSON`` is requested, as ROOT has no built-in Simpson mode.
    """
    bin_eval_mode = BinEvalMode.parse(bin_eval_mode)
    if bin_eval_mode == BinEvalMode.SIMPSON:
        raise ValueError(
            "BinEvalMode.SIMPSON is not supported by ROOT's TH1::Chisquare / "
            "TH1::Fit interface.  Use compute_th1_chi2_impl with SIMPSON instead."
        )
    return "I" if bin_eval_mode == BinEvalMode.EXACT else ""


def compute_TH1_chi2(
    hist: "ROOT.TH1",
    func: "ROOT.TF1",
    method: Union[str, int, Chi2Method] = Chi2Method.AUTO,
    bin_eval_mode: Union[str, int, BinEvalMode] = BinEvalMode.CENTER,
) -> float:
    """
    Compute the chi-squared statistic between a histogram and a function
    using ROOT's ``TH1::Chisquare``.

    The weightedness of ``hist`` is detected automatically from
    ``TH1.GetSumw2N()``, and is used to resolve ``Chi2Method.AUTO`` and to
    guard against using Baker-Cousins on weighted data.

    Parameters
    ----------
    hist : ROOT.TH1
        The histogram containing the observed data.
    func : ROOT.TF1
        The model function to compare against.
    method : str, int, or Chi2Method, optional
        Chi-squared estimator.  ``AUTO`` selects Baker-Cousins for unweighted
        histograms and Pearson for weighted ones.  Default is ``AUTO``.
    bin_eval_mode : str, int, or BinEvalMode, optional
        How the model is evaluated within each bin.  ``SIMPSON`` is not
        supported here; use ``compute_th1_chi2_impl`` instead.
        Default is ``CENTER``.

    Returns
    -------
    float
        The chi-squared value returned by ``TH1::Chisquare``.

    Raises
    ------
    ValueError
        If ``BAKERCOUSINS`` is requested for a weighted histogram, or if
        ``SIMPSON`` is requested as the bin-evaluation mode.
    """
    is_weighted = hist.GetSumw2N() > 0
    option = _chi2_method_to_root_option(method, is_weighted=is_weighted)
    option += _bin_eval_mode_to_root_option(bin_eval_mode)
    return hist.Chisquare(func, option)


def compute_TF1_chi2(
    hist: "ROOT.TH1",
    func: "ROOT.TF1",
    method: Union[str, int, Chi2Method] = Chi2Method.AUTO,
    bin_eval_mode: Union[str, int, BinEvalMode] = BinEvalMode.CENTER,
) -> float:
    """
    Compute the chi-squared statistic between a histogram and a function
    by fitting with ``TH1::Fit`` and reading back ``TF1::GetChisquare``.

    The weightedness of ``hist`` is detected automatically from
    ``TH1.GetSumw2N()``.

    Parameters
    ----------
    hist : ROOT.TH1
        The histogram containing the observed data.
    func : ROOT.TF1
        The model function to fit.  Its parameter values are updated in-place
        by the fit.
    method : str, int, or Chi2Method, optional
        Chi-squared estimator passed to the fit.  ``AUTO`` selects
        Baker-Cousins for unweighted histograms and Pearson for weighted ones.
        Default is ``AUTO``.
    bin_eval_mode : str, int, or BinEvalMode, optional
        How the model is evaluated within each bin.  ``SIMPSON`` is not
        supported here.  Default is ``CENTER``.

    Returns
    -------
    float
        The chi-squared value from ``TF1::GetChisquare`` after the fit.

    Raises
    ------
    ValueError
        If ``BAKERCOUSINS`` is requested for a weighted histogram, or if
        ``SIMPSON`` is requested as the bin-evaluation mode.
    """
    is_weighted = hist.GetSumw2N() > 0
    option = _chi2_method_to_root_option(method, is_weighted=is_weighted)
    option += _bin_eval_mode_to_root_option(bin_eval_mode)
    hist.Fit(func, f"Q{option}")
    return func.GetChisquare()


def compute_TH1_chi2_impl(
    hist: "ROOT.TH1",
    func: "ROOT.TF1",
    method: Union[Chi2Method, str, int] = Chi2Method.AUTO,
    bin_eval_mode: Union[BinEvalMode, str, int] = BinEvalMode.CENTER,
) -> float:
    """
    Explicit implementation of the TH1/TF1 chi-squared estimator.

    Evaluates the model within each bin and accumulates the chi-squared
    statistic according to the chosen estimator. Bins where the relevant
    denominator is zero are skipped, consistent with ROOT behaviour.

    Parameters
    ----------
    hist : ROOT.TH1
        The histogram containing the observed data.
    func : ROOT.TF1
        The model function.
    method : Union[Chi2Method, str, int], optional
        The statistical estimator to apply. ``AUTO`` resolves to
        ``BAKERCOUSINS`` for unweighted histograms and ``PEARSON`` for
        weighted ones. Default is ``AUTO``.
    bin_eval_mode : Union[BinEvalMode, str, int], optional
        How the model is evaluated within each bin. Default is ``CENTER``.

    Returns
    -------
    float
        The manually computed chi-squared sum.
    """
    method = Chi2Method.parse(method)
    bin_eval_mode = BinEvalMode.parse(bin_eval_mode)

    is_weighted = hist.GetSumw2N() > 0

    if method == Chi2Method.BAKERCOUSINS and is_weighted:
        raise ValueError(
            "Baker-Cousins (log-likelihood) chi-squared is only valid for "
            "Poisson-distributed data and cannot be used with a weighted histogram."
        )
    if method == Chi2Method.AUTO:
        method = Chi2Method.PEARSON if is_weighted else Chi2Method.BAKERCOUSINS

    n_bins = hist.GetNbinsX()
    total = 0.0

    for i in range(1, n_bins + 1):
        y = hist.GetBinContent(i)
        bin_lo = hist.GetBinLowEdge(i)
        bin_width = hist.GetBinWidth(i)
        bin_hi = bin_lo + bin_width
        bin_mid = 0.5 * (bin_lo + bin_hi)

        if bin_eval_mode == BinEvalMode.CENTER:
            f = func.Eval(bin_mid)
        elif bin_eval_mode == BinEvalMode.EXACT:
            f = func.Integral(bin_lo, bin_hi) / bin_width
        else:
            f = (func.Eval(bin_lo) + 4.0 * func.Eval(bin_mid) + func.Eval(bin_hi)) / 6.0

        if method == Chi2Method.BAKERCOUSINS:
            if f <= 0:
                continue
            term = f - y
            if y > 0:
                term += y * math.log(abs(y / f))
            total += term
        elif method == Chi2Method.PEARSON:
            if f == 0:
                continue
            total += (f - y) ** 2 / abs(f)
        elif method == Chi2Method.NEYMAN:
            if y == 0:
                continue
            if is_weighted:
                ey2 = hist.GetBinError(i) ** 2
            else:
                ey2 = abs(y)
            if ey2 == 0:
                continue
            total += (f - y) ** 2 / ey2

    if method == Chi2Method.BAKERCOUSINS:
        total *= 2.0

    return total

compute_TF1_chi2_impl = compute_TH1_chi2_impl
