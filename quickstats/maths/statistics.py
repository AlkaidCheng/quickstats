from typing import Union, Optional, List, Dict, Tuple, Sequence, Callable

import math
import numpy as np

from quickstats import module_exists, cached_import
from quickstats import DescriptiveEnum
from quickstats.core.typing import Numeric, Real, ArrayLike
from .numerics import array_issubset, safe_div


class BinErrorMode(DescriptiveEnum):
    """Strategy for evaluating the PDF model within each histogram bin."""
    AUTO    = (0, "Determine bin error method from data weights")
    SUMW2   = (1, "Errors with Wald approximation: sqrt(sum of weight^2)")
    POISSON = (2, "Errors from Poisson interval at 68.3% (1 sigma)")

class BinEvalMode(DescriptiveEnum):

    CENTER = (0, "Evaluate bin value at bin center")
    SIMPSON = (1, "Evaluate bin value with Simpson's 1/3 rule")
    EXACT = (2, "Evaluate bin value with exact integral")

    __aliases__ = {"integral": "EXACT"}
    
class HistComparisonMode(DescriptiveEnum):
    RATIO      = (0, "Ratio of data (target / reference)")
    DIFFERENCE = (1, "Difference of data (target - reference)")


class Chi2Method(DescriptiveEnum):
    """Statistical estimators for the chi-squared (or likelihood-ratio) statistic."""
    AUTO = (0, "Automatic selection: Baker-Cousins Chi2 for Poisson data, "
               "Weighted Least-Squares for non-Poisson data.")
    NEYMAN = (1, "Neyman Chi2: Uses a data-driven variance estimate in the denominator. "
                 "Sensitive to downward statistical fluctuations in low-count bins.")
    PEARSON = (2, "Pearson Chi2: Uses the model-predicted intensity as the variance estimate. "
                  "Asymptotically unbiased for large samples but unstable if predictions approach zero.")
    BAKERCOUSINS = (3, "Baker-Cousins Chi2: A statistic derived from the Poisson Likelihood-Ratio (2*NLL). "
                       "Correctly preserves Poisson statistics across all regimes, including low-count bins.")
    
    __aliases__ = {
        "baker-cousins": "BAKERCOUSINS",
        "ll": "BAKERCOUSINS",
        "likelihood": "BAKERCOUSINS",
        "automatic": "AUTO"
    }

class PoissonVarianceType(DescriptiveEnum):
    """Variance estimators for the Neyman chi-squared denominator.

    These define how ``sigma^2`` is estimated for each bin when computing
    the Neyman chi-squared statistic on Poisson-distributed count data.
    """

    WALD = (0, "Wald Approximation: Estimates variance as the observed count "
               "(sigma^2 = y). Equivalent to the normal approximation y ± sqrt(y). "
               "Simple and efficient but breaks down at the zero boundary where "
               "sqrt(0) = 0 causes division by zero.")
    GARWOOD = (1, "Garwood Interval: Derives variance from the central Poisson "
                  "confidence intervals via the Gamma distribution. Remains "
                  "well-defined at the zero boundary and is more conservative "
                  "than the Wald approximation, providing better coverage in "
                  "the low-count regime.")

    __aliases__ = {"plug_in": "WALD", "plug-in": "WALD", "normal": "WALD"}


def poisson_interval(
    data: ArrayLike,
    nsigma: float = 1.0,
    offset: bool = True,
    asymptotic_threshold: int = -1,
) -> Tuple[ArrayLike, ArrayLike]:
    r"""
    Calculate the Poisson error interval for binned data.

    For data values below the `asymptotic_threshold`, this function uses the
    **Garwood (Clopper-Pearson)** method via the Gamma distribution. This is an
    "exact" frequentist method that guarantees the coverage probability is
    at least the nominal confidence level, though it is known to be **conservative**
    (producing slightly wider intervals).

    For data values above the threshold, it switches to a **Wilson-Score-style
    asymptotic approximation**: $\mu = n + \frac{Z^2}{2} \pm Z\sqrt{n + \frac{Z^2}{4}}$.
    This provides a faster calculation that is more accurate on average for large $n$
    without the over-coverage of the Garwood method.

    See also: Agresti, A., & Coull, B. A. (1998): "Approximate is Better than 'Exact'
    for Interval Estimation of Binomial Proportions."

    Parameters
    ----------
    data : ArrayLike
        Array containing the event number in each bin. Must contain non-negative integers.
    nsigma : float, optional
        Number of standard deviations (sigma) to use for the Poisson interval.
        The default is 1-sigma, corresponding to a 68.27% confidence level.
    offset : bool, optional
        If True, returns intervals centered around the data (i.e., data - lower,
        upper - data). If False, returns the direct confidence limits. Default is True.
    asymptotic_threshold : int, default = -1
        The value of $n$ at which to switch from exact Gamma-based calculation
        to the asymptotic approximation. Set to -1 to always use the exact method.

    Returns
    -------
    lower : ArrayLike
        Lower bounds (or downward errors if offset=True).
    upper : ArrayLike
        Upper bounds (or upward errors if offset=True).

    Examples
    --------
    Basic usage with default settings:
    
    >>> data = np.array([10, 20, 30])
    >>> lower, upper = poisson_interval(data)
    >>> lower
    array([3.10869444, 4.43444798, 5.44652246])
    >>> upper
    array([4.26694976, 5.54651923, 6.53804637])

    Specifying a different confidence level (2-sigma):

    >>> lower, upper = poisson_interval(data, nsigma=2)
    >>> lower
    array([5.28076628, 7.9112049 , 9.92675366])
    >>> upper
    array([ 8.57711996, 11.12559528, 13.10339964])

    Without offset:

    >>> lower, upper = poisson_interval(data, offset=False)
    >>> lower
    array([ 6.89130556, 15.56555202, 24.55347754])
    >>> upper
    array([14.26694976, 25.54651923, 36.53804637])        
    """
    data = np.atleast_1d(data)
    
    if np.any(data < 0):
        raise ValueError("Poisson interval cannot be calculated for negative counts.")
    if not (nsigma > 0.0):
        raise ValueError(f"nsigma must be > 0, got {nsigma}")

    lower = np.zeros(data.shape, dtype=float)
    upper = np.zeros(data.shape, dtype=float)
    
    asy_mask = (
        (data > asymptotic_threshold)
        if asymptotic_threshold >= 0
        else np.zeros(data.shape, dtype=bool)
    )
    exact_mask = ~asy_mask

    # --- 1. Exact Calculation (Garwood / Clopper-Pearson) ---
    if np.any(exact_mask):
        if module_exists('scipy'):
            import scipy.stats
            beta = sigma_to_confidence_level(nsigma)
            alpha = (1 - beta)
            
            d_exact = data[exact_mask]
            
            # Lower bound (mu1): 0 for n=0, else alpha/2 tail
            # 0.5 * chisq_quantile(alpha/2, 2n) == gamma.ppf(alpha/2, n)
            nz_mask = (d_exact > 0)
            if np.any(nz_mask):
                tmp_low = lower[exact_mask]
                tmp_low[nz_mask] = scipy.stats.gamma.ppf(alpha / 2.0, d_exact[nz_mask])
                lower[exact_mask] = tmp_low

            # Upper bound (mu2): 1-alpha if n=0, else 1-alpha/2
            u_probs = np.full(d_exact.shape, 1.0 - (alpha / 2.0))
            u_probs[d_exact == 0] = 1.0 - alpha
            upper[exact_mask] = scipy.stats.gamma.ppf(u_probs, d_exact + 1)
            
        else:
            import quickstats.interface.root
            from quickstats.interface.cppyy.vectorize import array_to_vec, vec_to_array
            ROOT = cached_import('ROOT')
            
            vec_data = array_to_vec(data[exact_mask])
            vec_result = ROOT.THistUtils.GetPoissonError(vec_data, nsigma, False)
            result = vec_to_array(vec_result)
            
            n_exact = np.sum(exact_mask)
            lower[exact_mask] = result[:n_exact]
            upper[exact_mask] = result[n_exact:]

    # --- 2. Asymptotic Calculation (Wilson-score) ---
    if np.any(asy_mask):
        d_asy = data[asy_mask]
        z2 = nsigma**2
        center = d_asy + 0.5 * z2
        term = nsigma * np.sqrt(d_asy + 0.25 * z2)
        lower[asy_mask] = center - term
        upper[asy_mask] = center + term

    if offset:
        return data - lower, upper - data
        
    return lower, upper


def compute_chi2(
    y: ArrayLike, 
    f: ArrayLike, 
    v: Optional[ArrayLike] = None,
    method: Union[str, int, Chi2Method] = Chi2Method.AUTO,
    variance_type: Union[str, int, PoissonVarianceType] = PoissonVarianceType.GARWOOD
) -> float:
    r"""
    Compute the chi-squared statistic for binned data.

    This function supports standard Poisson counting statistics and weighted 
    data (e.g., histograms with sum-of-weights-squared errors).

    Parameters
    ----------
    y : array_like
        Observed counts or sum of weights in each bin.
    f : array_like
        Predicted intensity or counts from the model. Must match the shape of `y`.
    v : array_like, optional
        Variance of each bin. If provided, the data is treated as non-Poisson 
        (Weighted Least Squares). If not provided, the data is assumed to follow 
        Poisson statistics where the variance is estimated based on the 
        chosen estimator and variance type.
    method : Union[str, int, Chi2Method], default=Chi2Method.AUTO
        The statistical estimator to apply. Neyman and Pearson are both
        Weighted Least Squares (WLS) estimators that differ only in how the
        variance denominator is defined. Baker-Cousins is a fundamentally
        different approach based on per-bin Poisson log-likelihood ratios and
        is the statistically preferred choice for Poisson-distributed data,
        particularly in the low-count regime where WLS approximations break
        down. Supported choices:

        * ``AUTO``:
            - If `v` is provided: Weighted Least Squares.
            - If `v` is ``None``: Baker-Cousins.
        * ``NEYMAN`` (WLS):
            Uses the observed count `y` as the variance estimate
            (``sigma^2 = y``). Intuitive and computationally simple, but
            statistically biased: bins where `y` is small (or zero) are
            either up-weighted or excluded entirely, which can distort the
            fit in sparse regions.
        * ``PEARSON`` (WLS):
            Uses the model prediction `f` as the variance estimate
            (``sigma^2 = f``). Avoids the zero-denominator problem of
            Neyman, but the denominator depends on the model itself, which
            can introduce a subtle bias when the model is far from the data.
        * ``BAKERCOUSINS`` (Poisson deviance):
            Computes ``2 * sum(f - y + y * log(y/f))``, the Poisson
            likelihood-ratio statistic. Unlike WLS estimators, this
            correctly accounts for the discrete Poisson nature of count
            data in all regimes. Asymptotically equivalent to Pearson
            chi-squared for large counts, but far more reliable at low
            counts. Cannot be used with an explicit variance array `v`.

    variance_type : Union[str, int, PoissonVarianceType], default=PoissonVarianceType.GARWOOD
        The variance estimator used for the Neyman chi-squared denominator.
        Only applies when ``method=NEYMAN`` and no explicit variance array
        ``v`` is provided. Supported choices:

        * ``WALD``: Variance estimated as the observed count (``sigma^2 = y``),
          equivalent to the normal approximation ``y ± sqrt(y)``. Simple and
          fast but undefined at zero counts, where those bins are skipped.
        * ``GARWOOD``: Variance derived from the central Poisson confidence
          intervals via the Gamma distribution. Well-defined at the zero
          boundary and more conservative than ``WALD``, providing better
          coverage in the low-count regime at the cost of slightly wider
          intervals.

    Returns
    -------
    float
        The computed statistic (Chi-squared or 2*NLL).

    Raises
    ------
    ValueError
        If input arrays have mismatched shapes.
    ValueError
        If the Baker-Cousins estimator is requested together with an
        explicit variance array `v`.

    Notes
    -----
    **Weighted Least Squares (Neyman and Pearson)** treat the chi-squared
    statistic as a sum of squared standardised residuals:

    .. math::

        \chi^2 = \sum_i \frac{(f_i - y_i)^2}{\sigma_i^2}

    where :math:`\sigma_i^2` is estimated from either the data (Neyman) or
    the model (Pearson). This is formally valid when each bin count is large
    enough that the Poisson distribution is well approximated by a Gaussian.
    In the low-count regime this assumption fails, and WLS estimators can
    produce misleading goodness-of-fit results.

    **Baker-Cousins** [1]_ replaces the Gaussian approximation with the
    exact Poisson log-likelihood ratio:

    .. math::

        \chi^2_{\lambda} = 2 \sum_i \left[ f_i - y_i + y_i \ln\!\left(\frac{y_i}{f_i}\right) \right]

    This statistic converges to a :math:`\chi^2` distribution asymptotically
    (large counts), but unlike WLS it remains well-behaved at low counts
    because it is derived directly from the correct Poisson likelihood. It
    is therefore the recommended default for unweighted count data.

    When an explicit variance array `v` is provided (weighted data), none
    of the above Poisson arguments apply. The function falls back to plain
    WLS regardless of `method`:

    .. math::

        \chi^2 = \sum_i \frac{(f_i - y_i)^2}{v_i}, \quad v_i > 0

    References
    ----------
    .. [1] Baker, S. & Cousins, R.D. (1984). Clarification of the use of
       chi-square and likelihood functions in fits to histograms. *Nuclear
       Instruments and Methods in Physics Research*, 221(2), 437–442.
    """
    method_enum = Chi2Method.parse(method)
    var_type_enum = PoissonVarianceType.parse(variance_type)
    
    y_arr = np.asarray(y, dtype=float)
    f_arr = np.asarray(f, dtype=float)
    v_arr = np.asarray(v, dtype=float) if v is not None else None

    if y_arr.shape != f_arr.shape:
        raise ValueError(f"Shape mismatch: y {y_arr.shape} vs f {f_arr.shape}")
    if v_arr is not None and v_arr.shape != y_arr.shape:
        raise ValueError(f"Shape mismatch: variance v {v_arr.shape} must match y {y_arr.shape}")

    if v_arr is not None and method_enum == Chi2Method.BAKERCOUSINS:
        raise ValueError("The Baker-Cousins estimator requires Poisson-distributed data "
                         "and cannot be used with an explicit variance array.")

    # Weighted Least Squares — takes precedence regardless of method
    if v_arr is not None:
        mask = v_arr > 0
        return float(np.sum((f_arr[mask] - y_arr[mask]) ** 2 / v_arr[mask]))

    if method_enum == Chi2Method.AUTO:
        method_enum = Chi2Method.BAKERCOUSINS
        
    if method_enum == Chi2Method.PEARSON:
        mask = f_arr != 0
        return float(np.sum((f_arr[mask] - y_arr[mask])**2 / np.abs(f_arr[mask])))

    if method_enum == Chi2Method.NEYMAN:
        if var_type_enum == PoissonVarianceType.GARWOOD:
            el, eu = poisson_interval(y_arr, nsigma=1.0, offset=True)
            sigma_eff = np.where(f_arr > y_arr, eu, el)
            mask = sigma_eff > 0
            return float(np.sum((f_arr[mask] - y_arr[mask]) ** 2 / sigma_eff[mask] ** 2))
        else:
            mask = y_arr != 0
            return float(np.sum((f_arr[mask] - y_arr[mask])**2 / y_arr[mask]))

    if method_enum == Chi2Method.BAKERCOUSINS:
        valid = f_arr > 0
        f_v, y_v = f_arr[valid], y_arr[valid]
        term1 = f_v - y_v
        log_ratio = np.zeros_like(y_v)
        np.log(y_v / f_v, out=log_ratio, where=(y_v > 0))
        term2 = y_v * log_ratio
        return float(2.0 * np.sum(term1 + term2))

    raise ValueError(f"Unhandled method state: {method_enum}")

def chi2_to_pvalue(chi2_values: ArrayLike, k: int = 1) -> np.ndarray:
    chi2_values = np.asarray(chi2_values)
    
    if module_exists('scipy'):
        import scipy.special
        a = k / 2
        x = chi2_values / 2
        P = scipy.special.gammainc(a, x)
        return 1 - P
    
    ROOT = cached_import('ROOT')
    if np.ndim(chi2_values) == 0:
        return ROOT.TMath.Prob(chi2_values, k)
    return np.array([ROOT.TMath.Prob(chi2, k) for chi2 in chi2_values])

def pvalue_to_significance(pvalues: ArrayLike) -> np.ndarray:
    """
    Converts an array of p-values into significance values (Z-scores).

    The function attempts to use `scipy` if available. If `scipy` is not 
    available, it falls back on `ROOT` to compute the significance.

    Parameters
    ----------
    pvalues : ArrayLike
        Array-like object of p-values to convert into significance.

    Returns
    -------
    np.ndarray
        Array of significance values corresponding to the input p-values.
    
    Examples
    --------
    >>> pvalue_to_significance([0.05, 0.01])
    array([1.64485363, 2.32634787])
    """
    pvalues = np.asarray(pvalues)
    
    if module_exists('scipy'):
        import scipy.stats
        return scipy.stats.norm.isf(pvalues)
    
    ROOT = cached_import('ROOT')
    if np.ndim(pvalues) == 0:
        return ROOT.TMath.PValueToSignificance(pvalues)
    return np.array([ROOT.RooStats.PValueToSignificance(pvalue) for pvalue in pvalues])

def significance_to_pvalue(
    significances: ArrayLike,
    two_tailed: bool = False
) -> np.ndarray:
    """Converts an array of significance values (Z-scores) into p-values.

    This function can calculate either one-tailed or two-tailed p-values. It
    attempts to use `scipy` if available, falling back on `ROOT` otherwise.

    Parameters
    ----------
    significances : ArrayLike
        Array-like object of significance values (Z-scores) to convert.
    two_tailed : bool, default=False
        Specifies whether to calculate a two-tailed p-value.
        - False (default): Calculates a one-tailed p-value (the probability
          of observing a result this extreme or more in the upper tail).
        - True: Calculates a two-tailed p-value (the probability of
          observing a result this extreme or more in *either* direction).

    Returns
    -------
    np.ndarray
        An array of p-values corresponding to the input significances.

    Examples
    --------
    >>> # One-tailed p-value (default behavior)
    >>> significance_to_pvalue([1.96, 2.33])
    array([0.0249979 , 0.00990308])

    >>> # Two-tailed p-value
    >>> significance_to_pvalue([1.96, -1.96], two_tailed=True)
    array([0.04999579, 0.04999579])
    """
    significances = np.asarray(significances)
    is_scalar = np.ndim(significances) == 0

    # For a two-tailed test, the sign doesn't matter, only the magnitude.
    if two_tailed:
        significances = np.abs(significances)

    # Calculate the one-tailed p-value first.
    if module_exists('scipy'):
        import scipy.stats
        p_values = scipy.stats.norm.sf(significances)
        if is_scalar:
            p_values = p_values.item()
    else:
        ROOT = cached_import('ROOT')
        if is_scalar:
            p_values = 1 - ROOT.Math.normal_cdf(significances, 1, 0)
        else:
            p_values = np.array([
                1 - ROOT.Math.normal_cdf(sig, 1, 0) for sig in significances
            ])

    if two_tailed:
        p_values *= 2

    return p_values

def sigma_to_confidence_level(nsigma: float) -> float:
    """
    Convert a number of standard deviations (sigma) to a confidence level.

    This function computes the confidence level associated with a given number of 
    standard deviations (sigma) assuming a normal (Gaussian) distribution. The 
    confidence level is the cumulative probability within ±`nsigma` of the mean.

    Parameters
    ----------
    nsigma : float
        The number of standard deviations (sigma) to compute the confidence level for.

    Returns
    -------
    float
        The confidence level corresponding to the given number of sigmas. This will be 
        a value between 0 and 1 representing the probability that a measurement falls 
        within the interval defined by `nsigma` standard deviations.

    Examples
    --------
    Convert 1-sigma to a confidence level:

    >>> sigma_to_confidence_level(1)
    0.6826894921370859

    Convert 2-sigma to a confidence level:

    >>> sigma_to_confidence_level(2)
    0.9544997361036416

    """
    if module_exists('scipy'):
        import scipy.special
        return scipy.special.erf(nsigma / np.sqrt(2.))
    ROOT = cached_import('ROOT')
    return ROOT.Math.erf(nsigma / np.sqrt(2.0))

def confidence_level_to_chi2(q: float, k: int = 1) -> float:
    """
    Calculate a confidence level to a chi-squared value.
    
    Parameters
    ----------
    q : float
        Confidence level (1 - alpha).
    k : int
        Degrees of freedom of the chi-squared distribution
    
    Returns
    -------
    float
        The chi-squared value at the given confidence level.
    """
    if module_exists('scipy'):
        import scipy.stats
        chi2 = scipy.stats.chi2.ppf(q, df=k)
    else:
        ROOT = cached_import('ROOT')
        chi2 = ROOT.Math.chisquared_quantile(q, k)
    return np.round(chi2, 8)

def sigma_to_chi2(nsigma: float, k: int = 1) -> float:
    """
    Calculate a number of standard deviation to a chi-squared value.
    
    Parameters
    ----------
    nsigma : float
         The number of standard deviations (sigma) to compute the chi-squared value for.
    k : int
        Degrees of freedom of the chi-squared distribution
    
    Returns
    -------
    float
        The chi-squared value at the given standard deviation.
    """
    q = sigma_to_confidence_level(nsigma)
    return confidence_level_to_chi2(q, k)


def get_counting_significance(s: float, b: float, sigma_b: float = 0.0, leading_order: bool = False) -> float:
    """
    Calculate the median significance for a counting experiment using the Asimov approximation.

    This function computes the significance (Z-value) for a signal and background hypothesis in a counting 
    experiment. The significance quantifies how strongly the observed signal (s) stands out from the background (b),
    considering background uncertainties.

    Parameters
    ----------
    s : float
        Expected number of signal events.
    b : float
        Expected number of background events.
    sigma_b : float, optional, default=0.0
        Uncertainty in the number of background events. A value of 0 indicates that the background is 
        known exactly.
    leading_order : bool, optional, default=False
        If True, use the leading-order approximation for significance.

    Returns
    -------
    float
        The median significance (Z-value) of the signal given the background and its uncertainty.

    Examples
    --------
    Basic calculation with known background (no uncertainty):
    
    >>> get_counting_significance(s=10, b=20)
    2.0803621046562695

    Including background uncertainty:
    
    >>> get_counting_significance(s=10, b=20, sigma_b=5)
    1.3329067287155736

    Using leading-order approximation:
    
    >>> get_counting_significance(s=10, b=20, sigma_b=5, leading_order=True)
    1.4907119849998598

    """
    if sigma_b == 0:
        if leading_order:
            return s / np.sqrt(b)
        n = s + b
        return np.sqrt(2 * ((n * np.log(n / b)) - s))
    else:
        sigma_b2 = sigma_b * sigma_b
        if leading_order:
            return s / np.sqrt(b + sigma_b2)
        n = s + b
        b_plus_sigma2 = b + sigma_b2
        first_term = n * np.log((n * b_plus_sigma2) / (b * b + n * sigma_b2))
        second_term = (b * b / sigma_b2) * np.log(1 + (sigma_b2 * s) / (b * b_plus_sigma2))
        return np.sqrt(2 * (first_term - second_term))


def get_combined_counting_significance(s: np.ndarray, b: np.ndarray,
                                       sigma_b: Union[np.ndarray, float] = 0,
                                       leading_order: bool = False) -> float:
    """
    Calculate the combined significance for multiple independent counting experiments.

    This function computes the combined median significance (Z-value) for a set of 
    independent counting experiments, each with its own expected signal and background 
    events, optionally considering background uncertainties.

    Parameters
    ----------
    s : np.ndarray of float
        Array of expected number of signal events for each experiment.
    b : np.ndarray of float
        Array of expected number of background events for each experiment.
    sigma_b : Union[np.ndarray, float], optional, default=0
        Array of background uncertainties for each experiment. If a single float is provided, 
        it is assumed to apply to all experiments. A value of 0 means the background is known 
        exactly.
    leading_order : bool, optional, default=False
        If True, use the leading-order approximation for the significance calculation.

    Returns
    -------
    float
        The combined significance (Z-value) for the set of independent experiments.

    Examples
    --------
    Basic usage with known background (no uncertainty):

    >>> s = np.array([5, 10, 15])
    >>> b = np.array([10, 20, 30])
    >>> get_combined_counting_significance(s, b)
    3.60329286340558

    Including background uncertainty:

    >>> sigma_b = np.array([1, 2, 3])
    >>> get_combined_counting_significance(s, b, sigma_b=sigma_b)
    3.206386658407043

    Using leading-order approximation:

    >>> get_combined_counting_significance(s, b, sigma_b=sigma_b, leading_order=True)
    3.4940842446376
    """
    if isinstance(sigma_b, Real) and (sigma_b == 0):
        if leading_order:
            Z2 = s * s / b
        else:
            n = s + b
            Z2 = 2 * ((n * np.log(n / b)) - s)
    else:
        sigma_b2 = sigma_b * sigma_b
        if leading_order:
            Z2 = s * s / (b + sigma_b2)
        else:
            n = s + b
            b_plus_sigma2 = b + sigma_b2
            first_term = n * np.log((n * b_plus_sigma2)/(b * b + n * sigma_b2))
            second_term = b * b / sigma_b2 * np.log(1 + (sigma_b2 * s) / (b * b_plus_sigma2))
            Z2 = 2 * (first_term - second_term)
    
    if Z2.ndim > 1:
        Z_combined = np.sqrt(np.sum(Z2, axis=Z2.ndim - 1))
    else:
        Z_combined = np.sqrt(np.sum(Z2))
    
    return Z_combined

def sigma_from_median_limit(
    median_limit: float,
    target_cls: float = 0.05,
    dof: int = 1,
    round_chi2: int = -1
) -> float:
    r"""Calculate the limit distribution sigma from the median expected limit.

    This function estimates the standard deviation (`sigma`) of the upper limit
    distribution based on the median expected limit, assuming an asymptotic
    (large-sample) approximation for the profile likelihood test statistic.

    Parameters
    ----------
    median_limit : float
        The median expected upper limit on the parameter of interest (POI).
    target_cls : float, default=0.05
        The target confidence level size (`alpha`). For a 95% confidence level
        (CL) limit, this value should be 0.05.
    dof : int, default=1
        The number of degrees of freedom (`k`) for the chi-squared
        distribution. This is typically 1 for a single POI.
    round_chi2 : int, default=-1
        The number of decimal places to round the intermediate chi-squared
        value to. If negative, no rounding is performed. This can be useful for
        reproducing results from other tools that may use rounded values.        

    Returns
    -------
    float
        The estimated standard deviation (`sigma`) of the limit distribution.

    Raises
    ------
    ValueError
        If the calculated chi-squared value is non-positive, which can
        occur with invalid `target_cls` or `dof` values.

    Notes
    -----
    The derivation relies on the Wald approximation, where the test statistic
    `q_mu` follows a chi-squared distribution in the large sample limit.

    1.  The test statistic `q_mu` approximates a chi-squared distribution
        with `k` degrees of freedom (where `k` is the number of POIs):

        .. math:: q_{\mu} \sim \chi^2_k

    2.  Near the maximum likelihood estimate (`mu_hat`), the profile
        likelihood ratio behaves quadratically:

        .. math:: q_{\mu} \approx \frac{(\mu - \hat{\mu})^2}{\sigma^2}

    3.  For the median expected limit under the background-only hypothesis,
        we assume the best-fit value is `mu_hat = 0`. At a confidence level
        of `1 - alpha`, the upper limit `mu_limit` is found by setting `q_mu`
        to the `1 - alpha` quantile of the `chi^2_k` distribution:

        .. math::
            \frac{(\mu_{\text{limit}} - 0)^2}{\sigma^2} = \chi^2_{1-\alpha, k}

    4.  Solving this equation for `sigma` gives the formula used in this function:

        .. math::
            \sigma = \frac{\mu_{\text{limit}}}{\sqrt{\chi^2_{1-\alpha, k}}}

    Examples
    --------
    Calculate sigma for a median expected 95% CL upper limit of 2.0.

    >>> median_limit = 2.0
    >>> target_cls = 0.05
    >>> sigma = sigma_from_median_limit(median_limit, target_cls)
    >>> print(f"{sigma=:.4f}")
    sigma=1.0204
    """
    confidence_level = 1 - target_cls

    # Get the chi-squared value corresponding to the confidence level.
    # This is the (1-alpha) quantile of the chi2 distribution with `dof`.
    q_alpha = confidence_level_to_chi2(confidence_level, k=dof)

    if round_chi2 >= 0:
        q_alpha = np.round(q_alpha, round_chi2)    

    if q_alpha <= 0:
        raise ValueError(
            f"The derived chi-squared value ({q_alpha}) must be positive. "
            f"Check the target_cls ({target_cls}) and dof ({dof}) values."
        )

    sigma = float(median_limit / np.sqrt(q_alpha))
    return sigma

def cls_expected_bands(
    *,
    median_limit: Optional[float] = None,
    sigma: Optional[float] = None,
    target_cls: float = 0.05,
    n_sigma: int = 2,
    round_chi2: int = -1,
) -> Dict[int, float]:
    r"""Calculate asymptotic CLs expected upper-limit bands.

    This function computes the expected median and N-sigma bands for a CLs upper limit.
    These values are often used to create "Brazil plots" in high-energy physics.
    The calculation is based on asymptotic formulae for likelihood-based tests.

    Parameters
    ----------
    median_limit : float, optional
        The median expected upper limit. If provided, it is used to estimate
        the standard deviation `sigma` of the limit distribution. One of
        `median_limit` or `sigma` must be provided.
    sigma : float, optional
        The standard deviation of the limit distribution under the
        background-only hypothesis. If provided, it is used directly. One of
        `median_limit` or `sigma` must be provided.
    target_cls : float, default=0.05
        The target CLs value for the limit, corresponding to the p-value `alpha`.
        For a 95% CL limit, this value should be 0.05.
    n_sigma : int, default=2
        The number of standard deviations for the bands to calculate (e.g.,
        `n_sigma=2` calculates the -2, -1, 0, +1, and +2 sigma bands).
    round_chi2 : int, default=-1
        The number of decimal places to round the intermediate chi-squared
        value to. If negative, no rounding is performed. This can be useful for
        reproducing results from other tools that may use rounded values.

    Returns
    -------
    dict[int, float]
        A dictionary containing the calculated limits. The keys represent the
        sigma value (0 for median, +/-1 for 1-sigma bands, etc.), and the values
        are the corresponding expected upper limits.

    Raises
    ------
    ValueError
        If neither `median_limit` nor `sigma` is provided, or if the derived
        chi-squared value is non-positive.

    Notes
    -----
    The calculation relies on the asymptotic approximation where the test
    statistic for a signal strength parameter of interest (POI) `mu` follows
    a chi-squared distribution. The expected upper limit bands are given by the
    formula [1]_:

    .. math::

        \mu_{N\sigma} = \sigma \left[ \Phi^{-1}(1 - \alpha \Phi(N)) + N \right]

    where:
    - `mu_Nsigma` is the expected limit when the background estimate fluctuates by N standard deviations.
    - `sigma` is the standard deviation of the limit distribution.
    - `alpha` is the target p-value (`target_cls`).
    - `Phi` is the cumulative distribution function (CDF) of the standard normal distribution.
    - `Phi^-1` is the quantile function (inverse CDF) of the standard normal distribution.
    - `N` is the number of standard deviations (e.g., -2, -1, 0, 1, 2).

    References
    ----------
    .. [1] Cowan, G., Cranmer, K., Gross, E., & Vitells, O. (2011).
           Asymptotic formulae for likelihood-based tests of new physics.
           The European Physical Journal C, 71(2), 1-19.
           arXiv:1007.1727 [physics.data-an].

    """
    if median_limit is None and sigma is None:
        raise ValueError(
            "Either `median_limit` or `sigma` must be provided to calculate "
            "the expected CLs limit bands."
        )

    # Use scipy if available for statistical functions, otherwise fall back to ROOT
    if module_exists("scipy"):
        from scipy.stats import norm
        phi = norm.cdf
        phi_inv = norm.ppf
    else:
        ROOT = cached_import("ROOT")
        phi = ROOT.Math.gaussian_cdf
        phi_inv = ROOT.Math.gaussian_quantile

    # If sigma is not given, calculate it from the median limit.
    if sigma is None:
        sigma = sigma_from_median_limit(
            median_limit=median_limit,
            target_cls=target_cls,
            round_chi2=round_chi2,
            dof=1
        )

    limits = {}

    # Main loop to calculate all bands from -n_sigma to +n_sigma
    for i in range(-n_sigma, n_sigma + 1):
        # Asymptotic formula for the N-sigma expected limit
        limits[i] = float(sigma * (phi_inv(1 - target_cls * phi(i)) + i))

    # If the median limit was the input, ensure the output for the median band
    # exactly matches the input value to avoid floating-point discrepancies.
    if median_limit is not None:
        limits[0] = median_limit

    return limits

def bin_edge_to_bin_center(bin_edges: np.ndarray) -> np.ndarray:
    """
    Calculate bin centers from bin edges.

    Parameters
    ----------
    bin_edges : ArrayLike
        The edges of the bins.

    Returns
    -------
    np.ndarray
        The centers of the bins.
    """
    return (bin_edges[:-1] + bin_edges[1:]) / 2

def bin_center_to_bin_edge(bin_center:np.ndarray):
    bin_widths = np.round(np.diff(bin_center), 8)
    if len(np.unique(bin_widths)) != 1:
        raise ValueError("can not deduce bin edges from bin centers of irregular bin widths")
    bin_width = bin_widths[0]
    bin_edges = np.concatenate([bin_center - bin_width / 2, [bin_center[-1] + bin_width/2]])
    return bin_edges

def bin_edge_to_bin_width(bin_edge:np.ndarray):
    return np.diff(bin_edge)

def min_max_to_range(min_val:Optional[float]=None, max_val:Optional[float]=None):
    if (min_val is None) and (max_val is None):
        return None
    if (min_val is not None) and (max_val is not None):
        return (min_val, max_val)
    raise ValueError("min and max values must be all None or all float")

def get_clipped_data(x: np.ndarray,
                     bin_range: Optional[Sequence] = None,
                     clip_lower: bool = True,
                     clip_upper: bool = True) -> np.ndarray:
    """
    Clip an array of data within a specified range.

    This function clips the values in an array to a specified lower and/or upper bound. 
    If no bounds are provided or if both `clip_lower` and `clip_upper` are set to False, 
    the function returns the original array without modification.

    Parameters
    ----------
    x : np.ndarray
        The data to be clipped.
    bin_range : Optional[Sequence], optional
        A sequence (e.g., tuple or list) of two elements specifying the range `(min, max)` 
        for clipping. If None, no clipping is applied. Default is None.
    clip_lower : bool, optional, default=True
        Whether to apply clipping at the lower bound. If False, the lower bound is not 
        enforced even if `bin_range` is specified.
    clip_upper : bool, optional, default=True
        Whether to apply clipping at the upper bound. If False, the upper bound is not 
        enforced even if `bin_range` is specified.

    Returns
    -------
    np.ndarray
        The clipped array, where values are constrained between the lower and upper bounds 
        if specified and enabled. If no clipping is applied, the original array is returned.

    Examples
    --------
    Basic usage with both lower and upper clipping:

    >>> x = np.array([1, 5, 10, 15, 20])
    >>> get_clipped_data(x, bin_range=(5, 15))
    array([ 5,  5, 10, 15, 15])

    Only apply upper clipping:

    >>> get_clipped_data(x, bin_range=(5, 15), clip_lower=False)
    array([ 1,  5, 10, 15, 15])

    No clipping:

    >>> get_clipped_data(x, bin_range=(5, 15), clip_lower=False, clip_upper=False)
    array([ 1,  5, 10, 15, 20])

    """
    if (bin_range is None) or ((clip_lower == False) and (clip_upper == False)):
        return np.array(x)
    xmin = bin_range[0] if clip_lower else None
    xmax = bin_range[1] if clip_upper else None
    return np.clip(x, xmin, xmax)

def get_histogram_range(range=None,
                        D:int=1):
    # normalize the range argument
    if range is None:
        range = (None,) * D
    elif len(range) != D:
        raise ValueError('range argument must have one entry per dimension')
    return range

def get_histogram_bins(sample,
                       bins=10,
                       bin_range=None,
                       D:int=1):
    try:
        # Sample is an ND-array.
        N, D = sample.shape
    except (AttributeError, ValueError):
        # Sample is a sequence of 1D arrays.
        sample = np.atleast_2d(sample).T
        N, D = sample.shape
    
    nbin = np.empty(D, np.intp)
    edges = D*[None]
    dedges = D*[None]

    try:
        M = len(bins)
        if M != D:
            if (D == 2):
                xedges = yedges = np.asarray(bins)
                bins = [xedges, yedges]
            else:
                raise ValueError(
                    'The dimension of bins must be equal to the dimension of the '
                    'sample x.')
    except TypeError:
        # bins is an integer
        bins = D*[bins]

    bin_range = get_histogram_range(bin_range, D=D)

    import operator
    from numpy.lib.histograms import  _get_outer_edges
    
    # Create edge arrays
    for i in range(D):
        if np.ndim(bins[i]) == 0:
            if bins[i] < 1:
                raise ValueError(
                    f'`bins[{i}]` must be positive, when an integer')
            smin, smax = _get_outer_edges(sample[:,i], bin_range[i])
            try:
                n = operator.index(bins[i])
    
            except TypeError as e:
                raise TypeError(
                    f"`bins[{i}]` must be an integer, when a scalar"
                ) from e
    
            edges[i] = np.linspace(smin, smax, n + 1)
        elif np.ndim(bins[i]) == 1:
            edges[i] = np.asarray(bins[i])
            if np.any(edges[i][:-1] > edges[i][1:]):
                raise ValueError(
                    f'`bins[{i}]` must be monotonically increasing, when an array')
        else:
            raise ValueError(
                f'`bins[{i}]` must be a scalar or 1d array')
    
        nbin[i] = len(edges[i]) + 1  # includes an outlier on each end
        dedges[i] = np.diff(edges[i])
    return edges


def histogram(x:np.ndarray, weights:Optional[np.ndarray]=None,
              bins:Union[int, Sequence]=10,
              bin_range:Optional[Sequence]=None,
              underflow:bool=False,
              overflow:bool=False,
              divide_bin_width:bool=False,
              normalize:bool=True,
              clip_weight:bool=False,
              evaluate_error:bool=False,
              error_mode:Union[BinErrorMode, str]="auto"):
    """
        Compute the histogram of a data array.
        
        Arguments:
        -------------------------------------------------------------------------------
        x: ndarray
            Input data array from which the histogram is computed.
        weights: (optional) ndarray
            Array of weights with same shape as input data. If not given, the
            input data is assumed to have unit weights.
        bins: (optional) int or sequence of scalars, default = 10
            If integer, it defines the number of equal-width bins in the
            given range.
            If sequence, it defines a monotonically increasing array of bin edges,
            including the rightmost edge.
       bin_range: (optional) sequence of the form (float, float)
           The lower and upper range of the bins.  If not provided, range is simply 
           ``(x.min(), x.max())``.  Values outside the range are ignored.
       underflow: bool, default = False
           Include undeflow data in the first bin.
       overflow: bool, default = False
           Include overflow data in the last bin.
       divide_bin_width: bool, default = False
           Divide each bin by the bin width.           
       normalize: bool, default = True
           Normalize the sum of weights to one. Weights outside the bin range will
           not be counted if ``clip_weight`` is set to false, so the sum of bin
           content could be less than one.
       clip_weight: bool, default = False
           Ignore data outside given range when evaluating total weight
           used in normalization.
       evaluate_error: bool, default = True
           Evaluate the error of the bin contents using the given error option.
       error_mode: BinErrorMode or str, default = "auto"
           How to evaluate bin errors. If "sumw2", symmetric errors from the Wald
           approximation is used (square root of sum of squares of weights). If
           "poisson", asymmetric errors from Poisson interval at one sigma is
           used. If "auto", it will use sumw2 error if data has unit weights,
           else Poisson error will be used.
           
       Returns
       -------------------------------------------------------------------------------
       bin_content: np.ndarray
           The bin content of the histogram.
       bin_edges: np.ndarray
           The bin edges of the histogram.
       bin_errors: np.ndarray
           The bin errors of the histogram.
    """
    x = get_clipped_data(x, bin_range=bin_range, clip_lower=underflow,
                         clip_upper=overflow)

    unweighted = weights is None
    if weights is None:
        weights = np.ones(x.shape)
    else:
        # fix overflow bugs
        weights = np.array(weights, dtype=float)
        
    if normalize:
        if clip_weight and (bin_range is not None):
            first_edge, last_edge = bin_range
            norm_factor = weights[(x >= first_edge) & (x <= last_edge)].sum()
        else:
            norm_factor = weights.sum()
    else:
        norm_factor = 1

    # make sure bin_content has int type when no weights are given
    if unweighted:
        bin_content, bin_edges = np.histogram(x, bins=bins, range=bin_range)
    else:
        bin_content, bin_edges = np.histogram(x, bins=bins, range=bin_range, weights=weights)
    
    if divide_bin_width:
        bin_width = bin_edge_to_bin_width(bin_edges)
        norm_factor *= bin_width
    
    if evaluate_error:
        error_mode = BinErrorMode.parse(error_mode)
        if error_mode == BinErrorMode.AUTO:
            unweighted = unweighted or np.allclose(weights, np.ones(weights.shape))
            error_mode = BinErrorMode.POISSON if unweighted else BinErrorMode.SUMW2
        if error_mode == BinErrorMode.POISSON:
            bin_errors =  poisson_interval(bin_content)
        elif error_mode == BinErrorMode.SUMW2:
            bin_content_weight2, _ = np.histogram(x, bins=bins, range=bin_range, weights=weights**2)
            bin_errors = np.sqrt(bin_content_weight2)
        if norm_factor != 1:
            if isinstance(bin_errors, tuple):
                bin_errors = (bin_errors[0] / norm_factor, bin_errors[1] / norm_factor)
            else:
                bin_errors /= norm_factor
    else:
        bin_errors = None
        
    if norm_factor != 1:
        bin_content = bin_content.astype(float, copy=False)
        bin_content /= norm_factor
    
    return bin_content, bin_edges, bin_errors


def histogram2d(x:np.ndarray, y:np.ndarray, 
                weights:Optional[np.ndarray]=None,
                bins:Union[int, Sequence]=10,
                bin_range:Optional[Sequence]=None,
                underflow:bool=False,
                overflow:bool=False,
                divide_bin_width:bool=False,
                normalize:bool=True,
                clip_weight:bool=False,
                evaluate_error:bool=False,
                error_mode:Union[BinErrorMode, str]="auto"):
    """
        Compute the 2d histogram of a 2d data array.
        
        Arguments:
        -------------------------------------------------------------------------------
        x: ndarray
            Input data array for the x coordinates of the points to be histogrammed.
        y: ndarray
            Input data array for the y coordinates of the points to be histogrammed.
        weights: (optional) ndarray
            Array of weights with same shape as input data. If not given, the
            input data is assumed to have unit weights.
        bins: (optional) int or sequence of scalars, default = 10
            (same as numpy.histogram2d) The bin specification :

            If int, the number of bins for the two dimensions (nx=ny=bins).
            
            If array_like, the bin edges for the two dimensions (x_edges=y_edges=bins).
            
            If [int, int], the number of bins in each dimension (nx, ny = bins).
            
            If [array, array], the bin edges in each dimension (x_edges, y_edges = bins).
            
            A combination [int, array] or [array, int], where int is the number of bins and array is the bin edges.
       bin_range: (optional) sequence of the form (float, float)
           (same as numpy.histogram2d) The leftmost and rightmost edges of the bins along each dimension (if not specified explicitly in the bins parameters): [[xmin, xmax], [ymin, ymax]]. All values outside of this range will be considered outliers and not tallied in the histogram.
       underflow: bool, default = False
           Include undeflow data in the first bin.
       overflow: bool, default = False
           Include overflow data in the last bin.
       divide_bin_width: bool, default = False
           Divide each bin by the bin width.           
       normalize: bool, default = True
           Normalize the sum of weights to one. Weights outside the bin range will
           not be counted if ``clip_weight`` is set to false, so the sum of bin
           content could be less than one.
       clip_weight: bool, default = False
           Ignore data outside given range when evaluating total weight
           used in normalization.
       evaluate_error: bool, default = True
           Evaluate the error of the bin contents using the given error option.
       error_mode: BinErrorMode or str, default = "auto"
           How to evaluate bin errors. If "sumw2", symmetric errors from the Wald
           approximation is used (square root of sum of squares of weights). If
           "poisson", asymmetric errors from Poisson interval at one sigma is
           used. If "auto", it will use sumw2 error if data has unit weights,
           else Poisson error will be used.
           
       Returns
       -------------------------------------------------------------------------------
       bin_content: np.ndarray, shape(nx, ny)
           The bi-dimensional histogram of samples x and y. Values in x are histogrammed along the first dimension and values in y are histogrammed along the second dimension.
       x_edges: np.ndarray, shape(nx+1,)
           The bin edges along the first dimension.
       y_edges: np.ndarray, shape(ny+1,)
           The bin edges along the first dimension.
       bin_errors: np.ndarray, shape(nx, ny)
           The bin errors of the histogram.
    """
    
    if len(x) != len(y):
        raise ValueError('x and y must have the same length.')
        
    bin_range = get_histogram_range(bin_range, D=2)
    x = get_clipped_data(x, bin_range=bin_range[0], clip_lower=underflow,
                         clip_upper=overflow)
    y = get_clipped_data(y, bin_range=bin_range[1], clip_lower=underflow,
                         clip_upper=overflow)
    N = len(x)
    
    unweighted = weights is None
    if weights is None:
        weights = np.ones((N,))
    else:
        # fix overflow bugs
        weights = np.array(weights, dtype=float)
        
    if normalize:
        if clip_weight:
            mask = None
            if (bin_range[0] is not None):
                first_edge, last_edge = bin_range[0]
                mask = (x >= first_edge) & (x <= last_edge)
            if (bin_range[1] is not None):
                first_edge, last_edge = bin_range[1]
                mask &= ((y >= first_edge) & (y <= last_edge))
            norm_factor = weights[mask].sum()
        else:
            norm_factor = weights.sum()
    else:
        norm_factor = 1

    if unweighted:
        bin_content, x_edges, y_edges = np.histogram2d(x, y,
                                                       bins=bins,
                                                       range=bin_range)
    else:
        bin_content, x_edges, y_edges = np.histogram2d(x, y,
                                                       bins=bins,
                                                       range=bin_range,
                                                       weights=weights)
    
    if divide_bin_width:
        x_bin_width = bin_edge_to_bin_width(x_edges)
        y_bin_width = bin_edge_to_bin_width(y_edges)
        norm_factor *= (x_bin_width * y_bin_width)
    
    if evaluate_error:
        error_mode = BinErrorMode.parse(error_mode)
        if error_mode == BinErrorMode.AUTO:
            unweighted = unweighted or np.allclose(weights, np.ones(weights.shape))
            error_mode = BinErrorMode.POISSON if unweighted else BinErrorMode.SUMW2
        if error_mode == BinErrorMode.POISSON:
            errlo, errhi = poisson_interval(bin_content.flatten())
            bin_errors =  (errlo.reshape(bin_content.shape),
                           errhi.reshape(bin_content.shape))
        elif error_mode == BinErrorMode.SUMW2:
            bin_content_weight2, _, _ = np.histogram2d(x, y, bins=bins,
                                                       range=bin_range,
                                                       weights=weights**2)
            bin_errors = np.sqrt(bin_content_weight2)
        if norm_factor != 1:
            if isinstance(bin_errors, tuple):
                bin_errors = (bin_errors[0] / norm_factor, bin_errors[1] / norm_factor)
            else:
                bin_errors /= norm_factor
    else:
        bin_errors = None
        
    if norm_factor != 1:
        bin_content /= norm_factor
    
    return bin_content, x_edges, y_edges, bin_errors
        
def get_hist_data(x:np.ndarray, weights:Optional[np.ndarray]=None,
                  bins:Union[int, Sequence]=10,
                  bin_range:Optional[Sequence]=None,
                  underflow:bool=False,
                  overflow:bool=False,
                  divide_bin_width:bool=False,
                  normalize:bool=True,
                  clip_weight:bool=False,
                  xerr:bool=True,
                  yerr:bool=True,
                  error_mode:Union[BinErrorMode, str]="auto"):
    """
        Extract histogram data from a data array.
        
        Arguments:
        -------------------------------------------------------------------------------
        x: ndarray
            Input data array from which the histogram is computed.
        weights: (optional) ndarray
            Array of weights with same shape as input data. If not given, the
            input data is assumed to have unit weights.
        bins: (optional) int or sequence of scalars, default = 10
            If integer, it defines the number of equal-width bins in the
            given range.
            If sequence, it defines a monotonically increasing array of bin edges,
            including the rightmost edge.
        bin_range: (optional) sequence of the form (float, float)
            The lower and upper range of the bins.  If not provided, range is simply 
            ``(x.min(), x.max())``.  Values outside the range are ignored.
        underflow: bool, default = False
            Include undeflow data in the first bin.
        overflow: bool, default = False
            Include overflow data in the last bin.
        divide_bin_width: bool, default = False
            Divide each bin by the bin width.
        normalize: bool, default = True
            Normalize the sum of weights to one. Weights outside the bin range will
            not be counted if ``clip_weight`` is set to false, so the sum of bin
            content could be less than one.
        clip_weight: bool, default = False
            If True, ignore data outside given range when evaluating total weight
            used in normalization.
        xerr: bool, default = True
            If True, evaluate the error of the bin centers (= bin widths / 2).
        yerr: bool, default = True
            If True, evaluate the error of the bin contents using the given error
            option.
        error_mode: BinErrorMode or str, default = "auto"
            How to evaluate bin errors. If "sumw2", symmetric errors from the Wald
            approximation is used (square root of sum of squares of weights). If
            "poisson", asymmetric errors from Poisson interval at one sigma is
            used. If "auto", it will use sumw2 error if data has unit weights,
            else Poisson error will be used.
            
        Returns
        -------------------------------------------------------------------------------
        hist_data: dict
            A dictionary with the keys "x", "y", "xerr", "yerr" with the bin centers,
            bin content, half bin widths and bin errors as values.
    """
    y, bin_edges, yerr = histogram(x, weights=weights,
                                   bins=bins, bin_range=bin_range,
                                   underflow=underflow,
                                   overflow=overflow,
                                   normalize=normalize,
                                   divide_bin_width=divide_bin_width,
                                   clip_weight=clip_weight,
                                   evaluate_error=yerr,
                                   error_mode=error_mode)
    x = bin_edge_to_bin_center(bin_edges)
    if xerr:
        # todo do not hard-code number of digits to keep
        xerr = np.round(np.diff(bin_edges) / 2, 5)
    else:
        xerr = None
    hist_data = {
        "x": x,
        "y": y,
        "xerr": xerr,
        "yerr": yerr
    }
    return hist_data


def get_stacked_hist_data(x:List[np.ndarray],
                          weights:List[Optional[np.ndarray]]=None,
                          bins:Union[int, Sequence]=10,
                          bin_range:Optional[Sequence]=None,
                          underflow:bool=False,
                          overflow:bool=False,
                          divide_bin_width:bool=False,
                          normalize:bool=True,
                          clip_weight:bool=False,
                          xerr:bool=True,
                          yerr:bool=True,
                          merge:bool=True,
                          error_mode:Union[BinErrorMode, str]="auto"):
    merged_x = np.concatenate(x)
    if bin_range is None:
        bin_range = (np.min(merged_x), np.max(merged_x))
    if merge:
        if weights is not None:
            merged_weights = np.concatenate(weights)
            assert merged_x.shape == merged_weights.shape
        else:
            merged_weights = None
        hist_data = get_hist_data(x=merged_x, weights=merged_weights,
                                  bins=bins, bin_range=bin_range,
                                  underflow=underflow,
                                  overflow=overflow,
                                  divide_bin_width=divide_bin_width,
                                  normalize=normalize,
                                  clip_weight=clip_weight,
                                  xerr=xerr, yerr=yerr,
                                  error_mode=error_mode)
        return hist_data
    else:
        hist_data_list = []
        if weights is None:
            weights = len(x) * None
        for x_i, weights_i in zip(x, weights):
            hist_data = get_hist_data(x=x_i, weights=weights_i,
                                      bins=bins, bin_range=bin_range,
                                      underflow=underflow,
                                      overflow=overflow,
                                      divide_bin_width=False,
                                      normalize=False,
                                      clip_weight=clip_weight,
                                      xerr=xerr, yerr=yerr,
                                      error_mode=error_mode)
            hist_data_list.append(hist_data)
        if normalize:
            norm_factor = np.sum([data['y'] for data in hist_data_list])
            for data in hist_data_list:
                data['y'] = data['y'] / norm_factor
                if isinstance(data['yerr'], tuple):
                    data['yerr'] = (data['yerr'][0] / norm_factor,
                                    data['yerr'][1] / norm_factor)
                elif data['yerr'] is not None:
                    data['yerr'] = data['yerr'] / norm_factor
        if divide_bin_width:
            bin_edges = np.histogram_bin_edges([bin_range[0], bin_range[1]],
                                               bins=bins, range=bin_range)
            bin_widths = bin_edge_to_bin_width(bin_edges)
            for data in hist_data_list:
                data['y'] = data['y'] / bin_widths
                if isinstance(data['yerr'], tuple):
                    data['yerr'] = (data['yerr'][0] / bin_widths,
                                    data['yerr'][1] / bin_widths)
                elif data['yerr'] is not None:
                    data['yerr'] = data['yerr'] / bin_widths
        from quickstats.utils.common_utils import list_of_dict_to_dict_of_list
        stacked_hist_data = list_of_dict_to_dict_of_list(hist_data_list)
        return stacked_hist_data

def get_sumw2(weights: np.ndarray):
    return np.sqrt(np.sum(weights ** 2))

def get_hist_mean(x:np.ndarray, y:np.ndarray):
    return np.sum(x * y) / np.sum(y)

def get_hist_std(x:np.ndarray, y:np.ndarray):
    mean = get_hist_mean(x, y)
    count = np.sum(y)
    if count == 0.:
        return 0.
    # for negative stddev (e.g. when having negative weights) - return std=0
    std2 = np.max([np.sum(y * (x - mean)**2) / count, 0.])
    return np.sqrt(std2)

def get_hist_effective_entries(y:np.ndarray, yerr:np.ndarray):
    # neff = \frac{(\sum Weights )^2}{(\sum Weight^2 )}
    sumw2 = np.sum(yerr ** 2)
    if sumw2 != 0.:
        return (np.sum(y) ** 2) / sumw2
    else:
        return 0
    
def get_hist_mean_error(x:np.ndarray, y:np.ndarray, yerr:np.ndarray):
    # mean error = StdDev / sqrt( Neff )
    neff = get_hist_effective_entries(y, yerr)
    if neff > 0.:
        std = get_hist_std(x, y)
        return std / np.sqrt(neff)
    else:
        return 0.
    
def get_cumul_hist(y:np.ndarray, yerr:np.ndarray):
    y_cum = np.cumsum(y)
    yerr_cum = np.sqrt(np.cumsum(yerr ** 2))
    return y_cum, yerr_cum

def get_bin_centers_from_range(xlow:float, xhigh:float, nbins:int, bin_precision:int=8):
    bin_width = (xhigh - xlow) / nbins
    low_bin_center  = xlow + bin_width / 2
    high_bin_center = xhigh - bin_width /2
    bins = np.around(np.linspace(low_bin_center, high_bin_center, nbins), bin_precision)
    return bins

def select_binned_data(mask:np.ndarray, x:np.ndarray, y:np.ndarray,
                       xerr:Optional[ArrayLike]=None,
                       yerr:Optional[ArrayLike]=None):
    x, y = np.asarray(x)[mask], np.asarray(y)[mask]
    def select_err(err):
        if (err is None) or (not isinstance(err, (list, tuple, np.ndarray))):
            return err
        if np.ndim(err, 2) and (np.shape(err)[0] == 2):
            return (select_err(err[0]), select_err(err[1]))
        return err[mask]
    xerr, yerr = select_err(xerr), select_err(yerr)
    return x, y, xerr, yerr    

def dataset_is_binned(x:np.ndarray, y:np.ndarray, xlow:float, xhigh:float, nbins:int,
                      ghost_threshold:float=1e-8, bin_precision:int=8):
    bin_centers = get_bin_centers_from_range(xlow, xhigh, nbins, bin_precision=bin_precision)
    x = np.around(x, bin_precision)
    same_nbins = len(x) == len(bin_centers)
    if same_nbins and np.allclose(bin_centers, x):
        return True
    elif np.all(y == 1.):
        return False
    else:
        y_no_ghost = y[y > ghost_threshold]
        unit_weight_no_ghost = np.all(y_no_ghost) == 1.
        scaled_weight_no_ghost = len(np.unique(y_no_ghost)) == 1
        if unit_weight_no_ghost or scaled_weight_no_ghost:
            return False
        elif same_nbins:
            return True
        elif array_issubset(bin_centers, x):
            return True
    raise RuntimeError('found dataset with invalid binning')
    
def fill_missing_bins(x:np.ndarray, y:np.ndarray, xlow:float, xhigh:float, nbins:int,
                      value:float=0, bin_precision:int=8):
    bin_centers = get_bin_centers_from_range(xlow, xhigh, nbins, bin_precision=bin_precision)
    x_rounded = np.around(x, bin_precision)
    missing_bins = np.setdiff1d(bin_centers, x_rounded)
    if value == 0:
        missing_values = np.zeros(missing_bins.shape)
    else:
        missing_values = np.full(missing_bins.shape, value)
    x = np.concatenate([x, missing_bins])
    y = np.concatenate([y, missing_values])
    idx = np.argsort(x)
    x = x[idx]
    y = y[idx]
    return x, y

def rebin_dataset(x:np.ndarray, y:np.ndarray, nbins:int):
    bin_edges = bin_center_to_bin_edge(x)
    from quickstats.interface.root import TH1
    pyh = TH1.from_numpy_histogram(y, bin_edges=bin_edges)
    pyh.rebin(nbins)
    x = pyh.bin_center
    y = pyh.bin_content
    return x, y

def get_hist_comparison_data(reference_data, target_data,
                             mode:Union[HistComparisonMode, str]="ratio"):
    mode = HistComparisonMode.parse(mode)
    if not np.allclose(target_data['x'], reference_data['x']):
        raise RuntimeError("cannot compare two distributions with different binnings")

    from quickstats.concepts import Histogram1D
    
    h_ref = Histogram1D(bin_content=reference_data['y'],
                        bin_edges=bin_center_to_bin_edge(reference_data['x']),
                        bin_errors=reference_data.get('yerr', None))
    h_tar = Histogram1D(bin_content=target_data['y'],
                        bin_edges=bin_center_to_bin_edge(target_data['x']),
                        bin_errors=target_data.get('yerr', None))

    if mode == HistComparisonMode.RATIO:
        h_com = h_tar / h_ref
    elif mode == HistComparisonMode.DIFFERENCE:
        h_com = t_tar - h_ref
    else:
        raise ValueError(f'Unknown comparison mode: {mode}')
    
    comparison_data = {
        'x': reference_data['x'],
        'y': h_com.bin_content,
        'yerr': h_com.bin_errors,
        'xerr': reference_data.get('xerr', None)
    }
    return comparison_data

def get_global_pvalue_significance(x:np.ndarray, pvalue_local:Optional[np.ndarray]=None,
                                   Z_local:Optional[np.ndarray]=None, Z_ref:float=0):
    if (pvalue_local is None) and (Z_local is None):
        raise ValueError('either pvalue_local or Z_local must be provided')
    elif (pvalue_local is not None) and (Z_local is not None):
        raise ValueError('can not specify both pvalue_local and Z_local')        
    elif (pvalue_local is not None) and (Z_local is None):
        Z_local = pvalue_to_significance(pvalue_local)
        pvalue_local = np.array(pvalue_local)
    elif (pvalue_local is None) and (Z_local is not None):
        Z_local = np.array(Z_local)
        pvalue_local = significance_to_pvalue(Z_local)
    sort_idx = np.argsort(x)
    x = x[sort_idx]
    Z_local = Z_local[sort_idx]
    pvalue_local = pvalue_local[sort_idx]
    asign = np.sign(Z_local - Z_ref)
    sign_change = (np.roll(asign, 1) - asign)
    sign_change[0] = 0
    # number of downcrossings
    N_up = np.sum(sign_change < 0)
    exp_term = np.exp(-0.5*(Z_local**2 - Z_ref**2))
    p_global = N_up * exp_term + pvalue_local
    delta_p_global = np.sqrt(N_up) * exp_term
    Z_global = pvalue_to_significance(p_global)
    Z_global_delta_up = pvalue_to_significance(p_global + delta_p_global)
    mask = ~np.isinf(Z_global_delta_up)
    Z_global_errhi = np.where(mask, np.subtract(Z_global, Z_global_delta_up, where=mask), np.nan)
    Z_global_delta_down = pvalue_to_significance(p_global - delta_p_global)
    mask = ~np.isinf(Z_global_delta_down)
    Z_global_errlo = np.where(mask, np.subtract(Z_global_delta_down, Z_global, where=mask), np.nan)
    result = {
        'N_up'           : np.full(p_global.shape, N_up),
        'p_global'       : p_global,
        'p_global_err'   : delta_p_global,
        'Z_global'       : Z_global,
        'Z_global_errhi' : Z_global_errhi,
        'Z_global_errlo' : Z_global_errlo
    }
    return result

HistoMaskType = Union[ArrayLike, Callable]
def get_histogram_mask(x: np.ndarray,
                       condition: HistoMaskType,
                       y: Optional[np.ndarray]=None) -> np.ndarray:
    if (y is not None) and (len(x) != len(y)):
        raise ValueError('x and y values must have the same size')
    mask = np.full(x.shape[:1], False)
    if callable(condition):
        if y is None:
            mask |= np.array(list(map(condition, x)))
        else:
            mask |= np.array(list(map(condition, x, y)))
    else:
        try:
            condition = np.asarray(condition)
            if len(condition) == 2:
                xmin, xmax = condition
                mask |= ((x > xmin) & (x < xmax))
            elif len(condition) == 4:
                xmin, xmax, ymin, ymax = condition
                mask |= (x > xmin) & (x < xmax) & (y > ymin) & (y < ymax)
            else:
                raise ValueError("range based mask condition must be in the form "
                                 "(xmin, xmax) or (xmin, xmax, ymin, ymax)")
        except (TypeError, ValueError):
            raise TypeError(f'invalid mask condition: {condition}')
    return mask

def upcast_error(size:int, values:Union[float, ArrayLike, None]=None) -> Union[np.ndarray, None]:
    if values is None:
        return None
    values = np.asarray(values)
    if values.ndim == 0:
        return np.full((2, size), values)
    elif (values.ndim == 1) and (values.shape == (size,)):
        return np.tile(values, (2, 1))
    elif (values.ndim == 2) and (values.shape == (2, size)):
        return values
    else:
        raise ValueError(f'"values" (shape: {values.shape}) must be a scalar or a 1D or (2, n) '
                         f'array-like whose shape matches ({size},)')

def custom_median_with_tie(data, threshold=0.5):
    """
    Compute the median or a custom statistic based on the two middle values (in the case of ties).

    Parameters:
    - data: list or array of numeric values.
    - threshold: a value between 0 and 1 that defines what is considered an "extreme case".
      If the difference between the two middle values is greater than the threshold times the median, the mean-based custom action is taken.

    Returns:
    - Custom median (or value closest to the mean if the two middle values are too different).
    """
    data = np.sort(data)
    
    median = np.median(data)
    mean = np.mean(data)
    
    if len(data) % 2 == 0:
        mid_left = data[len(data)//2 - 1]
        mid_right = data[len(data)//2]
        
        if abs(mid_right - mid_left) > threshold * median:
            closest_to_mean = min([mid_left, mid_right], key=lambda x: abs(x - mean))
            return closest_to_mean
        else:
            return (mid_left + mid_right) / 2
    else:
        return median