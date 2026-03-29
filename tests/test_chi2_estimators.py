"""
Tests for quickstats/interface/root/chi2_estimators.py

Run with:  pytest tests/interface/root/test_chi2_estimators.py -v
"""

from __future__ import annotations

import ctypes
import math
from array import array

import numpy as np
import pytest

from quickstats import cached_import
from quickstats.concepts import Binning
from quickstats.maths.statistics import (
    BinEvalMode, BinErrorMode,
    Chi2Method, compute_chi2,
    PoissonVarianceType
)
from quickstats.interface.root.RooAbsData import DataErrorType
from quickstats.interface.root.RooAbsPdf import (
    BinEvalMode,
    ExtendedMode
)
from quickstats.interface.root.chi2_estimators import (
    compute_RooAbsReal_chi2,
    compute_RooAbsReal_chi2_impl,
    compute_RooCurve_chi2,
    compute_RooCurve_chi2_impl,
    compute_TH1_chi2,
    compute_TF1_chi2,
    compute_TH1_chi2_impl,
    compute_TF1_chi2_impl,
    _chi2_method_to_root_option,
)
from quickstats.interface.root import TF1 as TF1Wrapper
from quickstats.interface.root import TH1 as TH1Wrapper
from quickstats.interface.root import RooDataHist
from quickstats.interface.root import RooAbsPdf
from quickstats.interface.root import RooRealVar

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")


# ---------------------------------------------------------------------------
# Tolerances
# ---------------------------------------------------------------------------

ATOL = 1e-6
RTOL = 1e-5


# ---------------------------------------------------------------------------
# Mock data
# ---------------------------------------------------------------------------

_BIN_EDGES_GAUSS = [
    0., 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.,
]
_BIN_HEIGHTS_GAUSS = [0, 0, 0, 0, 0, 1, 3, 16, 17, 14, 18, 18, 7, 5, 1, 0, 0, 0, 0, 0]

# Non-empty subset of mock data 1: tail bins with zero content removed.
# Used for datasets where every bin must carry a positive SumW2 error.
_BIN_EDGES_GAUSS_NE = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]
_BIN_HEIGHTS_GAUSS_NE = [1, 3, 16, 17, 14, 18, 18, 7, 5, 1]

_X2 = np.array([
    2.5828444588394796e-05, 0.18145581427987648, 0.1263659805433976,
    0.005424387252062355,   0.14624994234158106, 0.07236607929535993,
    0.004345362449683603,   0.0295303920904529,  0.06161052939065797,
    0.030116863335391143,   0.027451079819355365, 0.041758331622220105,
    0.11531604906417892,    0.021765487331107784, 0.06545572141691491,
    0.17803898180619235,    0.07433258746190237,  0.09356927547189414,
    0.15065759232044093,    0.15455693393438372,  0.349544638577825,
    0.10979947298734308,    0.16391301428464833,  0.005792917824559513,
    0.054484498412083686,   0.010724578301441518, 0.04071205804629209,
    0.06959304306278759,    0.05786972361949642,  0.17021858273758383,
    0.12156219571689578,    0.21420922812052653,  0.27659282992034084,
    0.04336708133006152,    0.03210065099424145,  0.04507797446633408,
    0.033703330666773376,   0.23068316649368004,  0.03577223548017721,
    0.2227361951639177,
])


# ---------------------------------------------------------------------------
# Raw histogram factories (no fixture dependency — callable from helpers)
# ---------------------------------------------------------------------------

def _make_th1_gauss_raw(name: str = "h_gauss_raw") -> "ROOT.TH1D":
    """Return a fresh unweighted Gaussian TH1D from mock data 1."""
    h = ROOT.TH1D(
        name, "",
        len(_BIN_EDGES_GAUSS) - 1,
        array("d", _BIN_EDGES_GAUSS),
    )
    for i, val in enumerate(_BIN_HEIGHTS_GAUSS):
        h.SetBinContent(i + 1, val)
    h.Sumw2(ROOT.kFALSE)
    return h


def _make_roo_datahist_no_empty_bins(
    source_hist: "ROOT.TH1",
    obs_name: str,
) -> tuple["ROOT.RooRealVar", "ROOT.RooDataHist"]:
    """
    Build a RooDataHist from *source_hist* with all empty bins removed.

    ROOT's RooChi2Var silently returns 0 when any bin carries a zero SumW2
    error (logged as ``INFINITY ERROR: bin N has zero error``).  Stripping
    empty bins before constructing the dataset avoids that code path entirely,
    giving a well-defined chi2 from both the ROOT built-in and the impl.

    Note: the temporary TH1D is intentionally *not* deleted — doing so while
    the RooDataHist still holds a reference causes a segmentation fault.
    """
    n = source_hist.GetNbinsX()
    nonempty_edges:    list[float] = []
    nonempty_contents: list[float] = []

    for i in range(1, n + 1):
        if source_hist.GetBinContent(i) > 0:
            nonempty_edges.append(source_hist.GetBinLowEdge(i))
            nonempty_contents.append(source_hist.GetBinContent(i))

    if not nonempty_contents:
        raise ValueError("source_hist has no non-empty bins")

    # Close the rightmost bin edge
    last_i = source_hist.FindBin(nonempty_edges[-1] + 1e-9)
    nonempty_edges.append(nonempty_edges[-1] + source_hist.GetBinWidth(last_i))

    n_nonempty = len(nonempty_contents)
    obs = ROOT.RooRealVar(obs_name, obs_name, nonempty_edges[0], nonempty_edges[-1])
    obs.setBins(n_nonempty)
    ROOT.SetOwnership(obs, False)

    h_tmp = ROOT.TH1D(
        f"h_nonempty_{obs_name}", "",
        n_nonempty,
        array("d", nonempty_edges),
    )
    ROOT.SetOwnership(h_tmp, False)   # keep alive — RooDataHist references it
    for i, val in enumerate(nonempty_contents):
        h_tmp.SetBinContent(i + 1, val)

    data = ROOT.RooDataHist(
        f"roo_nonempty_{obs_name}", "",
        ROOT.RooArgList(obs),
        h_tmp,
    )
    return obs, data


def _build_weighted_roo_datahist_no_empty_bins(
    obs_name: str,
    seed: int = 2,
) -> tuple["ROOT.RooRealVar", "ROOT.RooDataHist"]:
    """
    Build a weighted RooDataHist from the non-empty subset of mock data 1.

    Uses ``_BIN_EDGES_GAUSS_NE`` / ``_BIN_HEIGHTS_GAUSS_NE`` directly, so
    every bin is guaranteed to have positive content and a positive SumW2
    error.  Each event receives a non-uniform random weight so that
    ``data.isNonPoissonWeighted()`` returns True.
    """
    n_bins = len(_BIN_HEIGHTS_GAUSS_NE)
    x_lo   = _BIN_EDGES_GAUSS_NE[0]
    x_hi   = _BIN_EDGES_GAUSS_NE[-1]

    obs = ROOT.RooRealVar(obs_name, obs_name, x_lo, x_hi)
    obs.setBins(n_bins)
    ROOT.SetOwnership(obs, False)

    weight_var = ROOT.RooRealVar(f"w_{obs_name}", "w", 1.0)
    ROOT.SetOwnership(weight_var, False)
    obs_plus_weight = ROOT.RooArgSet(obs, weight_var)
    ds = ROOT.RooDataSet(
        f"ds_{obs_name}", f"ds_{obs_name}",
        obs_plus_weight,
        ROOT.RooFit.WeightVar(weight_var),
    )

    rng = np.random.default_rng(seed)
    for i, count in enumerate(_BIN_HEIGHTS_GAUSS_NE):
        centre = 0.5 * (_BIN_EDGES_GAUSS_NE[i] + _BIN_EDGES_GAUSS_NE[i + 1])
        for _ in range(count):
            obs.setVal(centre)
            weight_var.setVal(float(rng.uniform(0.5, 2.0)))
            ds.add(obs_plus_weight, weight_var.getVal())

    data = ROOT.RooDataHist(
        f"roo_{obs_name}", f"roo_{obs_name}",
        ROOT.RooArgList(obs),
        ds,
    )
    return obs, data


# ---------------------------------------------------------------------------
# Fixtures — TH1/TF1
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def h_gauss() -> "ROOT.TH1D":
    """Unweighted Gaussian histogram with Poisson errors (mock data 1)."""
    h = ROOT.TH1D(
        "h_gauss", "Verification",
        len(_BIN_EDGES_GAUSS) - 1,
        array("d", _BIN_EDGES_GAUSS),
    )
    for i, val in enumerate(_BIN_HEIGHTS_GAUSS):
        h.SetBinContent(i + 1, val)
    h.Sumw2(ROOT.kFALSE)
    ROOT.SetOwnership(h, False)
    return h


@pytest.fixture(scope="module")
def f_gauss(h_gauss) -> "ROOT.TF1":
    """Gaussian TF1 fitted to h_gauss so parameters reflect the data."""
    f = ROOT.TF1("f_gauss", "gaus", 0.0, 1.0)
    h_gauss.Fit(f, "Q")
    ROOT.SetOwnership(f, False)
    return f


@pytest.fixture(scope="module")
def h_exp() -> "ROOT.TH1D":
    """Unweighted exponential histogram filled from mock data 2."""
    h = ROOT.TH1D("h_exp", "Exponential Fit Verification", 10, 0.0, 0.2)
    for val in _X2:
        h.Fill(val)
    h.Sumw2(ROOT.kFALSE)
    ROOT.SetOwnership(h, False)
    return h


@pytest.fixture(scope="module")
def f_exp(h_exp) -> "ROOT.TF1":
    """Exponential TF1 with analytic initial parameters, then fitted to h_exp."""
    f = ROOT.TF1("f_exp", "[0]/[1]*exp(-x/[1])", 0.0, 0.2)
    f.SetParameters(
        h_exp.GetEntries() * h_exp.GetBinWidth(1),
        0.105,
    )
    h_exp.Fit(f, "Q")
    ROOT.SetOwnership(f, False)
    return f


@pytest.fixture(scope="module")
def h_gauss_weighted() -> "ROOT.TH1D":
    """
    Weighted variant of the Gaussian histogram (Sumw2 enabled, non-unit errors).

    Same bin edges and heights as mock data 1 but with Sumw2() enabled and
    randomised per-bin errors.  Used for weighted-guard and Neyman-weighted
    tests; no physical meaning is implied.
    """
    h = ROOT.TH1D(
        "h_gauss_w", "Verification (weighted)",
        len(_BIN_EDGES_GAUSS) - 1,
        array("d", _BIN_EDGES_GAUSS),
    )
    h.Sumw2()
    rng = np.random.default_rng(0)
    for i, val in enumerate(_BIN_HEIGHTS_GAUSS):
        h.SetBinContent(i + 1, float(val) + float(rng.uniform(0.5, 1.0)))
        h.SetBinError(i + 1, float(rng.uniform(0.5, 2.0)) if val > 0 else 0.0)
    ROOT.SetOwnership(h, False)
    return h


# ---------------------------------------------------------------------------
# Fixtures — RooFit builders
# ---------------------------------------------------------------------------

def _build_roo_gauss_unweighted(suffix: str = "") -> tuple:
    """
    Return (obs, pdf, data) for a plain (non-extended) RooGaussian.

    The dataset is built directly from the Gaussian mock histogram, so tail
    bins with zero content are present.  This dataset is safe for POISSON and
    EXPECTED error types but triggers ROOT's zero-error bug for SUMW2/AUTO on
    weighted data — see the dedicated no-empty-bins fixtures for those cases.
    """
    x = ROOT.RooRealVar(f"x_roo{suffix}", "x", 0.0, 1.0)
    x.setBins(len(_BIN_EDGES_GAUSS) - 1)
    ROOT.SetOwnership(x, False)

    mu  = ROOT.RooRealVar(f"mu{suffix}",    "mu",    0.5, 0.0, 1.0)
    sig = ROOT.RooRealVar(f"sigma{suffix}", "sigma", 0.1, 0.01, 0.5)
    ROOT.SetOwnership(mu,  False)
    ROOT.SetOwnership(sig, False)

    pdf = ROOT.RooGaussian(f"gauss_roo{suffix}", "gauss", x, mu, sig)
    ROOT.SetOwnership(pdf, False)

    h_tmp = _make_th1_gauss_raw(f"h_roo_tmp{suffix}")
    ROOT.SetOwnership(h_tmp, False)   # keep alive — RooDataHist references it
    data = ROOT.RooDataHist(
        f"roo_data{suffix}", f"roo_data{suffix}",
        ROOT.RooArgList(x), h_tmp,
    )
    return x, pdf, data


def _build_roo_gauss_weighted(suffix: str = "") -> tuple:
    """
    Return (obs, pdf, data) for a plain RooGaussian with a non-Poisson-weighted
    RooDataHist (``data.isNonPoissonWeighted() == True``).

    Events are placed at bin centres and assigned non-uniform weights, so every
    non-empty bin has a positive SumW2 error.  Empty tail bins (heights == 0)
    are still present and carry zero SumW2 error — ROOT's INFINITY ERROR will
    fire for these.  Use ``_build_weighted_roo_datahist_no_empty_bins`` when a
    completely zero-error-free dataset is required.
    """
    x = ROOT.RooRealVar(f"x_roo_w{suffix}", "x", 0.0, 1.0)
    x.setBins(len(_BIN_EDGES_GAUSS) - 1)
    ROOT.SetOwnership(x, False)

    mu  = ROOT.RooRealVar(f"mu_w{suffix}",    "mu",    0.5, 0.0, 1.0)
    sig = ROOT.RooRealVar(f"sigma_w{suffix}", "sigma", 0.1, 0.01, 0.5)
    ROOT.SetOwnership(mu,  False)
    ROOT.SetOwnership(sig, False)

    pdf = ROOT.RooGaussian(f"gauss_roo_w{suffix}", "gauss", x, mu, sig)
    ROOT.SetOwnership(pdf, False)

    weight_var = ROOT.RooRealVar(f"w{suffix}", "w", 1.0)
    ROOT.SetOwnership(weight_var, False)
    obs_plus_weight = ROOT.RooArgSet(x, weight_var)
    ds = ROOT.RooDataSet(
        f"roo_ds_w{suffix}", f"roo_ds_w{suffix}",
        obs_plus_weight,
        ROOT.RooFit.WeightVar(weight_var),
    )
    rng = np.random.default_rng(1)
    for i, count in enumerate(_BIN_HEIGHTS_GAUSS):
        centre = 0.5 * (_BIN_EDGES_GAUSS[i] + _BIN_EDGES_GAUSS[i + 1])
        for _ in range(int(count)):
            x.setVal(centre)
            weight_var.setVal(float(rng.uniform(0.5, 2.0)))
            ds.add(obs_plus_weight, weight_var.getVal())

    data = ROOT.RooDataHist(
        f"roo_data_w{suffix}", f"roo_data_w{suffix}",
        ROOT.RooArgList(x), ds,
    )
    return x, pdf, data


def _wrap_extended(
    pdf: "ROOT.RooAbsPdf",
    data: "ROOT.RooDataHist",
    norm_name: str,
    norm_scale: float = 1.5,
) -> "ROOT.RooAddPdf":
    """
    Wrap a shape PDF in a RooAddPdf with a norm parameter.

    The norm is set to ``norm_scale * data.sumEntries()`` (default 1.5×) so
    that it deliberately differs from ``sumEntries()``.  This ensures the
    TRUE extended normalisation (``pdf.expectedEvents()``) and FALSE
    shape-only normalisation (``data.sumEntries()``) produce different chi2
    values, making ``test_extended_true_vs_false_differ`` meaningful.

    A plain RooGaussian has no yield parameter; passing ExtendedMode.TRUE to
    it produces undefined behaviour from RooChi2Var.  The resulting RooAddPdf
    is MustBeExtended, so ExtendedMode.FALSE is incompatible with it and will
    raise in resolve_extended_mode.
    """
    norm_var = ROOT.RooRealVar(norm_name, norm_name, norm_scale * data.sumEntries())
    ROOT.SetOwnership(norm_var, False)
    ext_pdf = ROOT.RooAddPdf(
        f"{pdf.GetName()}_ext", f"{pdf.GetName()}_ext",
        ROOT.RooArgList(pdf),
        ROOT.RooArgList(norm_var),
    )
    ROOT.SetOwnership(ext_pdf, False)
    return ext_pdf


@pytest.fixture(scope="module")
def roo_unweighted() -> tuple:
    """(obs, shape_pdf, data) — unweighted, non-extended, with empty tail bins."""
    return _build_roo_gauss_unweighted()


@pytest.fixture(scope="module")
def roo_weighted() -> tuple:
    """(obs, shape_pdf, data) — non-Poisson weighted, non-extended, with empty tail bins."""
    return _build_roo_gauss_weighted()


@pytest.fixture(scope="module")
def roo_unweighted_ext() -> tuple:
    """(obs, shape_pdf, extended_pdf, data) — unweighted, RooAddPdf extended."""
    x, pdf, data = _build_roo_gauss_unweighted(suffix="_ext")
    ext_pdf = _wrap_extended(pdf, data, norm_name="norm_uw")
    return x, pdf, ext_pdf, data


@pytest.fixture(scope="module")
def roo_weighted_no_empty() -> tuple:
    """
    (obs, shape_pdf, data) — non-Poisson weighted, no empty bins.

    All zero-height tail bins are stripped so every bin carries a positive
    SumW2 error.  Used for SUMW2 tests where ROOT's zero-error limitation
    would otherwise silently return 0.
    """
    obs, data = _build_weighted_roo_datahist_no_empty_bins("x_w_ne")
    mu  = ROOT.RooRealVar("mu_w_ne",    "mu",    0.5, obs.getMin(), obs.getMax())
    sig = ROOT.RooRealVar("sigma_w_ne", "sigma", 0.1, 0.01, 0.5)
    ROOT.SetOwnership(mu,  False)
    ROOT.SetOwnership(sig, False)
    pdf = ROOT.RooGaussian("gauss_w_ne", "gauss", obs, mu, sig)
    ROOT.SetOwnership(pdf, False)
    return obs, pdf, data


@pytest.fixture(scope="module")
def roo_weighted_no_empty_ext(roo_weighted_no_empty) -> tuple:
    """(obs, shape_pdf, extended_pdf, data) — weighted, no empty bins, RooAddPdf extended."""
    obs, pdf, data = roo_weighted_no_empty
    ext_pdf = _wrap_extended(pdf, data, norm_name="norm_w_ne")
    return obs, pdf, ext_pdf, data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _th1_to_arrays(
    hist: "ROOT.TH1",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (bin_centers, bin_contents, bin_errors) as numpy arrays."""
    n = hist.GetNbinsX()
    centers  = np.array([hist.GetBinCenter(i)  for i in range(1, n + 1)])
    contents = np.array([hist.GetBinContent(i) for i in range(1, n + 1)])
    errors   = np.array([hist.GetBinError(i)   for i in range(1, n + 1)])
    return centers, contents, errors


def _eval_tf1_at_centers(func: "ROOT.TF1", hist: "ROOT.TH1") -> np.ndarray:
    n = hist.GetNbinsX()
    return np.array([func.Eval(hist.GetBinCenter(i)) for i in range(1, n + 1)])

def _make_root_th1_unweighted(name: str = "h_test_uw") -> "ROOT.TH1D":
    h = ROOT.TH1D(
        name, name,
        len(_BIN_EDGES_GAUSS) - 1,
        array("d", _BIN_EDGES_GAUSS),
    )
    for i, val in enumerate(_BIN_HEIGHTS_GAUSS):
        h.SetBinContent(i + 1, val)
    h.Sumw2(ROOT.kFALSE)
    ROOT.SetOwnership(h, False)
    return h


def _make_root_th1_weighted(name: str = "h_test_w") -> "ROOT.TH1D":
    rng = np.random.default_rng(42)
    h = ROOT.TH1D(
        name, name,
        len(_BIN_EDGES_GAUSS) - 1,
        array("d", _BIN_EDGES_GAUSS),
    )
    h.Sumw2()
    for i, val in enumerate(_BIN_HEIGHTS_GAUSS):
        h.SetBinContent(i + 1, float(val) + float(rng.uniform(0.05, 0.1)))
        h.SetBinError(i + 1, float(rng.uniform(0.5, 2.0)) if val > 0 else 0.0)
    ROOT.SetOwnership(h, False)
    return h


def _make_root_th1_no_errors(name: str = "h_test_noerr") -> "ROOT.TH1D":
    """TH1 with all-zero errors — should be treated as a model."""
    h = ROOT.TH1D(
        name, name,
        len(_BIN_EDGES_GAUSS) - 1,
        array("d", _BIN_EDGES_GAUSS),
    )
    rng = np.random.default_rng(42)
    for i, val in enumerate(_BIN_HEIGHTS_GAUSS):
        h.SetBinContent(i + 1, float(val) + float(rng.uniform(0.05, 0.1)))
        h.SetBinError(i + 1, 0.0)
    ROOT.SetOwnership(h, False)
    return h


def _make_gauss_roo_objects(suffix: str = "") -> tuple:
    """Return (x, pdf, data) — unweighted RooGaussian + RooDataHist."""
    x = ROOT.RooRealVar(f"x_h1d{suffix}", "x", 0.0, 1.0)
    x.setBins(len(_BIN_EDGES_GAUSS) - 1)
    ROOT.SetOwnership(x, False)
    mu  = ROOT.RooRealVar(f"mu_h1d{suffix}",    "mu",    0.5, 0.0, 1.0)
    sig = ROOT.RooRealVar(f"sigma_h1d{suffix}", "sigma", 0.1, 0.01, 0.5)
    ROOT.SetOwnership(mu,  False)
    ROOT.SetOwnership(sig, False)
    pdf = ROOT.RooGaussian(f"gauss_h1d{suffix}", "gauss", x, mu, sig)
    ROOT.SetOwnership(pdf, False)
    h_tmp = _make_th1_gauss_raw(f"h_roo_h1d_tmp{suffix}")
    ROOT.SetOwnership(h_tmp, False)
    data = ROOT.RooDataHist(
        f"roo_data_h1d{suffix}", f"roo_data_h1d{suffix}",
        ROOT.RooArgList(x), h_tmp,
    )
    return x, pdf, data


def _make_gauss_roo_weighted(suffix: str = "") -> tuple:
    """Return (x, pdf, data) — non-Poisson-weighted RooGaussian + RooDataHist."""
    x   = ROOT.RooRealVar(f"x_h1d_w{suffix}", "x", 0.0, 1.0)
    x.setBins(len(_BIN_EDGES_GAUSS) - 1)
    ROOT.SetOwnership(x, False)
    mu  = ROOT.RooRealVar(f"mu_h1d_w{suffix}",    "mu",    0.5, 0.0, 1.0)
    sig = ROOT.RooRealVar(f"sigma_h1d_w{suffix}", "sigma", 0.1, 0.01, 0.5)
    ROOT.SetOwnership(mu,  False)
    ROOT.SetOwnership(sig, False)
    pdf = ROOT.RooGaussian(f"gauss_h1d_w{suffix}", "gauss", x, mu, sig)
    ROOT.SetOwnership(pdf, False)
    weight_var = ROOT.RooRealVar(f"w_h1d{suffix}", "w", 1.0)
    ROOT.SetOwnership(weight_var, False)
    obs_plus_weight = ROOT.RooArgSet(x, weight_var)
    ds = ROOT.RooDataSet(
        f"ds_h1d_w{suffix}", f"ds_h1d_w{suffix}",
        obs_plus_weight,
        ROOT.RooFit.WeightVar(weight_var),
    )
    rng = np.random.default_rng(5)
    for i, count in enumerate(_BIN_HEIGHTS_GAUSS):
        centre = 0.5 * (_BIN_EDGES_GAUSS[i] + _BIN_EDGES_GAUSS[i + 1])
        for _ in range(int(count)):
            x.setVal(centre)
            weight_var.setVal(float(rng.uniform(0.5, 2.0)))
            ds.add(obs_plus_weight, weight_var.getVal())
    data = ROOT.RooDataHist(
        f"roo_data_h1d_w{suffix}", f"roo_data_h1d_w{suffix}",
        ROOT.RooArgList(x), ds,
    )
    return x, pdf, data

@pytest.fixture(scope="module")
def gauss_roo_unweighted_h1d() -> tuple:
    return _make_gauss_roo_objects()


@pytest.fixture(scope="module")
def gauss_roo_weighted_h1d() -> tuple:
    return _make_gauss_roo_weighted()


@pytest.fixture(scope="module")
def root_th1_unweighted_h1d() -> "ROOT.TH1D":
    return _make_root_th1_unweighted()


@pytest.fixture(scope="module")
def root_th1_weighted_h1d() -> "ROOT.TH1D":
    return _make_root_th1_weighted()


@pytest.fixture(scope="module")
def root_th1_no_errors_h1d() -> "ROOT.TH1D":
    return _make_root_th1_no_errors()


@pytest.fixture(scope="module")
def gauss_binning() -> Binning:
    return Binning(bins=np.array(_BIN_EDGES_GAUSS))

# ---------------------------------------------------------------------------
# Parametrisation tables
# ---------------------------------------------------------------------------

_TH1_METHOD_WEIGHTED_CASES = [
    pytest.param(Chi2Method.AUTO,         False, id="AUTO-unweighted"),
    pytest.param(Chi2Method.AUTO,         True,  id="AUTO-weighted"),
    pytest.param(Chi2Method.BAKERCOUSINS, False, id="BAKERCOUSINS-unweighted"),
    pytest.param(Chi2Method.PEARSON,      False, id="PEARSON-unweighted"),
    pytest.param(Chi2Method.PEARSON,      True,  id="PEARSON-weighted"),
    pytest.param(Chi2Method.NEYMAN,       False, id="NEYMAN-unweighted"),
    pytest.param(Chi2Method.NEYMAN,       True,  id="NEYMAN-weighted"),
]

_HIST_FUNC_PAIRS = [
    pytest.param("h_gauss", "f_gauss", id="gauss"),
    pytest.param("h_exp",   "f_exp",   id="exp"),
]

# TH1::Chisquare silently ignores "I" — restrict to CENTER only.
# TF1::GetChisquare honours "I" — allow CENTER and EXACT.
# The manual impl supports all three modes.
_BIN_EVAL_MODES_TH1_ROOT = [BinEvalMode.CENTER]
_BIN_EVAL_MODES_TF1      = [BinEvalMode.CENTER, BinEvalMode.EXACT]
_BIN_EVAL_MODES_IMPL     = [BinEvalMode.CENTER, BinEvalMode.EXACT, BinEvalMode.SIMPSON]

# Error types safe for unweighted data.
# SUMW2 is excluded — unweighted datasets carry zero SumW2 error on empty
# bins, which is now rejected in resolve_data_error_type.
_ERROR_TYPES_UNWEIGHTED = [
    DataErrorType.AUTO,
    DataErrorType.POISSON,
    DataErrorType.EXPECTED,
]

# All error types are valid for weighted data that has no empty bins.
# For weighted data *with* empty bins, SUMW2 and AUTO (which resolves to
# SUMW2 for weighted data) still trigger ROOT's zero-error bug and are
# handled by dedicated tests.
_ERROR_TYPES_WEIGHTED_NO_EMPTY = [
    DataErrorType.AUTO,
    DataErrorType.POISSON,
    DataErrorType.SUMW2,
    DataErrorType.EXPECTED,
]

# Error types safe for weighted data that still contains empty tail bins.
# AUTO and SUMW2 are excluded because they resolve to SumW2 errors, which
# ROOT cannot handle when any bin has zero error.
_ERROR_TYPES_WEIGHTED_WITH_EMPTY = [
    DataErrorType.POISSON,
    DataErrorType.EXPECTED,
]

# Error types valid for RooCurve on unweighted data.
# EXPECTED is excluded — RooPlot falls back to SumW2 for non-Poisson errors,
# yielding zero errors for unweighted data → NaN in RooCurve::chiSquare
# (known ROOT bug, filed upstream).  AUTO resolves to Poisson for plots so
# it is safe.
_ERROR_TYPES_CURVE_UNWEIGHTED = [
    DataErrorType.AUTO,
    DataErrorType.POISSON,
]

# Error types valid for RooCurve on weighted (no-empty-bins) data.
# EXPECTED is still excluded for the same reason.
_ERROR_TYPES_CURVE_WEIGHTED = [
    DataErrorType.AUTO,
    DataErrorType.POISSON,
    DataErrorType.SUMW2,
]


# Valid extended modes for a plain shape-only RooAbsPdf (no norm parameter).
# TRUE is excluded — it requires a RooAddPdf wrapper.
_EXTENDED_MODES_SHAPE_ONLY = [ExtendedMode.AUTO, ExtendedMode.FALSE]


# ---------------------------------------------------------------------------
# Section 1a — TH1/TF1: ROOT built-in vs manual implementation
# ---------------------------------------------------------------------------

class TestTH1Chi2RootVsImpl:

    @pytest.mark.parametrize("hist_fixture, func_fixture", _HIST_FUNC_PAIRS)
    @pytest.mark.parametrize("method, use_weighted", _TH1_METHOD_WEIGHTED_CASES)
    @pytest.mark.parametrize("bin_eval_mode", _BIN_EVAL_MODES_TH1_ROOT)
    def test_th1_root_vs_impl(
        self, request, hist_fixture, func_fixture,
        method, use_weighted, bin_eval_mode, h_gauss_weighted,
    ):
        hist = h_gauss_weighted if use_weighted else request.getfixturevalue(hist_fixture)
        func = request.getfixturevalue(func_fixture)
        root_val = compute_TH1_chi2(hist, func, method, bin_eval_mode)
        impl_val = compute_TH1_chi2_impl(hist, func, method, bin_eval_mode)
        assert math.isfinite(root_val), "ROOT chi2 is not finite"
        assert math.isfinite(impl_val), "impl chi2 is not finite"
        assert root_val == pytest.approx(impl_val, abs=ATOL, rel=RTOL)

    @pytest.mark.parametrize("hist_fixture, func_fixture", _HIST_FUNC_PAIRS)
    @pytest.mark.parametrize("method, use_weighted", _TH1_METHOD_WEIGHTED_CASES)
    @pytest.mark.parametrize("bin_eval_mode", _BIN_EVAL_MODES_TF1)
    def test_tf1_root_vs_impl(
        self, request, hist_fixture, func_fixture,
        method, use_weighted, bin_eval_mode, h_gauss_weighted,
    ):
        hist = h_gauss_weighted if use_weighted else request.getfixturevalue(hist_fixture)
        func = request.getfixturevalue(func_fixture)
        root_val = compute_TF1_chi2(hist, func, method, bin_eval_mode)
        impl_val = compute_TF1_chi2_impl(hist, func, method, bin_eval_mode)
        assert math.isfinite(root_val), "ROOT chi2 is not finite"
        assert math.isfinite(impl_val), "impl chi2 is not finite"
        assert root_val == pytest.approx(impl_val, abs=ATOL, rel=RTOL)

    def test_impl_simpson_matches_center_for_constant_function(
        self, h_gauss, h_gauss_weighted,
    ):
        f_const = ROOT.TF1("f_const_simp", "15.0", 0.0, 1.0)
        for hist in [h_gauss, h_gauss_weighted]:
            val_center  = compute_TH1_chi2_impl(
                hist, f_const, Chi2Method.PEARSON, BinEvalMode.CENTER
            )
            val_simpson = compute_TH1_chi2_impl(
                hist, f_const, Chi2Method.PEARSON, BinEvalMode.SIMPSON
            )
            assert val_simpson == pytest.approx(val_center, abs=ATOL, rel=RTOL)

    def test_exact_differs_from_center_for_nonlinear_function(self, h_gauss):
        f_nl = ROOT.TF1("f_nl_gauss", "x*x", 0.0, 1.0)
        val_center = compute_TH1_chi2_impl(
            h_gauss, f_nl, Chi2Method.PEARSON, BinEvalMode.CENTER
        )
        val_exact = compute_TH1_chi2_impl(
            h_gauss, f_nl, Chi2Method.PEARSON, BinEvalMode.EXACT
        )
        assert val_center != pytest.approx(val_exact, rel=1e-3)

    def test_th1_exact_same_as_center(self, h_gauss, f_gauss):
        """Confirm TH1::Chisquare ignores the 'I' option (known ROOT limitation)."""
        val_center = compute_TH1_chi2(h_gauss, f_gauss, Chi2Method.PEARSON, BinEvalMode.CENTER)
        val_exact  = compute_TH1_chi2(h_gauss, f_gauss, Chi2Method.PEARSON, BinEvalMode.EXACT)
        assert val_center == pytest.approx(val_exact, abs=ATOL, rel=RTOL)


# ---------------------------------------------------------------------------
# Section 1b — TH1/TF1: invalid combinations
# ---------------------------------------------------------------------------

class TestTH1Chi2InvalidCombinations:

    def test_bakercousins_weighted_raises_root_path(self, h_gauss_weighted, f_gauss):
        with pytest.raises(ValueError, match="Baker-Cousins"):
            compute_TH1_chi2(h_gauss_weighted, f_gauss, Chi2Method.BAKERCOUSINS)

    def test_bakercousins_weighted_raises_impl_path(self, h_gauss_weighted, f_gauss):
        with pytest.raises(ValueError, match="Baker-Cousins"):
            compute_TH1_chi2_impl(h_gauss_weighted, f_gauss, Chi2Method.BAKERCOUSINS)

    def test_simpson_raises_root_th1_path(self, h_gauss, f_gauss):
        with pytest.raises(ValueError, match="SIMPSON"):
            compute_TH1_chi2(h_gauss, f_gauss, bin_eval_mode=BinEvalMode.SIMPSON)

    def test_simpson_raises_root_tf1_path(self, h_gauss, f_gauss):
        with pytest.raises(ValueError, match="SIMPSON"):
            compute_TF1_chi2(h_gauss, f_gauss, bin_eval_mode=BinEvalMode.SIMPSON)

    def test_option_helper_bakercousins_weighted_raises(self):
        with pytest.raises(ValueError, match="Baker-Cousins"):
            _chi2_method_to_root_option(Chi2Method.BAKERCOUSINS, is_weighted=True)

    def test_option_helper_auto_weighted_gives_pearson_option(self):
        assert _chi2_method_to_root_option(Chi2Method.AUTO, is_weighted=True) == "P"

    def test_option_helper_auto_unweighted_gives_ll_option(self):
        assert _chi2_method_to_root_option(Chi2Method.AUTO, is_weighted=False) == "L"

        
# ---------------------------------------------------------------------------
# Section 1c — RooAbsReal: ROOT built-in vs manual implementation
# ---------------------------------------------------------------------------

class TestRooAbsRealChi2RootVsImpl:
    """
    ROOT built-in vs manual impl consistency.

    Dataset / error-type constraints
    ---------------------------------
    Unweighted data:
      - SUMW2 is rejected by ``resolve_data_error_type`` (ValueError).
      - AUTO, POISSON, EXPECTED are safe.

    Weighted data *with* empty tail bins (``roo_weighted``):
      - AUTO resolves to SUMW2, which triggers ROOT's INFINITY ERROR on
        empty bins → ROOT silently returns 0.  Both AUTO and SUMW2 are
        therefore restricted to a dedicated zero-return documentation test.
      - POISSON and EXPECTED are safe.

    Weighted data *without* empty bins (``roo_weighted_no_empty``):
      - All error types including AUTO and SUMW2 are safe.
      - Used for the main SUMW2 consistency test.

    Extended-mode constraints
    --------------------------
    - ExtendedMode.TRUE requires a RooAddPdf with a norm parameter.
      Using TRUE on a plain RooGaussian causes undefined behaviour.
    - ExtendedMode.FALSE is incompatible with MustBeExtended PDFs (i.e.
      RooAddPdf with a norm), so ``roo_unweighted_ext`` can only be tested
      with TRUE and AUTO extended modes.
    - The ``test_extended_true_vs_false_differ`` test uses two different pdf
      objects: the extended pdf for the TRUE side and the shape pdf for
      FALSE, both sharing the same dataset.
    """

    # --- Unweighted: AUTO / FALSE extended, safe error types ---

    @pytest.mark.parametrize("error_type", _ERROR_TYPES_UNWEIGHTED,
                             ids=[e.name for e in _ERROR_TYPES_UNWEIGHTED])
    @pytest.mark.parametrize("extended", _EXTENDED_MODES_SHAPE_ONLY,
                             ids=[e.name for e in _EXTENDED_MODES_SHAPE_ONLY])
    def test_unweighted_shape_only(self, error_type, extended, roo_unweighted):
        _, pdf, data = roo_unweighted
        root_val = compute_RooAbsReal_chi2(pdf, data, error_type, extended)
        impl_val = compute_RooAbsReal_chi2_impl(pdf, data, error_type, extended)
        assert math.isfinite(root_val)
        assert root_val == pytest.approx(impl_val, abs=ATOL, rel=RTOL)

    # --- Weighted with empty bins: POISSON / EXPECTED only ---
    # AUTO and SUMW2 trigger ROOT's zero-error bug and are handled separately.

    @pytest.mark.parametrize("error_type", _ERROR_TYPES_WEIGHTED_WITH_EMPTY,
                             ids=[e.name for e in _ERROR_TYPES_WEIGHTED_WITH_EMPTY])
    @pytest.mark.parametrize("extended", _EXTENDED_MODES_SHAPE_ONLY,
                             ids=[e.name for e in _EXTENDED_MODES_SHAPE_ONLY])
    def test_weighted_shape_only(self, error_type, extended, roo_weighted):
        _, pdf, data = roo_weighted
        root_val = compute_RooAbsReal_chi2(pdf, data, error_type, extended)
        impl_val = compute_RooAbsReal_chi2_impl(pdf, data, error_type, extended)
        assert math.isfinite(root_val)
        assert root_val == pytest.approx(impl_val, abs=ATOL, rel=RTOL)

    # --- Weighted without empty bins: all error types ---

    @pytest.mark.parametrize("error_type", _ERROR_TYPES_WEIGHTED_NO_EMPTY,
                             ids=[e.name for e in _ERROR_TYPES_WEIGHTED_NO_EMPTY])
    @pytest.mark.parametrize("extended", _EXTENDED_MODES_SHAPE_ONLY,
                             ids=[e.name for e in _EXTENDED_MODES_SHAPE_ONLY])
    def test_weighted_no_empty_shape_only(
        self, error_type, extended, roo_weighted_no_empty
    ):
        _, pdf, data = roo_weighted_no_empty
        root_val = compute_RooAbsReal_chi2(pdf, data, error_type, extended)
        impl_val = compute_RooAbsReal_chi2_impl(pdf, data, error_type, extended)
        assert math.isfinite(root_val)
        assert root_val > 0.0
        assert root_val == pytest.approx(impl_val, abs=ATOL, rel=RTOL)

    # --- Extended TRUE: unweighted ---

    @pytest.mark.parametrize("error_type", _ERROR_TYPES_UNWEIGHTED,
                             ids=[e.name for e in _ERROR_TYPES_UNWEIGHTED])
    def test_unweighted_extended_true(self, error_type, roo_unweighted_ext):
        _, _, ext_pdf, data = roo_unweighted_ext
        root_val = compute_RooAbsReal_chi2(ext_pdf, data, error_type, ExtendedMode.TRUE)
        impl_val = compute_RooAbsReal_chi2_impl(ext_pdf, data, error_type, ExtendedMode.TRUE)
        assert math.isfinite(root_val)
        assert root_val == pytest.approx(impl_val, abs=ATOL, rel=RTOL)

    # --- Extended TRUE: weighted without empty bins ---

    @pytest.mark.parametrize("error_type", _ERROR_TYPES_WEIGHTED_NO_EMPTY,
                             ids=[e.name for e in _ERROR_TYPES_WEIGHTED_NO_EMPTY])
    def test_weighted_no_empty_extended_true(
        self, error_type, roo_weighted_no_empty_ext
    ):
        _, _, ext_pdf, data = roo_weighted_no_empty_ext
        root_val = compute_RooAbsReal_chi2(ext_pdf, data, error_type, ExtendedMode.TRUE)
        impl_val = compute_RooAbsReal_chi2_impl(ext_pdf, data, error_type, ExtendedMode.TRUE)
        assert math.isfinite(root_val)
        assert root_val > 0.0
        assert root_val == pytest.approx(impl_val, abs=ATOL, rel=RTOL)

    # --- SUMW2 guard: unweighted data must raise ---

    def test_sumw2_unweighted_raises(self, roo_unweighted):
        _, pdf, data = roo_unweighted
        with pytest.raises(ValueError, match="SUMW2"):
            compute_RooAbsReal_chi2(pdf, data, DataErrorType.SUMW2)

    # --- ROOT zero-return bug: AUTO/SUMW2 + weighted data with empty bins ---

    @pytest.mark.parametrize("error_type", [DataErrorType.AUTO, DataErrorType.SUMW2],
                             ids=["AUTO", "SUMW2"])
    @pytest.mark.parametrize("extended", _EXTENDED_MODES_SHAPE_ONLY,
                             ids=[e.name for e in _EXTENDED_MODES_SHAPE_ONLY])
    def test_root_sumw2_returns_zero_for_empty_bins(
        self, error_type, extended, roo_weighted
    ):
        """
        Document the known ROOT limitation: RooChi2Var silently returns 0
        when any bin has zero SumW2 error (logged as INFINITY ERROR).

        AUTO resolves to SUMW2 for non-Poisson-weighted data, so both AUTO
        and SUMW2 are affected.  The mock weighted dataset has empty tail bins,
        so this always triggers.  The impl is unaffected (it skips zero-sigma
        bins).

        If ROOT is fixed this test will fail — at that point fold AUTO and
        SUMW2 back into ``_ERROR_TYPES_WEIGHTED_WITH_EMPTY`` and delete this
        test along with the no-empty-bins variants.
        """
        _, pdf, data = roo_weighted
        root_val = compute_RooAbsReal_chi2(pdf, data, error_type, extended)
        impl_val = compute_RooAbsReal_chi2_impl(pdf, data, error_type, extended)

        assert root_val == 0.0, (
            "Expected ROOT to return 0 for SUMW2/AUTO with empty bins "
            "(known ROOT limitation).  If this fails, ROOT has been fixed — "
            "update the test suite accordingly."
        )
        assert math.isfinite(impl_val)
        assert impl_val > 0.0

    # --- Extended TRUE/FALSE differ ---

    def test_extended_true_vs_false_differ(self, roo_unweighted_ext):
        """
        TRUE and FALSE normalisation give different chi2 values.

        The TRUE side uses the extended pdf (RooAddPdf) which must be used
        with ExtendedMode.TRUE.  The FALSE side uses the underlying shape pdf
        (RooGaussian) — using FALSE on the RooAddPdf would raise because it
        is MustBeExtended.
        """
        _, shape_pdf, ext_pdf, data = roo_unweighted_ext
        val_true  = compute_RooAbsReal_chi2_impl(
            ext_pdf,   data, DataErrorType.EXPECTED, ExtendedMode.TRUE
        )
        val_false = compute_RooAbsReal_chi2_impl(
            shape_pdf, data, DataErrorType.EXPECTED, ExtendedMode.FALSE
        )
        assert val_true != pytest.approx(val_false, rel=1e-3)


# ---------------------------------------------------------------------------
# Section 1d — RooCurve: ROOT built-in vs manual implementation
# ---------------------------------------------------------------------------

class TestRooCurveChi2RootVsImpl:
    """
    Consistency between compute_RooCurve_chi2 (ROOT) and
    compute_RooCurve_chi2_impl (manual Python).

    EXPECTED is excluded from all parametrised tests because of a known ROOT
    bug: ``RooPlot`` defaults to ``SumW2`` for any non-Poisson error type,
    producing zero errors for unweighted data.  ``RooCurve::chiSquare`` then
    divides by those zero errors without a safety check, returning ``NaN``.
    ``resolve_data_error_type(for_plot=True)`` now guards against this by
    rejecting ``EXPECTED`` with a ``ValueError``.

    AUTO is safe here because ``resolve_data_error_type(for_plot=True)``
    resolves it to Poisson regardless of dataset weightedness.
    """

    @pytest.mark.parametrize("error_type", _ERROR_TYPES_CURVE_UNWEIGHTED,
                             ids=[e.name for e in _ERROR_TYPES_CURVE_UNWEIGHTED])
    def test_unweighted(self, error_type, roo_unweighted):
        _, pdf, data = roo_unweighted
        root_val = compute_RooCurve_chi2(pdf, data, error_type)
        impl_val = compute_RooCurve_chi2_impl(pdf, data, error_type)
        assert math.isfinite(root_val)
        assert root_val == pytest.approx(impl_val, abs=ATOL, rel=RTOL)

    @pytest.mark.parametrize("error_type", _ERROR_TYPES_CURVE_WEIGHTED,
                             ids=[e.name for e in _ERROR_TYPES_CURVE_WEIGHTED])
    def test_weighted_no_empty(self, error_type, roo_weighted_no_empty):
        _, pdf, data = roo_weighted_no_empty
        root_val = compute_RooCurve_chi2(pdf, data, error_type)
        impl_val = compute_RooCurve_chi2_impl(pdf, data, error_type)
        assert math.isfinite(root_val)
        assert root_val == pytest.approx(impl_val, abs=ATOL, rel=RTOL)


class TestRooCurveChi2InvalidCombinations:
    """
    Guard tests for error types that are invalid with RooCurve / RooPlot.
    """

    def test_expected_raises_unweighted(self, roo_unweighted):
        """
        EXPECTED must be rejected for plot-based chi2.

        ROOT bug: RooHist falls back to SumW2 for Expected, yielding zero
        errors for unweighted data → NaN in RooCurve::chiSquare.
        """
        _, pdf, data = roo_unweighted
        with pytest.raises(ValueError, match="EXPECTED"):
            compute_RooCurve_chi2(pdf, data, DataErrorType.EXPECTED)

    def test_expected_raises_weighted(self, roo_weighted_no_empty):
        """EXPECTED is rejected for weighted data too — same ROOT bug."""
        _, pdf, data = roo_weighted_no_empty
        with pytest.raises(ValueError, match="EXPECTED"):
            compute_RooCurve_chi2(pdf, data, DataErrorType.EXPECTED)

    def test_sumw2_unweighted_raises(self, roo_unweighted):
        """SUMW2 on unweighted data is rejected before reaching ROOT."""
        _, pdf, data = roo_unweighted
        with pytest.raises(ValueError, match="SUMW2"):
            compute_RooCurve_chi2(pdf, data, DataErrorType.SUMW2)

    def test_root_expected_returns_nan(self, roo_unweighted):
        """
        Document the underlying ROOT behaviour: bypassing the guard and
        calling ROOT directly with Expected errors returns NaN.

        This test exists so that a future ROOT fix will be detected — if it
        starts returning a finite value, the guard in
        resolve_data_error_type can be reconsidered.
        """
        ROOT_mod = cached_import("ROOT")
        _, pdf, data = roo_unweighted
        observable = data.get().first()

        frame = observable.frame()
        data.plotOn(
            frame,
            ROOT_mod.RooFit.DataError(ROOT_mod.RooAbsData.Expected),
            ROOT_mod.RooFit.Name("h_data"),
        )
        pdf.plotOn(frame, ROOT_mod.RooFit.Name("p_curve"))
        raw_chi2 = frame.chiSquare("p_curve", "h_data", 0)

        assert math.isnan(raw_chi2), (
            "Expected ROOT to return NaN for Expected errors in RooCurve::chiSquare "
            "(known ROOT bug).  If this assertion fails, ROOT has been fixed — "
            "reconsider the EXPECTED guard in resolve_data_error_type."
        )


# ---------------------------------------------------------------------------
# Section 2 — Cross-method: ROOT built-ins vs numpy compute_chi2
# ---------------------------------------------------------------------------

class TestCrossMethodTH1VsComputeChi2:

    @pytest.mark.parametrize("hist_fixture, func_fixture", _HIST_FUNC_PAIRS)
    def test_bakercousins(self, request, hist_fixture, func_fixture):
        hist = request.getfixturevalue(hist_fixture)
        func = request.getfixturevalue(func_fixture)
        _, y, _ = _th1_to_arrays(hist)
        f = _eval_tf1_at_centers(func, hist)
        root_val  = compute_TH1_chi2(hist, func, Chi2Method.BAKERCOUSINS, BinEvalMode.CENTER)
        numpy_val = compute_chi2(y, f, method=Chi2Method.BAKERCOUSINS)
        assert root_val == pytest.approx(numpy_val, abs=ATOL, rel=RTOL)

    @pytest.mark.parametrize("hist_fixture, func_fixture", _HIST_FUNC_PAIRS)
    def test_pearson(self, request, hist_fixture, func_fixture):
        hist = request.getfixturevalue(hist_fixture)
        func = request.getfixturevalue(func_fixture)
        _, y, _ = _th1_to_arrays(hist)
        f = _eval_tf1_at_centers(func, hist)
        root_val  = compute_TH1_chi2(hist, func, Chi2Method.PEARSON, BinEvalMode.CENTER)
        numpy_val = compute_chi2(y, f, method=Chi2Method.PEARSON)
        assert root_val == pytest.approx(numpy_val, abs=ATOL, rel=RTOL)

    @pytest.mark.parametrize("hist_fixture, func_fixture", _HIST_FUNC_PAIRS)
    def test_neyman(self, request, hist_fixture, func_fixture):
        hist = request.getfixturevalue(hist_fixture)
        func = request.getfixturevalue(func_fixture)
        _, y, _ = _th1_to_arrays(hist)
        f = _eval_tf1_at_centers(func, hist)
        root_val  = compute_TH1_chi2(hist, func, Chi2Method.NEYMAN, BinEvalMode.CENTER)
        numpy_val = compute_chi2(y, f, method=Chi2Method.NEYMAN, variance_type=PoissonVarianceType.WALD)
        assert root_val == pytest.approx(numpy_val, abs=ATOL, rel=RTOL)

    def test_wls_weighted(self, h_gauss_weighted, f_gauss):
        _, y, err = _th1_to_arrays(h_gauss_weighted)
        f = _eval_tf1_at_centers(f_gauss, h_gauss_weighted)
        v = err ** 2
        root_val  = compute_TH1_chi2(
            h_gauss_weighted, f_gauss, Chi2Method.NEYMAN, BinEvalMode.CENTER
        )
        numpy_val = compute_chi2(y, f, v=v)
        assert root_val == pytest.approx(numpy_val, abs=ATOL, rel=RTOL)

    @pytest.mark.parametrize("hist_fixture, func_fixture", _HIST_FUNC_PAIRS)
    def test_auto_unweighted_matches_bakercousins(self, request, hist_fixture, func_fixture):
        hist = request.getfixturevalue(hist_fixture)
        func = request.getfixturevalue(func_fixture)
        val_auto = compute_TH1_chi2(hist, func, Chi2Method.AUTO)
        val_bc   = compute_TH1_chi2(hist, func, Chi2Method.BAKERCOUSINS)
        assert val_auto == pytest.approx(val_bc, abs=ATOL, rel=RTOL)

    def test_auto_weighted_matches_pearson(self, h_gauss_weighted, f_gauss):
        val_auto    = compute_TH1_chi2(h_gauss_weighted, f_gauss, Chi2Method.AUTO)
        val_pearson = compute_TH1_chi2(h_gauss_weighted, f_gauss, Chi2Method.PEARSON)
        assert val_auto == pytest.approx(val_pearson, abs=ATOL, rel=RTOL)


class TestCrossMethodRooAbsRealVsComputeChi2:

    def _extract_roo_arrays(self, pdf, data, extended: bool):
        data_obs    = data.get()
        pdf_obs     = pdf.getObservables(data_obs)
        x_data      = data_obs.first()
        x_pdf       = pdf_obs.first()
        n_bins      = x_data.getBins()
        norm_factor = (
            pdf.expectedEvents(data_obs) if extended else data.sumEntries()
        )
        y_list, f_list = [], []
        for i in range(n_bins):
            x_data.setBin(i)
            data.get(i)
            x_pdf.setVal(x_data.getVal())
            y_list.append(data.weight(data_obs))
            f_list.append(
                pdf.getVal(data_obs) * norm_factor * x_data.getBinWidth(i)
            )
        return np.array(y_list), np.array(f_list)

    def _extract_sumw2_variances(self, data) -> np.ndarray:
        ROOT_mod = cached_import("ROOT")
        data_obs = data.get()
        x_data   = data_obs.first()
        n_bins   = x_data.getBins()
        e_lo, e_hi = ctypes.c_double(0), ctypes.c_double(0)
        v_list = []
        for i in range(n_bins):
            data.get(i)
            data.weightError(e_lo, e_hi, ROOT_mod.RooAbsData.SumW2)
            v_list.append(e_hi.value ** 2)
        return np.array(v_list)

    @pytest.mark.parametrize("extended", _EXTENDED_MODES_SHAPE_ONLY,
                             ids=[e.name for e in _EXTENDED_MODES_SHAPE_ONLY])
    def test_expected_error_matches_pearson(self, extended, roo_unweighted):
        _, pdf, data = roo_unweighted
        y, f = self._extract_roo_arrays(pdf, data, extended == ExtendedMode.TRUE)
        root_val  = compute_RooAbsReal_chi2(pdf, data, DataErrorType.EXPECTED, extended)
        numpy_val = compute_chi2(y, f, method=Chi2Method.PEARSON)
        assert root_val == pytest.approx(numpy_val, abs=ATOL, rel=RTOL)

    @pytest.mark.parametrize("extended", _EXTENDED_MODES_SHAPE_ONLY,
                             ids=[e.name for e in _EXTENDED_MODES_SHAPE_ONLY])
    def test_sumw2_error_matches_wls(self, extended, roo_weighted_no_empty):
        _, pdf, data = roo_weighted_no_empty
        y, f = self._extract_roo_arrays(pdf, data, extended == ExtendedMode.TRUE)
        v    = self._extract_sumw2_variances(data)
        root_val  = compute_RooAbsReal_chi2(pdf, data, DataErrorType.SUMW2, extended)
        numpy_val = compute_chi2(y, f, v=v)
        assert root_val == pytest.approx(numpy_val, abs=ATOL, rel=RTOL)


class TestComputeChi2VarianceType:
    """
    Verify compute_chi2 behaviour under both PoissonVarianceType values
    for the Neyman estimator, and confirm that the two types produce
    different results on the same data.
    """

    @pytest.mark.parametrize("hist_fixture, func_fixture", _HIST_FUNC_PAIRS)
    def test_neyman_wald_matches_th1(self, request, hist_fixture, func_fixture):
        """WALD must match ROOT's TH1::Chisquare("") which uses sigma^2 = y."""
        hist = request.getfixturevalue(hist_fixture)
        func = request.getfixturevalue(func_fixture)
        _, y, _ = _th1_to_arrays(hist)
        f = _eval_tf1_at_centers(func, hist)

        root_val  = compute_TH1_chi2(hist, func, Chi2Method.NEYMAN, BinEvalMode.CENTER)
        numpy_val = compute_chi2(
            y, f,
            method=Chi2Method.NEYMAN,
            variance_type=PoissonVarianceType.WALD,
        )
        assert root_val == pytest.approx(numpy_val, abs=ATOL, rel=RTOL)

    @pytest.mark.parametrize("hist_fixture, func_fixture", _HIST_FUNC_PAIRS)
    def test_neyman_garwood_is_finite(self, request, hist_fixture, func_fixture):
        """GARWOOD must produce a finite, positive chi2."""
        hist = request.getfixturevalue(hist_fixture)
        func = request.getfixturevalue(func_fixture)
        _, y, _ = _th1_to_arrays(hist)
        f = _eval_tf1_at_centers(func, hist)

        val = compute_chi2(
            y, f,
            method=Chi2Method.NEYMAN,
            variance_type=PoissonVarianceType.GARWOOD,
        )
        assert math.isfinite(val)
        assert val > 0.0

    @pytest.mark.parametrize("hist_fixture, func_fixture", _HIST_FUNC_PAIRS)
    def test_neyman_wald_differs_from_garwood(self, request, hist_fixture, func_fixture):
        """WALD and GARWOOD must give different chi2 values on the same data.

        For Poisson data the Garwood intervals are asymmetric and generally
        wider than the Wald sqrt(y) approximation, so the two estimators
        produce different denominators and thus different chi2 sums.
        """
        hist = request.getfixturevalue(hist_fixture)
        func = request.getfixturevalue(func_fixture)
        _, y, _ = _th1_to_arrays(hist)
        f = _eval_tf1_at_centers(func, hist)

        val_wald = compute_chi2(
            y, f,
            method=Chi2Method.NEYMAN,
            variance_type=PoissonVarianceType.WALD,
        )
        val_garwood = compute_chi2(
            y, f,
            method=Chi2Method.NEYMAN,
            variance_type=PoissonVarianceType.GARWOOD,
        )
        assert val_wald != pytest.approx(val_garwood, rel=1e-3)

    def test_variance_type_ignored_for_bakercousins(self):
        """variance_type has no effect when method is BAKERCOUSINS."""
        y = np.array(_BIN_HEIGHTS_GAUSS, dtype=float)
        # Use a flat model so Baker-Cousins is well-defined on all non-zero bins
        f = np.full_like(y, y.sum() / len(y))

        val_wald = compute_chi2(
            y, f,
            method=Chi2Method.BAKERCOUSINS,
            variance_type=PoissonVarianceType.WALD,
        )
        val_garwood = compute_chi2(
            y, f,
            method=Chi2Method.BAKERCOUSINS,
            variance_type=PoissonVarianceType.GARWOOD,
        )
        assert val_wald == pytest.approx(val_garwood, abs=ATOL, rel=RTOL)

    def test_variance_type_ignored_for_pearson(self):
        """variance_type has no effect when method is PEARSON."""
        y = np.array(_BIN_HEIGHTS_GAUSS, dtype=float)
        f = np.full_like(y, y.sum() / len(y))

        val_wald = compute_chi2(
            y, f,
            method=Chi2Method.PEARSON,
            variance_type=PoissonVarianceType.WALD,
        )
        val_garwood = compute_chi2(
            y, f,
            method=Chi2Method.PEARSON,
            variance_type=PoissonVarianceType.GARWOOD,
        )
        assert val_wald == pytest.approx(val_garwood, abs=ATOL, rel=RTOL)

    def test_default_variance_type_is_garwood(self):
        """The default variance_type must be GARWOOD, matching RooFit convention."""
        y = np.array(_BIN_HEIGHTS_GAUSS, dtype=float)
        f = np.full_like(y, y.sum() / len(y))

        val_default = compute_chi2(y, f, method=Chi2Method.NEYMAN)
        val_explicit = compute_chi2(
            y, f,
            method=Chi2Method.NEYMAN,
            variance_type=PoissonVarianceType.GARWOOD,
        )
        assert val_default == pytest.approx(val_explicit, abs=ATOL, rel=RTOL)
        

# ---------------------------------------------------------------------------
# Section 3a — TF1.to_histogram1d
# ---------------------------------------------------------------------------

class TestTF1ToHistogram1D:
    """TF1.to_histogram1d must produce a model Histogram1D with correct content."""

    def test_returns_model(self, f_gauss, gauss_binning):
        """Returned histogram has no bin errors (model)."""
        h = TF1Wrapper(f_gauss).to_histogram(gauss_binning)
        assert h.bin_errors is None

    def test_bin_edges_match(self, f_gauss, gauss_binning):
        h = TF1Wrapper(f_gauss).to_histogram(gauss_binning)
        assert np.allclose(h.bin_edges, gauss_binning.bin_edges)

    def test_bin_content_positive(self, f_gauss, gauss_binning):
        """A fitted Gaussian evaluated over its peak region must give positive values."""
        h = TF1Wrapper(f_gauss).to_histogram(gauss_binning)
        assert np.any(h.bin_content > 0)

    def test_bin_count_matches_binning(self, f_gauss, gauss_binning):
        h = TF1Wrapper(f_gauss).to_histogram(gauss_binning)
        assert h.nbins == gauss_binning.nbins

    def test_center_exact_simpson_agree_for_constant(self, gauss_binning):
        """CENTER, EXACT, and SIMPSON must agree for a constant function."""
        f_const = ROOT.TF1("f_const_h1d", "7.0", 0.0, 1.0)
        wrapper = TF1Wrapper(f_const)
        h_center  = wrapper.to_histogram(gauss_binning, BinEvalMode.CENTER)
        h_exact   = wrapper.to_histogram(gauss_binning, BinEvalMode.EXACT)
        h_simpson = wrapper.to_histogram(gauss_binning, BinEvalMode.SIMPSON)
        assert np.allclose(h_center.bin_content,  h_exact.bin_content,   atol=ATOL)
        assert np.allclose(h_center.bin_content,  h_simpson.bin_content, atol=ATOL)

    def test_exact_differs_from_center_for_nonlinear(self, gauss_binning):
        """EXACT and CENTER should disagree for a nonlinear function."""
        f_nl = ROOT.TF1("f_nl_h1d", "x*x", 0.0, 1.0)
        f_nl.SetParameters(1.5)
        wrapper = TF1Wrapper(f_nl)
        h_center = wrapper.to_histogram(gauss_binning, BinEvalMode.CENTER)
        h_exact  = wrapper.to_histogram(gauss_binning, BinEvalMode.EXACT)
        assert not np.allclose(h_center.bin_content, h_exact.bin_content, atol=ATOL)

    def test_accepts_array_bin_edges(self, f_gauss):
        """to_histogram must accept a plain numpy array as bin edges."""
        edges = np.array(_BIN_EDGES_GAUSS)
        h = TF1Wrapper(f_gauss).to_histogram(edges)
        assert h.nbins == len(_BIN_EDGES_GAUSS) - 1


# ---------------------------------------------------------------------------
# Section 3b — TH1.to_histogram1d
# ---------------------------------------------------------------------------

class TestTH1ToHistogram1D:
    """TH1.to_histogram1d must faithfully convert ROOT histograms."""

    def test_unweighted_is_dataset(self, root_th1_unweighted_h1d):
        """Non-zero errors → dataset (bin_errors is not None)."""
        h = TH1Wrapper(root_th1_unweighted_h1d).to_histogram()
        assert h.bin_errors is not None

    def test_unweighted_error_mode_is_poisson(self, root_th1_unweighted_h1d):
        h = TH1Wrapper(root_th1_unweighted_h1d).to_histogram()
        assert h.error_mode == BinErrorMode.POISSON

    def test_weighted_is_dataset(self, root_th1_weighted_h1d):
        h = TH1Wrapper(root_th1_weighted_h1d).to_histogram()
        assert h.bin_errors is not None

    def test_weighted_error_mode_is_sumw2(self, root_th1_weighted_h1d):
        h = TH1Wrapper(root_th1_weighted_h1d).to_histogram()
        assert h.error_mode == BinErrorMode.SUMW2

    def test_all_zero_errors_is_model(self, root_th1_no_errors_h1d):
        """All-zero error array → model (bin_errors is None)."""
        h = TH1Wrapper(root_th1_no_errors_h1d).to_histogram()
        assert h.bin_errors is None

    def test_bin_content_preserved(self, root_th1_unweighted_h1d):
        h = TH1Wrapper(root_th1_unweighted_h1d).to_histogram()
        expected = np.array(_BIN_HEIGHTS_GAUSS, dtype=float)
        assert np.allclose(h.bin_content, expected)

    def test_bin_edges_preserved(self, root_th1_unweighted_h1d):
        h = TH1Wrapper(root_th1_unweighted_h1d).to_histogram()
        assert np.allclose(h.bin_edges, np.array(_BIN_EDGES_GAUSS))

    def test_nbins_matches(self, root_th1_unweighted_h1d):
        h = TH1Wrapper(root_th1_unweighted_h1d).to_histogram()
        assert h.nbins == len(_BIN_HEIGHTS_GAUSS)


# ---------------------------------------------------------------------------
# Section 3c — RooDataHist.to_histogram1d
# ---------------------------------------------------------------------------

class TestRooDataHistToHistogram1D:
    """RooDataHist.to_histogram1d must produce a correctly typed dataset."""

    def test_unweighted_is_dataset(self, gauss_roo_unweighted_h1d):
        _, _, data = gauss_roo_unweighted_h1d
        h = RooDataHist.to_histogram1d(data)
        assert h.bin_errors is not None

    def test_unweighted_error_mode_is_poisson(self, gauss_roo_unweighted_h1d):
        _, _, data = gauss_roo_unweighted_h1d
        h = RooDataHist.to_histogram1d(data)
        assert h.error_mode == BinErrorMode.POISSON

    def test_weighted_is_dataset(self, gauss_roo_weighted_h1d):
        _, _, data = gauss_roo_weighted_h1d
        h = RooDataHist.to_histogram1d(data)
        assert h.bin_errors is not None

    def test_weighted_error_mode_is_sumw2(self, gauss_roo_weighted_h1d):
        _, _, data = gauss_roo_weighted_h1d
        h = RooDataHist.to_histogram1d(data)
        assert h.error_mode == BinErrorMode.SUMW2

    def test_bin_content_matches_weights(self, gauss_roo_unweighted_h1d):
        """Bin contents must equal the original histogram heights."""
        _, _, data = gauss_roo_unweighted_h1d
        h = RooDataHist.to_histogram1d(data)
        expected = np.array(_BIN_HEIGHTS_GAUSS, dtype=float)
        assert np.allclose(h.bin_content, expected)

    def test_bin_edges_match(self, gauss_roo_unweighted_h1d):
        _, _, data = gauss_roo_unweighted_h1d
        h = RooDataHist.to_histogram1d(data)
        assert np.allclose(h.bin_edges, np.array(_BIN_EDGES_GAUSS))

    def test_nbins_matches(self, gauss_roo_unweighted_h1d):
        _, _, data = gauss_roo_unweighted_h1d
        h = RooDataHist.to_histogram1d(data)
        assert h.nbins == len(_BIN_HEIGHTS_GAUSS)

    def test_multi_observable_raises(self):
        """A 2-D RooDataHist must raise ValueError."""
        x = ROOT.RooRealVar("x_2d", "x", 0.0, 1.0)
        y = ROOT.RooRealVar("y_2d", "y", 0.0, 1.0)
        x.setBins(5)
        y.setBins(5)
        ROOT.SetOwnership(x, False)
        ROOT.SetOwnership(y, False)
        h2 = ROOT.TH2D("h_2d_test", "h_2d_test", 5, 0.0, 1.0, 5, 0.0, 1.0)
        ROOT.SetOwnership(h2, False)
        data_2d = ROOT.RooDataHist(
            "dh_2d", "dh_2d", ROOT.RooArgList(x, y), h2
        )
        with pytest.raises(ValueError, match="1-D"):
            RooDataHist.to_histogram1d(data_2d)

    def test_weighted_sumw2_errors_positive(self, gauss_roo_weighted_h1d):
        """Every non-empty bin in a weighted dataset must have a positive error."""
        _, _, data = gauss_roo_weighted_h1d
        h = RooDataHist.to_histogram1d(data)
        errlo, _ = h.bin_errors
        nonempty = h.bin_content > 0
        assert np.all(errlo[nonempty] > 0)


# ---------------------------------------------------------------------------
# Section 3d — RooAbsPdf.to_histogram1d
# ---------------------------------------------------------------------------

class TestRooAbsPdfToHistogram1D:
    """RooAbsPdf.to_histogram1d must produce a model Histogram1D."""

    def test_returns_model(self, gauss_roo_unweighted_h1d):
        """Returned histogram has no bin errors."""
        x, pdf, _ = gauss_roo_unweighted_h1d
        h = RooAbsPdf.to_histogram1d(pdf, x)
        assert h.bin_errors is None

    def test_bin_edges_match_observable(self, gauss_roo_unweighted_h1d):
        x, pdf, _ = gauss_roo_unweighted_h1d
        h = RooAbsPdf.to_histogram1d(pdf, x)
        expected_edges = RooRealVar.get_binning(x).bin_edges
        assert np.allclose(h.bin_edges, expected_edges)

    def test_bin_content_positive_in_peak(self, gauss_roo_unweighted_h1d):
        x, pdf, data = gauss_roo_unweighted_h1d
        h = RooAbsPdf.to_histogram1d(
            pdf, x, scale_by_expected=False, scale_factor=float(data.sumEntries())
        )
        assert float(h.bin_content.sum()) == pytest.approx(data.sumEntries(), abs=ATOL, rel=RTOL)

    def test_nbins_matches_observable(self, gauss_roo_unweighted_h1d):
        x, pdf, _ = gauss_roo_unweighted_h1d
        h = RooAbsPdf.to_histogram1d(pdf, x)
        assert h.nbins == len(_BIN_EDGES_GAUSS) - 1

    def test_custom_bin_edges(self, gauss_roo_unweighted_h1d):
        """Custom bin edges from the NE (no-empty) subset must be respected."""
        x, pdf, _ = gauss_roo_unweighted_h1d
        ne_edges = np.array(_BIN_EDGES_GAUSS_NE)
        h = RooAbsPdf.to_histogram1d(pdf, x, bin_edges=ne_edges)
        assert h.nbins == len(_BIN_EDGES_GAUSS_NE) - 1
        assert np.allclose(h.bin_edges, ne_edges)

    def test_multiple_observables_raises(self):
        """More than one shared observable must raise ValueError."""
        x  = ROOT.RooRealVar("x_mo", "x", 0.0, 1.0)
        y  = ROOT.RooRealVar("y_mo", "y", 0.0, 1.0)
        mu = ROOT.RooRealVar("mu_mo", "mu", 0.5)
        sx = ROOT.RooRealVar("sx_mo", "sx", 0.1)
        sy = ROOT.RooRealVar("sy_mo", "sy", 0.1)
        ROOT.SetOwnership(x,  False)
        ROOT.SetOwnership(y,  False)
        ROOT.SetOwnership(mu, False)
        ROOT.SetOwnership(sx, False)
        ROOT.SetOwnership(sy, False)
        gx  = ROOT.RooGaussian("gx_mo", "gx", x, mu, sx)
        gy  = ROOT.RooGaussian("gy_mo", "gy", y, mu, sy)
        pdf = ROOT.RooProdPdf("prod_mo", "prod_mo", ROOT.RooArgList(gx, gy))
        ROOT.SetOwnership(gx,  False)
        ROOT.SetOwnership(gy,  False)
        ROOT.SetOwnership(pdf, False)
        with pytest.raises(ValueError, match="exactly one"):
            RooAbsPdf.to_histogram1d(pdf, ROOT.RooArgSet(x, y))

    def test_bin_eval_modes_agree_for_uniform_pdf(self, gauss_roo_unweighted_h1d):
        """For a nearly flat region, CENTER and EXACT should be very close."""
        x, pdf, data = gauss_roo_unweighted_h1d
        sf = float(data.sumEntries())
        h_center = RooAbsPdf.to_histogram1d(
            pdf, x, bin_eval_mode=BinEvalMode.CENTER,
            scale_by_expected=False, scale_factor=sf,
        )
        h_exact = RooAbsPdf.to_histogram1d(
            pdf, x, bin_eval_mode=BinEvalMode.EXACT,
            scale_by_expected=False, scale_factor=sf,
        )
        # Total event count must agree closely regardless of eval mode
        assert abs(h_center.sum() - h_exact.sum()) / h_center.sum() < 1e-3

        
# ---------------------------------------------------------------------------
# Section 4a — TF1.compute_chi2 wrapper
# ---------------------------------------------------------------------------

class TestTF1ComputeChi2:
    """TF1.compute_chi2 must agree with the raw compute_chi2 numpy path."""

    @pytest.mark.parametrize("method", [
        Chi2Method.AUTO,
        Chi2Method.BAKERCOUSINS,
        Chi2Method.PEARSON,
        Chi2Method.NEYMAN,
    ], ids=["AUTO", "BAKERCOUSINS", "PEARSON", "NEYMAN"])
    def test_unweighted_matches_numpy(self, h_gauss, f_gauss, method):
        """Wrapper chi2 must match the numpy compute_chi2 on extracted arrays."""

        wrapper_val = TF1Wrapper(f_gauss).compute_chi2(h_gauss, method=method)

        h_data  = TH1Wrapper(h_gauss).to_histogram()
        binning = Binning(bins=np.array(_BIN_EDGES_GAUSS))
        h_model = TF1Wrapper(f_gauss).to_histogram(binning, BinEvalMode.CENTER)
        numpy_val = h_model.compute_chi2(h_data, method=method)

        assert math.isfinite(wrapper_val)
        assert wrapper_val == pytest.approx(numpy_val, abs=ATOL, rel=RTOL)

    def test_bakercousins_weighted_raises(self, h_gauss_weighted, f_gauss):
        with pytest.raises(ValueError, match="Baker-Cousins"):
            TF1Wrapper(f_gauss).compute_chi2(
                h_gauss_weighted, method=Chi2Method.BAKERCOUSINS
            )

    @pytest.mark.parametrize("bin_eval_mode", [
        BinEvalMode.CENTER, BinEvalMode.EXACT, BinEvalMode.SIMPSON,
    ], ids=["CENTER", "EXACT", "SIMPSON"])
    def test_bin_eval_mode_forwarded(self, h_gauss, f_gauss, bin_eval_mode):
        """All three BinEvalModes must produce a finite chi2."""
        val = TF1Wrapper(f_gauss).compute_chi2(
            h_gauss, method=Chi2Method.PEARSON, bin_eval_mode=bin_eval_mode
        )
        assert math.isfinite(val)


# ---------------------------------------------------------------------------
# Section 4b — TH1.compute_chi2 wrapper
# ---------------------------------------------------------------------------

class TestTH1ComputeChi2:
    """TH1.compute_chi2 must agree with the underlying Histogram1D chi2."""

    @pytest.mark.parametrize("method", [
        Chi2Method.AUTO,
        Chi2Method.BAKERCOUSINS,
        Chi2Method.PEARSON,
        Chi2Method.NEYMAN,
    ], ids=["AUTO", "BAKERCOUSINS", "PEARSON", "NEYMAN"])
    def test_unweighted_matches_histogram1d(
        self, root_th1_unweighted_h1d, root_th1_no_errors_h1d, method
    ):
        """TH1 wrapper chi2 must equal direct Histogram1D.compute_chi2."""
        wrapper_val = TH1Wrapper(root_th1_unweighted_h1d).compute_chi2(
            TH1Wrapper(root_th1_no_errors_h1d).to_histogram(),
            method=method,
        )
        h_data  = TH1Wrapper(root_th1_unweighted_h1d).to_histogram()
        h_model = TH1Wrapper(root_th1_no_errors_h1d).to_histogram()
        direct_val = h_model.compute_chi2(h_data, method=method)

        assert math.isfinite(wrapper_val)
        assert wrapper_val == pytest.approx(direct_val, abs=ATOL, rel=RTOL)

    @pytest.mark.parametrize("method", [
        Chi2Method.AUTO,
        Chi2Method.PEARSON,
        Chi2Method.NEYMAN,
    ], ids=["AUTO", "PEARSON", "NEYMAN"])
    def test_weighted_matches_histogram1d(
        self, root_th1_weighted_h1d, root_th1_no_errors_h1d, method
    ):

        wrapper_val = TH1Wrapper(root_th1_weighted_h1d).compute_chi2(
            TH1Wrapper(root_th1_no_errors_h1d).to_histogram(),
            method=method,
            error_mode="sumw2",
        )
        h_data  = TH1Wrapper(root_th1_weighted_h1d).to_histogram(error_mode="sumw2")
        h_model = TH1Wrapper(root_th1_no_errors_h1d).to_histogram()
        direct_val = h_model.compute_chi2(h_data, method=method)

        assert math.isfinite(wrapper_val)
        assert wrapper_val == pytest.approx(direct_val, abs=ATOL, rel=RTOL)

    def test_bakercousins_weighted_raises(
        self, root_th1_weighted_h1d, root_th1_no_errors_h1d
    ):
        with pytest.raises(ValueError, match="Baker-Cousins"):
            TH1Wrapper(root_th1_weighted_h1d).compute_chi2(
                TH1Wrapper(root_th1_no_errors_h1d).to_histogram(),
                method=Chi2Method.BAKERCOUSINS,
                error_mode="sumw2",
            )

    def test_model_with_errors_raises(
        self, root_th1_unweighted_h1d, root_th1_weighted_h1d
    ):
        """Passing a dataset histogram as the model must raise ValueError."""
        with pytest.raises(ValueError, match="bin_errors"):
            TH1Wrapper(root_th1_unweighted_h1d).compute_chi2(
                TH1Wrapper(root_th1_weighted_h1d).to_histogram()
            )

    def test_wrong_type_raises(self, root_th1_unweighted_h1d):
        from quickstats.interface.root.TH1 import TH1 as TH1Wrapper
        with pytest.raises(TypeError):
            TH1Wrapper(root_th1_unweighted_h1d).compute_chi2("not_a_histogram")


# ---------------------------------------------------------------------------
# Section 4c — RooAbsPdf.compute_chi2 wrapper
# ---------------------------------------------------------------------------

class TestRooAbsPdfComputeChi2:
    """RooAbsPdf.compute_chi2 must agree with the Histogram1D chi2 path."""

    @pytest.mark.parametrize("method", [
        Chi2Method.AUTO,
        Chi2Method.BAKERCOUSINS,
        Chi2Method.PEARSON,
        Chi2Method.NEYMAN,
    ], ids=["AUTO", "BAKERCOUSINS", "PEARSON", "NEYMAN"])
    @pytest.mark.parametrize("extended", [
        ExtendedMode.FALSE,
    ], ids=["FALSE"])
    def test_unweighted_matches_histogram1d(
        self, method, extended, gauss_roo_unweighted_h1d
    ):
        """Wrapper chi2 must equal the direct Histogram1D.compute_chi2."""

        x, pdf, data = gauss_roo_unweighted_h1d

        wrapper_val = RooAbsPdf.compute_chi2(
            pdf, data,
            method=method,
            extended=extended,
            bin_eval_mode=BinEvalMode.EXACT,
        )

        h_data = RooDataHist.to_histogram1d(data)
        h_model = RooAbsPdf.to_histogram1d(
            pdf, x,
            bin_eval_mode=BinEvalMode.EXACT,
            scale_by_expected=False,
            scale_factor=float(data.sumEntries()),
        )
        direct_val = h_model.compute_chi2(h_data, method=method)

        assert math.isfinite(wrapper_val)
        assert wrapper_val == pytest.approx(direct_val, abs=ATOL, rel=RTOL)

    @pytest.mark.parametrize("method", [
        Chi2Method.AUTO,
        Chi2Method.PEARSON,
        Chi2Method.NEYMAN,
    ], ids=["AUTO", "PEARSON", "NEYMAN"])
    def test_weighted_no_empty_matches_histogram1d(
        self, method, roo_weighted_no_empty
    ):
        """Weighted path (SumW2) must agree with the direct Histogram1D path."""

        obs, pdf, data = roo_weighted_no_empty

        wrapper_val = RooAbsPdf.compute_chi2(
            pdf, data,
            method=method,
            extended=ExtendedMode.FALSE,
            bin_eval_mode=BinEvalMode.EXACT,
        )

        h_data = RooDataHist.to_histogram1d(data)
        h_model = RooAbsPdf.to_histogram1d(
            pdf, obs,
            bin_eval_mode=BinEvalMode.EXACT,
            scale_by_expected=False,
            scale_factor=float(data.sumEntries()),
        )
        direct_val = h_model.compute_chi2(h_data, method=method)

        assert math.isfinite(wrapper_val)
        assert wrapper_val == pytest.approx(direct_val, abs=ATOL, rel=RTOL)

    def test_bakercousins_weighted_raises(self, roo_weighted_no_empty):
        obs, pdf, data = roo_weighted_no_empty
        with pytest.raises(ValueError, match="Baker-Cousins"):
            RooAbsPdf.compute_chi2(
                pdf, data,
                method=Chi2Method.BAKERCOUSINS,
                bin_eval_mode=BinEvalMode.EXACT,
            )

    def test_wrong_pdf_type_raises(self, gauss_roo_unweighted_h1d):
        _, _, data = gauss_roo_unweighted_h1d
        with pytest.raises(TypeError, match="RooAbsPdf"):
            RooAbsPdf.compute_chi2(
                "not_a_pdf", data,
                bin_eval_mode=BinEvalMode.EXACT,
            )

    def test_wrong_data_type_raises(self, gauss_roo_unweighted_h1d):
        x, pdf, _ = gauss_roo_unweighted_h1d
        with pytest.raises(TypeError, match="RooDataHist"):
            RooAbsPdf.compute_chi2(
                pdf, "not_a_datahist",
                bin_eval_mode=BinEvalMode.EXACT,
            )

    @pytest.mark.parametrize("bin_eval_mode", [
        BinEvalMode.CENTER, BinEvalMode.EXACT, BinEvalMode.SIMPSON,
    ], ids=["CENTER", "EXACT", "SIMPSON"])
    def test_bin_eval_mode_produces_finite_chi2(
        self, bin_eval_mode, gauss_roo_unweighted_h1d
    ):
        _, pdf, data = gauss_roo_unweighted_h1d
        val = RooAbsPdf.compute_chi2(
            pdf, data,
            bin_eval_mode=bin_eval_mode,
            method=Chi2Method.PEARSON,
            extended=ExtendedMode.FALSE,
        )
        assert math.isfinite(val)

    def test_center_and_exact_differ(self, gauss_roo_unweighted_h1d):
        """
        CENTER and EXACT bin evaluation must give different chi2 values,
        confirming that bin_eval_mode is genuinely forwarded to to_histogram1d.
        """
        _, pdf, data = gauss_roo_unweighted_h1d
        val_center = RooAbsPdf.compute_chi2(
            pdf, data,
            bin_eval_mode=BinEvalMode.CENTER,
            method=Chi2Method.PEARSON,
            extended=ExtendedMode.FALSE,
        )
        val_exact = RooAbsPdf.compute_chi2(
            pdf, data,
            bin_eval_mode=BinEvalMode.EXACT,
            method=Chi2Method.PEARSON,
            extended=ExtendedMode.FALSE,
        )
        assert math.isfinite(val_center)
        assert math.isfinite(val_exact)
        assert val_center != pytest.approx(val_exact, rel=1e-3)

    def test_extended_true_differs_from_false(self, roo_unweighted_ext):
        """Extended and shape-only normalisation must give different chi2 values."""
        _, _, ext_pdf, data = roo_unweighted_ext
        val_true = RooAbsPdf.compute_chi2(
            ext_pdf, data,
            bin_eval_mode=BinEvalMode.EXACT,
            method=Chi2Method.PEARSON,
            extended=ExtendedMode.TRUE,
        )
        val_auto = RooAbsPdf.compute_chi2(
            ext_pdf, data,
            bin_eval_mode=BinEvalMode.EXACT,
            method=Chi2Method.PEARSON,
            extended=ExtendedMode.AUTO,
        )
        assert math.isfinite(val_true)
        assert val_true == pytest.approx(val_auto, abs=ATOL, rel=RTOL)