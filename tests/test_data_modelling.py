"""
Tests for DataModelling class.

Run with:  pytest tests/components/modelling/test_data_modelling.py -v
"""

from __future__ import annotations

import array

import numpy as np
import pytest
import scipy.stats

from quickstats.concepts import Binning, Histogram1D, MixtureModel
from quickstats.components.modelling import DataModelling
from quickstats.components.modelling.predefined_models import (
    ExponentialModel,
    GaussianModel,
)
from quickstats.maths.statistics import BinEvalMode, Chi2Method

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SEED        = 42
_N_GAUSS     = 10_000
_GAUSS_MU    = 0.5
_GAUSS_SIGMA = 0.05
_OBS_LO      = 0.0
_OBS_HI      = 1.0
_NBINS       = 20
_FIT_RANGE   = (_OBS_LO, _OBS_HI)

_BKG_LO    = 0.0
_BKG_HI    = 10.0
_BLIND_LO  = 3.0
_BLIND_HI  = 5.0
_NBINS_BKG = 40
_N_BKG     = 20_000

# ---------------------------------------------------------------------------
# Module-level data generation
# ---------------------------------------------------------------------------

_rng = np.random.default_rng(_SEED)

_gauss_samples = _rng.normal(loc=_GAUSS_MU, scale=_GAUSS_SIGMA, size=_N_GAUSS)
_gauss_samples = _gauss_samples[
    (_gauss_samples >= _OBS_LO) & (_gauss_samples <= _OBS_HI)
]

_bkg_samples = scipy.stats.expon.rvs(scale=5.0, size=_N_BKG, random_state=_SEED)
_bkg_samples = _bkg_samples[(_bkg_samples >= _BKG_LO) & (_bkg_samples <= _BKG_HI)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_gauss_dm(**kwargs) -> DataModelling:
    defaults = dict(
        model="Gaussian",
        fit_range=_FIT_RANGE,
        nbins=_NBINS,
        observable_name="x",
        verbosity="WARNING",
    )
    defaults.update(kwargs)
    return DataModelling(**defaults)


def _make_exp_dm(fit_range=None, bin_range=None, **kwargs) -> DataModelling:
    defaults = dict(
        model=ExponentialModel(),
        fit_range=fit_range or _FIT_RANGE,
        bin_range=bin_range,
        nbins=_NBINS_BKG,
        observable_name="mass",
        verbosity="WARNING",
    )
    defaults.update(kwargs)
    return DataModelling(**defaults)


def _assert_fit_success(result) -> None:
    assert result is not None, "Fit returned None"
    assert result.is_fit_success(), "Fit did not converge"


def _assert_chi2_reasonable(result, max_chi2_per_ndf: float = 3.0) -> None:
    chi2_per_ndf = result.stats.get("chi2/ndf")
    assert chi2_per_ndf is not None
    assert np.isfinite(chi2_per_ndf), f"chi2/ndf is not finite: {chi2_per_ndf}"
    assert chi2_per_ndf < max_chi2_per_ndf, (
        f"chi2/ndf = {chi2_per_ndf:.3f} exceeds threshold {max_chi2_per_ndf}"
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def gauss_roo_dataset():
    x   = ROOT.RooRealVar("x_gds", "x", _OBS_LO, _OBS_HI)
    mu  = ROOT.RooRealVar("mu_gen",    "mu",    _GAUSS_MU)
    sig = ROOT.RooRealVar("sigma_gen", "sigma", _GAUSS_SIGMA)
    ROOT.SetOwnership(x,   False)
    ROOT.SetOwnership(mu,  False)
    ROOT.SetOwnership(sig, False)
    pdf = ROOT.RooGaussian("gauss_gen", "gauss_gen", x, mu, sig)
    ROOT.SetOwnership(pdf, False)
    ds = pdf.generate(ROOT.RooArgSet(x), _N_GAUSS)
    ds.SetName("gauss_rds")
    return ds


@pytest.fixture(scope="module")
def gauss_tree():
    tree = ROOT.TTree("gauss_tree", "gauss_tree")
    x = array.array("d", [0.0])
    tree.Branch("x", x, "x/D")
    for value in _gauss_samples:
        x[0] = value
        tree.Fill()
    tree.ResetBranchAddresses()
    return tree


@pytest.fixture(scope="module")
def gauss_histogram1d():
    return Histogram1D.create(
        _gauss_samples,
        bins=_NBINS,
        bin_range=_FIT_RANGE,
        evaluate_error=True,
    )


@pytest.fixture(scope="module")
def gauss_roo_datahist(gauss_histogram1d):
    from array import array as carray
    x = ROOT.RooRealVar("x_gdh", "x", _OBS_LO, _OBS_HI)
    ROOT.SetOwnership(x, False)
    h_tmp = ROOT.TH1D(
        "h_gdh_tmp", "h_gdh_tmp",
        gauss_histogram1d.nbins,
        carray("d", gauss_histogram1d.bin_edges),
    )
    ROOT.SetOwnership(h_tmp, False)
    for i, val in enumerate(gauss_histogram1d.bin_content):
        h_tmp.SetBinContent(i + 1, val)
    return ROOT.RooDataHist(
        "gauss_rdh", "gauss_rdh", ROOT.RooArgList(x), h_tmp
    )


@pytest.fixture(scope="module")
def bkg_histogram1d():
    h = Histogram1D.create(
        _bkg_samples,
        bins=_NBINS_BKG,
        bin_range=(_BKG_LO, _BKG_HI),
        evaluate_error=True,
    )
    h.mask((_BLIND_LO, _BLIND_HI))
    return h


@pytest.fixture(scope="module")
def fitted_gauss():
    """A fitted Gaussian as (the DataModelling instance, the object fit returned)."""
    dm = _make_gauss_dm()
    result = dm.fit(_gauss_samples)
    return dm, result


# ---------------------------------------------------------------------------
# Section 1 — Model input variants
# ---------------------------------------------------------------------------

class TestModelInputVariants:

    def test_analytic_model_instance(self):
        model = GaussianModel(
            parameters="mean[0.5, 0.3, 0.7], sigma[0.05, 0.01, 0.2]"
        )
        _assert_fit_success(_make_gauss_dm(model=model).fit(_gauss_samples))

    def test_mixture_model(self):
        rng  = np.random.default_rng(7)
        sig  = rng.normal(loc=0.5, scale=0.05, size=2_000)
        bkg  = rng.exponential(scale=1.0, size=8_000)
        bkg  = bkg[bkg <= 1.0]
        data = np.concatenate([sig, bkg])
        data = data[(data >= _OBS_LO) & (data <= _OBS_HI)]

        mixture = MixtureModel(
            components=[
                GaussianModel(
                    parameters="mean[0.5,0.3,0.7], sigma[0.05,0.01,0.2]",
                    name="Signal",
                ),
                ExponentialModel(parameters="c[-1.0,-5.0,0.0]", name="Background"),
            ],
            name="SigPlusBkg",
        )
        dm = DataModelling(
            model=mixture,
            fit_range=_FIT_RANGE,
            nbins=_NBINS,
            observable_name="x",
            verbosity="WARNING",
        )
        result = dm.fit(data)
        _assert_fit_success(result)
        assert "norm_Signal"     in result.parameters
        assert "norm_Background" in result.parameters
        assert result.parameters["norm_Signal"].value == pytest.approx(2_000, rel=0.15)

    def test_extended_model_wrapping(self):
        dm = DataModelling(
            model="Gaussian",
            fit_range=_FIT_RANGE,
            nbins=_NBINS,
            observable_name="x",
            extended=True,
            verbosity="WARNING",
        )
        _assert_fit_success(dm.fit(_gauss_samples))
        assert dm.norm is not None

    def test_extended_is_bool_property(self):
        """extended is a plain read-only bool property."""
        dm = _make_gauss_dm(extended=True)
        assert dm.extended is True
        assert isinstance(dm.extended, bool)

    def test_invalid_model_type_raises(self):
        with pytest.raises(TypeError):
            DataModelling(model=42, fit_range=_FIT_RANGE, nbins=_NBINS)


# ---------------------------------------------------------------------------
# Section 2 — Data source variants
# ---------------------------------------------------------------------------

class TestDataSourceVariants:

    def test_numpy_array(self):
        _assert_fit_success(_make_gauss_dm().fit(_gauss_samples))

    def test_numpy_array_with_weights(self):
        counts, edges = np.histogram(_gauss_samples, bins=_NBINS, range=_FIT_RANGE)
        centers = 0.5 * (edges[:-1] + edges[1:])
        _assert_fit_success(
            _make_gauss_dm().fit(centers, weights=counts.astype(float))
        )

    def test_roo_dataset(self, gauss_roo_dataset):
        _assert_fit_success(
            _make_gauss_dm(observable_name="x_gds").fit(gauss_roo_dataset)
        )

    def test_roo_datahist(self, gauss_roo_datahist):
        _assert_fit_success(
            _make_gauss_dm(observable_name="x_gdh").fit(gauss_roo_datahist)
        )

    def test_histogram1d(self, gauss_histogram1d):
        _assert_fit_success(_make_gauss_dm().fit(gauss_histogram1d))

    def test_root_tree(self, gauss_tree):
        _assert_fit_success(_make_gauss_dm(weight_name=None).fit(gauss_tree))

    def test_data_source_passthrough(self, gauss_histogram1d):
        from quickstats.components.modelling.histogram_data_source import HistogramDataSource
        dm = _make_gauss_dm()
        ds = HistogramDataSource(gauss_histogram1d, observable="x")
        assert dm.create_data_source(ds) is ds

    def test_unsupported_type_raises(self):
        with pytest.raises(ValueError, match="Unsupported"):
            _make_gauss_dm().create_data_source({"x": _gauss_samples})

    def test_roo_datahist_ignores_eval_binning(self, gauss_roo_datahist):
        """eval_binning in fit_options is ignored for RooDataHist inputs."""
        custom_binning = Binning(5, (_OBS_LO, _OBS_HI))
        dm = _make_gauss_dm(
            observable_name="x_gdh",
            fit_options={"eval_binning": custom_binning},
        )
        result = dm.fit(gauss_roo_datahist)
        _assert_fit_success(result)
        # nbins must match the datahist's own binning, not custom_binning
        assert result.stats["nbins"] == _NBINS

    def test_histogram1d_ignores_eval_binning(self, gauss_histogram1d):
        """eval_binning in fit_options is ignored for Histogram1D inputs."""
        custom_binning = Binning(5, (_OBS_LO, _OBS_HI))
        dm = _make_gauss_dm(fit_options={"eval_binning": custom_binning})
        result = dm.fit(gauss_histogram1d)
        _assert_fit_success(result)
        assert result.stats["nbins"] == _NBINS


# ---------------------------------------------------------------------------
# Section 3 — Fit range variants
# ---------------------------------------------------------------------------

class TestFitRangeVariants:

    def test_single_range_subset(self):
        dm = DataModelling(
            model="Gaussian",
            fit_range=(0.3, 0.7),
            bin_range=_FIT_RANGE,
            nbins=_NBINS,
            observable_name="x",
            verbosity="WARNING",
        )
        _assert_fit_success(dm.fit(_gauss_samples))

    def test_multi_range_blinded_fit(self, bkg_histogram1d):
        dm = _make_exp_dm(
            fit_range={"SB_Low": (_BKG_LO, _BLIND_LO), "SB_High": (_BLIND_HI, _BKG_HI)},
            bin_range=(_BKG_LO, _BKG_HI),
        )
        result = dm.fit(bkg_histogram1d)
        _assert_fit_success(result)
        _assert_chi2_reasonable(result)

    def test_multi_range_requires_bin_range(self):
        with pytest.raises(ValueError, match="bin_range"):
            DataModelling(
                model=ExponentialModel(),
                fit_range={"SB_Low": (_BKG_LO, _BLIND_LO), "SB_High": (_BLIND_HI, _BKG_HI)},
                nbins=_NBINS_BKG,
                observable_name="mass",
                verbosity="WARNING",
            )

    def test_fit_range_names_propagated(self):
        fit_ranges = {"SB_Low": (_BKG_LO, _BLIND_LO), "SB_High": (_BLIND_HI, _BKG_HI)}
        dm = _make_exp_dm(fit_range=fit_ranges, bin_range=(_BKG_LO, _BKG_HI))
        assert set(dm.fit_range.names) == set(fit_ranges.keys())


# ---------------------------------------------------------------------------
# Section 4 — Fit options
# ---------------------------------------------------------------------------

class TestFitOptions:

    @pytest.mark.parametrize("bin_eval_mode", [
        BinEvalMode.CENTER,
        BinEvalMode.EXACT,
        BinEvalMode.SIMPSON,
    ], ids=["CENTER", "EXACT", "SIMPSON"])
    def test_bin_eval_mode(self, bin_eval_mode):
        dm = DataModelling(
            model="Gaussian",
            fit_range=_FIT_RANGE,
            nbins=_NBINS,
            observable_name="x",
            fit_options={"bin_eval_mode": bin_eval_mode},
            verbosity="WARNING",
        )
        result = dm.fit(_gauss_samples)
        _assert_fit_success(result)
        assert np.isfinite(result.stats["chi2/ndf"])

    @pytest.mark.parametrize("chi2_method", [
        Chi2Method.AUTO,
        Chi2Method.BAKERCOUSINS,
        Chi2Method.PEARSON,
        Chi2Method.NEYMAN,
    ], ids=["AUTO", "BAKERCOUSINS", "PEARSON", "NEYMAN"])
    def test_chi2_method(self, chi2_method):
        dm = DataModelling(
            model="Gaussian",
            fit_range=_FIT_RANGE,
            nbins=_NBINS,
            observable_name="x",
            fit_options={"chi2_method": chi2_method},
            verbosity="WARNING",
        )
        result = dm.fit(_gauss_samples)
        _assert_fit_success(result)
        assert np.isfinite(result.stats["chi2/ndf"])

    def test_center_and_exact_give_different_chi2(self):
        """CENTER and EXACT bin evaluation must produce different chi2 values."""
        def _chi2(mode):
            dm = DataModelling(
                model="Gaussian",
                fit_range=_FIT_RANGE,
                nbins=_NBINS,
                observable_name="x",
                fit_options={"bin_eval_mode": mode},
                verbosity="WARNING",
            )
            dm.fit(_gauss_samples)
            return dm.result.stats["chi2/ndf"]

        assert _chi2(BinEvalMode.CENTER) != pytest.approx(
            _chi2(BinEvalMode.EXACT), rel=1e-3
        )

    def test_eval_binning_applied_for_array_data(self):
        """A custom eval_binning is used for chi2 when data is a RooDataSet."""
        coarse = Binning(5, (_OBS_LO, _OBS_HI))
        fine   = Binning(_NBINS, (_OBS_LO, _OBS_HI))

        dm_coarse = _make_gauss_dm(fit_options={"eval_binning": coarse})
        dm_fine   = _make_gauss_dm(fit_options={"eval_binning": fine})

        dm_coarse.fit(_gauss_samples)
        dm_fine.fit(_gauss_samples)

        assert dm_coarse.result.stats["nbins"] == 5
        assert dm_fine.result.stats["nbins"]   == _NBINS

    def test_prefit_disabled(self):
        dm = DataModelling(
            model="Gaussian",
            fit_range=_FIT_RANGE,
            nbins=_NBINS,
            observable_name="x",
            fit_options={"prefit": False},
            verbosity="WARNING",
        )
        assert dm.fit(_gauss_samples) is not None

    def test_strategy_option(self):
        dm = DataModelling(
            model="Gaussian",
            fit_range=_FIT_RANGE,
            nbins=_NBINS,
            observable_name="x",
            fit_options={"strategy": 2, "max_fit": 5},
            verbosity="WARNING",
        )
        _assert_fit_success(dm.fit(_gauss_samples))

    def test_extended_true_yields_norm_parameter(self):
        dm = DataModelling(
            model="Gaussian",
            fit_range=_FIT_RANGE,
            nbins=_NBINS,
            observable_name="x",
            extended=True,
            verbosity="WARNING",
        )
        result = dm.fit(_gauss_samples)
        _assert_fit_success(result)
        assert dm.norm is not None
        assert dm.norm.value == pytest.approx(len(_gauss_samples), rel=0.05)

    def test_reset_parameters(self):
        dm = _make_gauss_dm()
        dm.fit(_gauss_samples)
        first_mean = dm.parameters["mean"].value
        dm.parameters["mean"].value = 0.1
        dm.fit(_gauss_samples, reset_parameters=True)
        assert abs(dm.parameters["mean"].value - first_mean) < 0.05


# ---------------------------------------------------------------------------
# Section 5 — Fit result sanity checks
# ---------------------------------------------------------------------------

class TestFitResultSanity:

    def test_gaussian_mean_near_truth(self, fitted_gauss):
        dm, _ = fitted_gauss
        assert abs(dm.result.parameters["mean"].value - _GAUSS_MU) < 0.02

    def test_gaussian_sigma_near_truth(self, fitted_gauss):
        dm, _ = fitted_gauss
        assert abs(dm.result.parameters["sigma"].value - _GAUSS_SIGMA) < 0.01

    def test_chi2_reasonable_for_good_model(self, fitted_gauss):
        dm, _ = fitted_gauss
        _assert_chi2_reasonable(dm.result, max_chi2_per_ndf=2.5)

    def test_fit_stats_keys_present(self, fitted_gauss):
        dm, _ = fitted_gauss
        for key in ("chi2/ndf", "chi2", "ndf", "pvalue", "nbins", "n_float_params"):
            assert key in dm.result.stats, f"Missing key '{key}' in fit stats"

    def test_result_stored_on_dm(self, fitted_gauss):
        dm, result = fitted_gauss
        assert dm.result is result

    def test_pvalue_in_range(self, fitted_gauss):
        dm, _ = fitted_gauss
        pval = dm.result.stats["pvalue"]
        assert np.isfinite(pval)
        assert 0.0 <= pval <= 1.0

    def test_exponential_slope_negative(self, bkg_histogram1d):
        dm = _make_exp_dm()
        dm.fit(bkg_histogram1d)
        assert dm.parameters["c"].value < 0.0


# ---------------------------------------------------------------------------
# Section 6 — create_data_source dispatch
# ---------------------------------------------------------------------------

class TestCreateDataSourceDispatch:

    def test_numpy_returns_array_source(self):
        from quickstats.components.modelling.array_data_source import ArrayDataSource
        assert isinstance(_make_gauss_dm().create_data_source(_gauss_samples), ArrayDataSource)

    def test_roo_dataset_returns_roo_source(self, gauss_roo_dataset):
        from quickstats.components.modelling.roodataset_data_source import RooDataSetDataSource
        assert isinstance(
            _make_gauss_dm(observable_name="x_gds").create_data_source(gauss_roo_dataset),
            RooDataSetDataSource,
        )

    def test_roo_datahist_returns_roo_datahist_source(self, gauss_roo_datahist):
        from quickstats.components.modelling.roodatahist_data_source import RooDataHistDataSource
        assert isinstance(
            _make_gauss_dm(observable_name="x_gdh").create_data_source(gauss_roo_datahist),
            RooDataHistDataSource,
        )

    def test_histogram1d_returns_histogram_source(self, gauss_histogram1d):
        from quickstats.components.modelling.histogram_data_source import HistogramDataSource
        assert isinstance(
            _make_gauss_dm().create_data_source(gauss_histogram1d),
            HistogramDataSource,
        )

    def test_root_tree_returns_tree_source(self, gauss_tree):
        from quickstats.components.modelling import TreeDataSource
        assert isinstance(
            _make_gauss_dm(weight_name=None).create_data_source(gauss_tree),
            TreeDataSource,
        )


# ---------------------------------------------------------------------------
# Section 7 — create_histogram
# ---------------------------------------------------------------------------

class TestCreateHistogram:

    def test_returns_histogram1d(self, fitted_gauss):
        dm, _ = fitted_gauss
        assert isinstance(dm.create_histogram(), Histogram1D)

    def test_histogram_is_model(self, fitted_gauss):
        """create_histogram returns a model histogram with no bin errors."""
        dm, _ = fitted_gauss
        assert dm.create_histogram().bin_errors is None

    def test_histogram_nbins_matches_observable(self, fitted_gauss):
        dm, _ = fitted_gauss
        assert dm.create_histogram().nbins == _NBINS

    def test_histogram_content_positive_at_peak(self, fitted_gauss):
        dm, _ = fitted_gauss
        h = dm.create_histogram()
        peak = (h.bin_centers > 0.4) & (h.bin_centers < 0.6)
        assert np.all(h.bin_content[peak] > 0)

    def test_histogram_custom_binning_nbins(self, fitted_gauss):
        """Passing a Binning with different nbins is respected."""
        dm, _ = fitted_gauss
        h = dm.create_histogram(binning=Binning(50, (_OBS_LO, _OBS_HI)))
        assert h.nbins == 50

    def test_histogram_number_of_bins_divides_the_observable_range(self, fitted_gauss):
        dm, _ = fitted_gauss
        h = dm.create_histogram(binning=50)
        np.testing.assert_allclose(h.bin_edges, Binning(50, (_OBS_LO, _OBS_HI)).bin_edges)

    def test_histogram_custom_binning_edges(self, fitted_gauss):
        """Passing explicit bin edges is respected."""
        dm, _ = fitted_gauss
        edges = np.linspace(0.3, 0.7, 11)
        h = dm.create_histogram(binning=edges)
        assert h.nbins == 10
        assert h.bin_edges[0]  == pytest.approx(0.3)
        assert h.bin_edges[-1] == pytest.approx(0.7)

    def test_histogram_default_uses_observable_binning(self, fitted_gauss):
        """No binning argument → uses the observable's own nbins and range."""
        dm, _ = fitted_gauss
        h = dm.create_histogram()
        assert h.bin_edges[0]  == pytest.approx(_OBS_LO)
        assert h.bin_edges[-1] == pytest.approx(_OBS_HI)

    def test_histogram_without_nbins_raises(self):
        """create_histogram with no binning and no observable nbins raises."""
        dm = DataModelling(
            model="Gaussian",
            fit_range=_FIT_RANGE,
            observable_name="x",
            verbosity="WARNING",
        )
        with pytest.raises(ValueError, match="nbins"):
            dm.create_histogram()
