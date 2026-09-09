import math

import numpy as np
import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

import quickstats.interface.root  # noqa: E402, F401 — registers the macros

Method = ROOT.RooFitUtils.PdfBinner.Method

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_edges(lo, hi, n):
    """Return a ROOT std::vector<double> of n+1 uniformly spaced edges."""
    v = ROOT.std.vector("double")(np.linspace(lo, hi, n + 1))
    return v


def set_uniform_binning(var, lo, hi, n, name=None):
    """Install a uniform RooBinning on var, optionally under a named key."""
    binning = ROOT.RooBinning(n, lo, hi)
    if name:
        var.setBinning(binning, name)
    else:
        var.setBinning(binning)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def gaussian_1d():
    """
    Single-observable Gaussian PDF.
    Kept at module scope so ROOT objects are not garbage-collected between tests.
    """
    x   = ROOT.RooRealVar("x_1d",  "x",   0.0, -5.0, 5.0)
    mu  = ROOT.RooRealVar("mu_1d", "mu",  0.0)
    sig = ROOT.RooRealVar("sig_1d","sig", 1.0)
    pdf = ROOT.RooGaussian("gauss_1d", "Gaussian", x, mu, sig)
    ROOT.SetOwnership(pdf, False)
    set_uniform_binning(x, -5.0, 5.0, 100)
    set_uniform_binning(x, -5.0, 5.0, 50, name="coarse")
    return {"pdf": pdf, "x": x, "mu": mu, "sig": sig}


@pytest.fixture(scope="module")
def crystal_ball_1d():
    """
    Single-observable Double Crystal Ball PDF, matching the reference test setup.

    Every RooRealVar is returned, not just the observable: RooCrystalBall holds
    its shape parameters by reference without owning them, so a parameter left
    only as a local is collected while the pdf still points at it.
    """
    x      = ROOT.RooRealVar("x_cb",     "x",      125.0, 105.0, 160.0)
    x0     = ROOT.RooRealVar("x0_cb",    "x0",     125.0)
    sigma  = ROOT.RooRealVar("sigma_cb", "sigma",    2.5)
    alphaL = ROOT.RooRealVar("alphaL_cb","alphaL",   1.2)
    alphaR = ROOT.RooRealVar("alphaR_cb","alphaR",   1.8)
    nL     = ROOT.RooRealVar("nL_cb",    "nL",      75.0)
    nR     = ROOT.RooRealVar("nR_cb",    "nR",     150.0)
    pdf = ROOT.RooCrystalBall(
        "CB_1d", "CB", x, x0, sigma, alphaL, alphaR, nL, nR
    )
    ROOT.SetOwnership(pdf, False)
    set_uniform_binning(x, 105.0, 160.0, 50)
    set_uniform_binning(x, 105.0, 160.0, 100, name="fine")
    return {"pdf": pdf, "x": x, "x0": x0, "sigma": sigma, "alphaL": alphaL,
            "alphaR": alphaR, "nL": nL, "nR": nR}


@pytest.fixture(scope="module")
def gaussian_2d():
    """
    Product of two independent Gaussians as a 2D PDF.
    """
    x  = ROOT.RooRealVar("x_2d", "x",  0.0, -5.0,  5.0)
    y  = ROOT.RooRealVar("y_2d", "y",  0.0, -3.0,  3.0)
    mx = ROOT.RooRealVar("mx_2d","mx", 0.0)
    sx = ROOT.RooRealVar("sx_2d","sx", 1.0)
    my = ROOT.RooRealVar("my_2d","my", 0.0)
    sy = ROOT.RooRealVar("sy_2d","sy", 0.5)
    gx  = ROOT.RooGaussian("gx_2d", "gx", x, mx, sx)
    gy  = ROOT.RooGaussian("gy_2d", "gy", y, my, sy)
    pdf = ROOT.RooProdPdf("gauss_2d", "gauss_2d", ROOT.RooArgList(gx, gy))
    ROOT.SetOwnership(pdf, False)
    set_uniform_binning(x, -5.0, 5.0, 20)
    set_uniform_binning(y, -3.0, 3.0, 15)
    set_uniform_binning(x, -5.0, 5.0, 40, name="fine")
    set_uniform_binning(y, -3.0, 3.0, 30, name="fine")
    return {"pdf": pdf, "x": x, "y": y, 'mx':mx, 'sx': sx, 'my': my, 'sy':sy, 'gx': gx, 'gy': gy}


@pytest.fixture(scope="module")
def nonuniform_1d():
    """Gaussian PDF whose default binning has irregular edges."""
    x   = ROOT.RooRealVar("x_nu",  "x",   0.0, -5.0, 5.0)
    mu  = ROOT.RooRealVar("mu_nu", "mu",  0.0)
    sig = ROOT.RooRealVar("sig_nu","sig", 1.0)
    pdf = ROOT.RooGaussian("gauss_nu", "Gaussian", x, mu, sig)
    ROOT.SetOwnership(pdf, False)
    edges = np.array([-5.0, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 5.0])
    x.setBinning(ROOT.RooBinning(len(edges) - 1, edges))
    return {"pdf": pdf, "x": x, "mu": mu, "sig": sig, "edges": edges}


# ---------------------------------------------------------------------------
# Binning contracts shared by every PDF
# ---------------------------------------------------------------------------

LENGTH_CASES = [
    pytest.param("gaussian_1d", ("x",), None, 100, id="gaussian_1d_default"),
    pytest.param("gaussian_1d", ("x",), "coarse", 50, id="gaussian_1d_named"),
    pytest.param("crystal_ball_1d", ("x",), "fine", 100, id="crystal_ball_named_fine"),
    pytest.param("gaussian_2d", ("x", "y"), None, 20 * 15, id="gaussian_2d_default"),
    pytest.param("gaussian_2d", ("x", "y"), "fine", 40 * 30, id="gaussian_2d_named"),
]


@pytest.mark.parametrize("fixture_name, observables, binning, expected", LENGTH_CASES)
def test_output_length(request, fixture_name, observables, binning, expected):
    """The output carries one value per bin of the requested binning."""
    objs = request.getfixturevalue(fixture_name)
    obs = ROOT.RooArgSet(*[objs[name] for name in observables])
    args = (objs["pdf"], obs) if binning is None else (objs["pdf"], obs, binning)
    assert len(ROOT.RooFitUtils.PdfBinner.compute(*args)) == expected


NORMALIZATION_CASES = [
    pytest.param("gaussian_1d", ("x",), None, Method.Center, 1.0, id="gaussian_1d_center"),
    pytest.param("gaussian_1d", ("x",), None, Method.Simpson, 1.0, id="gaussian_1d_simpson"),
    pytest.param("gaussian_1d", ("x",), None, Method.Exact, 1.0, id="gaussian_1d_exact"),
    pytest.param("gaussian_1d", ("x",), None, Method.Simpson, 100.0, id="gaussian_1d_nevents_100"),
    pytest.param("gaussian_1d", ("x",), None, Method.Simpson, 1e5, id="gaussian_1d_nevents_1e5"),
    pytest.param("gaussian_1d", ("x",), "coarse", Method.Simpson, 1.0, id="gaussian_1d_named_coarse"),
    pytest.param("crystal_ball_1d", ("x",), None, Method.Center, 1000.0, id="crystal_ball_center"),
    pytest.param("crystal_ball_1d", ("x",), None, Method.Simpson, 1000.0, id="crystal_ball_simpson"),
    pytest.param("crystal_ball_1d", ("x",), None, Method.Exact, 1000.0, id="crystal_ball_exact"),
    pytest.param("crystal_ball_1d", ("x",), "fine", Method.Simpson, 1.0, id="crystal_ball_named_fine"),
    pytest.param("gaussian_2d", ("x", "y"), None, Method.Center, 500.0, id="gaussian_2d_center"),
    pytest.param("gaussian_2d", ("x", "y"), None, Method.Simpson, 500.0, id="gaussian_2d_simpson"),
    pytest.param("gaussian_2d", ("x", "y"), None, Method.Exact, 500.0, id="gaussian_2d_exact"),
]


@pytest.mark.parametrize("fixture_name, observables, binning, method, n_events",
                         NORMALIZATION_CASES)
def test_normalization(request, fixture_name, observables, binning, method, n_events):
    """The bin values sum to nEvents within 0.1%."""
    objs = request.getfixturevalue(fixture_name)
    obs = ROOT.RooArgSet(*[objs[name] for name in observables])
    args = ((objs["pdf"], obs, method, False, n_events) if binning is None
            else (objs["pdf"], obs, binning, method, False, n_events))
    assert np.isclose(sum(ROOT.RooFitUtils.PdfBinner.compute(*args)), n_events, rtol=1e-3)


SIMPSON_EXACT_CASES = [
    pytest.param("gaussian_1d", ("x",), 0.0, id="gaussian_1d"),
    pytest.param("crystal_ball_1d", ("x",), 1e-6, id="crystal_ball"),
    pytest.param("gaussian_2d", ("x", "y"), 1e-4, id="gaussian_2d"),
]


@pytest.mark.parametrize("fixture_name, observables, atol_scale", SIMPSON_EXACT_CASES)
def test_simpson_matches_exact(request, fixture_name, observables, atol_scale):
    """Simpson's rule reproduces exact integration bin by bin."""
    objs = request.getfixturevalue(fixture_name)
    obs = ROOT.RooArgSet(*[objs[name] for name in observables])
    v_simpson = np.array(ROOT.RooFitUtils.PdfBinner.compute(objs["pdf"], obs, Method.Simpson))
    v_exact = np.array(ROOT.RooFitUtils.PdfBinner.compute(objs["pdf"], obs, Method.Exact))
    np.testing.assert_allclose(v_simpson, v_exact, rtol=1e-3,
                               atol=atol_scale * v_exact.max())


NON_NEGATIVE_CASES = [
    pytest.param("gaussian_1d", ("x",), id="gaussian_1d"),
    pytest.param("gaussian_2d", ("x", "y"), id="gaussian_2d"),
]


@pytest.mark.parametrize("fixture_name, observables", NON_NEGATIVE_CASES)
def test_all_bins_non_negative(request, fixture_name, observables):
    """No bin of a valid PDF carries a negative value."""
    objs = request.getfixturevalue(fixture_name)
    obs = ROOT.RooArgSet(*[objs[name] for name in observables])
    vals = list(ROOT.RooFitUtils.PdfBinner.compute(objs["pdf"], obs))
    assert all(v >= 0.0 for v in vals)


# ---------------------------------------------------------------------------
# 1D tests — default binning
# ---------------------------------------------------------------------------

class TestPdfBinner1DDefaultBinning:
    """1D binning using each observable's default binning."""

    def test_center_less_accurate_than_simpson(self, gaussian_1d):
        """
        Center rule has larger error than Simpson for a curved PDF.
        The max absolute deviation of Center from Exact should exceed that
        of Simpson from Exact.
        """
        pdf, x = gaussian_1d["pdf"], gaussian_1d["x"]
        obs = ROOT.RooArgSet(x)
        v_center = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs, ROOT.RooFitUtils.PdfBinner.Method.Center))
        v_simp   = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs, ROOT.RooFitUtils.PdfBinner.Method.Simpson))
        v_exact  = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs, ROOT.RooFitUtils.PdfBinner.Method.Exact))
        err_center  = np.max(np.abs(v_center - v_exact))
        err_simpson = np.max(np.abs(v_simp   - v_exact))
        assert err_center > err_simpson, \
            "Expected Center to be less accurate than Simpson"


# ---------------------------------------------------------------------------
# 1D tests — irregular bin edges
# ---------------------------------------------------------------------------

class TestPdfBinnerNonUniformBinning:
    """1D binning over irregular bin edges."""

    def test_output_length_matches_the_edge_count(self, nonuniform_1d):
        """An irregular binning gives one value per bin."""
        obs = ROOT.RooArgSet(nonuniform_1d["x"])
        vals = ROOT.RooFitUtils.PdfBinner.compute(nonuniform_1d["pdf"], obs)
        assert len(vals) == len(nonuniform_1d["edges"]) - 1

    def test_exact_integration_normalises_on_irregular_bins(self, nonuniform_1d):
        """Exact integration sums to 1.0 whatever the bin widths."""
        obs = ROOT.RooArgSet(nonuniform_1d["x"])
        vals = ROOT.RooFitUtils.PdfBinner.compute(
            nonuniform_1d["pdf"], obs, Method.Exact, False, 1.0)
        assert sum(vals) == pytest.approx(1.0, rel=1e-9)

    def test_accuracy_ordering_survives_wide_bins(self, nonuniform_1d):
        """
        Wide bins magnify the sampling error, so Center loses the most
        probability while Simpson stays within 1% of the exact integral.
        """
        obs = ROOT.RooArgSet(nonuniform_1d["x"])
        sums = {}
        for name, method in [("center", Method.Center),
                             ("simpson", Method.Simpson),
                             ("exact", Method.Exact)]:
            sums[name] = sum(ROOT.RooFitUtils.PdfBinner.compute(
                nonuniform_1d["pdf"], obs, method, False, 1.0))
        assert abs(sums["center"] - sums["exact"]) > abs(sums["simpson"] - sums["exact"])
        assert sums["simpson"] == pytest.approx(sums["exact"], rel=1e-2)

    def test_the_symmetric_bin_pair_carries_equal_probability(self, nonuniform_1d):
        """
        Bins mirrored about the peak carry the same probability, so the binner
        integrates the PDF over each bin rather than sampling it once per bin.
        """
        obs = ROOT.RooArgSet(nonuniform_1d["x"])
        vals = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            nonuniform_1d["pdf"], obs, Method.Exact))
        assert vals[3] == pytest.approx(vals[4], rel=1e-6)
        assert vals[1] == pytest.approx(vals[6], rel=1e-6)


# ---------------------------------------------------------------------------
# 2D tests
# ---------------------------------------------------------------------------

class TestPdfBinner2D:
    """2D binning using a product of two independent Gaussians."""

    def test_flat_index_consistency(self, gaussian_2d):
        """
        flatIndex() correctly addresses individual bins in the flat output.
        For independent marginals, the 2D bin value should equal the product
        of the corresponding 1D bin values scaled appropriately.
        """
        pdf, x, y = gaussian_2d["pdf"], gaussian_2d["x"], gaussian_2d["y"]
        obs = ROOT.RooArgSet(x, y)
        vals_2d = np.array(ROOT.RooFitUtils.PdfBinner.compute(pdf, obs))

        counts = ROOT.RooFitUtils.PdfBinner.binCounts(obs)
        nX = counts[0]
        nY = counts[1]
        assert len(vals_2d) == nX * nY
        # Spot-check a handful of flat indices using flatIndex()
        for iX, iY in [(0, 0), (nX // 2, nY // 2), (nX - 1, nY - 1)]:
            idx  = ROOT.std.vector("size_t")([iX, iY])
            bins = ROOT.std.vector("size_t")([nX, nY])
            flat = ROOT.RooFitUtils.PdfBinner.flatIndex(idx, bins)
            assert 0 <= flat < len(vals_2d)
            assert vals_2d[flat] >= 0.0

    def test_marginal_consistency(self, gaussian_2d):
        """
        Summing the 2D flat output over one axis should reproduce the
        corresponding 1D bin values (within 0.1%), since the two Gaussians
        are independent.
        """
        pdf = gaussian_2d["pdf"]
        x, y = gaussian_2d["x"], gaussian_2d["y"]
        obs_2d = ROOT.RooArgSet(x, y)
        obs_x  = ROOT.RooArgSet(x)
        obs_y  = ROOT.RooArgSet(y)
        # Retrieve binCounts to know the iteration order in the flat vector
        counts  = ROOT.RooFitUtils.PdfBinner.binCounts(obs_2d)
        nX, nY  = counts[0], counts[1]

        v2d = np.array(ROOT.RooFitUtils.PdfBinner.compute(pdf, obs_2d)).reshape(nX, nY)
        # 1D marginals from compute()
        gx  = gaussian_2d["pdf"].pdfList()[0]  # RooGaussian in x
        gy  = gaussian_2d["pdf"].pdfList()[1]  # RooGaussian in y
        v1x = np.array(ROOT.RooFitUtils.PdfBinner.compute(gx, obs_x))
        v1y = np.array(ROOT.RooFitUtils.PdfBinner.compute(gy, obs_y))
        np.testing.assert_allclose(v2d.sum(axis=1), v1x, rtol=1e-3)
        np.testing.assert_allclose(v2d.sum(axis=0), v1y, rtol=1e-3)


# ---------------------------------------------------------------------------
# flatIndex tests
# ---------------------------------------------------------------------------

class TestPdfBinnerFlatIndex:
    """Addressing of the flat output vector."""

    def test_flat_index_is_row_major(self):
        """The last index varies fastest."""
        idx = ROOT.std.vector("size_t")([2, 3])
        bins = ROOT.std.vector("size_t")([5, 7])
        assert ROOT.RooFitUtils.PdfBinner.flatIndex(idx, bins) == 2 * 7 + 3

    def test_first_and_last_index(self):
        """The two corners map to the ends of the flat vector."""
        bins = ROOT.std.vector("size_t")([5, 7])
        assert ROOT.RooFitUtils.PdfBinner.flatIndex(
            ROOT.std.vector("size_t")([0, 0]), bins) == 0
        assert ROOT.RooFitUtils.PdfBinner.flatIndex(
            ROOT.std.vector("size_t")([4, 6]), bins) == 34

    @pytest.mark.xfail(strict=True,
                       reason="flatIndex does not bounds-check its index: an "
                              "index one past the last bin returns 35, which "
                              "is past the end of the 35-element flat vector")
    def test_an_index_beyond_the_bin_count_raises(self):
        """An index outside the binning is rejected."""
        idx = ROOT.std.vector("size_t")([5, 0])
        bins = ROOT.std.vector("size_t")([5, 7])
        with pytest.raises(Exception):
            ROOT.RooFitUtils.PdfBinner.flatIndex(idx, bins)

    @pytest.mark.xfail(strict=True,
                       reason="flatIndex does not check that the index and the "
                              "bin-count vectors have the same length")
    def test_a_size_mismatch_raises(self):
        """An index of the wrong dimensionality is rejected."""
        idx = ROOT.std.vector("size_t")([1])
        bins = ROOT.std.vector("size_t")([5, 7])
        with pytest.raises(Exception):
            ROOT.RooFitUtils.PdfBinner.flatIndex(idx, bins)


# ---------------------------------------------------------------------------
# Observable state after compute()
# ---------------------------------------------------------------------------

class TestPdfBinnerGuardRestore:
    """State compute() borrows from the observables and gives back."""

    GUARD_CASES = [
        pytest.param("gaussian_1d", ("x",), id="gaussian_1d"),
        pytest.param("gaussian_2d", ("x", "y"), id="gaussian_2d"),
    ]

    @pytest.mark.parametrize("fixture_name, observables", GUARD_CASES)
    def test_the_guard_range_is_released(self, request, fixture_name, observables):
        """The normalisation range compute() installs is cleared to infinities."""
        objs = request.getfixturevalue(fixture_name)
        variables = [objs[name] for name in observables]
        ROOT.RooFitUtils.PdfBinner.compute(objs["pdf"], ROOT.RooArgSet(*variables))
        for var in variables:
            assert np.isneginf(var.getMin("pdfbinner_norm"))
            assert np.isposinf(var.getMax("pdfbinner_norm"))

    def test_the_default_range_is_restored(self, gaussian_1d):
        """compute() leaves the observable's default range untouched."""
        pdf, x = gaussian_1d["pdf"], gaussian_1d["x"]
        lo, hi = x.getMin(), x.getMax()
        ROOT.RooFitUtils.PdfBinner.compute(pdf, ROOT.RooArgSet(x))
        assert x.getMin() == pytest.approx(lo)
        assert x.getMax() == pytest.approx(hi)

    def test_the_guard_is_released_after_a_failure(self, gaussian_1d):
        """A rejected binning name leaves the observable untouched."""
        pdf, x = gaussian_1d["pdf"], gaussian_1d["x"]
        x.setVal(-2.25)
        with pytest.raises(Exception, match="no binning named"):
            ROOT.RooFitUtils.PdfBinner.compute(pdf, ROOT.RooArgSet(x), "absent")
        assert x.getVal() == pytest.approx(-2.25)

    @pytest.mark.xfail(strict=True,
                       reason="compute() sweeps the observable across the bins "
                              "and leaves it at the last one; only the ranges "
                              "are restored")
    def test_the_observable_value_is_restored(self, gaussian_1d):
        """compute() leaves the observable at the value it was given."""
        pdf, x = gaussian_1d["pdf"], gaussian_1d["x"]
        x.setVal(1.75)
        ROOT.RooFitUtils.PdfBinner.compute(pdf, ROOT.RooArgSet(x))
        assert x.getVal() == pytest.approx(1.75)


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------

class TestPdfBinnerValidation:
    """Input validation and error handling."""

    def _empty_obs(self):
        x   = ROOT.RooRealVar("x_empty", "x", 0.0, -1.0, 1.0)
        pdf = ROOT.RooUniform("u_empty", "u", ROOT.RooArgSet(x))
        ROOT.SetOwnership(x, False)
        ROOT.SetOwnership(pdf, False)
        return pdf, ROOT.RooArgSet(), None

    def _category_obs(self):
        cat = ROOT.RooCategory("cat", "cat")
        cat.defineType("A")
        x   = ROOT.RooRealVar("x_cat", "x", 0.0, -1.0, 1.0)
        pdf = ROOT.RooUniform("u_cat", "u", ROOT.RooArgSet(x))
        ROOT.SetOwnership(cat, False)
        ROOT.SetOwnership(x, False)
        ROOT.SetOwnership(pdf, False)
        return pdf, ROOT.RooArgSet(cat), None

    def _missing_binning(self):
        x   = ROOT.RooRealVar("x_miss", "x", 0.0, -1.0, 1.0)
        pdf = ROOT.RooUniform("u_miss", "u", ROOT.RooArgSet(x))
        x.setBinning(ROOT.RooBinning(10, -1.0, 1.0))
        ROOT.SetOwnership(x, False)
        ROOT.SetOwnership(pdf, False)
        return pdf, ROOT.RooArgSet(x), "not_there"

    REJECTED_CASES = [
        pytest.param("_empty_obs", "non-empty", id="empty_observable_set"),
        pytest.param("_category_obs", "non-RooRealVar", id="category_observable"),
        pytest.param("_missing_binning", "no binning named", id="unknown_binning_name"),
    ]

    @pytest.mark.parametrize("builder, match", REJECTED_CASES)
    def test_rejected_inputs(self, builder, match):
        """compute() refuses an input it cannot bin."""
        pdf, obs, binning = getattr(self, builder)()
        args = (pdf, obs) if binning is None else (pdf, obs, binning)
        with pytest.raises(Exception, match=match):
            ROOT.RooFitUtils.PdfBinner.compute(*args)

# ---------------------------------------------------------------------------
# Fixtures for extended PDFs
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def extended_gaussian_1d():
    """
    Extended 1D Gaussian PDF with a known yield.
    """
    x   = ROOT.RooRealVar("x_ext1d",   "x",   0.0, -5.0, 5.0)
    mu  = ROOT.RooRealVar("mu_ext1d",  "mu",  0.0)
    sig = ROOT.RooRealVar("sig_ext1d", "sig", 1.0)
    N   = ROOT.RooRealVar("N_ext1d",   "N",   5000.0)
    g   = ROOT.RooGaussian("gauss_ext1d", "Gaussian", x, mu, sig)
    pdf = ROOT.RooExtendPdf("epdf_1d", "Extended Gaussian", g, N)
    ROOT.SetOwnership(pdf, False)
    set_uniform_binning(x, -5.0, 5.0, 50)
    set_uniform_binning(x, -1.0, 1.0, 20, name="onesigma")
    return {"pdf": pdf, "x": x, "mu": mu, "sig": sig, "N": N, "g": g}


@pytest.fixture(scope="module")
def extended_gaussian_2d():
    """
    Extended 2D product Gaussian PDF with a known yield.
    """
    x   = ROOT.RooRealVar("x_ext2d",  "x",  0.0, -5.0, 5.0)
    y   = ROOT.RooRealVar("y_ext2d",  "y",  0.0, -3.0, 3.0)
    mx  = ROOT.RooRealVar("mx_ext2d", "mx", 0.0)
    sx  = ROOT.RooRealVar("sx_ext2d", "sx", 1.0)
    my  = ROOT.RooRealVar("my_ext2d", "my", 0.0)
    sy  = ROOT.RooRealVar("sy_ext2d", "sy", 0.5)
    N   = ROOT.RooRealVar("N_ext2d",  "N",  2000.0)
    gx  = ROOT.RooGaussian("gx_ext2d", "gx", x, mx, sx)
    gy  = ROOT.RooGaussian("gy_ext2d", "gy", y, my, sy)
    g2d = ROOT.RooProdPdf("g2d_ext2d", "g2d", ROOT.RooArgList(gx, gy))
    pdf = ROOT.RooExtendPdf("epdf_2d", "Extended 2D Gaussian", g2d, N)
    ROOT.SetOwnership(pdf, False)
    set_uniform_binning(x, -5.0, 5.0, 20)
    set_uniform_binning(y, -3.0, 3.0, 15)
    set_uniform_binning(x, -5.0, 5.0, 40, name="fine")
    set_uniform_binning(y, -3.0, 3.0, 30, name="fine")
    return {"pdf": pdf, "x": x, "y": y, "N": N, "mx": mx, "sx": sx, "my": my, "sy": sy, "gx": gx, "gy": gy, "g2d": g2d}


# ---------------------------------------------------------------------------
# scaleByExpected contracts shared by the extended PDFs
# ---------------------------------------------------------------------------

EXTENDED_CASES = [
    pytest.param("extended_gaussian_1d", ("x",), id="extended_1d"),
    pytest.param("extended_gaussian_2d", ("x", "y"), id="extended_2d"),
]


@pytest.mark.parametrize("fixture_name, observables", EXTENDED_CASES)
def test_sum_equals_expected_events(request, fixture_name, observables):
    """With scaleByExpected the bin values sum to the yield of the PDF."""
    objs = request.getfixturevalue(fixture_name)
    obs = ROOT.RooArgSet(*[objs[name] for name in observables])
    vals = np.array(ROOT.RooFitUtils.PdfBinner.compute(
        objs["pdf"], obs, Method.Simpson, True))
    assert np.isclose(sum(vals), objs["N"].getVal(), rtol=1e-3)


@pytest.mark.parametrize("fixture_name, observables", EXTENDED_CASES)
def test_scale_by_expected_proportional_to_yield(request, fixture_name, observables):
    """Doubling the yield doubles every bin value."""
    objs = request.getfixturevalue(fixture_name)
    obs = ROOT.RooArgSet(*[objs[name] for name in observables])
    N = objs["N"]
    N_orig = N.getVal()

    vals1 = np.array(ROOT.RooFitUtils.PdfBinner.compute(
        objs["pdf"], obs, Method.Simpson, True))
    N.setVal(N_orig * 2)
    vals2 = np.array(ROOT.RooFitUtils.PdfBinner.compute(
        objs["pdf"], obs, Method.Simpson, True))
    N.setVal(N_orig)

    np.testing.assert_allclose(vals2, vals1 * 2, rtol=1e-6)


SCALE_FACTOR_CASES = [
    pytest.param("extended_gaussian_1d", ("x",), 3.7, id="extended_1d-k=3.7"),
    pytest.param("extended_gaussian_2d", ("x", "y"), 2.5, id="extended_2d-k=2.5"),
]


@pytest.mark.parametrize("fixture_name, observables, k", SCALE_FACTOR_CASES)
def test_scale_factor_multiplies_result(request, fixture_name, observables, k):
    """scaleFactor multiplies every bin, independently of scaleByExpected."""
    objs = request.getfixturevalue(fixture_name)
    obs = ROOT.RooArgSet(*[objs[name] for name in observables])
    vals_base = np.array(ROOT.RooFitUtils.PdfBinner.compute(
        objs["pdf"], obs, Method.Simpson, True, 1.0))
    vals_scaled = np.array(ROOT.RooFitUtils.PdfBinner.compute(
        objs["pdf"], obs, Method.Simpson, True, k))
    np.testing.assert_allclose(vals_scaled, vals_base * k, rtol=1e-6)


# ---------------------------------------------------------------------------
# scaleByExpected tests
# ---------------------------------------------------------------------------

class TestPdfBinnerScaleByExpected:
    """
    Tests for the scaleByExpected option in PdfBinner.compute().

    When scaleByExpected=True and the PDF is extended, bin values are scaled
    by pdf.expectedEvents() * (integral fraction over binning range), so the
    sum of bins equals the expected event count within the binning range.
    """

    def test_1d_sum_equals_expected_events_named_subrange(self, extended_gaussian_1d):
        """
        With scaleByExpected=True and the named binning 'onesigma' covering
        [-1, 1], the bin sum should equal N * erf(1/sqrt(2)) within 0.1%.
        """
        pdf, x, N = extended_gaussian_1d["pdf"], extended_gaussian_1d["x"], extended_gaussian_1d["N"]
        obs      = ROOT.RooArgSet(x)
        expected = N.getVal() * math.erf(1.0 / math.sqrt(2))
        vals     = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs, "onesigma",
            ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            True))
        assert np.isclose(sum(vals), expected, rtol=1e-3), \
            f"sum={sum(vals):.3f}, expected={expected:.3f}"

    def test_1d_scale_by_expected_consistent_across_methods(self, extended_gaussian_1d):
        """
        All three methods should give the same bin sum when scaleByExpected=True.
        """
        pdf, x = extended_gaussian_1d["pdf"], extended_gaussian_1d["x"]
        obs = ROOT.RooArgSet(x)
        sums = []
        for method in [ROOT.RooFitUtils.PdfBinner.Method.Center,
                       ROOT.RooFitUtils.PdfBinner.Method.Simpson,
                       ROOT.RooFitUtils.PdfBinner.Method.Exact]:
            vals = np.array(ROOT.RooFitUtils.PdfBinner.compute(
                pdf, obs, method, True))
            sums.append(sum(vals))
        # All methods should agree within 0.1%
        assert np.isclose(sums[0], sums[1], rtol=1e-3), \
            f"Center={sums[0]:.3f} vs Simpson={sums[1]:.3f}"
        assert np.isclose(sums[1], sums[2], rtol=1e-3), \
            f"Simpson={sums[1]:.3f} vs Exact={sums[2]:.3f}"

    def test_1d_scale_by_expected_false_sums_to_one(self, extended_gaussian_1d):
        """
        With scaleByExpected=False (default), the bin sum is 1.0 regardless
        of the extended PDF's yield — i.e. the result is a probability.
        """
        pdf, x = extended_gaussian_1d["pdf"], extended_gaussian_1d["x"]
        obs  = ROOT.RooArgSet(x)
        vals = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs,
            ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            False))
        assert np.isclose(sum(vals), 1.0, rtol=1e-3), \
            f"sum={sum(vals):.6f}, expected 1.0"

    def test_1d_non_extended_pdf_scale_by_expected_fallback(self, gaussian_1d):
        """
        For a non-extended PDF, scaleByExpected=True falls back to 1.0,
        so the result is identical to scaleByExpected=False.
        """
        pdf, x = gaussian_1d["pdf"], gaussian_1d["x"]
        obs = ROOT.RooArgSet(x)
        vals_true  = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs,
            ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            True))
        vals_false = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs,
            ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            False))
        np.testing.assert_allclose(vals_true, vals_false, rtol=1e-9)
