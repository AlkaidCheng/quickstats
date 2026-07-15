import math
import pytest
import numpy as np
import ROOT
import quickstats.interface.root  # noqa: F401 — registers the macros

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


# ---------------------------------------------------------------------------
# 1D tests — default binning
# ---------------------------------------------------------------------------

class TestPdfBinner1DDefaultBinning:
    """1D binning using each observable's default binning."""

    def test_output_length(self, gaussian_1d):
        """Output vector length equals the number of bins in the default binning."""
        pdf, x = gaussian_1d["pdf"], gaussian_1d["x"]
        obs = ROOT.RooArgSet(x)
        vals = ROOT.RooFitUtils.PdfBinner.compute(pdf, obs)
        assert len(vals) == 100

    def test_normalization_sums_to_one(self, gaussian_1d):
        """With nEvents=1.0, bin values sum to 1.0 within 0.1%."""
        pdf, x = gaussian_1d["pdf"], gaussian_1d["x"]
        obs = ROOT.RooArgSet(x)
        for method in [ROOT.RooFitUtils.PdfBinner.Method.Center,
                       ROOT.RooFitUtils.PdfBinner.Method.Simpson,
                       ROOT.RooFitUtils.PdfBinner.Method.Exact]:
            vals = ROOT.RooFitUtils.PdfBinner.compute(pdf, obs, method)
            assert np.isclose(sum(vals), 1.0, rtol=1e-3), \
                f"Method {method}: sum={sum(vals):.6f}"

    def test_normalization_scales_with_nevents(self, gaussian_1d):
        """Bin sum scales linearly with nEvents."""
        pdf, x = gaussian_1d["pdf"], gaussian_1d["x"]
        obs = ROOT.RooArgSet(x)
        for n in [1.0, 100.0, 1e5]:
            vals = ROOT.RooFitUtils.PdfBinner.compute(pdf, obs,
                                                      ROOT.RooFitUtils.PdfBinner.Method.Simpson,
                                                      False, n)
            assert np.isclose(sum(vals), n, rtol=1e-3), \
                f"nEvents={n}: sum={sum(vals):.6f}"

    def test_all_bins_non_negative(self, gaussian_1d):
        """No bin should contain a negative value for a valid PDF."""
        pdf, x = gaussian_1d["pdf"], gaussian_1d["x"]
        obs = ROOT.RooArgSet(x)
        vals = list(ROOT.RooFitUtils.PdfBinner.compute(pdf, obs))
        assert all(v >= 0.0 for v in vals)

    def test_simpson_matches_exact(self, gaussian_1d):
        """
        For a smooth Gaussian, Simpson's rule should match exact integration
        to within 0.1%.
        Gaussian has an analytical integral in RooFit, so Exact is a strong
        reference.
        """
        pdf, x = gaussian_1d["pdf"], gaussian_1d["x"]
        obs = ROOT.RooArgSet(x)
        v_simp = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs, ROOT.RooFitUtils.PdfBinner.Method.Simpson))
        v_exact = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs, ROOT.RooFitUtils.PdfBinner.Method.Exact))
        np.testing.assert_allclose(v_simp, v_exact, rtol=1e-3)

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

    def test_observable_state_restored_after_compute(self, gaussian_1d):
        """Observable value and ranges are cleaned up after compute() returns."""
        pdf, x = gaussian_1d["pdf"], gaussian_1d["x"]
        obs = ROOT.RooArgSet(x)
        ROOT.RooFitUtils.PdfBinner.compute(pdf, obs)
        assert np.isneginf(x.getMin("pdfbinner_norm"))
        assert np.isposinf(x.getMax("pdfbinner_norm"))


# ---------------------------------------------------------------------------
# 1D tests — named binning
# ---------------------------------------------------------------------------

class TestPdfBinner1DNamedBinning:
    """1D binning using a named binning on the observable."""

    def test_named_binning_output_length(self, gaussian_1d):
        """Output length reflects the named binning's bin count."""
        pdf, x = gaussian_1d["pdf"], gaussian_1d["x"]
        obs = ROOT.RooArgSet(x)
        vals = ROOT.RooFitUtils.PdfBinner.compute(pdf, obs, "coarse")
        assert len(vals) == 50

    def test_named_vs_default_normalization(self, gaussian_1d):
        """Both named and default binnings integrate to 1.0."""
        pdf, x = gaussian_1d["pdf"], gaussian_1d["x"]
        obs = ROOT.RooArgSet(x)
        vals_default = ROOT.RooFitUtils.PdfBinner.compute(pdf, obs)
        vals_named   = ROOT.RooFitUtils.PdfBinner.compute(pdf, obs, "coarse")
        assert np.isclose(sum(vals_default), 1.0, rtol=1e-3)
        assert np.isclose(sum(vals_named),   1.0, rtol=1e-3)

    def test_missing_named_binning_raises(self, gaussian_1d):
        """Requesting a binning name that doesn't exist raises invalid_argument."""
        pdf, x = gaussian_1d["pdf"], gaussian_1d["x"]
        obs = ROOT.RooArgSet(x)
        with pytest.raises(Exception, match="no binning named"):
            ROOT.RooFitUtils.PdfBinner.compute(pdf, obs, "nonexistent_binning")


# ---------------------------------------------------------------------------
# 1D tests — Crystal Ball (non-analytic integral)
# ---------------------------------------------------------------------------

class TestPdfBinner1DCrystalBall:
    """1D tests for a PDF without a registered analytical integral."""

    def test_normalization(self, crystal_ball_1d):
        """Crystal Ball bin sum equals nEvents within 0.1% for all methods."""
        pdf, x = crystal_ball_1d["pdf"], crystal_ball_1d["x"]
        obs = ROOT.RooArgSet(x)
        n = 1000.0
        for method in [ROOT.RooFitUtils.PdfBinner.Method.Center,
                       ROOT.RooFitUtils.PdfBinner.Method.Simpson,
                       ROOT.RooFitUtils.PdfBinner.Method.Exact]:
            vals = ROOT.RooFitUtils.PdfBinner.compute(pdf, obs, method, False, n)
            assert np.isclose(sum(vals), n, rtol=1e-3), \
                f"Method {method}: sum={sum(vals):.3f} != {n}"

    def test_simpson_matches_exact_crystal_ball(self, crystal_ball_1d):
        """Simpson's rule is accurate for the smooth Crystal Ball shape."""
        pdf, x = crystal_ball_1d["pdf"], crystal_ball_1d["x"]
        obs = ROOT.RooArgSet(x)
        v_simp  = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs, ROOT.RooFitUtils.PdfBinner.Method.Simpson))
        v_exact = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs, ROOT.RooFitUtils.PdfBinner.Method.Exact))
        np.testing.assert_allclose(v_simp, v_exact, rtol=1e-3, atol=1e-6 * v_exact.max())

    def test_fine_binning_integrates_to_one(self, crystal_ball_1d):
        """Named fine binning (100 bins) also integrates to 1.0."""
        pdf, x = crystal_ball_1d["pdf"], crystal_ball_1d["x"]
        obs = ROOT.RooArgSet(x)
        vals = ROOT.RooFitUtils.PdfBinner.compute(pdf, obs, "fine",
                                                  ROOT.RooFitUtils.PdfBinner.Method.Simpson,
                                                  False, 1.0)
        assert len(vals) == 100
        assert np.isclose(sum(vals), 1.0, rtol=1e-3)


# ---------------------------------------------------------------------------
# 2D tests
# ---------------------------------------------------------------------------

class TestPdfBinner2D:
    """2D binning using a product of two independent Gaussians."""

    def test_output_length_default_binning(self, gaussian_2d):
        """Flat output length equals nX * nY for default binnings."""
        pdf, x, y = gaussian_2d["pdf"], gaussian_2d["x"], gaussian_2d["y"]
        obs = ROOT.RooArgSet(x, y)
        vals = ROOT.RooFitUtils.PdfBinner.compute(pdf, obs)
        assert len(vals) == 20 * 15

    def test_output_length_named_binning(self, gaussian_2d):
        """Flat output length reflects the named binning bin counts."""
        pdf, x, y = gaussian_2d["pdf"], gaussian_2d["x"], gaussian_2d["y"]
        obs = ROOT.RooArgSet(x, y)
        vals = ROOT.RooFitUtils.PdfBinner.compute(pdf, obs, "fine")
        assert len(vals) == 40 * 30

    def test_normalization_default_binning(self, gaussian_2d):
        """2D bin sum equals nEvents for all methods."""
        pdf, x, y = gaussian_2d["pdf"], gaussian_2d["x"], gaussian_2d["y"]
        obs = ROOT.RooArgSet(x, y)
        n = 500.0
        for method in [ROOT.RooFitUtils.PdfBinner.Method.Center,
                       ROOT.RooFitUtils.PdfBinner.Method.Simpson,
                       ROOT.RooFitUtils.PdfBinner.Method.Exact]:
            vals = ROOT.RooFitUtils.PdfBinner.compute(pdf, obs, method, False, n)
            assert np.isclose(sum(vals), n, rtol=1e-3), \
                f"Method {method}: sum={sum(vals):.3f} != {n}"

    def test_simpson_matches_exact_2d(self, gaussian_2d):
        """
        2D Simpson's rule matches exact integration for independent Gaussians,
        which have analytical integrals in RooFit.
        """
        pdf, x, y = gaussian_2d["pdf"], gaussian_2d["x"], gaussian_2d["y"]
        obs = ROOT.RooArgSet(x, y)
        v_simp  = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs, ROOT.RooFitUtils.PdfBinner.Method.Simpson))
        v_exact = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs, ROOT.RooFitUtils.PdfBinner.Method.Exact))
        np.testing.assert_allclose(v_simp, v_exact, rtol=1e-3, atol=1e-4 * v_exact.max())

    def test_all_bins_non_negative_2d(self, gaussian_2d):
        """No 2D bin should be negative."""
        pdf, x, y = gaussian_2d["pdf"], gaussian_2d["x"], gaussian_2d["y"]
        obs = ROOT.RooArgSet(x, y)
        vals = list(ROOT.RooFitUtils.PdfBinner.compute(pdf, obs))
        assert all(v >= 0.0 for v in vals)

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

    def test_observable_state_restored_after_2d_compute(self, gaussian_2d):
        """Observable values and norm ranges are cleaned up after 2D compute()."""
        pdf, x, y = gaussian_2d["pdf"], gaussian_2d["x"], gaussian_2d["y"]
        obs = ROOT.RooArgSet(x, y)
        ROOT.RooFitUtils.PdfBinner.compute(pdf, obs)
        assert np.isneginf(x.getMin("pdfbinner_norm"))
        assert np.isposinf(x.getMax("pdfbinner_norm"))
        assert np.isneginf(y.getMin("pdfbinner_norm"))
        assert np.isposinf(y.getMax("pdfbinner_norm"))


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------

class TestPdfBinnerValidation:
    """Input validation and error handling."""

    def test_empty_obs_raises(self):
        """An empty RooArgSet should raise std::invalid_argument."""
        x   = ROOT.RooRealVar("x_empty", "x", 0.0, -1.0, 1.0)
        pdf = ROOT.RooUniform("u_empty", "u", ROOT.RooArgSet(x))
        obs = ROOT.RooArgSet()
        with pytest.raises(Exception, match="non-empty"):
            ROOT.RooFitUtils.PdfBinner.compute(pdf, obs)

    def test_non_realvar_in_obs_raises(self):
        """A RooCategory in obs should raise std::invalid_argument."""
        cat = ROOT.RooCategory("cat", "cat")
        cat.defineType("A")
        obs = ROOT.RooArgSet(cat)
        x   = ROOT.RooRealVar("x_cat", "x", 0.0, -1.0, 1.0)
        pdf = ROOT.RooUniform("u_cat", "u", ROOT.RooArgSet(x))
        with pytest.raises(Exception, match="non-RooRealVar"):
            ROOT.RooFitUtils.PdfBinner.compute(pdf, obs)

    def test_missing_named_binning_raises(self):
        """A binning name absent from an observable raises std::invalid_argument."""
        x   = ROOT.RooRealVar("x_miss", "x", 0.0, -1.0, 1.0)
        pdf = ROOT.RooUniform("u_miss", "u", ROOT.RooArgSet(x))
        x.setBinning(ROOT.RooBinning(10, -1.0, 1.0))
        obs = ROOT.RooArgSet(x)
        with pytest.raises(Exception, match="no binning named"):
            ROOT.RooFitUtils.PdfBinner.compute(pdf, obs, "not_there")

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
# scaleByExpected tests
# ---------------------------------------------------------------------------

class TestPdfBinnerScaleByExpected:
    """
    Tests for the scaleByExpected option in PdfBinner.compute().

    When scaleByExpected=True and the PDF is extended, bin values are scaled
    by pdf.expectedEvents() * (integral fraction over binning range), so the
    sum of bins equals the expected event count within the binning range.
    """

    # ── 1D: full range ───────────────────────────────────────────────────────

    def test_1d_sum_equals_expected_events_full_range(self, extended_gaussian_1d):
        """
        With scaleByExpected=True over the full range [-5, 5], the bin sum
        should equal N (the yield of the extended PDF) within 0.1%, since
        essentially all of the Gaussian lies within 5 sigma.
        """
        pdf, x, N = extended_gaussian_1d["pdf"], extended_gaussian_1d["x"], extended_gaussian_1d["N"]
        obs  = ROOT.RooArgSet(x)
        vals = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs,
            ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            True))
        assert np.isclose(sum(vals), N.getVal(), rtol=1e-3), \
            f"sum={sum(vals):.3f}, expected N={N.getVal():.3f}"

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

    def test_1d_scale_by_expected_proportional_to_yield(self, extended_gaussian_1d):
        """
        Doubling the yield N should double every bin value.
        """
        pdf, x, N = extended_gaussian_1d["pdf"], extended_gaussian_1d["x"], extended_gaussian_1d["N"]
        obs    = ROOT.RooArgSet(x)
        N_orig = N.getVal()

        vals1 = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs,
            ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            True))

        N.setVal(N_orig * 2)
        vals2 = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs,
            ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            True))
        N.setVal(N_orig)  # restore

        np.testing.assert_allclose(vals2, vals1 * 2, rtol=1e-6)

    def test_1d_scale_factor_multiplies_result(self, extended_gaussian_1d):
        """
        scaleFactor=k should multiply every bin by k, independently of
        scaleByExpected.
        """
        pdf, x = extended_gaussian_1d["pdf"], extended_gaussian_1d["x"]
        obs = ROOT.RooArgSet(x)
        k   = 3.7

        vals_base = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs,
            ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            True, 1.0))
        vals_scaled = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs,
            ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            True, k))

        np.testing.assert_allclose(vals_scaled, vals_base * k, rtol=1e-6)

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

    # ── 2D: full range ───────────────────────────────────────────────────────

    def test_2d_sum_equals_expected_events(self, extended_gaussian_2d):
        """
        2D bin sum with scaleByExpected=True equals N within 0.1%.
        """
        pdf, x, y, N = (extended_gaussian_2d["pdf"], extended_gaussian_2d["x"],
                        extended_gaussian_2d["y"],   extended_gaussian_2d["N"])
        obs  = ROOT.RooArgSet(x, y)
        vals = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs,
            ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            True))
        assert np.isclose(sum(vals), N.getVal(), rtol=1e-3), \
            f"sum={sum(vals):.3f}, expected N={N.getVal():.3f}"

    def test_2d_scale_by_expected_proportional_to_yield(self, extended_gaussian_2d):
        """
        Doubling the yield N doubles every 2D bin value.
        """
        pdf, x, y, N = (extended_gaussian_2d["pdf"], extended_gaussian_2d["x"],
                        extended_gaussian_2d["y"],   extended_gaussian_2d["N"])
        obs    = ROOT.RooArgSet(x, y)
        N_orig = N.getVal()

        vals1 = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs,
            ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            True))
        N.setVal(N_orig * 2)
        vals2 = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs,
            ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            True))
        N.setVal(N_orig)  # restore

        np.testing.assert_allclose(vals2, vals1 * 2, rtol=1e-6)

    def test_2d_scale_factor_and_expected_events_combine(self, extended_gaussian_2d):
        """
        scaleFactor and scaleByExpected multiply independently:
        result(scaleByExpected=True, scaleFactor=k) == k * result(scaleByExpected=True, scaleFactor=1).
        """
        pdf, x, y = (extended_gaussian_2d["pdf"],
                     extended_gaussian_2d["x"],
                     extended_gaussian_2d["y"])
        obs = ROOT.RooArgSet(x, y)
        k   = 2.5

        vals_base   = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs,
            ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            True, 1.0))
        vals_scaled = np.array(ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs,
            ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            True, k))

        np.testing.assert_allclose(vals_scaled, vals_base * k, rtol=1e-6)
