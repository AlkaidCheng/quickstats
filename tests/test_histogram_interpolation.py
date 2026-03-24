import pytest
import numpy as np
import numpy.testing as npt

from quickstats.concepts.binning import Binning
from quickstats.concepts.histogram1d import Histogram1D


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def uniform_hist():
    """Histogram with uniform binning and linearly increasing content."""
    bin_edges = np.linspace(0, 10, 11)       # 10 bins: [0,1], [1,2], ..., [9,10]
    bin_content = np.arange(1, 11, dtype=float)  # [1, 2, 3, ..., 10]
    return Histogram1D(bin_content=bin_content, bin_edges=bin_edges)


@pytest.fixture
def nonuniform_hist():
    """Histogram with non-uniform binning and constant content."""
    bin_edges = np.array([0.0, 1.0, 3.0, 6.0, 10.0])
    bin_content = np.array([5.0, 5.0, 5.0, 5.0])
    return Histogram1D(bin_content=bin_content, bin_edges=bin_edges)


@pytest.fixture
def root_curve(uniform_hist):
    """
    RooCurve built from the uniform histogram for cross-validation.
    The curve is sampled at the bin centres of the source histogram.
    """
    ROOT = pytest.importorskip("ROOT")
    centers = uniform_hist.bin_centers
    content = uniform_hist.bin_content

    curve = ROOT.RooCurve()
    for x, y in zip(centers, content):
        curve.addPoint(x, y)
    return curve


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def roocurve_average(curve, x_first, x_last):
    """Thin wrapper around RooCurve::average for use in assertions."""
    return curve.average(x_first, x_last)


# ---------------------------------------------------------------------------
# find_nearest_bin
# ---------------------------------------------------------------------------

class TestFindNearestBin:

    def test_exact_bin_centre(self, uniform_hist):
        """Returns the exact bin index when x falls on a bin centre."""
        centers = uniform_hist.bin_centers
        for i, x in enumerate(centers):
            assert uniform_hist.find_nearest_bin(x) == i

    def test_midpoint_between_centres(self, uniform_hist):
        """When x is equidistant between two centres, returns the left one."""
        # Midpoint between centres 0.5 and 1.5 is 1.0; left bin wins on tie.
        assert uniform_hist.find_nearest_bin(1.0) == 0

    def test_closer_to_right_centre(self, uniform_hist):
        """Returns the right bin index when x is closer to the right centre."""
        # 1.4 is closer to centre 1.5 (bin 1) than to centre 0.5 (bin 0)
        assert uniform_hist.find_nearest_bin(1.4) == 1

    def test_closer_to_left_centre(self, uniform_hist):
        """Returns the left bin index when x is closer to the left centre."""
        # 1.1 is closer to centre 0.5... wait, 0.5->0.6, 1.5->0.4: bin 1
        # 0.6 is closer to centre 0.5 (bin 0) than to centre 1.5 (bin 1)
        assert uniform_hist.find_nearest_bin(0.6) == 0

    def test_below_range(self, uniform_hist):
        """Returns bin 0 when x is below the histogram range."""
        assert uniform_hist.find_nearest_bin(-5.0) == 0

    def test_above_range(self, uniform_hist):
        """Returns the last bin index when x is above the histogram range."""
        assert uniform_hist.find_nearest_bin(100.0) == uniform_hist.nbins - 1

    def test_at_lower_edge(self, uniform_hist):
        """Returns bin 0 when x is exactly at the lower histogram edge."""
        assert uniform_hist.find_nearest_bin(0.0) == 0

    def test_at_upper_edge(self, uniform_hist):
        """Returns the last bin when x is exactly at the upper histogram edge."""
        assert uniform_hist.find_nearest_bin(10.0) == uniform_hist.nbins - 1

    def test_nonuniform_binning(self, nonuniform_hist):
        """Correctly finds nearest bin for non-uniform bin widths."""
        # Bin centres: [0.5, 2.0, 4.5, 8.0]
        assert nonuniform_hist.find_nearest_bin(0.4) == 0
        assert nonuniform_hist.find_nearest_bin(1.5) == 1
        assert nonuniform_hist.find_nearest_bin(6.0) == 2
        assert nonuniform_hist.find_nearest_bin(9.0) == 3


# ---------------------------------------------------------------------------
# _interpolate_at
# ---------------------------------------------------------------------------

class TestInterpolateAt:

    def test_scalar_at_bin_centre(self, uniform_hist):
        """Returns exact bin content when x falls on a bin centre."""
        centers = uniform_hist.bin_centers
        content = uniform_hist.bin_content
        for x, y in zip(centers, content):
            npt.assert_almost_equal(uniform_hist._interpolate_at(x), y)

    def test_scalar_midpoint(self, uniform_hist):
        """Linear interpolation at midpoint between two bin centres."""
        # Midpoint between centres 0.5 (y=1) and 1.5 (y=2) → y=1.5
        npt.assert_almost_equal(uniform_hist._interpolate_at(1.0), 1.5)

    def test_scalar_below_range(self, uniform_hist):
        """Returns first bin content when x is below the histogram range."""
        npt.assert_almost_equal(uniform_hist._interpolate_at(-1.0), 1.0)

    def test_scalar_above_range(self, uniform_hist):
        """Returns last bin content when x is above the histogram range."""
        npt.assert_almost_equal(uniform_hist._interpolate_at(100.0), 10.0)

    def test_array_input_matches_scalar(self, uniform_hist):
        """Array input produces the same results as individual scalar calls."""
        x_query = np.array([0.5, 1.0, 1.5, 5.0, 9.5])
        result_array = uniform_hist._interpolate_at(x_query)
        result_scalar = np.array([uniform_hist._interpolate_at(x) for x in x_query])

        npt.assert_array_almost_equal(result_array, result_scalar)

    def test_array_preserves_shape(self, uniform_hist):
        """Output array has the same shape as the input array."""
        x_query = np.linspace(0, 10, 50)
        result = uniform_hist._interpolate_at(x_query)
        assert result.shape == x_query.shape

    def test_scalar_returns_float(self, uniform_hist):
        """Scalar input returns a plain Python float."""
        result = uniform_hist._interpolate_at(3.0)
        assert isinstance(result, float)

    def test_array_returns_ndarray(self, uniform_hist):
        """Array input returns a numpy array."""
        result = uniform_hist._interpolate_at(np.array([1.0, 2.0]))
        assert isinstance(result, np.ndarray)


# ---------------------------------------------------------------------------
# interpolate_bin
# ---------------------------------------------------------------------------

class TestInterpolateBin:

    def test_raises_on_inverted_interval(self, uniform_hist):
        """Raises ValueError when x_first > x_last."""
        with pytest.raises(ValueError, match="x_first"):
            uniform_hist.interpolate_bin(5.0, 2.0)

    def test_degenerate_interval_returns_interpolated_value(self, uniform_hist):
        """Returns interpolated content when x_first == x_last."""
        x = 3.0
        expected = uniform_hist._interpolate_at(x)
        npt.assert_almost_equal(uniform_hist.interpolate_bin(x, x), expected)

    def test_single_bin_interval(self, uniform_hist):
        """Average over a single bin matches its content for linear data."""
        # For linear content, the trapezoid average over one bin is exact.
        # Bin 2 spans [2, 3] with centre at 2.5 and content 3.
        npt.assert_almost_equal(uniform_hist.interpolate_bin(2.0, 3.0), 3.0, decimal=5)

    def test_interval_spanning_multiple_bins(self, uniform_hist):
        """Average over multiple bins is consistent with interpolate_bins."""
        result_bin  = uniform_hist.interpolate_bin(1.0, 4.0)
        result_bins = uniform_hist.interpolate_bins([1.0, 4.0])[0]
        npt.assert_almost_equal(result_bin, result_bins)

    def test_full_range(self, uniform_hist):
        """Average over the full histogram range equals the mean content."""
        # Content is [1..10], mean = 5.5
        result = uniform_hist.interpolate_bin(0.0, 10.0)
        npt.assert_almost_equal(result, 5.5, decimal=5)

    def test_interval_outside_range_clamped(self, uniform_hist):
        """Intervals extending beyond the histogram range are clamped correctly."""
        # Should not raise and should return a finite value
        result = uniform_hist.interpolate_bin(-5.0, 15.0)
        assert np.isfinite(result)

    @pytest.mark.skipif(
        not pytest.importorskip("ROOT", reason="ROOT not available"),
        reason="ROOT not available"
    )
    def test_matches_roocurve_average(self, uniform_hist, root_curve):
        """Matches RooCurve::average for a range of intervals."""
        test_intervals = [
            (1.0, 3.0),
            (0.5, 2.5),
            (2.0, 7.0),
            (0.0, 10.0),
            (3.5, 6.5),
        ]
        for x_first, x_last in test_intervals:
            expected = roocurve_average(root_curve, x_first, x_last)
            result   = uniform_hist.interpolate_bin(x_first, x_last)
            npt.assert_almost_equal(
                result, expected, decimal=6,
                err_msg=f"Mismatch for interval ({x_first}, {x_last})"
            )


# ---------------------------------------------------------------------------
# interpolate_bins
# ---------------------------------------------------------------------------

class TestInterpolateBins:

    def test_raises_on_non_increasing_edges(self, uniform_hist):
        """Raises ValueError when target edges are not strictly increasing."""
        with pytest.raises(ValueError, match="strictly increasing"):
            uniform_hist.interpolate_bins([3.0, 1.0, 2.0])

    def test_raises_on_single_edge(self, uniform_hist):
        """Raises ValueError when fewer than two edges are provided."""
        with pytest.raises(ValueError):
            uniform_hist.interpolate_bins([1.0])

    def test_output_length_matches_n_target_bins(self, uniform_hist):
        """Output array length equals the number of target bins."""
        target_edges = np.linspace(0, 10, 6)   # 5 target bins
        result = uniform_hist.interpolate_bins(target_edges)
        assert len(result) == 5

    def test_same_binning_identity(self, uniform_hist):
        """
        Interpolating onto the same binning does not recover the original content
        exactly. Since only bin centres carry content, the left and right histogram
        edges fall outside the sampled range and are clamped to the nearest bin
        centre content. This causes a small deviation in the first and last bin:
    
            bin edges:  [0,   1,   2, ...,  9,  10]
            y_edges:    [1.0, 1.5, 2.5, ..., 9.5, 10.0]  (clamped at 0 and 10)
    
            First bin [0, 1], interior centre at x=0.5, y=1:
                left_trap  = 0.5*(0.5-0)  *(1.0+1.0) = 0.500
                right_trap = 0.5*(1.0-0.5)*(1.0+1.5) = 0.625
                average    = 1.125
    
            Last bin [9, 10], interior centre at x=9.5, y=10:
                left_trap  = 0.5*(9.5-9.0) *(9.5+10.0)  = 4.875
                right_trap = 0.5*(10.0-9.5)*(10.0+10.0) = 5.000
                average    = 9.875
    
            Interior bins recover the exact content due to symmetric trapeziods.
        """
        result   = uniform_hist.interpolate_bins(uniform_hist.bin_edges)
        expected = np.array([1.125, 2., 3., 4., 5., 6., 7., 8., 9., 9.875])
        npt.assert_array_almost_equal(result, expected, decimal=8)

    def test_coarser_binning(self, uniform_hist):
        """
        Coarser target binning returns the correct trapezoid-integrated averages.
        For target edges [0, 5, 10] applied to a histogram with bin centres
        [0.5..9.5] and content [1..10]:
    
            y_edges = [1.0, 5.5, 10.0]   (0 and 10 are clamped to nearest centre)
    
            Bin 0 [0, 5], interior centres [0.5, 1.5, 2.5, 3.5, 4.5], content [1..5]:
                left_trap  = 0.5*(0.5-0.0)*(1.0+1)  = 0.5
                interior   = 0.5*(3+5+7+9)          = 12.0
                right_trap = 0.5*(5.0-4.5)*(5+5.5)  = 2.625
                average    = 15.125 / 5             = 3.025
    
            Bin 1 [5, 10], interior centres [5.5, 6.5, 7.5, 8.5, 9.5], content [6..10]:
                left_trap  = 0.5*(5.5-5.0)*(5.5+6)   = 2.875
                interior   = 0.5*(13+15+17+19)       = 32.0
                right_trap = 0.5*(10.0-9.5)*(10+10)  = 5.0
                average    = 39.875 / 5              = 7.975
        """
        result = uniform_hist.interpolate_bins([0.0, 5.0, 10.0])
        npt.assert_array_almost_equal(result, [3.025, 7.975], decimal=8)

    def test_constant_histogram_returns_constant(self, nonuniform_hist):
        """Interpolating a flat histogram onto any binning returns the constant."""
        target_edges = np.linspace(0, 10, 8)
        result = nonuniform_hist.interpolate_bins(target_edges)
        npt.assert_array_almost_equal(result, np.full(7, 5.0), decimal=5)

    def test_accepts_histogram1d_target(self, uniform_hist, nonuniform_hist):
        """Accepts a Histogram1D as target and produces the correct shape."""
        result = uniform_hist.interpolate_bins(nonuniform_hist)
        assert len(result) == nonuniform_hist.nbins

    def test_accepts_binning_target(self, uniform_hist):
        """Accepts a Binning object as target."""
        binning = Binning(np.linspace(0, 10, 6))
        result  = uniform_hist.interpolate_bins(binning)
        assert len(result) == binning.nbins

    def test_consistent_with_interpolate_bin(self, uniform_hist):
        """Each element matches the scalar interpolate_bin for the same interval."""
        target_edges = np.array([0.0, 2.5, 5.0, 7.5, 10.0])
        result_bins  = uniform_hist.interpolate_bins(target_edges)
        for i in range(len(target_edges) - 1):
            expected = uniform_hist.interpolate_bin(target_edges[i], target_edges[i + 1])
            npt.assert_almost_equal(
                result_bins[i], expected, decimal=8,
                err_msg=f"Mismatch at bin {i}"
            )

    def test_target_edges_outside_source_range(self, uniform_hist):
        """Target edges extending beyond source range return finite clamped values."""
        result = uniform_hist.interpolate_bins([-5.0, 0.0, 5.0, 15.0])
        assert np.all(np.isfinite(result))

    @pytest.mark.skipif(
        not pytest.importorskip("ROOT", reason="ROOT not available"),
        reason="ROOT not available"
    )
    def test_matches_roocurve_average_vectorised(self, uniform_hist, root_curve):
        """Each target bin matches RooCurve::average for the same interval."""
        target_edges = np.array([0.5, 1.5, 3.0, 5.5, 8.0, 9.5])
        result = uniform_hist.interpolate_bins(target_edges)

        for i in range(len(target_edges) - 1):
            expected = roocurve_average(root_curve, target_edges[i], target_edges[i + 1])
            npt.assert_almost_equal(
                result[i], expected, decimal=6,
                err_msg=f"Mismatch at bin {i}: [{target_edges[i]}, {target_edges[i+1]}]"
            )