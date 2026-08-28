"""Tests for the HypoTestInverterData scan container."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

from quickstats.concepts import HypoTestInverterData

MU = [0.5, 1.5, 1.0]          # deliberately unsorted
CLS = [0.8, 0.1, 0.4]


def make_result(mu=MU, with_dists=True):
    """A real RooStats scan: one HypoTestResult per point, carrying toy
    distributions whose CLs falls with the scanned value."""
    ROOT = pytest.importorskip('ROOT')
    rng = np.random.default_rng(1)
    poi = ROOT.RooRealVar('mu', 'mu', 1.0)
    result = ROOT.RooStats.HypoTestInverterResult('scan', poi, 0.95)
    for value in mu:
        point = ROOT.RooStats.HypoTestResult(f'point_{value}')
        point.SetBackgroundAsAlt(True)
        if with_dists:
            null = ROOT.RooStats.SamplingDistribution(
                'null', 'null',
                ROOT.std.vector('double')(rng.chisquare(1, 300) / value))
            alt = ROOT.RooStats.SamplingDistribution(
                'alt', 'alt',
                ROOT.std.vector('double')(rng.chisquare(1, 300)))
            # the result stores raw pointers: let it delete them
            ROOT.SetOwnership(null, False)
            ROOT.SetOwnership(alt, False)
            point.SetNullDistribution(null)
            point.SetAltDistribution(alt)
        point.SetTestStatisticData(1.5)
        result.Add(value, point)
    return result


class TestFromResult:
    """from_result owns the ROOT extraction: observed p-values at every
    point, expected quantiles reduced from each point's stored toys."""

    def test_the_scan_is_read_and_sorted(self):
        result = make_result()
        data = HypoTestInverterData.from_result(result)
        assert data.size == 3
        assert list(data.poi_values) == sorted(MU)
        # the observed p-values follow the sort: CLs read back per point
        by_mu = {result.GetXValue(i): result.CLs(i) for i in range(3)}
        assert list(data.CLs) == [by_mu[mu] for mu in sorted(MU)]

    def test_expected_quantiles_align_with_their_points(self):
        data = HypoTestInverterData.from_result(make_result())
        assert data.has_expected
        assert sorted(data.expected_CLs_quantiles) == [-2, -1, 0, 1, 2]
        assert list(data.expected_poi_values) == sorted(MU)
        levels = data.expected_CLs_quantiles
        # quantiles are ordered within every point
        for index in range(data.size):
            column = [levels[level][index] for level in (-2, -1, 0, 1, 2)]
            assert column == sorted(column)

    def test_the_two_sided_flag_mirrors_the_result(self):
        result = make_result()
        data = HypoTestInverterData.from_result(result)
        assert data.two_sided == bool(result.IsTwoSided())

    def test_a_non_result_is_refused(self):
        with pytest.raises(TypeError, match='HypoTestInverterResult'):
            HypoTestInverterData.from_result(42)


class TestValidation:

    @staticmethod
    def _kwargs(**overrides):
        kwargs = dict(
            poi_values=[1.0, 2.0], CLs=[0.5, 0.4], CLb=[0.5, 0.5],
            CLsplusb=[0.3, 0.2], CLs_errors=[0.1, 0.1],
            CLb_errors=[0.1, 0.1], CLsplusb_errors=[0.1, 0.1])
        kwargs.update(overrides)
        return kwargs

    def test_misaligned_observed_arrays_are_refused(self):
        with pytest.raises(ValueError, match='must align with `poi_values`'):
            HypoTestInverterData(**self._kwargs(CLs=[0.5]))

    def test_misaligned_quantiles_are_refused(self):
        with pytest.raises(ValueError, match='expected_CLs_quantiles'):
            HypoTestInverterData(**self._kwargs(
                expected_poi_values=[1.0],
                expected_CLs_quantiles={0: [0.5, 0.6]}))

    def test_equality_is_by_content(self):
        assert (HypoTestInverterData(**self._kwargs())
                == HypoTestInverterData(**self._kwargs()))
        assert (HypoTestInverterData(**self._kwargs())
                != HypoTestInverterData(**self._kwargs(CLs=[0.5, 0.3])))
        assert (HypoTestInverterData(**self._kwargs())
                != HypoTestInverterData(**self._kwargs(two_sided=True)))


class TestScanViews:
    """The per-point views hand a consumer one entry per scanned value."""

    def test_observed_pvalues_by_poi(self):
        data = HypoTestInverterData.from_result(make_result())
        table = data.observed_pvalues_by_poi()
        assert sorted(table) == sorted(MU)
        first = table[sorted(MU)[0]]
        assert sorted(first) == ['CLb', 'CLb_error', 'CLs', 'CLs_error',
                                 'CLsplusb', 'CLsplusb_error']

    def test_expected_CLs_by_poi(self):
        data = HypoTestInverterData.from_result(make_result())
        table = data.expected_CLs_by_poi()
        assert sorted(table) == sorted(MU)
        assert sorted(table[sorted(MU)[0]]) == [-2, -1, 0, 1, 2]

    def test_a_scan_without_toys_has_an_empty_expected_view(self):
        data = HypoTestInverterData.from_result(
            make_result(with_dists=False))
        assert data.expected_CLs_by_poi() == {}


class TestPlotIntake:
    """The plot takes the container or the native result, reading the
    native one through from_result at intake."""

    def test_both_intakes_hold_the_same_scan(self):
        from quickstats.plots import HypoTestInverterPlot
        result = make_result()
        from_native = HypoTestInverterPlot(result)
        from_container = HypoTestInverterPlot(
            HypoTestInverterData.from_result(make_result()))
        assert from_native.data == from_container.data

    def test_the_utils_return_the_container(self):
        from quickstats.utils.roostats_utils import get_hypotest_inverter_data
        data = get_hypotest_inverter_data(make_result())
        assert isinstance(data, HypoTestInverterData)
