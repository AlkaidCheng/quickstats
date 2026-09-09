"""Tests for the HypoTestInverterData scan container."""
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

    def test_a_rescanned_point_reads_as_one_row(self):
        """A value scanned twice holds a single entry in the result — the
        new toys are appended to the point already there — so the scan
        reads back one row per value."""
        data = HypoTestInverterData.from_result(make_result(mu=[1.0, 1.0, 2.0]))
        assert list(data.poi_values) == [1.0, 2.0]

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

    @pytest.mark.parametrize('overrides, match', [
        pytest.param({'CLs': [0.5]}, 'must align with `poi_values`',
                     id='observed-array'),
        pytest.param({'CLb_errors': [0.1]}, 'must align with `poi_values`',
                     id='observed-error-array'),
        pytest.param({'expected_poi_values': [1.0],
                      'expected_CLs_quantiles': {0: [0.5, 0.6]}},
                     'expected_CLs_quantiles', id='expected-quantiles'),
    ])
    def test_a_misaligned_array_is_refused(self, overrides, match):
        with pytest.raises(ValueError, match=match):
            HypoTestInverterData(**self._kwargs(**overrides))

    @pytest.mark.parametrize('overrides, match', [
        pytest.param({'poi_values': [1.0, 1.0]}, '`poi_values` must hold one',
                     id='observed'),
        pytest.param({'expected_poi_values': [1.0, 1.0],
                      'expected_CLs_quantiles': {0: [0.5, 0.6]}},
                     '`expected_poi_values` must hold one', id='expected'),
    ])
    def test_a_repeated_scan_point_is_refused(self, overrides, match):
        """The per-value views key on the scanned value, so a repeated one
        would drop a row silently."""
        with pytest.raises(ValueError, match=match):
            HypoTestInverterData(**self._kwargs(**overrides))

    @pytest.mark.parametrize('overrides, equal', [
        pytest.param({}, True, id='identical'),
        pytest.param({'CLs': [0.5, 0.3]}, False, id='different-observed'),
        pytest.param({'two_sided': True}, False, id='different-two-sided'),
    ])
    def test_equality_is_by_content(self, overrides, equal):
        reference = HypoTestInverterData(**self._kwargs())
        other = HypoTestInverterData(**self._kwargs(**overrides))
        assert (reference == other) is equal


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
