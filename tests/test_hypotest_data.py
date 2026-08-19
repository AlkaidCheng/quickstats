"""Tests for the HypoTestData container."""
import numpy as np
import pytest

from quickstats.concepts import HypoTestData, HypoTestPValues

PVALUES = {'CLsplusb': 0.05, 'CLsplusbError': 0.011, 'CLb': 0.4,
           'CLbError': 0.012, 'CLs': 0.125, 'CLsError': 0.021}


def record_dict():
    null = np.array([0.1, 0.2, 0.3])
    alt = np.array([1.0, 2.0])
    return {
        'null': {'data': null, 'weight': np.ones_like(null)},
        'alt': {'data': alt, 'weight': np.ones_like(alt)},
        'observed': {'teststat': 2.3, **PVALUES},
        'expected': {'teststat': {0: 2.0, 1: 3.0, -1: 1.5}, **PVALUES},
    }


class TestHypoTestPValues:

    def test_pmu_is_clsplusb_and_pb_is_one_minus_clb(self):
        pvalues = HypoTestPValues.from_dict(PVALUES)
        assert pvalues.pmu == PVALUES['CLsplusb']
        assert pvalues.pmu_error == PVALUES['CLsplusbError']
        assert pvalues.pb == pytest.approx(1 - PVALUES['CLb'])
        assert pvalues.pb_error == PVALUES['CLbError']

    def test_missing_entries_are_refused(self):
        with pytest.raises(ValueError, match="'CLsError'"):
            HypoTestPValues.from_dict({k: v for k, v in PVALUES.items()
                                       if k != 'CLsError'})

    def test_extra_keys_are_ignored(self):
        pvalues = HypoTestPValues.from_dict({**PVALUES, 'teststat': 2.3})
        assert pvalues.to_dict() == PVALUES


class TestHypoTestData:

    def test_from_dict_and_back(self):
        record = HypoTestData.from_dict(record_dict())
        assert record.null_size == 3
        assert record.alt_size == 2
        assert record.observed_teststat == 2.3
        roundtrip = HypoTestData.from_dict(record.to_dict())
        assert roundtrip.expected_teststats == record.expected_teststats

    def test_missing_entries_are_refused(self):
        data = record_dict()
        del data['expected']
        with pytest.raises(ValueError, match="'expected'"):
            HypoTestData.from_dict(data)

    def test_mismatched_weights_are_refused(self):
        data = record_dict()
        data['null']['weight'] = np.ones(5)
        with pytest.raises(ValueError, match='same size'):
            HypoTestData.from_dict(data)

    def test_a_missing_median_is_refused(self):
        data = record_dict()
        data['expected']['teststat'] = {1: 3.0}
        with pytest.raises(ValueError, match='key 0'):
            HypoTestData.from_dict(data)

    def test_expected_teststat_lookup(self):
        record = HypoTestData.from_dict(record_dict())
        assert record.expected_teststat() == 2.0
        assert record.expected_teststat(-1) == 1.5
        with pytest.raises(KeyError, match='available: -1, 0, 1'):
            record.expected_teststat(2)

    def test_max_teststat_spans_both_distributions(self):
        assert HypoTestData.from_dict(record_dict()).max_teststat == 2.0

    def test_equality_compares_contents(self):
        record = HypoTestData.from_dict(record_dict())
        same = HypoTestData.from_dict(record_dict())
        other = HypoTestData.from_dict(record_dict())
        other.observed_teststat = 9.9
        assert record == same
        assert record != other

    def test_slots_reject_unknown_attributes(self):
        record = HypoTestData.from_dict(record_dict())
        with pytest.raises(AttributeError):
            record.observd_teststat = 1.0

    def test_from_result_reads_a_synthesized_root_result(self):
        ROOT = pytest.importorskip('ROOT')
        rng = np.random.default_rng(5)

        def sampling(values, name):
            vec = ROOT.std.vector('double')()
            for value in values:
                vec.push_back(float(value))
            return ROOT.RooStats.SamplingDistribution(name, name, vec)

        null = rng.chisquare(1, 400)
        alt = rng.chisquare(1, 400) + 1.0
        result = ROOT.RooStats.HypoTestResult('result')
        # the result stores raw pointers: keep the distributions alive on
        # the Python side and let the result delete them
        null_dist, alt_dist = sampling(null, 'null'), sampling(alt, 'alt')
        ROOT.SetOwnership(null_dist, False)
        ROOT.SetOwnership(alt_dist, False)
        result.SetNullDistribution(null_dist)
        result.SetAltDistribution(alt_dist)
        result.SetTestStatisticData(2.3)
        record = HypoTestData.from_result(result)
        assert record.null_size == 400
        assert record.alt_size == 400
        assert record.observed_teststat == 2.3
        assert sorted(record.expected_teststats) == [-2, -1, 0, 1, 2]
        assert record.expected_teststat(0) == pytest.approx(
            np.quantile(alt, 0.5))
        assert 0.0 <= record.observed_pvalues.pmu <= 1.0

    def test_distribution_pairs(self):
        record = HypoTestData.from_dict(record_dict())
        values, weights = record.distribution('alt')
        assert values.tolist() == [1.0, 2.0]
        assert weights.tolist() == [1.0, 1.0]
        with pytest.raises(ValueError, match="'null' or 'alt'"):
            record.distribution('observed')
