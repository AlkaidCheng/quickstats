"""Tests for the HypoTestData container."""
import numpy as np
import pytest

from quickstats.concepts import HypoTestData, HypoTestPValues

PVALUES = {'CLsplusb': 0.05, 'CLsplusbError': 0.011, 'CLb': 0.4,
           'CLbError': 0.012, 'CLs': 0.125, 'CLsError': 0.021}


def record(**overrides):
    null = np.array([0.1, 0.2, 0.3])
    alt = np.array([1.0, 2.0])
    fields = dict(
        null_teststats=null, null_weights=np.ones_like(null),
        alt_teststats=alt, alt_weights=np.ones_like(alt),
        observed_teststat=2.3,
        observed_pvalues=HypoTestPValues(**PVALUES),
        expected_teststats={0: 2.0, 1: 3.0, -1: 1.5},
        expected_pvalues=HypoTestPValues(**PVALUES),
    )
    fields.update(overrides)
    return HypoTestData(**fields)


def make_result(null=None, alt=None, observed=2.3):
    """A real RooStats hypothesis test carrying the given toy
    distributions; one passed as ``None`` is not stored at all."""
    ROOT = pytest.importorskip('ROOT')

    def sampling(values, name):
        vec = ROOT.std.vector('double')()
        for value in values:
            vec.push_back(float(value))
        dist = ROOT.RooStats.SamplingDistribution(name, name, vec)
        # the result stores raw pointers: let it delete them
        ROOT.SetOwnership(dist, False)
        return dist

    result = ROOT.RooStats.HypoTestResult('result')
    if null is not None:
        result.SetNullDistribution(sampling(null, 'null'))
    if alt is not None:
        result.SetAltDistribution(sampling(alt, 'alt'))
    result.SetTestStatisticData(observed)
    return result


class TestHypoTestPValues:

    def test_pmu_is_clsplusb_and_pb_is_one_minus_clb(self):
        pvalues = HypoTestPValues(**PVALUES)
        assert pvalues.pmu == PVALUES['CLsplusb']
        assert pvalues.pmu_error == PVALUES['CLsplusbError']
        assert pvalues.pb == pytest.approx(1 - PVALUES['CLb'])
        assert pvalues.pb_error == PVALUES['CLbError']


class TestHypoTestData:

    def test_sizes_and_observed(self):
        data = record()
        assert data.null_size == 3
        assert data.alt_size == 2
        assert data.observed_teststat == 2.3

    @pytest.mark.parametrize('overrides, exception, match', [
        pytest.param({'observed_pvalues': dict(PVALUES)}, TypeError,
                     'HypoTestPValues', id='observed-pvalues-not-a-container'),
        pytest.param({'expected_pvalues': dict(PVALUES)}, TypeError,
                     'HypoTestPValues', id='expected-pvalues-not-a-container'),
        pytest.param({'null_weights': np.ones(5)}, ValueError, 'same size',
                     id='null-weights-mismatch'),
        pytest.param({'alt_weights': np.ones(5)}, ValueError, 'same size',
                     id='alt-weights-mismatch'),
        pytest.param({'null_teststats': np.ones((2, 2)),
                      'null_weights': np.ones((2, 2))}, ValueError,
                     'one-dimensional', id='two-dimensional-distribution'),
        pytest.param({'expected_teststats': {1: 3.0}}, ValueError, 'key 0',
                     id='missing-median'),
    ])
    def test_a_refused_record(self, overrides, exception, match):
        with pytest.raises(exception, match=match):
            record(**overrides)

    def test_expected_teststat_lookup(self):
        data = record()
        assert data.expected_teststat() == 2.0
        assert data.expected_teststat(-1) == 1.5
        with pytest.raises(KeyError, match='available: -1, 0, 1'):
            data.expected_teststat(2)

    def test_max_teststat_spans_both_distributions(self):
        assert record().max_teststat == 2.0

    def test_distribution_pairs(self):
        values, weights = record().distribution('alt')
        assert values.tolist() == [1.0, 2.0]
        assert weights.tolist() == [1.0, 1.0]
        with pytest.raises(ValueError, match="'null' or 'alt'"):
            record().distribution('observed')

    def test_equality_compares_contents(self):
        data, same, other = record(), record(), record()
        other.observed_teststat = 9.9
        assert data == same
        assert data != other

    def test_slots_reject_unknown_attributes(self):
        with pytest.raises(AttributeError):
            record().observd_teststat = 1.0

    def test_from_result_reads_a_synthesized_root_result(self):
        rng = np.random.default_rng(5)
        null = rng.chisquare(1, 400)
        alt = rng.chisquare(1, 400) + 1.0
        data = HypoTestData.from_result(make_result(null=null, alt=alt))
        assert data.null_size == 400
        assert data.alt_size == 400
        assert data.observed_teststat == 2.3
        assert sorted(data.expected_teststats) == [-2, -1, 0, 1, 2]
        assert data.expected_teststat(0) == pytest.approx(
            np.quantile(alt, 0.5))
        assert 0.0 <= data.observed_pvalues.pmu <= 1.0

    @pytest.mark.parametrize('kwargs, match', [
        pytest.param({'alt': None}, 'no alternative test-statistic',
                     id='no-alt-distribution'),
        pytest.param({'null': None}, 'no null test-statistic',
                     id='no-null-distribution'),
        pytest.param({'null': None, 'alt': None},
                     'no null and no alternative', id='neither'),
    ])
    def test_from_result_refuses_a_missing_distribution(self, kwargs, match):
        """A record holds both distributions — the expected quantities are
        reduced from the alternative one — so a result missing either is
        refused instead of dereferencing a null pointer."""
        rng = np.random.default_rng(5)
        fields = {'null': rng.chisquare(1, 50),
                  'alt': rng.chisquare(1, 50) + 1.0}
        fields.update(kwargs)
        with pytest.raises(ValueError, match=match):
            HypoTestData.from_result(make_result(**fields))
