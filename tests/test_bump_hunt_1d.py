"""Unit tests for algorithms.bump_hunt.bump_hunt_1d module."""

import unittest

import numpy as np

from quickstats.algorithms.bump_hunt.bump_hunt_1d import BumpHunt1D


def sample_events():
    """A falling reference and data with a bump near 15."""
    rng = np.random.default_rng(1)
    ref = rng.exponential(10, 1000)
    data = np.concatenate([rng.exponential(10, 2000), rng.normal(15, 1, 150)])
    return data, ref


def make_hunter(**options):
    options = {'bins': 20, 'scan_range': (0, 40), **options}
    return BumpHunt1D(npseudo=20, seed=1, parallel=0, verbosity='WARNING', **options)


def bump_counts():
    """Counts in 20 unit bins: 100 per bin, with an excess of 60 in bins 10 and 11."""
    data = np.full(20, 100)
    data[10:12] += 60
    return data


def scan_counts(data, ref, do_pseudo=False, **options):
    options = {'bins': 20, 'scan_range': (0, 20), 'width_min': 1, 'width_max': 4, **options}
    hunter = BumpHunt1D(npseudo=10, seed=1, parallel=0, verbosity='WARNING', **options)
    return hunter.bump_scan(data, ref, binned=True, do_pseudo=do_pseudo)


class TestBumpScan(unittest.TestCase):

    def test_reference_weights_scale_the_reference(self):
        """Weights of 2 per reference event scan as the reference listed twice."""
        data, ref = sample_events()
        weighted = make_hunter().bump_scan(data, ref, weights=np.full(ref.size, 2.0))
        doubled = make_hunter().bump_scan(data, np.concatenate([ref, ref]))
        np.testing.assert_allclose(weighted.results['nll'], doubled.results['nll'])
        np.testing.assert_array_equal(weighted.bump_edge, doubled.bump_edge)

    def test_histogram_input_scans_as_the_events(self):
        """With binned=True the counts scan as the events they histogram, with
        the edges from bins alone or from bins and scan_range."""
        data, ref = sample_events()
        edges = np.linspace(0, 40, 21)
        data_hist = np.histogram(data, edges)[0]
        ref_hist = np.histogram(ref, edges)[0]
        unbinned = make_hunter().bump_scan(data, ref)
        for options in ({}, {'bins': edges, 'scan_range': None}):
            with self.subTest(options=options):
                binned = make_hunter(**options).bump_scan(data_hist, ref_hist, binned=True)
                np.testing.assert_allclose(binned.results['nll'], unbinned.results['nll'])
                np.testing.assert_array_equal(binned.bump_edge, unbinned.bump_edge)
                np.testing.assert_array_equal(binned.binnings[0].bin_edges, edges)

    def test_histogram_input_must_match_the_binning(self):
        data, ref = sample_events()
        edges = np.linspace(0, 40, 11)
        data_hist = np.histogram(data, edges)[0]
        ref_hist = np.histogram(ref, edges)[0]
        with self.assertRaisesRegex(ValueError, "binning has 20 bins"):
            make_hunter().bump_scan(data_hist, ref_hist, binned=True)


class TestBumpLocation(unittest.TestCase):

    def test_bump_edges_when_the_scan_starts_past_the_first_bin(self):
        """The bump edges are those of the excess when windows are shifted by
        more than one bin or the reference starts with empty bins."""
        data = bump_counts()
        ref = np.full(20, 100)
        empty_start = ref.copy()
        empty_start[:3] = 0
        for label, ref_counts, options in (('scan_step', ref, {'scan_step': 2}),
                                           ('empty start', empty_start, {})):
            with self.subTest(label):
                output = scan_counts(data, ref_counts, **options)
                np.testing.assert_array_equal(output.bump_edge, [10, 12])


class TestSidebandNormalization(unittest.TestCase):
    """A reference at half the data normalization, scaled to the data outside
    the scan window."""

    def test_reference_is_scaled_to_the_sidebands(self):
        data = bump_counts()
        sideband = scan_counts(data, np.full(20, 50), use_sideband=True, sideband_width=2)
        doubled = scan_counts(data, np.full(20, 100))
        np.testing.assert_array_equal(sideband.bump_edge, [10, 12])
        self.assertEqual(sideband.results['norm_scale'][0], 2.0)
        self.assertEqual(sideband.results['min_pval'][0], doubled.results['min_pval'][0])

    def test_underflowing_pvalues_are_floored(self):
        data = np.full(20, 100)
        data[10:12] += 3000
        output = scan_counts(data, np.full(20, 100), use_sideband=True, sideband_width=2)
        self.assertEqual(output.results['min_pval'][0], 1e-300)

    def test_bin_significance_uses_the_data_scale(self):
        data = bump_counts()
        sideband = scan_counts(data, np.full(20, 50), do_pseudo=True,
                               use_sideband=True, sideband_width=2)
        doubled = scan_counts(data, np.full(20, 100), do_pseudo=True)
        np.testing.assert_allclose(sideband.get_bin_by_bin_significance(),
                                   doubled.get_bin_by_bin_significance())


if __name__ == "__main__":
    unittest.main()
