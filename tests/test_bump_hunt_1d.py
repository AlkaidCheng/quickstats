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


if __name__ == "__main__":
    unittest.main()
