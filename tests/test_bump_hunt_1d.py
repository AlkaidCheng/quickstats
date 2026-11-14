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


def make_hunter():
    return BumpHunt1D(bins=20, scan_range=(0, 40), npseudo=20, seed=1,
                      parallel=0, verbosity='WARNING')


class TestBumpScan(unittest.TestCase):

    def test_reference_weights_scale_the_reference(self):
        """Weights of 2 per reference event scan as the reference listed twice."""
        data, ref = sample_events()
        weighted = make_hunter().bump_scan(data, ref, weights=np.full(ref.size, 2.0))
        doubled = make_hunter().bump_scan(data, np.concatenate([ref, ref]))
        np.testing.assert_allclose(weighted.results['nll'], doubled.results['nll'])
        np.testing.assert_array_equal(weighted.bump_edge, doubled.bump_edge)


if __name__ == "__main__":
    unittest.main()
