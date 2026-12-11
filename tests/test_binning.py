import unittest
from copy import copy, deepcopy

import numpy as np

from quickstats.concepts import Binning
from quickstats.concepts.binning import BinningError

class TestBinning(unittest.TestCase):

    def test_binning_with_array(self):
        bins = [0, 1, 2, 3, 4]
        binning = Binning(bins)
        np.testing.assert_array_equal(binning.bin_edges, bins)
        np.testing.assert_array_equal(binning.bin_centers, [0.5, 1.5, 2.5, 3.5])
        np.testing.assert_array_equal(binning.bin_widths, [1, 1, 1, 1])
        self.assertEqual(binning.nbins, 4)
        self.assertTrue(binning.is_uniform())

    def test_binning_with_number(self):
        bins = 4
        bin_range = (0, 4)
        binning = Binning(bins, bin_range)
        np.testing.assert_array_equal(binning.bin_edges, [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(binning.bin_centers, [0.5, 1.5, 2.5, 3.5])
        np.testing.assert_array_equal(binning.bin_widths, [1, 1, 1, 1])
        self.assertEqual(binning.nbins, 4)
        self.assertTrue(binning.is_uniform())

    def test_non_uniform_binning(self):
        bins = [0, 1, 3, 4]
        binning = Binning(bins)
        np.testing.assert_array_equal(binning.bin_edges, bins)
        np.testing.assert_array_equal(binning.bin_centers, [0.5, 2, 3.5])
        np.testing.assert_array_equal(binning.bin_widths, [1, 2, 1])
        self.assertEqual(binning.nbins, 3)
        self.assertFalse(binning.is_uniform())

    INVALID_CASES = [
        ('too_few_edges', ([0],), {}),
        ('zero_bin_count', (0,), {'bin_range': (0, 4)}),
        ('missing_bin_range', (4,), {}),
        ('inverted_bin_range', (4,), {'bin_range': (4, 0)}),
        ('non_increasing_edges', ([0, 2, 1],), {}),
    ]

    def test_invalid_specifications_raise_binning_error(self):
        """Every construction failure is reported as a BinningError."""
        for label, args, kwargs in self.INVALID_CASES:
            with self.subTest(label):
                with self.assertRaises(BinningError):
                    Binning(*args, **kwargs)

    def test_bin_range_is_the_outer_edges(self):
        self.assertEqual(Binning([0, 1, 3, 4]).bin_range, (0, 4))

    def test_is_well_defined(self):
        self.assertTrue(Binning(4, (0, 4)).is_well_defined())
        self.assertFalse(Binning(4, (-np.inf, np.inf)).is_well_defined())

    def test_overlapped_edges_full_overlap(self):
        edges = np.linspace(0, 10, 11)
        np.testing.assert_array_equal(
            Binning(edges).overlapped_edges(Binning(edges)), np.arange(11)
        )

    def test_overlapped_edges_partial_overlap(self):
        binning = Binning(np.linspace(0, 10, 11))
        other = Binning(np.linspace(5, 15, 11))
        np.testing.assert_array_equal(
            binning.overlapped_edges(other), [5, 6, 7, 8, 9, 10]
        )

    def test_overlapped_edges_no_overlap(self):
        binning = Binning(np.linspace(0, 10, 11))
        other = Binning(np.linspace(20, 30, 11))
        self.assertEqual(len(binning.overlapped_edges(other)), 0)

    COMPATIBILITY_CASES = [
        ('identical', np.linspace(0, 10, 11), np.linspace(0, 10, 11), True),
        ('coarse_into_fine', np.linspace(0, 10, 6), np.linspace(0, 10, 11), True),
        ('fine_into_coarse', np.linspace(0, 10, 11), np.linspace(0, 10, 6), False),
        ('offset', np.linspace(0, 10, 11), np.linspace(1, 11, 11), False),
    ]

    def test_is_compatible(self):
        """Compatibility is one-sided: every edge of the binning must appear
        in the other one."""
        for label, edges, other_edges, expected in self.COMPATIBILITY_CASES:
            with self.subTest(label):
                self.assertEqual(
                    Binning(edges).is_compatible(Binning(other_edges)), expected
                )

    def test_is_compatible_accepts_an_array(self):
        edges = np.linspace(0, 10, 11)
        self.assertTrue(Binning(np.linspace(0, 10, 6)).is_compatible(edges))

    def test_equality_and_copy(self):
        binning = Binning([0, 1, 3, 4])
        self.assertEqual(binning, Binning([0, 1, 3, 4]))
        self.assertNotEqual(binning, Binning([0, 1, 2, 4]))
        self.assertEqual(copy(binning), binning)
        self.assertEqual(deepcopy(binning), binning)

if __name__ == '__main__':
    unittest.main()


class TestBinningCreate(unittest.TestCase):

    def test_create_returns_a_binning_unchanged(self):
        binning = Binning([0, 1, 3])
        self.assertIs(Binning.create(binning), binning)

    def test_create_reads_edges_or_a_number_of_bins(self):
        np.testing.assert_array_equal(Binning.create((0, 1, 3)).bin_edges, [0, 1, 3])
        np.testing.assert_array_equal(
            Binning.create(np.int64(2), bin_range=(0, 4)).bin_edges, [0, 2, 4]
        )

    def test_one_specification_is_used_for_every_axis(self):
        specs = ([0, 1, 3], (0, 1, 3), np.array([0, 1, 3]), Binning([0, 1, 3]),
                 [Binning([0, 1, 3])])
        for spec in specs:
            with self.subTest(spec=spec):
                binnings = Binning.create_many(spec, ndim=2)
                self.assertEqual([binning.nbins for binning in binnings], [2, 2])

    def test_a_sequence_gives_one_binning_per_axis(self):
        binnings = Binning.create_many(
            [[0, 1, 3], (0, 5, 10, 20), 4], ndim=3, bin_ranges=[None, None, (0, 2)]
        )
        self.assertEqual([binning.nbins for binning in binnings], [2, 3, 4])

    def test_a_sequence_of_the_wrong_length_is_refused(self):
        with self.assertRaisesRegex(ValueError, "one binning per axis"):
            Binning.create_many([[0, 1], [0, 1], [0, 1]], ndim=2)
