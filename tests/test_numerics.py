"""Unit tests for quickstats.maths.numerics."""
import numpy as np

from quickstats.maths.numerics import reorder_arrays


class TestReorderArrays:

    def test_descending_by_the_first_array(self):
        keys = np.array([1.0, 3.0, 2.0])
        labels = np.array(['a', 'c', 'b'])
        reorder_arrays(keys, labels)
        np.testing.assert_array_equal(keys, [3.0, 2.0, 1.0])
        np.testing.assert_array_equal(labels, ['c', 'b', 'a'])
        names = np.array([b'b', b'c', b'a'])
        reorder_arrays(names)
        np.testing.assert_array_equal(names, [b'c', b'b', b'a'])
