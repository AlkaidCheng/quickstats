"""Unit tests for extensions.extension_dataframe module."""

import unittest

import pandas as pd

from quickstats.extensions import ExtensionDataFrame


def sample_frame():
    """Three rows indexed by process and id, with mass and channel columns."""
    index = pd.MultiIndex.from_tuples([("ggF", 1), ("VBF", 2), ("ggF", 3)],
                                      names=["process", "id"])
    return pd.DataFrame({"mass": [125, 300, 125], "channel": ["bb", "yy", "yy"]},
                        index=index)


class TestSelectValues(unittest.TestCase):

    def test_axis_selects_on_the_columns(self):
        """With axis 'columns' or 1, the mapper selects rows by column value,
        as the columns argument does."""
        frame = ExtensionDataFrame(sample_frame())
        expected = [("ggF", 1), ("ggF", 3)]
        for axis in ("columns", 1):
            with self.subTest(axis=axis):
                result = frame.select_values({"mass": 125}, axis=axis)
                self.assertEqual(result.index.tolist(), expected)
                rejected = frame.reject_values({"mass": 125}, axis=axis)
                self.assertEqual(rejected.index.tolist(), [("VBF", 2)])

    def test_an_empty_selection_key_is_refused(self):
        frame = ExtensionDataFrame(sample_frame())
        for invert in (False, True):
            with self.subTest(invert=invert):
                with self.assertRaisesRegex(ValueError, "names no attribute"):
                    frame.select_values({(): ()}, invert=invert)


if __name__ == "__main__":
    unittest.main()
