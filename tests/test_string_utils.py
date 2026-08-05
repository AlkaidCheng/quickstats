import unittest

from quickstats.utils.string_utils import split_str


class TestSplitStr(unittest.TestCase):

    def test_plain_split(self):
        self.assertEqual(split_str('a=1, b=2', sep=','), ['a=1', 'b=2'])

    def test_paranthesis_split_with_default_maxsplit(self):
        """The default maxsplit (-1, str.split convention) must mean
        unlimited in the parenthesis-aware branch too; re.split treats a
        negative maxsplit as no splits at all."""
        self.assertEqual(
            split_str('klambda=-1.0,ktop=-5.0_5.0_1.0', sep=',', use_paranthesis=True),
            ['klambda=-1.0', 'ktop=-5.0_5.0_1.0'],
        )

    def test_paranthesis_protects_the_separator(self):
        self.assertEqual(
            split_str('a=(1,2),b=3', sep=',', use_paranthesis=True),
            ['a=(1,2)', 'b=3'],
        )

    def test_paranthesis_split_honours_an_explicit_maxsplit(self):
        self.assertEqual(
            split_str('a,b,c', sep=',', maxsplit=1, use_paranthesis=True),
            ['a', 'b,c'],
        )


if __name__ == '__main__':
    unittest.main()
