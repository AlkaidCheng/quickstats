"""Unit tests for core.versions module."""

import unittest

import numpy as np

from quickstats.core.versions import ROOTVersion, Version, VersionInfo

class TestVersion(unittest.TestCase):

    STRING_CASES = [
        ('major_minor_micro', "1.2.3", (1, 2, 3, "", "")),
        ('major_minor', "1.2", (1, 2, 0, "", "")),
        ('prerelease', "1.2.3-rc.1", (1, 2, 3, "rc.1", "")),
        ('build', "1.2.3+b5", (1, 2, 3, "", "b5")),
        ('prerelease_and_build', "1.2.3-alpha.1+build5", (1, 2, 3, "alpha.1", "build5")),
    ]

    INVALID_STRINGS = [
        ('four_components', "1.2.3.4"),
        ('non_numeric_micro', "1.2.a"),
        ('empty', ""),
    ]

    TUPLE_CASES = [
        ('major_minor', (1, 2), (1, 2, 0, "", "")),
        ('major_minor_micro', (1, 2, 3), (1, 2, 3, "", "")),
        ('micro_omitted_prerelease_third', (1, 2, 'a'), (1, 2, 0, "a", "")),
        ('four_elements', (1, 2, 3, 'rc1'), (1, 2, 3, "rc1", "")),
        ('five_elements', (1, 2, 3, 'rc1', 'b5'), (1, 2, 3, "rc1", "b5")),
    ]

    INVALID_TUPLES = [
        ('non_string_prerelease', (1, 2, 3, 4)),
        ('too_short', (1,)),
        ('too_long', (1, 2, 3, 'a', 'b', 'c')),
    ]

    REPR_CASES = [
        ('major_minor_micro', "1.2.3", "Version(1, 2, 3)", "1.2.3"),
        ('major_minor', "1.2", "Version(1, 2)", "1.2"),
        ('prerelease', "1.2.3-rc1", "Version(1, 2, 3, 'rc1')", "1.2.3-rc1"),
    ]

    def test_init_with_string(self):
        for label, text, expected in self.STRING_CASES:
            with self.subTest(label):
                self.assertEqual(Version(text).to_tuple(), expected)

    def test_invalid_string_raises(self):
        for label, text in self.INVALID_STRINGS:
            with self.subTest(label):
                with self.assertRaises(ValueError):
                    Version(text)

    def test_init_with_tuple(self):
        """A version tuple carries two to five elements; a string in the third
        position is read as the pre-release identifier."""
        for label, value, expected in self.TUPLE_CASES:
            with self.subTest(label):
                self.assertEqual(Version(value).to_tuple(), expected)

    def test_invalid_tuple_raises(self):
        for label, value in self.INVALID_TUPLES:
            with self.subTest(label):
                with self.assertRaises(ValueError):
                    Version(value)

    def test_comparisons(self):
        v1 = Version("1.2.3")
        v2 = Version("1.2.4")
        v3 = Version("1.3.0")
        v4 = Version((1, 2, 3))

        self.assertTrue(v1 == v4)
        self.assertTrue(v1 != v2)
        self.assertTrue(v1 < v2)
        self.assertTrue(v2 > v1)
        self.assertTrue(v3 >= v2)
        self.assertTrue(v1 <= v4)

        self.assertTrue(v1 == "1.2.3")
        self.assertTrue(v1 != "1.2.4")
        self.assertTrue(v1 < "1.2.4")
        self.assertTrue(v2 > "1.2.3")
        self.assertTrue(v3 >= "1.2.4")
        self.assertTrue(v1 <= "1.2.3")

        self.assertTrue(v1 == (1, 2, 3))
        self.assertTrue(v1 != (1, 2, 4))
        self.assertTrue(v1 < (1, 2, 4))
        self.assertTrue(v2 > (1, 2, 3))
        self.assertTrue(v3 >= (1, 2, 4))
        self.assertTrue(v1 <= (1, 2, 3))

    def test_str_and_repr(self):
        for label, text, expected_repr, expected_str in self.REPR_CASES:
            with self.subTest(label):
                self.assertEqual(repr(Version(text)), expected_repr)
                self.assertEqual(str(Version(text)), expected_str)

    def test_a_release_outranks_its_prerelease(self):
        self.assertTrue(Version("1.2.3") > Version("1.2.3-rc1"))
        self.assertTrue(Version("1.2.3-rc1") < Version("1.2.3"))

    def test_a_build_is_not_a_prerelease(self):
        """A build tag and a pre-release tag of the same text give different
        versions, and str spells the difference."""
        self.assertEqual(str(Version("1.2.3+b5")), "1.2.3+b5")
        self.assertEqual(str(Version("1.2.3-b5")), "1.2.3-b5")
        self.assertNotEqual(Version("1.2.3+b5"), Version("1.2.3-b5"))

    @unittest.expectedFailure
    def test_a_build_only_version_reprs_distinguishably(self):
        """A build-only version reprs apart from the pre-release of the same text."""
        self.assertEqual(repr(Version("1.2.3+b5")), "Version(1, 2, 3, '', 'b5')")

    def test_build_metadata_is_ignored_by_equality(self):
        self.assertEqual(Version("1.2.3+a"), Version("1.2.3+b"))
        self.assertEqual(hash(Version("1.2.3+a")), hash(Version("1.2.3+b")))

    def test_cast_rejects_an_unrelated_object(self):
        with self.assertRaises(TypeError):
            Version.cast(object())

class TestVersionInfo(unittest.TestCase):

    def test_defaults(self):
        self.assertEqual(VersionInfo(1, 2).to_tuple(), (1, 2, 0, "", ""))

    def test_negative_component_rejected(self):
        with self.assertRaises(ValueError):
            VersionInfo(1, -2)

class TestROOTVersion(unittest.TestCase):

    PARSE_CASES = [
        ('integer', 63002, (6, 30, 2, "", "")),
        ('numpy_integer', np.int64(63002), (6, 30, 2, "", "")),
        ('slash_string', "6.30/02", (6, 30, 2, "", "")),
        ('dotted_string', "6.30.02", (6, 30, 2, "", "")),
        ('tuple', (6, 30, 2), (6, 30, 2, "", "")),
    ]

    def test_parse(self):
        for label, value, expected in self.PARSE_CASES:
            with self.subTest(label):
                self.assertEqual(ROOTVersion(value).to_tuple(), expected)

    def test_str_uses_the_root_convention(self):
        self.assertEqual(str(ROOTVersion(63002)), "6.30/02")

    def test_to_int(self):
        self.assertEqual(ROOTVersion(63002).to_int(), 63002)
        self.assertEqual(ROOTVersion((6, 40, 0)).to_int(), 64000)

    def test_to_int_rejects_out_of_range_components(self):
        with self.assertRaises(ValueError):
            ROOTVersion((6, 300, 2)).to_int()

    def test_short_integer_rejected(self):
        with self.assertRaises(ValueError):
            ROOTVersion(9999)

class TestPrereleaseOrdering(unittest.TestCase):
    """Ordering between two pre-release versions."""

    @unittest.expectedFailure
    def test_prereleases_order_by_identifier(self):
        """Pre-release identifiers order alphabetically: alpha precedes beta."""
        self.assertTrue(Version("1.2.3-alpha") < Version("1.2.3-beta"))

    @unittest.expectedFailure
    def test_numeric_prerelease_precedes_alphanumeric(self):
        """A numeric pre-release identifier ranks below an alphanumeric one."""
        self.assertTrue(Version("1.2.3-1") < Version("1.2.3-alpha"))

if __name__ == "__main__":
    unittest.main()
