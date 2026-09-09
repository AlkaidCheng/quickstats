"""Unit tests for core.enums module."""

import unittest
from quickstats.core.enums import (
    CaseInsensitiveStrEnum,
    GeneralEnum,
    DescriptiveEnum
)

class TestCaseInsensitiveStrEnum(unittest.TestCase):
    """Test CaseInsensitiveStrEnum functionality."""

    def setUp(self):
        class Format(CaseInsensitiveStrEnum):
            JSON = "json"
            XML = "xml"
        self.Format = Format

    def test_case_insensitive_match(self):
        """A member is matched whatever the case of the given string."""
        cases = [
            ("upper", "JSON"),
            ("lower", "json"),
            ("mixed", "JsOn"),
        ]
        for label, value in cases:
            with self.subTest(label):
                self.assertEqual(self.Format(value), self.Format.JSON)

    def test_invalid_value(self):
        """Test handling of invalid values."""
        with self.assertRaises(ValueError):
            self.Format("INVALID")
        self.assertIsNone(self.Format._missing_(123))

class TestGeneralEnum(unittest.TestCase):
    """Test GeneralEnum functionality."""

    def setUp(self):
        class Status(GeneralEnum):
            ACTIVE = 1
            INACTIVE = 2
            __aliases__ = {
                "enabled": "active",
                "disabled": "inactive"
            }
        self.Status = Status

    def test_parse(self):
        """parse accepts a member name in any case, a value, an alias, a member or None."""
        cases = [
            ("lowercase_name", "active", self.Status.ACTIVE),
            ("uppercase_name", "ACTIVE", self.Status.ACTIVE),
            ("value", 1, self.Status.ACTIVE),
            ("alias", "enabled", self.Status.ACTIVE),
            ("other_alias", "disabled", self.Status.INACTIVE),
            ("none", None, None),
            ("member", self.Status.ACTIVE, self.Status.ACTIVE),
        ]
        for label, value, expected in cases:
            with self.subTest(label):
                self.assertEqual(self.Status.parse(value), expected)

    def test_parse_rejects(self):
        """An unknown name or value is a ValueError."""
        cases = [
            ("unknown_name", "INVALID"),
            ("unknown_value", 999),
        ]
        for label, value in cases:
            with self.subTest(label):
                with self.assertRaises(ValueError):
                    self.Status.parse(value)

    def test_equality(self):
        """A member compares equal to its own name and value only."""
        cases = [
            ("name", "active", True),
            ("value", 1, True),
            ("other_name", "inactive", False),
            ("other_value", 2, False),
        ]
        for label, other, expected in cases:
            with self.subTest(label):
                self.assertEqual(self.Status.ACTIVE == other, expected)

    def test_has_member(self):
        """has_member is case-insensitive and false for an unknown name."""
        cases = [
            ("lowercase", "active", True),
            ("uppercase", "ACTIVE", True),
            ("unknown", "invalid", False),
        ]
        for label, name, expected in cases:
            with self.subTest(label):
                self.assertEqual(self.Status.has_member(name), expected)

    def test_mapping_methods(self):
        """Test mapping utility methods."""
        self.assertEqual(
            set(self.Status.get_members()),
            {"active", "inactive"}
        )
        self.assertEqual(
            self.Status.get_values_map(),
            {1: self.Status.ACTIVE, 2: self.Status.INACTIVE}
        )
        self.assertEqual(
            self.Status.get_aliases_map(),
            {"enabled": "active", "disabled": "inactive"}
        )

    def test_get_members_map(self):
        """get_members_map keys the members by their lowercase name."""
        self.assertEqual(
            self.Status.get_members_map(),
            {"active": self.Status.ACTIVE, "inactive": self.Status.INACTIVE}
        )

    def test_get_member_by_attribute(self):
        """A member is retrievable by any of its attribute values."""
        class Level(DescriptiveEnum):
            HIGH = (1, "High priority")
            LOW = (3, "Low priority")

        self.assertIs(
            Level.get_member_by_attribute("description", "Low priority"),
            Level.LOW
        )
        self.assertIsNone(Level.get_member_by_attribute("description", "absent"))

class TestDescriptiveEnum(unittest.TestCase):
    """Test DescriptiveEnum functionality."""

    def setUp(self):
        class Level(DescriptiveEnum):
            HIGH = (1, "High priority")
            MEDIUM = (2, "Medium priority")
            LOW = (3, "Low priority")
        self.Level = Level

    def test_descriptions(self):
        """Every member carries the description given with its value."""
        cases = [
            ("high", self.Level.HIGH, "High priority"),
            ("medium", self.Level.MEDIUM, "Medium priority"),
            ("low", self.Level.LOW, "Low priority"),
        ]
        for label, member, expected in cases:
            with self.subTest(label):
                self.assertEqual(member.description, expected)

    def test_parse_with_description(self):
        """Test parsing with description preservation."""
        level = self.Level.parse("HIGH")
        self.assertEqual(level.description, "High priority")
        self.assertEqual(level.value, 1)

    def test_invalid_with_descriptions(self):
        """Test error messages include descriptions."""
        with self.assertRaises(ValueError) as cm:
            self.Level.parse("INVALID")
        error_msg = str(cm.exception)
        self.assertIn("High priority", error_msg)
        self.assertIn("Medium priority", error_msg)
        self.assertIn("Low priority", error_msg)

if __name__ == '__main__':
    unittest.main()
