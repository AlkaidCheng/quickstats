"""Unit tests for AbstractObject class."""

from __future__ import annotations

import pickle
import unittest
from typing import Any

from quickstats.core.abstract_object import AbstractObject
from quickstats.core.logger import Logger, Verbosity
from quickstats.core.decorators import semistaticmethod


class TestObject(AbstractObject):
    """Test class extending AbstractObject."""

    __test__ = False

    def __init__(self, value: Any = None, **kwargs: Any) -> None:
        self.value = value
        super().__init__(**kwargs)

    @semistaticmethod
    def log_message(self_or_cls, message: str) -> None:
        """Log message using either instance or class stdout."""
        self_or_cls.stdout.info(message)

    @semistaticmethod
    def get_verbosity(self_or_cls) -> Verbosity:
        """Get current verbosity level."""
        return self_or_cls.stdout.verbosity


class TestAbstractObject(unittest.TestCase):
    """Test suite for AbstractObject functionality."""

    def setUp(self) -> None:
        """Initialize test fixtures."""
        # Reset class-level default for each test
        TestObject._class_stdout = Logger(Verbosity.INFO)

    def test_initialization(self) -> None:
        """An instance without a verbosity of its own is bound to the class
        logger; init_verbosity reports which of the two it uses."""
        # Default initialization
        obj = TestObject()
        self.assertEqual(obj.stdout.verbosity, Verbosity.INFO)
        self.assertIs(obj._stdout, TestObject._class_stdout)
        self.assertIsNone(obj.init_verbosity)

        # Custom verbosity
        obj = TestObject(verbosity="DEBUG")
        self.assertEqual(obj.stdout.verbosity, Verbosity.DEBUG)
        self.assertIsNot(obj._stdout, TestObject._class_stdout)
        self.assertEqual(obj.init_verbosity, Verbosity.DEBUG)

        # None verbosity
        obj = TestObject(verbosity=None)
        self.assertEqual(obj.stdout.verbosity, Verbosity.INFO)
        self.assertIs(obj._stdout, TestObject._class_stdout)

    def test_explicit_logger(self) -> None:
        """Test initialization from a logger instance."""
        logger = Logger(Verbosity.WARNING)
        obj = TestObject(logger=logger)
        self.assertIs(obj.stdout, logger)

    def test_logger_and_verbosity_together_raise(self) -> None:
        """Test rejection of a logger combined with a verbosity level."""
        with self.assertRaises(ValueError):
            TestObject(verbosity="DEBUG", logger=Logger(Verbosity.INFO))

    def test_stdout_property(self) -> None:
        """Test stdout property behavior at class and instance level."""
        # Class-level access
        self.assertEqual(TestObject.stdout.verbosity, Verbosity.INFO)

        # Instance with default
        obj1 = TestObject()
        self.assertEqual(obj1.stdout.verbosity, Verbosity.INFO)
        self.assertIs(obj1.stdout, TestObject._class_stdout)

        # Instance with custom
        obj2 = TestObject(verbosity="DEBUG")
        self.assertEqual(obj2.stdout.verbosity, Verbosity.DEBUG)
        self.assertIsNot(obj2.stdout, TestObject._class_stdout)

    def test_verbosity_inheritance(self) -> None:
        """Test verbosity inheritance from class to instance."""
        # Set class default
        TestObject.set_default_verbosity("DEBUG")

        # New instance should inherit
        obj = TestObject()
        self.assertEqual(obj.stdout.verbosity, Verbosity.DEBUG)
        self.assertTrue(obj.debug_mode)

        # Custom verbosity should override
        obj.set_verbosity("WARNING")
        self.assertEqual(obj.stdout.verbosity, Verbosity.WARNING)
        self.assertFalse(obj.debug_mode)

    def test_set_verbosity(self) -> None:
        """Test verbosity changes."""
        obj = TestObject()

        # Set custom verbosity
        obj.set_verbosity("DEBUG")
        self.assertEqual(obj.stdout.verbosity, Verbosity.DEBUG)
        self.assertIsNot(obj._stdout, TestObject._class_stdout)

        # Reset to the class logger
        obj.set_verbosity(None)
        self.assertEqual(obj.stdout.verbosity, Verbosity.INFO)
        self.assertIs(obj._stdout, TestObject._class_stdout)

        # Test invalid verbosity
        with self.assertRaises(ValueError):
            obj.set_verbosity("INVALID")

    def test_semistaticmethod(self) -> None:
        """Test stdout access with semistaticmethod."""
        # Class-level access
        TestObject.log_message("class message")
        self.assertEqual(TestObject.get_verbosity(), Verbosity.INFO)

        # Instance with default
        obj1 = TestObject()
        obj1.log_message("default message")
        self.assertEqual(obj1.get_verbosity(), Verbosity.INFO)

        # Instance with custom
        obj2 = TestObject(verbosity="DEBUG")
        obj2.log_message("debug message")
        self.assertEqual(obj2.get_verbosity(), Verbosity.DEBUG)

    def test_debug_mode(self) -> None:
        """Test debug_mode property."""
        obj = TestObject()
        self.assertFalse(obj.debug_mode)

        obj.set_verbosity("DEBUG")
        self.assertTrue(obj.debug_mode)

        obj.set_verbosity("INFO")
        self.assertFalse(obj.debug_mode)

    def test_pickling(self) -> None:
        """Test serialization and deserialization."""
        # Test with custom verbosity
        original = TestObject(value="test", verbosity="DEBUG")
        pickled = pickle.dumps(original)
        unpickled = pickle.loads(pickled)

        self.assertEqual(unpickled.value, "test")
        self.assertEqual(unpickled.stdout.verbosity, Verbosity.DEBUG)
        self.assertEqual(unpickled.init_verbosity, Verbosity.DEBUG)

        # Test with default verbosity
        original = TestObject(value="test")
        pickled = pickle.dumps(original)
        unpickled = pickle.loads(pickled)

        self.assertEqual(unpickled.value, "test")
        self.assertEqual(unpickled.stdout.verbosity, Verbosity.INFO)

    def test_class_default_changes(self) -> None:
        """set_default_verbosity replaces the class logger, so it reaches new
        instances only; instances already bound keep the logger they hold."""
        # Create instances
        default_obj = TestObject()
        custom_obj = TestObject(verbosity="WARNING")

        # Change class default
        TestObject.set_default_verbosity("DEBUG")

        # Reaches the class and every instance created afterwards
        self.assertEqual(TestObject.stdout.verbosity, Verbosity.DEBUG)
        self.assertEqual(TestObject().stdout.verbosity, Verbosity.DEBUG)

        # Leaves the loggers the existing instances hold untouched
        self.assertEqual(default_obj.stdout.verbosity, Verbosity.INFO)
        self.assertEqual(custom_obj.stdout.verbosity, Verbosity.WARNING)

    INVALID_VERBOSITIES = [('unknown_name', "INVALID"), ('unknown_level', -1)]

    def test_invalid_verbosity_rejected(self) -> None:
        """Test rejection of unusable verbosity levels."""
        obj = TestObject()
        for label, value in self.INVALID_VERBOSITIES:
            with self.subTest(label):
                with self.assertRaises(ValueError):
                    obj.set_verbosity(value)


if __name__ == '__main__':
    unittest.main(verbosity=2)
