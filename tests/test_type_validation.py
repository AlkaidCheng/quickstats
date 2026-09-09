"""Unit tests for type validation module."""

from __future__ import annotations

import unittest
from typing import (
    Union, Optional, Any, Literal
)

from quickstats.core.type_validation import (
    ValidatorFactory,
    check_type,
    get_type_hint_str,
    ValidationError
)


class TestCheckType(unittest.TestCase):
    """Test suite for value validation against a type hint."""

    CASES = [
        ('int', 42, int, True),
        ('str', 'hello', str, True),
        ('float', 3.14, float, True),
        ('bool', True, bool, True),
        ('int_as_str', 42, str, False),
        ('str_as_int', '42', int, False),
        ('float_as_int', 3.14, int, False),
        ('list_of_int', [1, 2, 3], list[int], True),
        ('list_of_mixed', [1, '2', 3], list[int], False),
        ('dict_str_int', {'a': 1, 'b': 2}, dict[str, int], True),
        ('dict_wrong_value', {'a': '1'}, dict[str, int], False),
        ('set_of_int', {1, 2, 3}, set[int], True),
        ('set_of_mixed', {1, '2'}, set[int], False),
        ('list_is_not_set', [1, 2, 3], set[int], False),
        ('frozenset_of_int', frozenset({1, 2}), frozenset[int], True),
        ('heterogeneous_tuple', (1, '2', 3.0), tuple[int, str, float], True),
        ('variadic_tuple', (1, 2), tuple[int, ...], True),
        ('optional_none', None, Optional[int], True),
        ('optional_value', 42, Optional[int], True),
        ('optional_wrong', 'hello', Optional[int], False),
        ('optional_list_none', None, Optional[list[int]], True),
        ('optional_list_value', [1, 2, 3], Optional[list[int]], True),
        ('optional_list_wrong', [1, '2'], Optional[list[int]], False),
        ('union_int', 42, Union[int, str], True),
        ('union_str', 'hello', Union[int, str], True),
        ('union_wrong', 3.14, Union[int, str], False),
        ('union_container_list', [1, 2], Union[list[int], dict[str, int]], True),
        ('union_container_dict', {'a': 1}, Union[list[int], dict[str, int]], True),
        ('union_container_wrong', {1: 'a'}, Union[list[int], dict[str, int]], False),
        ('nested_dict_list', {'a': [1, 2], 'b': [3, 4]}, dict[str, list[int]], True),
        ('nested_dict_list_wrong', {'a': [1, '2']}, dict[str, list[int]], False),
        ('nested_list_list', [[1, 2], [3, 4]], list[list[int]], True),
        ('nested_dict_dict_list', {'a': {'b': [1, 2]}}, dict[str, dict[str, list[int]]], True),
        ('any_int', 42, Any, True),
        ('any_str', 'hello', Any, True),
        ('any_list', [1, 2], Any, True),
        ('any_dict', {'a': 1}, Any, True),
        ('any_set', {1, 2}, Any, True),
        ('any_tuple', (1, 2), Any, True),
        ('any_none', None, Any, True),
        ('literal_member', 'a', Literal['a', 'b'], True),
        ('literal_non_member', 'c', Literal['a', 'b'], False),
        ('literal_int_member', 2, Literal[1, 2, 3], True),
        ('literal_mixed_none', None, Literal['a', None], True),
        ('literal_in_container', ['a', 'b'], list[Literal['a', 'b']], True),
        ('literal_in_container_wrong', ['a', 'c'], list[Literal['a', 'b']], False),
    ]

    def test_check_type(self) -> None:
        """Test validation of basic, container, optional, union, nested,
        Any and Literal type hints."""
        for label, value, type_hint, expected in self.CASES:
            with self.subTest(label):
                self.assertEqual(check_type(value, type_hint), expected)

    def test_validation_errors(self) -> None:
        """Test error handling during validation."""
        with self.assertRaises(ValidationError):
            check_type("hello", int, raise_error=True)

        with self.assertRaises(ValidationError):
            check_type([1, "2"], list[int], raise_error=True)

        # Test error message content
        try:
            check_type(42, str, raise_error=True)
        except ValidationError as e:
            self.assertIn("str", str(e))
            self.assertIn("int", str(e))


class TestGetTypeHintStr(unittest.TestCase):
    """Test suite for the human-readable rendering of type hints."""

    CASES = [
        ('int', int, 'int'),
        ('list', list[int], 'List[int]'),
        ('dict', dict[str, int], 'Dict[str, int]'),
        ('set', set[int], 'Set[int]'),
        ('optional', Optional[int], 'Optional[int]'),
        ('union', Union[int, str], 'int | str'),
        ('nested', list[dict[str, int]], 'List[Dict[str, int]]'),
        ('variadic_tuple', tuple[int, ...], 'Tuple[int, ...]'),
    ]

    def test_get_type_hint_str(self) -> None:
        """Test string representation of type hints."""
        for label, type_hint, expected in self.CASES:
            with self.subTest(label):
                self.assertEqual(get_type_hint_str(type_hint), expected)

    @unittest.expectedFailure
    def test_literal_renders_its_values(self) -> None:
        """A Literal renders its values comma-separated, as every other generic does."""
        self.assertEqual(get_type_hint_str(Literal['a', 'b']), "Literal['a', 'b']")


class TestPEP604Unions(unittest.TestCase):
    """Test suite for the `X | Y` union spelling."""

    def test_pep604_unions(self) -> None:
        """PEP 604 `X | Y` unions validate and render like typing.Union / Optional."""
        # validation
        self.assertTrue(check_type(None, str | None))
        self.assertTrue(check_type("x", str | None))
        self.assertFalse(check_type(5, str | None))
        self.assertTrue(check_type(5, int | str))
        self.assertTrue(check_type(5, float | int))
        self.assertFalse(check_type([], int | str))
        # nested inside a container (the config_templates.py `list[float | int]` case)
        self.assertTrue(check_type([1.0, 2], list[float | int]))
        self.assertFalse(check_type(["a"], list[float | int]))
        # equivalence with the typing spelling
        self.assertEqual(check_type(None, str | None), check_type(None, Optional[str]))
        self.assertEqual(check_type(5, int | str), check_type(5, Union[int, str]))
        # rendering matches the typing spelling
        self.assertEqual(get_type_hint_str(str | None), get_type_hint_str(Optional[str]))
        self.assertEqual(get_type_hint_str(int | str), get_type_hint_str(Union[int, str]))
        self.assertEqual(get_type_hint_str(str | None), "Optional[str]")
        self.assertEqual(get_type_hint_str(int | str), "int | str")


class TestValidatorFactory(unittest.TestCase):
    """Test suite for the validator factory."""

    def test_validator_factory_cache(self) -> None:
        """Test caching behavior of ValidatorFactory."""
        # Get validators for same type multiple times
        validator1 = ValidatorFactory.get_validator(list[int])
        validator2 = ValidatorFactory.get_validator(list[int])

        # Should return same cached validator
        self.assertIs(validator1, validator2)

        # Test with different types
        validator3 = ValidatorFactory.get_validator(dict[str, int])
        self.assertIsNot(validator1, validator3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
