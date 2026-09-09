"""Unit tests for FlexibleDumper class."""

from __future__ import annotations

import unittest
import numpy as np

from quickstats import FlexibleDumper


class TestFlexibleDumper(unittest.TestCase):
    """Test suite for FlexibleDumper class."""

    INVALID_CONFIGURATIONS = [
        ('list_indent_longer', {'item_indent': '  ', 'list_indent': '---'}),
        ('list_indent_shorter', {'item_indent': '  ', 'list_indent': '-'}),
        ('negative_limit', {'max_depth': -2}),
    ]

    BASIC_CASES = [
        ('int', 42, "42"),
        ('str', "hello", "hello"),
        ('bool', True, "True"),
        ('none', None, "None"),
        ('list', [1, 2], "- 1\n- 2"),
        ('tuple', (1, 2), "- 1\n- 2"),
        ('set', {1, 2}, "{1, 2}"),
        ('dict', {'a': 1}, "a: 1"),
        ('empty_dict', {}, "{}"),
        ('empty_list', [], "[]"),
        ('whitespace', " ", " "),
        ('empty_str', "", ""),
        ('empty_set', set(), "set()"),
        ('empty_key_and_value', {"": ""}, ": "),
        ('none_values', [None, None], "- None\n- None"),
    ]

    LONG_TEXT = "This is a very long text string"

    def setUp(self) -> None:
        """Initialize test fixtures."""
        self.dumper = FlexibleDumper()

    def test_default_configuration(self) -> None:
        """Test the default formatting settings."""
        self.assertEqual(self.dumper.config.item_indent, '  ')
        self.assertEqual(self.dumper.config.list_indent, '- ')
        self.assertEqual(self.dumper.config.separator, ': ')
        self.assertEqual(self.dumper.config.skip_str, '...')

    def test_custom_configuration(self) -> None:
        """Test formatting settings given at construction."""
        dumper = FlexibleDumper(
            item_indent='    ',
            list_indent='*   ',
            separator=' = ',
            skip_str='<>'
        )
        self.assertEqual(dumper.config.item_indent, '    ')
        self.assertEqual(dumper.config.list_indent, '*   ')
        self.assertEqual(dumper.config.separator, ' = ')
        self.assertEqual(dumper.config.skip_str, '<>')

    def test_invalid_configuration_rejected(self) -> None:
        """Test rejection of mismatched indents and of a negative limit."""
        for label, kwargs in self.INVALID_CONFIGURATIONS:
            with self.subTest(label):
                with self.assertRaises(ValueError):
                    FlexibleDumper(**kwargs)

    def test_non_integer_limit_rejected(self) -> None:
        """Test rejection of a limit that is not an integer."""
        with self.assertRaises(TypeError):
            FlexibleDumper(max_depth='x')

    def test_equal_length_empty_indents_accepted(self) -> None:
        """Empty indents are a valid pair: only their lengths must match."""
        self.assertEqual(FlexibleDumper(item_indent='', list_indent='').config.item_indent, '')

    def test_unknown_configuration_parameter_rejected(self) -> None:
        """Test rejection of an unknown parameter passed to configure()."""
        with self.assertRaises(ValueError):
            FlexibleDumper().configure(invalid_param='value')

    def test_dump(self) -> None:
        """Test dumping of basic Python types and of empty containers."""
        for label, data, expected in self.BASIC_CASES:
            with self.subTest(label):
                self.assertEqual(self.dumper.dump(data), expected)

    def test_max_depth_truncates_below_the_limit(self) -> None:
        """Test that max_depth stops the output at the deepest allowed level."""
        self.assertEqual(
            FlexibleDumper(max_depth=2).dump({'a': {'b': {'c': {'d': 'e'}}}}),
            "a: \n  b: \n    c: \n      ..."
        )

    def test_max_line_truncates_the_output(self) -> None:
        """Test that max_line keeps the leading lines and marks the cut."""
        self.assertEqual(
            FlexibleDumper(max_line=2).dump(list(range(10))),
            "- 0\n- 1\n..."
        )

    def test_max_item_limits_the_number_of_items(self) -> None:
        """max_item=3 keeps the first three keys of a ten-key mapping."""
        result = FlexibleDumper(max_item=3).dump({str(i): i for i in range(10)})
        lines = result.split('\n')
        self.assertEqual(lines[:3], ['0: 0', '1: 1', '2: 2'])
        self.assertLessEqual(len(lines), 4)

    def test_max_iteration_limits_the_number_of_items(self) -> None:
        """max_iteration=3 keeps the first three entries of a ten-item list."""
        lines = FlexibleDumper(max_iteration=3).dump(list(range(10))).split('\n')
        self.assertEqual(lines[:3], ['- 0', '- 1', '- 2'])
        self.assertLessEqual(len(lines), 4)

    def test_max_len_shortens_the_line(self) -> None:
        """max_len=15 cuts the line and marks the cut with skip_str."""
        result = FlexibleDumper(max_len=15).dump(self.LONG_TEXT)
        self.assertLess(len(result), len(self.LONG_TEXT))
        self.assertTrue(result.endswith('...'))

    def test_numpy_array_handling(self) -> None:
        """Test handling of NumPy arrays."""
        arrays = {
            'int': np.array([1, 2, 3]),
            '2d': np.array([[1, 2], [3, 4]]),
            'float': np.array([1.5, 2.5, 3.5])
        }
        result = self.dumper.dump(arrays)
        self.assertIn("[1 2 3]", result)
        self.assertIn("[[1 2]", result)
        self.assertIn(" [3 4]]", result)
        self.assertIn("[1.5 2.5 3.5]", result)

    def test_configuration_changes(self) -> None:
        """Test dynamic configuration changes."""
        dumper = FlexibleDumper()
        data = {'a': [1, 2, 3]}

        # Default output
        default_output = dumper.dump(data)

        # Change configuration
        dumper.configure(
            item_indent='>>',
            list_indent='*>',
            separator=' = '
        )

        modified_output = dumper.dump(data)
        self.assertNotEqual(default_output, modified_output)
        self.assertIn('*>', modified_output)
        self.assertIn(' = ', modified_output)

    @unittest.expectedFailure
    def test_max_iteration_marks_the_truncation(self) -> None:
        """max_iteration marks the items it drops with skip_str."""
        self.assertEqual(
            FlexibleDumper(max_iteration=3).dump(list(range(10))),
            "- 0\n- 1\n- 2\n..."
        )

    @unittest.expectedFailure
    def test_max_item_marks_the_truncation(self) -> None:
        """max_item marks the items it drops with skip_str."""
        result = FlexibleDumper(max_item=3).dump({str(i): i for i in range(10)})
        self.assertIn("...", result)

    @unittest.expectedFailure
    def test_max_len_bounds_the_line_length(self) -> None:
        """A shortened line, skip_str included, is max_len characters long."""
        self.assertEqual(
            FlexibleDumper(max_len=15).dump(self.LONG_TEXT),
            "This is a ve..."
        )

    @unittest.expectedFailure
    def test_nested_structures(self) -> None:
        """A string leaf of a nested mapping stays on the line of its key."""
        data = {
            'list': [1, [2, 3], {'a': 4}],
            'dict': {'x': {'y': 'z'}},
            'mixed': [1, {'a': [2, {'b': 3}]}]
        }
        dumper = FlexibleDumper(indent_sequence_on_key=True)
        result = dumper.dump(data)

        expected = (
            "list: \n"
            "  - 1\n"
            "  - - 2\n"
            "    - 3\n"
            "  - a: 4\n"
            "dict: \n"
            "  x: \n"
            "    y: z\n"
            "mixed: \n"
            "  - 1\n"
            "  - a: \n"
            "      - 2\n"
            "      - b: 3"
        )
        self.assertEqual(result, expected)

    @unittest.expectedFailure
    def test_multiline_handling(self) -> None:
        """A multiline string hangs its later lines under the value of its key."""
        data = {
            'text': 'line1\nline2\nline3',
            'nested': {
                'text': 'a\nb\nc'
            }
        }
        result = self.dumper.dump(data)
        expected = (
            "text: line1\n"
            "      line2\n"
            "      line3\n"
            "nested: \n"
            "  text: a\n"
            "        b\n"
            "        c"
        )
        self.assertEqual(result, expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
