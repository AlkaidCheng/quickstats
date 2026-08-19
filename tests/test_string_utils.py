import unittest

from quickstats.utils.string_utils import (
    PartialFormatter,
    PartialPercentFormatter,
    PlainStr,
    extract_variable_names,
    format_aligned_dict,
    format_delimited_dict,
    get_field_names,
    indent_str,
    parse_as_dict,
    parse_format_str_with_regex,
    pascal_to_words,
    remove_cpp_type_casts,
    remove_format_spec,
    remove_neg_zero,
    remove_newline,
    remove_whitespace,
    replace_with_mapping,
    split_lines,
    split_str,
    str_to_bool,
    unique_string,
    wrap_text,
)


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

    def test_default_sep_splits_on_whitespace(self):
        self.assertEqual(split_str('a  b\tc\nd'), ['a', 'b', 'c', 'd'])

    def test_maxsplit_with_plain_split(self):
        self.assertEqual(split_str('a,b,c', sep=',', maxsplit=1), ['a', 'b,c'])

    def test_strip_disabled_keeps_surrounding_whitespace(self):
        self.assertEqual(split_str('a , b', sep=',', strip=False), ['a ', ' b'])

    def test_remove_empty_drops_empty_tokens(self):
        self.assertEqual(split_str('a,,b,', sep=',', remove_empty=True), ['a', 'b'])

    def test_empty_tokens_kept_by_default(self):
        self.assertEqual(split_str('a,,b', sep=','), ['a', '', 'b'])

    def test_cast_applied_to_nonempty_tokens_only(self):
        self.assertEqual(split_str('1,,2', sep=',', cast=int), [1, '', 2])

    def test_empty_value_replaces_empty_tokens(self):
        self.assertEqual(
            split_str('1,,2', sep=',', cast=int, empty_value=None),
            [1, None, 2],
        )

    def test_paranthesis_without_sep_raises(self):
        with self.assertRaises(ValueError):
            split_str('a,b', use_paranthesis=True)


class TestSplitLines(unittest.TestCase):

    def test_basic_split(self):
        self.assertEqual(split_lines('a\nb\nc'), ['a', 'b', 'c'])

    def test_comments_are_stripped(self):
        """Text after the comment string is removed; the text before it is
        kept as-is, including trailing whitespace."""
        self.assertEqual(split_lines('a # note\nb'), ['a ', 'b'])

    def test_full_comment_line_is_removed_as_blank(self):
        self.assertEqual(split_lines('# only a comment\nvalue'), ['value'])

    def test_comment_string_none_keeps_comments(self):
        self.assertEqual(
            split_lines('a # note\nb', comment_string=None),
            ['a # note', 'b'],
        )

    def test_remove_blank_false_keeps_blank_lines(self):
        self.assertEqual(
            split_lines('a\n\nb', remove_blank=False),
            ['a', '', 'b'],
        )

    def test_with_line_number_returns_line_number_pairs(self):
        self.assertEqual(
            split_lines('a\n\nb', with_line_number=True),
            [('a', 1), ('b', 3)],
        )

    def test_with_line_number_without_remove_blank(self):
        self.assertEqual(
            split_lines('a\n\nb', remove_blank=False, with_line_number=True),
            [('a', 1), ('', 2), ('b', 3)],
        )

    def test_keepends_keeps_line_breaks(self):
        self.assertEqual(
            split_lines('a\nb', comment_string=None, keepends=True),
            ['a\n', 'b'],
        )

    def test_empty_string_gives_empty_list(self):
        self.assertEqual(split_lines(''), [])


class TestRemoveWhitespace(unittest.TestCase):

    def test_removes_space_tab_newline_return_vtab(self):
        self.assertEqual(remove_whitespace(' a\tb\rc\nd\ve '), 'abcde')

    def test_empty_string(self):
        self.assertEqual(remove_whitespace(''), '')


class TestRemoveNewline(unittest.TestCase):

    def test_removes_newlines_and_carriage_returns_only(self):
        self.assertEqual(remove_newline('a\r\nb\nc d'), 'abc d')

    def test_empty_string(self):
        self.assertEqual(remove_newline(''), '')


class TestRemoveNegZero(unittest.TestCase):

    def test_docstring_example(self):
        self.assertEqual(
            remove_neg_zero('The temperature is -0.000 degrees.'),
            'The temperature is 0.000 degrees.',
        )

    def test_nonzero_value_is_unchanged(self):
        self.assertEqual(remove_neg_zero('-0.5'), '-0.5')
        self.assertEqual(remove_neg_zero('-0.001'), '-0.001')

    def test_short_neg_zero(self):
        self.assertEqual(remove_neg_zero('-0.0'), '0.0')

    def test_subtraction_is_preserved(self):
        self.assertEqual(remove_neg_zero('x-0.000'), 'x-0.000')
        self.assertEqual(remove_neg_zero('1-0.0'), '1-0.0')

    def test_replaced_after_non_word_characters(self):
        self.assertEqual(remove_neg_zero('mu = -0.00'), 'mu = 0.00')
        self.assertEqual(remove_neg_zero('(-0.0)'), '(0.0)')

    def test_decimal_point_is_literal(self):
        self.assertEqual(remove_neg_zero('-0x000'), '-0x000')
        self.assertEqual(remove_neg_zero('-0 000'), '-0 000')
        self.assertEqual(remove_neg_zero('-0-000'), '-0-000')


class TestParseAsDict(unittest.TestCase):

    def test_docstring_example(self):
        self.assertEqual(parse_as_dict("name='John',age=25"), {'name': 'John', 'age': 25})

    def test_custom_separators(self):
        self.assertEqual(parse_as_dict('a:1;b:2', item_sep=';', key_value_sep=':'), {'a': 1, 'b': 2})

    def test_empty_string_gives_empty_dict(self):
        self.assertEqual(parse_as_dict(''), {})

    def test_missing_key_value_separator_raises(self):
        with self.assertRaises(ValueError):
            parse_as_dict('a=1,b')

    def test_too_many_separators_raises(self):
        with self.assertRaises(ValueError):
            parse_as_dict('a=1=2')

    def test_duplicate_key_raises(self):
        with self.assertRaises(RuntimeError):
            parse_as_dict('a=1,a=2')

    def test_non_literal_value_raises(self):
        with self.assertRaises(ValueError):
            parse_as_dict('a=foo')


class TestWrapText(unittest.TestCase):

    def test_wraps_between_words(self):
        self.assertEqual(
            wrap_text('one two three', 8, break_word=False),
            'one two\nthree',
        )

    def test_retokenizes_whitespace(self):
        self.assertEqual(wrap_text('one  two\tthree\nfour', 100), 'one two three four')

    def test_long_word_broken_at_the_width_by_default(self):
        self.assertEqual(wrap_text('abcdefgh', 3), 'abc\ndef\ngh')

    def test_long_word_kept_whole_without_break_word(self):
        self.assertEqual(
            wrap_text('abcdefghij k', 4, break_word=False),
            'abcdefghij\nk',
        )

    def test_subsequent_indent_counts_toward_the_width(self):
        self.assertEqual(
            wrap_text('one two three', 7, break_word=False, subsequent_indent='  '),
            'one two\n  three',
        )

    def test_first_line_uses_the_full_width(self):
        self.assertEqual(
            wrap_text('aaaa bb cc', 7, break_word=False, subsequent_indent='  '),
            'aaaa bb\n  cc',
        )

    def test_initial_indent_counts_toward_the_width(self):
        self.assertEqual(
            wrap_text('one two three', 9, break_word=False, initial_indent='>> '),
            '>> one\ntwo three',
        )

    def test_retokenize_false_preserves_spacing(self):
        self.assertEqual(wrap_text('one  two', 100, retokenize=False), 'one  two')

    def test_tab_handling_without_retokenization(self):
        self.assertEqual(wrap_text('a\tb', 100, retokenize=False, tabsize=4), 'a   b')
        self.assertEqual(
            wrap_text('a\tb', 100, retokenize=False, expand_tabs=False),
            'a b',
        )

    def test_max_lines_truncates_with_the_placeholder(self):
        self.assertEqual(
            wrap_text('one two three four five', 11, break_word=False, max_lines=2),
            'one two\nthree [...]',
        )
        self.assertEqual(
            wrap_text('one two three four five', 11, break_word=False,
                      max_lines=2, placeholder=' ...'),
            'one two\nthree ...',
        )

    def test_hyphenated_word_is_not_split(self):
        self.assertEqual(wrap_text('alpha-beta', 6, break_word=False), 'alpha-beta')

    def test_empty_text(self):
        self.assertEqual(wrap_text('', 5), '')


class TestGetFieldNames(unittest.TestCase):

    def test_simple_fields(self):
        self.assertEqual(get_field_names('{a}_{b}'), ['a', 'b'])

    def test_format_spec_is_ignored(self):
        self.assertEqual(get_field_names('{value:.2f}'), ['value'])

    def test_duplicates_are_kept(self):
        self.assertEqual(get_field_names('{a}{a}'), ['a', 'a'])

    def test_positional_fields_are_dropped(self):
        self.assertEqual(get_field_names('{} {name}'), ['name'])

    def test_no_fields(self):
        self.assertEqual(get_field_names('plain text'), [])


class TestParseFormatStrWithRegex(unittest.TestCase):

    def test_basic_extraction(self):
        results = parse_format_str_with_regex(
            ['run_123', 'nomatch'],
            'run_{run}',
            {'run': r'(?P<run>\d+)'},
        )
        self.assertEqual(results, [('run_123', {'run': '123'})])

    def test_single_string_input_is_wrapped(self):
        results = parse_format_str_with_regex(
            'run_7', 'run_{run}', {'run': r'(?P<run>\d+)'},
        )
        self.assertEqual(results, [('run_7', {'run': '7'})])

    def test_multiple_fields(self):
        results = parse_format_str_with_regex(
            ['a1_b2'],
            '{x}_{y}',
            {'x': r'(?P<x>a\d)', 'y': r'(?P<y>b\d)'},
        )
        self.assertEqual(results, [('a1_b2', {'x': 'a1', 'y': 'b2'})])

    def test_duplicate_field_must_match_same_value(self):
        results = parse_format_str_with_regex(
            ['1vs1', '1vs2'],
            '{x}vs{x}',
            {'x': r'(?P<x>\d+)'},
        )
        self.assertEqual(results, [('1vs1', {'x': '1'})])

    def test_fullmatch_mode_rejects_partial_match(self):
        results = parse_format_str_with_regex(
            ['run_123_extra'],
            'run_{run}',
            {'run': r'(?P<run>\d+)'},
            mode='fullmatch',
        )
        self.assertEqual(results, [])

    def test_missing_regex_pattern_raises(self):
        with self.assertRaises(ValueError):
            parse_format_str_with_regex(['x'], '{a}', {})

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            parse_format_str_with_regex(
                ['x'], '{a}', {'a': r'(?P<a>\w+)'}, mode='find',
            )

    def test_single_string_input_honors_mode(self):
        results = parse_format_str_with_regex(
            'run_123_extra', 'run_{run}', {'run': r'(?P<run>\d+)'},
            mode='fullmatch',
        )
        self.assertEqual(results, [])

    def test_single_string_input_rejects_invalid_mode(self):
        with self.assertRaises(ValueError):
            parse_format_str_with_regex(
                'x', '{a}', {'a': r'(?P<a>\w+)'}, mode='find',
            )


class TestFormatDelimitedDict(unittest.TestCase):

    def test_values_are_rendered_with_repr(self):
        self.assertEqual(
            format_delimited_dict({'key1': 'value1', 'key2': 'value2'}),
            "key1='value1', key2='value2'",
        )

    def test_custom_separator_and_delimiter(self):
        self.assertEqual(
            format_delimited_dict({'a': 1, 'b': 2}, separator=':', delimiter=';'),
            'a:1;b:2',
        )

    def test_empty_dict(self):
        self.assertEqual(format_delimited_dict({}), '')

    def test_plain_str_value_is_unquoted(self):
        self.assertEqual(
            format_delimited_dict({'a': PlainStr('raw')}),
            'a=raw',
        )


class TestFormatAlignedDict(unittest.TestCase):

    def test_empty_dict_gives_empty_string(self):
        self.assertEqual(format_aligned_dict({}), '')

    def test_keys_are_aligned(self):
        result = format_aligned_dict({'a': 'x', 'bb': 'y'})
        lines = result.splitlines()
        self.assertEqual(lines[0], 'a  : x')
        self.assertEqual(lines[1], 'bb : y')

    def test_left_margin_prepends_spaces(self):
        result = format_aligned_dict({'a': 'x'}, left_margin=2)
        self.assertTrue(result.startswith('  a : '))

    def test_newlines_in_values_are_flattened(self):
        result = format_aligned_dict({'a': 'x\ny'})
        self.assertEqual(result.splitlines()[0], 'a : x y')

    def test_long_value_is_wrapped_and_indented(self):
        result = format_aligned_dict({'key': 'aaa bbb ccc'}, linebreak=14)
        self.assertEqual(result, 'key : aaa bbb\n      ccc\n')

    def test_empty_value_keeps_the_key_line(self):
        self.assertEqual(format_aligned_dict({'a': ''}), 'a : \n')
        self.assertEqual(format_aligned_dict({'a': '  '}), 'a : \n')

    def test_too_small_linebreak_raises(self):
        with self.assertRaises(ValueError):
            format_aligned_dict({'a': 'x'}, linebreak=3)


class TestStrToBool(unittest.TestCase):

    def test_true_literals(self):
        for value in ('true', 'True', 'TRUE', '1', ' true '):
            self.assertIs(str_to_bool(value), True)

    def test_false_literals(self):
        for value in ('false', 'False', 'FALSE', '0', ' 0 '):
            self.assertIs(str_to_bool(value), False)

    def test_invalid_literal_raises(self):
        with self.assertRaises(ValueError):
            str_to_bool('yes')

    def test_empty_string_raises(self):
        with self.assertRaises(ValueError):
            str_to_bool('')


class TestRemoveCppTypeCasts(unittest.TestCase):

    def test_simple_cast_removed(self):
        self.assertEqual(remove_cpp_type_casts('(int)x'), 'x')

    def test_pointer_cast_removed(self):
        self.assertEqual(remove_cpp_type_casts('(double*)y'), 'y')

    def test_cast_before_number_removed(self):
        self.assertEqual(remove_cpp_type_casts('(int) 3'), '3')

    def test_function_call_is_preserved(self):
        self.assertEqual(remove_cpp_type_casts('f(x)'), 'f(x)')

    def test_multiple_casts(self):
        self.assertEqual(remove_cpp_type_casts('(int)a + (float)b'), 'a + b')

    def test_expression_without_cast_unchanged(self):
        self.assertEqual(remove_cpp_type_casts('a + b'), 'a + b')


class TestExtractVariableNames(unittest.TestCase):

    def test_simple_expression(self):
        self.assertEqual(extract_variable_names('x + y'), ['x', 'y'])

    def test_function_names_excluded_arguments_kept(self):
        self.assertEqual(extract_variable_names('x + f(z)'), ['x', 'z'])

    def test_duplicates_removed(self):
        self.assertEqual(extract_variable_names('x*x + y'), ['x', 'y'])

    def test_member_access_kept_whole(self):
        self.assertEqual(extract_variable_names('obj.attr + b'), ['obj.attr', 'b'])

    def test_type_cast_removed_before_extraction(self):
        self.assertEqual(extract_variable_names('(int)a + b'), ['a', 'b'])

    def test_empty_expression(self):
        self.assertEqual(extract_variable_names(''), [])


class TestReplaceWithMapping(unittest.TestCase):

    def test_simple_replacement(self):
        self.assertEqual(replace_with_mapping('a+b', {'a': 'x', 'b': 'y'}), 'x+y')

    def test_empty_mapping_returns_input(self):
        self.assertEqual(replace_with_mapping('abc', {}), 'abc')

    def test_replacements_are_sequential(self):
        """Each mapping entry is applied with str.replace in dict order, so
        earlier replacements can be rewritten by later ones."""
        self.assertEqual(replace_with_mapping('a', {'a': 'b', 'b': 'c'}), 'c')


class TestIndentStr(unittest.TestCase):

    def test_default_indent(self):
        self.assertEqual(
            indent_str('Line 1\nLine 2'),
            '    Line 1\n    Line 2',
        )

    def test_custom_indent_char(self):
        self.assertEqual(
            indent_str('Line 1\nLine 2', indent=2, indent_char='-'),
            '--Line 1\n--Line 2',
        )

    def test_zero_indent(self):
        self.assertEqual(indent_str('a\nb', indent=0), 'a\nb')

    def test_empty_string(self):
        self.assertEqual(indent_str(''), '')

    def test_trailing_newline_is_dropped(self):
        self.assertEqual(indent_str('a\n', indent=2), '  a')


class TestPartialFormatter(unittest.TestCase):

    def setUp(self):
        self.pf = PartialFormatter()

    def test_full_format(self):
        self.assertEqual(
            self.pf.format('Hello {name}!', name='Alice'),
            'Hello Alice!',
        )

    def test_missing_key_placeholder_preserved_with_spec(self):
        self.assertEqual(
            self.pf.format('Hello {name:s}, your rank is {rank:2d}!', name='Alice'),
            'Hello Alice, your rank is {rank:2d}!',
        )

    def test_two_stage_formatting(self):
        partial = self.pf.format('{a} and {b:2d}', a='x')
        self.assertEqual(self.pf.format(partial, b=3), 'x and  3')

    def test_conversion_r_applied(self):
        self.assertEqual(self.pf.format('{v!r}', v='x'), "'x'")

    def test_missing_key_with_conversion_preserved(self):
        self.assertEqual(self.pf.format('{v!r:>10}'), '{v!r:>10}')

    def test_double_braces_preserved(self):
        self.assertEqual(
            self.pf.format('literal {{brace}} and {a}', a=1),
            'literal {{brace}} and 1',
        )

    def test_positional_placeholder_preserved(self):
        self.assertEqual(self.pf.format('{} stays'), '{} stays')

    def test_missing_key_handler(self):
        pf = PartialFormatter(missing_key_handler=lambda name: f'<{name}>')
        self.assertEqual(pf.format('{a} {b}', a=1), '1 <b>')

    def test_is_fully_formatted_true(self):
        self.assertTrue(self.pf.is_fully_formatted('Hello Alice'))

    def test_is_fully_formatted_false(self):
        self.assertFalse(self.pf.is_fully_formatted('Hello {name}'))

    def test_is_fully_formatted_ignores_double_braces(self):
        self.assertTrue(self.pf.is_fully_formatted('literal {{brace}}'))


class TestPartialPercentFormatter(unittest.TestCase):

    def setUp(self):
        self.pf = PartialPercentFormatter()

    def test_full_format(self):
        self.assertEqual(
            self.pf.format('Delta %(poi)s', poi='mu'),
            'Delta mu',
        )

    def test_missing_key_placeholder_preserved_with_spec(self):
        self.assertEqual(
            self.pf.format('%(poi)s at rank %(rank)02d', poi='mu'),
            'mu at rank %(rank)02d',
        )

    def test_two_stage_formatting(self):
        partial = self.pf.format('%(a)s and %(b)02d', a='x')
        self.assertEqual(self.pf.format(partial, b=3), 'x and 03')

    def test_conversion_applied(self):
        self.assertEqual(self.pf.format('%(v).2f', v=1.234), '1.23')

    def test_conversion_mismatch_falls_back_to_str(self):
        self.assertEqual(self.pf.format('%(v)d', v='text'), 'text')

    def test_literal_percent(self):
        self.assertEqual(self.pf.format('50%% done'), '50% done')

    def test_braces_untouched(self):
        template = r'$q_{\mu}^{obs}$ {level:.0%} %(poi)s'
        self.assertEqual(
            self.pf.format(template, poi='mu'),
            r'$q_{\mu}^{obs}$ {level:.0%} mu',
        )

    def test_missing_key_handler(self):
        pf = PartialPercentFormatter(missing_key_handler=lambda name: name.upper())
        self.assertEqual(pf.format('%(poi)s and %(other)s', poi='mu'), 'mu and OTHER')

    def test_format_map(self):
        self.assertEqual(self.pf.format_map('%(a)s', {'a': 1}), '1')

    def test_non_template_passthrough(self):
        self.assertEqual(self.pf.format('plain text'), 'plain text')


class TestPlainStr(unittest.TestCase):

    def test_repr_equals_str(self):
        s = PlainStr('hello')
        self.assertEqual(repr(s), 'hello')
        self.assertEqual(str(s), 'hello')

    def test_is_a_str(self):
        self.assertIsInstance(PlainStr('x'), str)

    def test_format_repr_conversion_is_plain(self):
        self.assertEqual(f'{PlainStr("x")!r}', 'x')


class TestUniqueString(unittest.TestCase):

    def test_shape(self):
        s = unique_string()
        self.assertIsInstance(s, str)
        self.assertEqual(len(s), 32)
        self.assertTrue(all(c in '0123456789abcdef' for c in s))

    def test_two_calls_differ(self):
        self.assertNotEqual(unique_string(), unique_string())


class TestRemoveFormatSpec(unittest.TestCase):

    def test_spec_removed(self):
        self.assertEqual(
            remove_format_spec('width={bin_width:.2g}', 'bin_width'),
            'width={bin_width}',
        )

    def test_field_without_spec_unchanged(self):
        self.assertEqual(remove_format_spec('{a}', 'a'), '{a}')

    def test_other_fields_untouched(self):
        self.assertEqual(
            remove_format_spec('{a:.2f} {b:.2f}', 'a'),
            '{a} {b:.2f}',
        )

    def test_whitespace_around_field_name(self):
        self.assertEqual(remove_format_spec('{ a :.2f}', 'a'), '{a}')


class TestPascalToWords(unittest.TestCase):

    def test_pascal_case(self):
        self.assertEqual(pascal_to_words('PascalCase'), 'Pascal Case')

    def test_camel_case(self):
        self.assertEqual(pascal_to_words('camelCase'), 'camel Case')

    def test_acronym_prefix(self):
        self.assertEqual(pascal_to_words('HTTPResponse'), 'HTTP Response')

    def test_digit_boundary(self):
        self.assertEqual(pascal_to_words('value2Note'), 'value2 Note')

    def test_single_word_unchanged(self):
        self.assertEqual(pascal_to_words('word'), 'word')

    def test_empty_string(self):
        self.assertEqual(pascal_to_words(''), '')


if __name__ == '__main__':
    unittest.main()
