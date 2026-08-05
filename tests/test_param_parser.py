import os
import tempfile
import unittest

from quickstats.parsers import ParamParser
from quickstats.parsers.param_parser import MatchMode


class TestMatchMode(unittest.TestCase):

    def test_numerical_match_compares_by_value(self):
        self.assertTrue(MatchMode.Numerical.match_func("2", "2.0"))
        self.assertTrue(MatchMode.Numerical.match_func(2.5, "2.5"))
        self.assertFalse(MatchMode.Numerical.match_func(2.1, 2))

    def test_numerical_match_rounds_to_eight_decimals(self):
        self.assertTrue(MatchMode.Numerical.match_func(2.000000001, 2))
        self.assertFalse(MatchMode.Numerical.match_func(2.00000001, 2))

    def test_numerical_match_falls_back_to_string_comparison(self):
        """An exact filter on a string-valued attribute compares as strings
        instead of crashing on the float conversion."""
        self.assertTrue(MatchMode.Numerical.match_func("ggF", "ggF"))
        self.assertFalse(MatchMode.Numerical.match_func("ggF", "VBF"))
        self.assertFalse(MatchMode.Numerical.match_func("ggF", "1.0"))

    def test_wildcard_match_uses_fnmatch_on_string_form(self):
        self.assertTrue(MatchMode.Wildcard.match_func(0.5, "0.*"))
        self.assertTrue(MatchMode.Wildcard.match_func("abc", "a*"))
        self.assertFalse(MatchMode.Wildcard.match_func(0.5, "1*"))

    def test_enum_members_carry_value_and_description(self):
        self.assertEqual(MatchMode.Numerical.value, 0)
        self.assertEqual(MatchMode.Wildcard.value, 1)
        self.assertEqual(MatchMode.Numerical.description, "Match by value")
        self.assertEqual(MatchMode.Wildcard.description, "Match by wildcard")


class TestParamParserProperties(unittest.TestCase):

    def test_defaults(self):
        parser = ParamParser()
        self.assertEqual(parser.format_str, ParamParser.DEFAULT_FORMAT_STR)
        self.assertEqual(parser.file_ext, ParamParser.DEFAULT_FILE_EXT)
        self.assertEqual(parser.param_names, [])

    def test_file_ext_gains_leading_dot(self):
        self.assertEqual(ParamParser(file_ext="json").file_ext, ".json")
        self.assertEqual(ParamParser(file_ext=".json").file_ext, ".json")

    def test_format_str_setter_rebuilds_regex_and_parser(self):
        parser = ParamParser(format_str="ws_<kl[F]>")
        self.assertIsNotNone(parser.filename_regex.match("ws_1.5.root"))
        self.assertEqual(list(parser.attribute_parser), ["kl"])
        parser.format_str = "ws_<mu[F]>"
        self.assertEqual(list(parser.attribute_parser), ["mu"])
        self.assertIsNone(parser.filename_regex.match("ws_x.root"))

    def test_param_names_merges_internal_and_external_sorted(self):
        parser = ParamParser(format_str="ws_<mu[F]>", param_str="k=1")
        self.assertEqual(parser.param_names, ["k", "mu"])

    def test_overlapping_internal_and_external_names_raise(self):
        with self.assertRaises(RuntimeError):
            ParamParser(format_str="ws_<mu[F]>", param_str="mu=1")


class TestParamParserSignatureMap(unittest.TestCase):

    def test_get_signature_map(self):
        result = ParamParser.get_signature_map("ws_<a[F]>_<b[P]>_<c[S]>")
        self.assertEqual(result, {"a": "F", "b": "P", "c": "S"})

    def test_get_signature_map_without_attributes_is_empty(self):
        self.assertEqual(ParamParser.get_signature_map("plain_name"), {})

    def test_get_attribute_parser_parses_each_signature(self):
        parser = ParamParser().get_attribute_parser("ws_<a[F]>_<b[P]>_<c[S]>")
        self.assertEqual(parser["a"]("-1.5"), -1.5)
        self.assertEqual(parser["a"]("2.0"), 2)
        self.assertEqual(parser["b"]("n2p5"), -2.5)
        self.assertEqual(parser["c"]("tag"), "tag")

    def test_get_attribute_parser_unknown_signature_raises(self):
        with self.assertRaises(ValueError):
            ParamParser().get_attribute_parser("ws_<a[X]>")

    def test_get_attribute_parser_signature_is_case_insensitive(self):
        parser = ParamParser().get_attribute_parser("ws_<a[f]>")
        self.assertEqual(parser["a"]("-1.5"), -1.5)


class TestParamParserFilenameRegex(unittest.TestCase):

    def test_all_signatures_match_and_capture(self):
        regex = ParamParser.get_filename_regex("ws_<a[F]>_<b[P]>_<c[S]>")
        match = regex.match("ws_-1.5_n2p5_tag.root")
        self.assertIsNotNone(match)
        self.assertEqual(match.groupdict(), {"a": "-1.5", "b": "n2p5", "c": "tag"})

    def test_custom_extension(self):
        regex = ParamParser.get_filename_regex("ws_<a[F]>", ext=".json")
        self.assertIsNotNone(regex.match("ws_1.0.json"))
        self.assertIsNone(regex.match("ws_1.0.root"))

    def test_float_signature_rejects_non_numeric(self):
        regex = ParamParser.get_filename_regex("ws_<a[F]>")
        self.assertIsNone(regex.match("ws_abc.root"))

    def test_unknown_signature_raises(self):
        with self.assertRaises(ValueError):
            ParamParser.get_filename_regex("ws_<a[X]>")

    def test_signature_is_case_insensitive(self):
        regex = ParamParser.get_filename_regex("ws_<a[f]>")
        match = regex.match("ws_1.5.root")
        self.assertIsNotNone(match)
        self.assertEqual(match.group("a"), "1.5")


class TestParamParserFilenameSignatures(unittest.TestCase):

    def test_float_signature_matches_negative_values(self):
        """A filename carrying a negative parameter value must match the F
        signature rather than being silently skipped."""
        regex = ParamParser.get_filename_regex('workspace_klambda_<klambda[F]>')
        match = regex.match('workspace_klambda_-1.0.root')
        self.assertIsNotNone(match)
        self.assertEqual(match.group('klambda'), '-1.0')

    def test_float_signature_still_matches_positive_values(self):
        regex = ParamParser.get_filename_regex('workspace_klambda_<klambda[F]>')
        match = regex.match('workspace_klambda_2.5.root')
        self.assertIsNotNone(match)
        self.assertEqual(match.group('klambda'), '2.5')

    def test_negative_value_parses_to_float(self):
        parser = ParamParser().get_attribute_parser('workspace_klambda_<klambda[F]>')
        self.assertEqual(parser['klambda']('-1.0'), -1.0)


class TestParamParserParseParamStr(unittest.TestCase):

    def test_none_yields_nothing(self):
        self.assertEqual(list(ParamParser.parse_param_str(None)), [])

    def test_single_value(self):
        self.assertEqual(list(ParamParser.parse_param_str("mu=1")), [{"mu": 1.0}])

    def test_range_lo_hi_step(self):
        result = list(ParamParser.parse_param_str("mu=0_1_0.5"))
        self.assertEqual(result, [{"mu": 0.0}, {"mu": 0.5}, {"mu": 1.0}])

    def test_value_list_in_parentheses(self):
        result = list(ParamParser.parse_param_str("mu=(2,1)"))
        self.assertEqual(result, [{"mu": 1.0}, {"mu": 2.0}])

    def test_multiple_params_form_cartesian_product(self):
        result = list(ParamParser.parse_param_str("a=0_1_1,b=(5,6)"))
        expected = [
            {"a": 0.0, "b": 5.0},
            {"a": 0.0, "b": 6.0},
            {"a": 1.0, "b": 5.0},
            {"a": 1.0, "b": 6.0},
        ]
        self.assertEqual(result, expected)

    def test_semicolon_separates_independent_components(self):
        result = list(ParamParser.parse_param_str("mu=1;k=2"))
        self.assertEqual(result, [{"mu": 1.0}, {"k": 2.0}])

    def test_profiled_param_has_none_value(self):
        self.assertEqual(list(ParamParser.parse_param_str("mu")), [{"mu": None}])

    def test_log_space_single_value(self):
        self.assertEqual(list(ParamParser.parse_param_str("mu=[log]1")), [{"mu": 10.0}])

    def test_log_space_range(self):
        result = list(ParamParser.parse_param_str("mu=[log]0_2_3"))
        self.assertEqual(result, [{"mu": 1.0}, {"mu": 10.0}, {"mu": 100.0}])

    def test_log_space_custom_base(self):
        self.assertEqual(list(ParamParser.parse_param_str("mu=[log2]3")), [{"mu": 8.0}])

    def test_unique_deduplicates_across_components(self):
        result = list(ParamParser.parse_param_str("mu=1;mu=1", unique=True))
        self.assertEqual(result, [{"mu": 1.0}])
        result = list(ParamParser.parse_param_str("mu=1;mu=1", unique=False))
        self.assertEqual(result, [{"mu": 1.0}, {"mu": 1.0}])

    def test_duplicate_profiled_param_raises(self):
        with self.assertRaises(RuntimeError):
            list(ParamParser.parse_param_str("mu,mu"))
        with self.assertRaises(RuntimeError):
            list(ParamParser.parse_param_str("mu=1,mu"))

    def test_profiled_and_valued_param_raises(self):
        with self.assertRaises(RuntimeError):
            list(ParamParser.parse_param_str("mu,mu=1"))

    def test_invalid_value_token_count_raises(self):
        with self.assertRaises(ValueError):
            list(ParamParser.parse_param_str("mu=1_2"))

    def test_invalid_space_expression_raises(self):
        with self.assertRaises(ValueError):
            list(ParamParser.parse_param_str("mu=[foo]1"))

    def test_double_equals_raises(self):
        with self.assertRaises(ValueError):
            list(ParamParser.parse_param_str("mu=1=2"))


class TestParamParserEncoders(unittest.TestCase):

    def test_val_encode_parameters(self):
        encoded = ParamParser.val_encode_parameters({"a": 1.0, "b": None, "c": 2})
        self.assertEqual(encoded, "a=1.0,b,c=2")

    def test_str_encode_parameters_encodes_floats_and_sorts(self):
        encoded = ParamParser.str_encode_parameters({"b": 1.5, "a": -2.0, "c": "x"})
        self.assertEqual(encoded, "a_n2p0_b_1p5_c_x")


class TestParamParserSortParamPoints(unittest.TestCase):

    def setUp(self):
        self.points = [
            {"parameters": {"a": 2, "b": 1}},
            {"parameters": {"a": 1, "b": 3}},
            {"parameters": {"a": 1, "b": 2}},
        ]

    def test_sorts_by_all_attributes_by_default(self):
        result = ParamParser.sort_param_points(self.points)
        self.assertEqual(
            [pt["parameters"] for pt in result],
            [{"a": 1, "b": 2}, {"a": 1, "b": 3}, {"a": 2, "b": 1}],
        )

    def test_sorts_by_explicit_attribute_subset(self):
        result = ParamParser.sort_param_points(self.points, attributes=["b"])
        self.assertEqual(
            [pt["parameters"] for pt in result],
            [{"a": 2, "b": 1}, {"a": 1, "b": 2}, {"a": 1, "b": 3}],
        )


class TestParamParserFilterExpr(unittest.TestCase):

    def test_none_returns_empty_list(self):
        self.assertEqual(ParamParser.parse_filter_expr(None), [])

    def test_structure_of_parsed_conditions(self):
        conditions = ParamParser.parse_filter_expr("a=1,b=(2,3);c=4*")
        self.assertEqual(len(conditions), 2)
        self.assertEqual(list(conditions[0]), ["a", "b"])
        self.assertEqual(len(conditions[0]["a"]), 1)
        self.assertEqual(len(conditions[0]["b"]), 2)
        self.assertEqual(list(conditions[1]), ["c"])

    def test_condition_without_equals_raises(self):
        with self.assertRaises(ValueError):
            ParamParser.parse_filter_expr("a")

    def test_is_point_selected(self):
        conditions = ParamParser.parse_filter_expr("a=1")
        self.assertTrue(ParamParser.is_point_selected({"a": 1.0}, conditions))
        self.assertFalse(ParamParser.is_point_selected({"a": 2.0}, conditions))

    def test_is_point_selected_empty_conditions_is_false(self):
        self.assertFalse(ParamParser.is_point_selected({"a": 1.0}, []))


class TestParamParserSelectParamPoints(unittest.TestCase):

    def setUp(self):
        self.parser = ParamParser(param_str="var1=0_10_0.5,var2=7_8_0.2")
        self.param_points = self.parser.get_internal_param_points()

    def test_single_condition_single_param_numerical_match(self):
        """Exact numerical match on var1=2 should return all var2 points at var1=2.0."""
        result = self.parser.get_selected_points(self.param_points, filter_expr="var1=2")
        expected = [
            {'var1': 2.0, 'var2': 7.0},
            {'var1': 2.0, 'var2': 7.2},
            {'var1': 2.0, 'var2': 7.4},
            {'var1': 2.0, 'var2': 7.6},
            {'var1': 2.0, 'var2': 7.8},
            {'var1': 2.0, 'var2': 8.0},
        ]
        self.assertEqual(result, expected)

    def test_single_condition_single_param_wildcard_match(self):
        """Wildcard match on var1=0.* should return all points where var1 starts with '0.'."""
        result = self.parser.get_selected_points(self.param_points, filter_expr="var1=0.*")
        expected = [
            {'var1': 0.0, 'var2': 7.0},
            {'var1': 0.0, 'var2': 7.2},
            {'var1': 0.0, 'var2': 7.4},
            {'var1': 0.0, 'var2': 7.6},
            {'var1': 0.0, 'var2': 7.8},
            {'var1': 0.0, 'var2': 8.0},
            {'var1': 0.5, 'var2': 7.0},
            {'var1': 0.5, 'var2': 7.2},
            {'var1': 0.5, 'var2': 7.4},
            {'var1': 0.5, 'var2': 7.6},
            {'var1': 0.5, 'var2': 7.8},
            {'var1': 0.5, 'var2': 8.0},
        ]
        self.assertEqual(result, expected)

    def test_single_condition_two_param_wildcard_match(self):
        """Wildcard match on var1=0.* and var2=*.2 should return only points matching both."""
        result = self.parser.get_selected_points(
            self.param_points, filter_expr="var1=0.*,var2=*.2"
        )
        expected = [
            {'var1': 0.0, 'var2': 7.2},
            {'var1': 0.5, 'var2': 7.2},
        ]
        self.assertEqual(result, expected)

    def test_single_condition_two_param_numerical_match(self):
        """Exact numerical match on var1=5 and var2=8 should return exactly one point."""
        result = self.parser.get_selected_points(
            self.param_points, filter_expr="var1=5,var2=8"
        )
        expected = [
            {'var1': 5.0, 'var2': 8.0},
        ]
        self.assertEqual(result, expected)

    def test_exact_match_on_string_valued_attribute(self):
        """A non-wildcard filter on a string attribute (e.g. an S-signature
        parameter) selects by exact value instead of crashing."""
        points = [{'tag': 'ggF', 'mass': 125.0}, {'tag': 'VBF', 'mass': 125.0}]
        result = self.parser.get_selected_points(points, filter_expr="tag=ggF")
        self.assertEqual(result, [{'tag': 'ggF', 'mass': 125.0}])

    def test_two_conditions_two_param_mixed_match(self):
        """Two semicolon-separated conditions should union results from each condition."""
        result = self.parser.get_selected_points(
            self.param_points, filter_expr="var1=5.*,var2=7.4;var1=7.5"
        )
        expected = [
            {'var1': 5.0, 'var2': 7.4},
            {'var1': 5.5, 'var2': 7.4},
            {'var1': 7.5, 'var2': 7.0},
            {'var1': 7.5, 'var2': 7.2},
            {'var1': 7.5, 'var2': 7.4},
            {'var1': 7.5, 'var2': 7.6},
            {'var1': 7.5, 'var2': 7.8},
            {'var1': 7.5, 'var2': 8.0},
        ]
        self.assertEqual(result, expected)

    def test_value_list_condition(self):
        """A parenthesised value list selects the union of the listed values."""
        result = self.parser.get_selected_points(
            self.param_points, filter_expr="var1=(2,3),var2=8"
        )
        expected = [
            {'var1': 2.0, 'var2': 8.0},
            {'var1': 3.0, 'var2': 8.0},
        ]
        self.assertEqual(result, expected)

    def test_exclude_expr_removes_matching_points(self):
        result = self.parser.get_selected_points(
            self.param_points, filter_expr="var1=2", exclude_expr="var2=*.2;var2=*.4"
        )
        expected = [
            {'var1': 2.0, 'var2': 7.0},
            {'var1': 2.0, 'var2': 7.6},
            {'var1': 2.0, 'var2': 7.8},
            {'var1': 2.0, 'var2': 8.0},
        ]
        self.assertEqual(result, expected)

    def test_no_expressions_returns_all_points(self):
        result = self.parser.get_selected_points(self.param_points)
        self.assertEqual(result, self.param_points)

    def test_dict_keys_str_reads_nested_parameters(self):
        wrapped = [{'parameters': dict(point)} for point in self.param_points]
        result = self.parser.get_selected_points(
            wrapped, filter_expr="var1=2", dict_keys="parameters"
        )
        self.assertEqual(len(result), 6)
        self.assertTrue(all(point['parameters']['var1'] == 2.0 for point in result))

    def test_dict_keys_list_merges_nested_parameters(self):
        wrapped = [
            {'a': {'var1': point['var1']}, 'b': {'var2': point['var2']}}
            for point in self.param_points
        ]
        result = self.parser.get_selected_points(
            wrapped, filter_expr="var1=2,var2=8", dict_keys=["a", "b"]
        )
        self.assertEqual(result, [{'a': {'var1': 2.0}, 'b': {'var2': 8.0}}])

    def test_invalid_dict_keys_raises(self):
        with self.assertRaises(ValueError):
            self.parser.get_selected_points(
                self.param_points, filter_expr="var1=2", dict_keys=42
            )

    def test_string_values_match_by_wildcard(self):
        points = [{'tag': 'ggF'}, {'tag': 'VBF'}]
        result = ParamParser.get_selected_points(points, filter_expr="tag=ggF*")
        self.assertEqual(result, [{'tag': 'ggF'}])


class TestParamParserExternalParamPoints(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.dirname = self._tmpdir.name
        filenames = [
            "ws_kl_-1.0.root",
            "ws_kl_2.5.root",
            "ws_kl_0.0.root",
            "ws_kl_abc.root",
            "other.txt",
        ]
        for filename in filenames:
            open(os.path.join(self.dirname, filename), "w").close()
        self.parser = ParamParser(format_str="ws_kl_<kl[F]>")

    def test_points_are_parsed_and_sorted(self):
        points = self.parser.get_external_param_points(self.dirname)
        self.assertEqual([pt["parameters"] for pt in points],
                         [{"kl": -1}, {"kl": 0}, {"kl": 2.5}])
        self.assertEqual([pt["basename"] for pt in points],
                         ["ws_kl_-1.0", "ws_kl_0.0", "ws_kl_2.5"])
        for point in points:
            self.assertEqual(point["filename"],
                             os.path.join(self.dirname, point["basename"] + ".root"))

    def test_filter_expr_selects_points(self):
        points = self.parser.get_external_param_points(self.dirname, filter_expr="kl=2.5")
        self.assertEqual([pt["parameters"] for pt in points], [{"kl": 2.5}])

    def test_exclude_expr_removes_points(self):
        points = self.parser.get_external_param_points(self.dirname, exclude_expr="kl=-1")
        self.assertEqual([pt["parameters"] for pt in points], [{"kl": 0}, {"kl": 2.5}])

    def test_glob_pattern_instead_of_directory(self):
        points = self.parser.get_external_param_points(os.path.join(self.dirname, "ws_kl_2*"))
        self.assertEqual([pt["basename"] for pt in points], ["ws_kl_2.5"])

    def test_no_matching_files_gives_empty_list(self):
        parser = ParamParser(format_str="nomatch_<x[F]>")
        self.assertEqual(parser.get_external_param_points(self.dirname), [])


class TestParamParserInternalParamPoints(unittest.TestCase):

    def test_returns_list_of_plain_dicts(self):
        parser = ParamParser(param_str="mu=1")
        self.assertEqual(parser.get_internal_param_points(), [{"mu": 1.0}])

    def test_filter_and_exclude(self):
        parser = ParamParser(param_str="mu=0_2_1")
        self.assertEqual(parser.get_internal_param_points(filter_expr="mu=1"),
                         [{"mu": 1.0}])
        self.assertEqual(parser.get_internal_param_points(exclude_expr="mu=1"),
                         [{"mu": 0.0}, {"mu": 2.0}])

    def test_unique_flag_controls_deduplication(self):
        parser = ParamParser(param_str="mu=1;mu=1")
        self.assertEqual(parser.get_internal_param_points(), [{"mu": 1.0}])
        self.assertEqual(parser.get_internal_param_points(unique=False),
                         [{"mu": 1.0}, {"mu": 1.0}])

    def test_no_param_str_gives_empty_list(self):
        self.assertEqual(ParamParser().get_internal_param_points(), [])


class TestParamParserSanityCheck(unittest.TestCase):

    def test_allow_none_permits_profiled_parameters(self):
        parser = ParamParser(param_str="mu", allow_none=True)
        parser.sanity_check([{"mu": None}], [])

    def test_disallow_none_rejects_profiled_parameters(self):
        parser = ParamParser(param_str="mu", allow_none=False)
        with self.assertRaises(RuntimeError):
            parser.sanity_check([{"mu": None}], [])

    def test_disallow_none_accepts_valued_parameters(self):
        parser = ParamParser(param_str="mu=1", allow_none=False)
        parser.sanity_check([{"mu": 1.0}], [])


class TestParamParserGetParamPoints(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.dirname = self._tmpdir.name
        for filename in ["ws_kl_-1.0.root", "ws_kl_2.5.root"]:
            open(os.path.join(self.dirname, filename), "w").close()

    def test_combines_external_and_internal_parameters(self):
        parser = ParamParser(format_str="ws_kl_<kl[F]>", param_str="mu=0_1_1")
        points = parser.get_param_points(self.dirname)
        self.assertEqual(len(points), 4)
        self.assertEqual(points[0]["basename"], "ws_kl_-1.0")
        self.assertEqual(points[0]["external_parameters"], {"kl": -1})
        self.assertEqual(points[0]["internal_parameters"], {"mu": 0.0})
        self.assertEqual(points[3]["external_parameters"], {"kl": 2.5})
        self.assertEqual(points[3]["internal_parameters"], {"mu": 1.0})

    def test_filter_spans_internal_and_external_parameters(self):
        parser = ParamParser(format_str="ws_kl_<kl[F]>", param_str="mu=0_1_1")
        points = parser.get_param_points(self.dirname, filter_expr="kl=2.5,mu=1")
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0]["external_parameters"], {"kl": 2.5})
        self.assertEqual(points[0]["internal_parameters"], {"mu": 1.0})

    def test_exclude_spans_internal_parameters(self):
        parser = ParamParser(format_str="ws_kl_<kl[F]>", param_str="mu=0_1_1")
        points = parser.get_param_points(self.dirname, exclude_expr="mu=0")
        self.assertEqual(len(points), 2)
        for point in points:
            self.assertEqual(point["internal_parameters"], {"mu": 1.0})

    def test_without_param_str_internal_parameters_are_empty(self):
        parser = ParamParser(format_str="ws_kl_<kl[F]>")
        points = parser.get_param_points(self.dirname)
        self.assertEqual(len(points), 2)
        for point in points:
            self.assertEqual(point["internal_parameters"], {})

    def test_disallow_none_rejects_profiled_param_str(self):
        parser = ParamParser(format_str="ws_kl_<kl[F]>", param_str="mu", allow_none=False)
        with self.assertRaises(RuntimeError):
            parser.get_param_points(self.dirname)


if __name__ == "__main__":
    unittest.main()
