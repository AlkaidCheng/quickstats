import unittest
from quickstats.parsers import ParamParser


class TestParamParserSelectParamPoints(unittest.TestCase):

    def setUp(self):
        self.parser = ParamParser(param_str="var1=0_10_0.5,var2=7_8_0.2")
        self.param_points = self.parser.get_internal_param_points()

    def test_single_condition_single_param_numerical_match(self):
        """Exact numerical match on var1=2 should return all var2 points at var1=2.0."""
        result = self.parser.select_param_points(self.param_points, filter_expr="var1=2")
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
        result = self.parser.select_param_points(self.param_points, filter_expr="var1=0.*")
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
        result = self.parser.select_param_points(self.param_points, filter_expr="var1=0.*,var2=*.2")
        expected = [
            {'var1': 0.0, 'var2': 7.2},
            {'var1': 0.5, 'var2': 7.2},
        ]
        self.assertEqual(result, expected)

    def test_single_condition_two_param_numerical_match(self):
        """Exact numerical match on var1=5 and var2=8 should return exactly one point."""
        result = self.parser.select_param_points(self.param_points, filter_expr="var1=5,var2=8")
        expected = [
            {'var1': 5.0, 'var2': 8.0},
        ]
        self.assertEqual(result, expected)

    def test_two_conditions_two_param_mixed_match(self):
        """Two semicolon-separated conditions should union results from each condition."""
        result = self.parser.select_param_points(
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


if __name__ == "__main__":
    unittest.main()
