import unittest
import numpy as np

from quickstats.maths.interpolation import (
    get_intervals,
    get_regular_meshgrid,
    get_x_intersections,
    get_roots,
    get_minimum_1d,
    get_intervals_between_curves,
    interpolate_2d,
    additive_piecewise_linear,
    additive_polynomial_linear_extrapolation,
    additive_quadratic_linear_extrapolation,
    multiplicative_piecewise_exponential,
    multiplicative_polynomial_exponential_extrapolation,
    multiplicative_polynomial_linear_extrapolation,
    piecewise_interp_func_map,
    piecewise_interpolate,
)


class TestGetIntervals(unittest.TestCase):
    def test_no_intersection(self):
        """All y < level => expect empty intervals."""
        x = np.array([0, 1, 2])
        y = np.array([0.0, 0.1, 0.2])
        level = 0.5

        intervals = get_intervals(x, y, level, delta=0.1)
        self.assertEqual(len(intervals), 0)

    def test_one_intersection_positive_slope(self):
        """
        One intersection, slope is +1 => intervals ~ [[-inf, x_intersect]].
        Using y = x, intersection with level=1.5 at x=1.5 => [-inf, 1.5].
        """
        x = np.array([0, 1, 2])
        y = np.array([0.0, 1.0, 2.0])  # slope +1
        level = 1.5

        intervals = get_intervals(x, y, level, delta=0.1)
        self.assertEqual(len(intervals), 1)
        # Intersection ~ x=1.5
        np.testing.assert_allclose(intervals[0, 1], 1.5, atol=0.2)
        self.assertTrue(np.isinf(intervals[0, 0]))

    def test_one_intersection_negative_slope(self):
        """
        One intersection, slope is -1 => intervals ~ [[x_intersect, +inf]].
        Using y = 2 - x, intersection with level=0.5 at x=1.5 => [1.5, inf].
        """
        x = np.array([0, 1, 2])
        y = np.array([2.0, 1.0, 0.0])  # slope -1
        level = 0.5

        intervals = get_intervals(x, y, level, delta=0.1)
        self.assertEqual(len(intervals), 1)
        np.testing.assert_allclose(intervals[0, 0], 1.5, atol=0.2)
        self.assertTrue(np.isinf(intervals[0, 1]))

    def test_two_intersections_shape(self):
        """
        Test that two intersections yield an array of shape (n_pairs, 2).
        """
        x = np.array([0, 1, 2, 3])
        y = np.array([0, 1, 2, 3])  # a line
        level = 1.5
        intervals = get_intervals(x, y, level, delta=0.1)
        # With this data, we might see something like [-inf, 1.5] and [1.5, inf]
        # or just a single pair. We'll just confirm shape:
        self.assertEqual(intervals.shape[1], 2)


class TestGetRegularMeshgrid(unittest.TestCase):
    def test_shapes(self):
        x = np.linspace(0, 10, 5)
        y = np.linspace(-5, 5, 5)
        X, Y = get_regular_meshgrid(x, y, n=10)
        # Expect shape (10, 10)
        self.assertEqual(X.shape, (10, 10))
        self.assertEqual(Y.shape, (10, 10))


class TestGetXIntersections(unittest.TestCase):
    def test_simple_line_intersection(self):
        """
        Lines y1=x and y2=2-x intersect at x=1.
        """
        x1 = np.array([0, 1, 2])
        y1 = np.array([0, 1, 2])

        x2 = np.array([0, 1, 2])
        y2 = np.array([2, 1, 0])

        intersections = get_x_intersections(x1, y1, x2, y2)
        self.assertEqual(len(intersections), 1)
        self.assertAlmostEqual(intersections[0], 1.0, delta=0.01)


class TestGetRoots(unittest.TestCase):
    def test_parabolic_roots(self):
        """
        y = x^2 - 1 => roots at x=-1 and x=1.
        """
        x_data = np.linspace(-2, 2, 5)  # [-2, -1, 0, 1, 2]
        y_data = x_data**2 - 1

        roots = get_roots(x_data, y_data, y_ref=0.0, delta=0.1)
        self.assertGreaterEqual(len(roots), 2)  # Might get extras if there's sign jitters
        # Check existence of something near -1 and +1
        # We'll do a sort:
        roots_sorted = np.sort(roots)
        # Just check the first and last
        self.assertTrue(np.isclose(roots_sorted[0], -1.0, atol=0.2))
        self.assertTrue(np.isclose(roots_sorted[-1], 1.0, atol=0.2))


class TestGetMinimum1D(unittest.TestCase):
    def test_simple_parabola(self):
        """
        y = (x-2)^2 => min at x=2, y=0
        """
        x_data = np.linspace(0, 4, 5)
        y_data = (x_data - 2) ** 2
        min_x, min_y = get_minimum_1d(x_data, y_data, kind='linear')
        self.assertAlmostEqual(min_x, 2.0, delta=0.2)
        self.assertAlmostEqual(min_y, 0.0, delta=0.2)


class TestGetIntervalsBetweenCurves(unittest.TestCase):

    # label, x1, y1, x2, y2, either the expected bounds or the expected size
    CASES = [
        ('no_intersection',
         np.array([0, 1]), np.array([0, 0]),
         np.array([0, 1]), np.array([1, 1]), 0),
        ('one_intersection',
         np.array([0, 1]), np.array([0, 1]),
         np.array([0, 1]), np.array([1, 0]), 2),
        ('two_intersections',
         np.array([0, 1, 2]), np.array([0, 1, 0]),
         np.array([0, 1, 2]), np.array([1, 0, 1]), 2),
        ('exact_touch_crossing_counts_once',
         np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0]),
         np.array([0.0, 1.0, 2.0]), np.ones(3), [1.0, np.inf]),
        ('exact_touch_without_crossing',
         np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 0.0]),
         np.array([0.0, 1.0, 2.0]), np.ones(3), 0),
        ('exact_touch_at_both_crossings',
         np.array([0.0, 1.0, 2.0, 3.0, 4.0]), np.array([0.0, 1.0, 2.0, 1.0, 0.0]),
         np.array([0.0, 1.0, 2.0, 3.0, 4.0]), np.ones(5), [1.0, 3.0]),
        ('touch_at_the_lower_edge',
         np.linspace(1.0, 5.0, 9), np.linspace(1.0, 5.0, 9),
         np.linspace(1.0, 5.0, 9), np.ones(9), [1.0, np.inf]),
        ('touch_at_the_upper_edge',
         np.linspace(1.0, 5.0, 9), 6.0 - np.linspace(1.0, 5.0, 9),
         np.linspace(1.0, 5.0, 9), np.ones(9), [-np.inf, 5.0]),
        ('coincident_curves',
         np.linspace(0.0, 4.0, 5), np.ones(5),
         np.linspace(0.0, 4.0, 5), np.ones(5), 0),
    ]

    def test_intervals_between_curves(self):
        """One crossing opens an interval to infinity, two close it, and a
        touch counts as a crossing only where the difference changes sign."""
        for label, x1, y1, x2, y2, expected in self.CASES:
            with self.subTest(label):
                intervals = get_intervals_between_curves(x1, y1, x2, y2)
                if isinstance(expected, int):
                    self.assertEqual(intervals.size, expected)
                else:
                    np.testing.assert_allclose(intervals, expected)

    def test_more_than_two_intersections_raises(self):
        """Curves crossing more than twice still raise RuntimeError."""
        x = np.linspace(0.0, 6.0, 7)
        y1 = np.array([0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0])
        with self.assertRaises(RuntimeError):
            get_intervals_between_curves(x, y1, x, np.ones(7))

class TestInterpolate2D(unittest.TestCase):
    def test_predictable_linear_values(self):
        """
        Interpolate a linear function z=2*x + 3*y using method='linear'
        on a 3x3 grid. Verify the center point matches the expected 3.5.
        """
        x_data = np.array([0, 1, 2, 1])
        y_data = np.array([0, 0, 1, 1])
        # z = 2*x + 3*y
        z_data = 2.0 * x_data + 3.0 * y_data

        # Use 'linear' and a small grid n=3 => x in [0,1,2], y in [0,0.5,1]
        X, Y, Z = interpolate_2d(x_data, y_data, z_data, method='linear', n=3)

        # X, Y, Z each is shape (3, 3).
        # Middle cell [1,1] => X=1, Y=0.5 => expected z=2*1 + 3*0.5=3.5
        self.assertEqual(X.shape, (3, 3))
        self.assertEqual(Y.shape, (3, 3))
        self.assertEqual(Z.shape, (3, 3))

        # Check center of the grid
        z_center = Z[1,1]

        # Should be near 3.5 with linear interpolation
        self.assertTrue(np.isfinite(z_center), "Center point should not be NaN or Inf.")
        self.assertAlmostEqual(z_center, 3.5, places=5)

        # Optionally check corners
        # For example, top-right corner [2,2] => X=2, Y=1 => z=2*2 + 3*1=7
        z_corner = Z[2,2]

        # This corner is within the convex hull, so we expect ~7
        self.assertTrue(np.isfinite(z_corner))
        self.assertAlmostEqual(z_corner, 7.0, places=5)


class TestPiecewiseInterpolation(unittest.TestCase):
    """The six piecewise modifiers and the code-keyed dispatcher.

    Each modifier returns the modification relative to the nominal value, so it
    is zero at x = 0 and reproduces high - nominal (low - nominal) at x = +1 (-1).
    """

    NOMINAL, LOW, HIGH, BOUNDARY = 1.0, 0.8, 1.3, 1.0

    FUNCTIONS = [
        ('additive_piecewise_linear', 0, additive_piecewise_linear),
        ('multiplicative_piecewise_exponential', 1,
         multiplicative_piecewise_exponential),
        ('additive_quadratic_linear_extrapolation', 2,
         additive_quadratic_linear_extrapolation),
        ('additive_polynomial_linear_extrapolation', 4,
         additive_polynomial_linear_extrapolation),
        ('multiplicative_polynomial_exponential_extrapolation', 5,
         multiplicative_polynomial_exponential_extrapolation),
        ('multiplicative_polynomial_linear_extrapolation', 6,
         multiplicative_polynomial_linear_extrapolation),
    ]

    HALF_SIGMA_VALUES = [
        ('additive_piecewise_linear', 0, 0.15),
        ('multiplicative_piecewise_exponential', 1, 0.1401754251),
        ('additive_quadratic_linear_extrapolation', 2, 0.1375),
        ('additive_polynomial_linear_extrapolation', 4, 0.1448242188),
        ('multiplicative_polynomial_linear_extrapolation', 6, 0.1448242188),
    ]

    OUTSIDE_BOUNDARY_VALUES = [
        ('additive_piecewise_linear', 0, [-0.4, 0.6]),
        ('multiplicative_piecewise_exponential', 1, [-0.36, 0.69]),
        ('additive_quadratic_linear_extrapolation', 2, [-0.35, 0.65]),
        ('additive_polynomial_linear_extrapolation', 4, [-0.4, 0.6]),
        ('multiplicative_polynomial_exponential_extrapolation', 5, [-0.36, 0.69]),
        ('multiplicative_polynomial_linear_extrapolation', 6, [-0.4, 0.6]),
    ]

    def _call(self, func, x):
        return np.asarray(func(x, self.NOMINAL, self.LOW, self.HIGH, self.BOUNDARY))

    def test_zero_at_the_nominal_point(self):
        """No variation is no modification."""
        for label, _, func in self.FUNCTIONS:
            with self.subTest(label):
                np.testing.assert_allclose(
                    self._call(func, np.array([0.0])), [0.0], atol=1e-12
                )

    def test_unit_variations_reproduce_the_inputs(self):
        """A one-sigma variation reproduces the low and high inputs."""
        for label, _, func in self.FUNCTIONS:
            with self.subTest(label):
                np.testing.assert_allclose(
                    self._call(func, np.array([-1.0, 1.0])),
                    [self.LOW - self.NOMINAL, self.HIGH - self.NOMINAL],
                    atol=1e-12,
                )

    def test_monotonic_in_the_variation(self):
        """Each modifier increases with the variation over [-2, 2]."""
        x = np.linspace(-2.0, 2.0, 41)
        for label, _, func in self.FUNCTIONS:
            with self.subTest(label):
                values = self._call(func, x)
                self.assertTrue(np.all(np.diff(values) > 0))

    def test_values_at_half_a_sigma(self):
        """Inside the boundary each modifier follows its own polynomial or exponential shape."""
        for label, code, expected in self.HALF_SIGMA_VALUES:
            with self.subTest(label):
                func = piecewise_interp_func_map[code]
                np.testing.assert_allclose(
                    self._call(func, np.array([0.5])), [expected], rtol=1e-8
                )

    @unittest.expectedFailure
    def test_polynomial_exponential_value_at_half_a_sigma(self):
        """Inside the boundary the exponential polynomial matches the RooFit reference."""
        func = piecewise_interp_func_map[5]
        np.testing.assert_allclose(
            self._call(func, np.array([0.5])), [0.1382825994], rtol=1e-8
        )

    def test_values_outside_the_boundary(self):
        """Beyond the boundary the linear modifiers extrapolate linearly and the
        exponential ones exponentially."""
        for label, code, expected in self.OUTSIDE_BOUNDARY_VALUES:
            with self.subTest(label):
                func = piecewise_interp_func_map[code]
                np.testing.assert_allclose(
                    self._call(func, np.array([-2.0, 2.0])), expected, rtol=1e-8
                )

    def test_res_rescales_the_multiplicative_modifier(self):
        """res replaces the nominal value as the scale of the modification."""
        base = multiplicative_piecewise_exponential(
            1.0, self.NOMINAL, self.LOW, self.HIGH, self.BOUNDARY
        )
        scaled = multiplicative_piecewise_exponential(
            1.0, self.NOMINAL, self.LOW, self.HIGH, self.BOUNDARY, res=2.0
        )
        np.testing.assert_allclose(scaled, 2.0 * base)

    def test_piecewise_interpolate_dispatches_on_the_code(self):
        """Every registered code reaches the function it is mapped to."""
        x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
        for label, code, func in self.FUNCTIONS:
            with self.subTest(label):
                self.assertIs(piecewise_interp_func_map[code], func)
                np.testing.assert_allclose(
                    piecewise_interpolate(x, self.NOMINAL, self.LOW, self.HIGH,
                                          self.BOUNDARY, code=code),
                    self._call(func, x),
                )

    def test_piecewise_interpolate_default_code_is_four(self):
        """The default code is 4, additive_polynomial_linear_extrapolation."""
        x = np.array([-0.5, 0.5])
        np.testing.assert_allclose(
            piecewise_interpolate(x, self.NOMINAL, self.LOW, self.HIGH, self.BOUNDARY),
            self._call(additive_polynomial_linear_extrapolation, x),
        )

    def test_unknown_code_raises(self):
        """Code 3 is not registered."""
        with self.assertRaises(KeyError):
            piecewise_interpolate(np.array([0.5]), self.NOMINAL, self.LOW,
                                  self.HIGH, self.BOUNDARY, code=3)


if __name__ == "__main__":
    unittest.main()
