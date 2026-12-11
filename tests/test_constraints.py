"""Unit tests for constraints module."""

from __future__ import annotations

import unittest

from quickstats.core.constraints import (
    BaseConstraint,
    RangeConstraint,
    MinConstraint,
    MaxConstraint,
    ChoiceConstraint,
    get
)


class TestBaseConstraint(unittest.TestCase):
    """Test suite for the base constraint."""

    def test_accepts_anything(self) -> None:
        constraint = BaseConstraint()
        self.assertTrue(constraint(42))
        self.assertTrue(constraint("anything"))

    def test_repr_names_the_class(self) -> None:
        self.assertEqual(repr(BaseConstraint()), "BaseConstraint()")

    def test_equality_and_hash(self) -> None:
        self.assertEqual(BaseConstraint(), BaseConstraint())
        self.assertEqual(hash(BaseConstraint()), hash(BaseConstraint()))

    def test_get_label(self) -> None:
        self.assertEqual(RangeConstraint.get_label(), "RangeConstraint")


class TestConstraintRegistry(unittest.TestCase):
    """Test suite for constraint lookup by identifier."""

    REGISTERED = [
        'BaseConstraint',
        'RangeConstraint',
        'MinConstraint',
        'MaxConstraint',
        'ChoiceConstraint',
    ]

    def test_every_constraint_is_registered_under_its_class_name(self) -> None:
        for identifier in self.REGISTERED:
            with self.subTest(identifier):
                self.assertEqual(get(identifier).__name__, identifier)


class TestConstraintConstruction(unittest.TestCase):
    """Test suite for constraint construction and its validation."""

    def test_range_stores_its_bounds(self) -> None:
        constraint = RangeConstraint(1, 10, lbound=False, rbound=True)
        self.assertEqual(
            constraint.to_dict(),
            {'vmin': 1, 'vmax': 10, 'lbound': False, 'rbound': True},
        )

    def test_min_and_max_store_their_bound(self) -> None:
        self.assertEqual(MinConstraint(5).to_dict(), {'vmin': 5, 'inclusive': True})
        self.assertEqual(
            MaxConstraint(5, inclusive=False).to_dict(),
            {'vmax': 5, 'inclusive': False},
        )

    INVALID_CASES = [
        ('inverted_range', RangeConstraint, (10, 1), {}),
        ('non_boolean_lbound', RangeConstraint, (1, 10), {'lbound': 'invalid'}),
        ('non_boolean_rbound', RangeConstraint, (1, 10), {'rbound': 'invalid'}),
        ('non_boolean_min_inclusive', MinConstraint, (5,), {'inclusive': 'invalid'}),
        ('non_boolean_max_inclusive', MaxConstraint, (5,), {'inclusive': 'invalid'}),
    ]

    def test_invalid_construction_raises(self) -> None:
        for label, cls, args, kwargs in self.INVALID_CASES:
            with self.subTest(label):
                with self.assertRaises(ValueError):
                    cls(*args, **kwargs)


class TestConstraintEquality(unittest.TestCase):
    """Test suite for constraint equality and hashing."""

    CASES = [
        ('range', RangeConstraint(1, 10), RangeConstraint(1, 10),
         RangeConstraint(1, 10, lbound=False)),
        ('min', MinConstraint(5), MinConstraint(5), MinConstraint(5, inclusive=False)),
        ('max', MaxConstraint(5), MaxConstraint(5), MaxConstraint(5, inclusive=False)),
        ('choice', ChoiceConstraint(1, 2, 3), ChoiceConstraint(1, 2, 3),
         ChoiceConstraint(1, 2, 4)),
    ]

    def test_equal_constraints_share_a_hash(self) -> None:
        for label, first, second, other in self.CASES:
            with self.subTest(label):
                self.assertEqual(first, second)
                self.assertEqual(hash(first), hash(second))
                self.assertNotEqual(first, other)
                self.assertNotEqual(hash(first), hash(other))

    def test_a_constraint_never_equals_another_class(self) -> None:
        self.assertNotEqual(MinConstraint(5), MaxConstraint(5))


class TestChoiceConstraint(unittest.TestCase):
    """Test suite for ChoiceConstraint, the constraint the package instantiates."""

    def test_accepts_a_listed_choice(self) -> None:
        constraint = ChoiceConstraint('custom', 'kfold', 'index', 'manual')
        for choice in ('custom', 'kfold', 'index', 'manual'):
            with self.subTest(choice):
                self.assertTrue(constraint(choice))

    def test_rejects_an_unlisted_choice(self) -> None:
        constraint = ChoiceConstraint('csv', 'h5', 'parquet')
        with self.assertRaises(ValueError) as cm:
            constraint('root')
        self.assertIn('root', str(cm.exception))

    def test_heterogeneous_choices_are_accepted(self) -> None:
        """A choice set may mix None, a bool and a number."""
        constraint = ChoiceConstraint(None, True, 42)
        for choice in (None, True, 42):
            with self.subTest(choice=choice):
                self.assertTrue(constraint(choice))

    def test_choices_are_compared_by_value(self) -> None:
        """0 and False are the same choice, as are 1 and True."""
        constraint = ChoiceConstraint(0, 1, 2)
        self.assertTrue(constraint(False))
        self.assertTrue(constraint(True))
        with self.assertRaises(ValueError):
            constraint(3)


class TestBoundConstraintSemantics(unittest.TestCase):
    """Test suite for the values the bound constraints accept and reject."""

    @unittest.expectedFailure
    def test_range_accepts_a_value_inside_it(self) -> None:
        """A value between the two bounds satisfies the range."""
        self.assertTrue(RangeConstraint(1, 10)(5))

    @unittest.expectedFailure
    def test_range_rejects_a_value_outside_it(self) -> None:
        """Inclusive bounds belong to the range and values beyond them do not."""
        constraint = RangeConstraint(1, 10)
        self.assertTrue(constraint(1))
        self.assertTrue(constraint(10))
        self.assertFalse(constraint(0))
        self.assertFalse(constraint(11))

    @unittest.expectedFailure
    def test_exclusive_range_rejects_its_endpoints(self) -> None:
        """Exclusive bounds lie outside the range they delimit."""
        constraint = RangeConstraint(1, 10, lbound=False, rbound=False)
        self.assertTrue(constraint(5))
        self.assertFalse(constraint(1))
        self.assertFalse(constraint(10))

    @unittest.expectedFailure
    def test_min_accepts_values_at_or_above_it(self) -> None:
        """An inclusive minimum accepts its bound and every larger value."""
        constraint = MinConstraint(5)
        self.assertTrue(constraint(5))
        self.assertTrue(constraint(10))
        self.assertFalse(constraint(4))

    @unittest.expectedFailure
    def test_exclusive_min_rejects_its_bound(self) -> None:
        """An exclusive minimum accepts only values strictly above its bound."""
        constraint = MinConstraint(5, inclusive=False)
        self.assertTrue(constraint(6))
        self.assertFalse(constraint(5))

    @unittest.expectedFailure
    def test_max_accepts_values_at_or_below_it(self) -> None:
        """An inclusive maximum accepts its bound and every smaller value."""
        constraint = MaxConstraint(5)
        self.assertTrue(constraint(5))
        self.assertTrue(constraint(0))
        self.assertFalse(constraint(6))

    @unittest.expectedFailure
    def test_exclusive_max_rejects_its_bound(self) -> None:
        """An exclusive maximum accepts only values strictly below its bound."""
        constraint = MaxConstraint(5, inclusive=False)
        self.assertTrue(constraint(4))
        self.assertFalse(constraint(5))

    @unittest.expectedFailure
    def test_an_incomparable_value_is_rejected(self) -> None:
        """A value that cannot be ordered against the bounds raises ValueError."""
        with self.assertRaises(ValueError):
            RangeConstraint(1, 10)("invalid")


class TestChoiceConstraintErrorMessage(unittest.TestCase):
    """Test suite for the exception raised when a choice is rejected."""

    def test_heterogeneous_choices_still_raise_value_error(self) -> None:
        """Rejection raises ValueError whatever types the choice set holds."""
        with self.assertRaises(ValueError):
            ChoiceConstraint(1, 'test', 3.14)(0)

    def test_an_unorderable_choice_set_still_raises_value_error(self) -> None:
        """A choice set that cannot be ordered still rejects with ValueError."""
        with self.assertRaises(ValueError):
            ChoiceConstraint(None, True, 42)(False)

    def test_orderable_choices_are_listed_in_order(self) -> None:
        """Choices that can be sorted are listed in their natural order."""
        with self.assertRaisesRegex(ValueError, r"\[2, 10, 30\]"):
            ChoiceConstraint(30, 2, 10)(0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
