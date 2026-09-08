"""Unit tests for core.mappings module."""

import unittest
from copy import deepcopy
from typing import Any

import numpy as np

from quickstats.core.mappings import (
    NestedDict,
    concat,
    concatenate,
    merge_classattr,
    recursive_update,
)
from quickstats.core.trees import NamedTreeNode


class TestRecursiveUpdate(unittest.TestCase):
    """Test recursive_update functionality."""

    def setUp(self):
        self.base_dict = {
            'a': 1,
            'b': {
                'c': 2,
                'd': {'e': 3}
            }
        }

    def test_simple_update(self):
        """Test basic dictionary update."""
        update_dict = {'a': 10, 'x': 20}
        result = recursive_update(self.base_dict.copy(), update_dict)

        self.assertEqual(result['a'], 10)
        self.assertEqual(result['x'], 20)
        self.assertEqual(result['b']['c'], 2)

    def test_nested_update(self):
        """Test updating nested dictionaries."""
        update_dict = {
            'b': {
                'c': 20,
                'd': {'f': 30}
            }
        }
        result = recursive_update(self.base_dict.copy(), update_dict)

        self.assertEqual(result['b']['c'], 20)
        self.assertEqual(result['b']['d']['e'], 3)
        self.assertEqual(result['b']['d']['f'], 30)

    def test_none_values(self):
        """Test handling of None values."""
        update_dict = {'a': None, 'b': {'c': None}}
        result = recursive_update(self.base_dict.copy(), update_dict)

        self.assertIsNone(result['a'])
        self.assertIsNone(result['b']['c'])

    def test_new_nested_structure(self):
        """Test creating new nested structures."""
        update_dict = {'new': {'nested': {'value': 42}}}
        result = recursive_update(self.base_dict.copy(), update_dict)

        self.assertEqual(result['new']['nested']['value'], 42)

    def test_a_mapping_and_a_scalar_replace_each_other(self):
        """A value of another kind replaces the stored one; a source mapping is
        stored by reference.
        """
        result = recursive_update(deepcopy(self.base_dict), {'b': 5})
        self.assertEqual(result, {'a': 1, 'b': 5})

        update_dict = {'a': {'x': 1}}
        target = {'a': 1}
        result = recursive_update(target, update_dict)
        self.assertIs(result, target)
        self.assertEqual(result, {'a': {'x': 1}})
        self.assertIs(result['a'], update_dict['a'])


class TestConcatenate(unittest.TestCase):
    """Test concatenate functionality."""

    def setUp(self):
        self.dict1 = {'a': 1, 'b': {'c': 2}}
        self.dict2 = {'b': {'d': 3}, 'e': 4}

    def test_basic_concatenation(self):
        """Test basic dictionary concatenation."""
        result = concatenate([self.dict1, self.dict2])

        self.assertEqual(result['a'], 1)
        self.assertEqual(result['b']['c'], 2)
        self.assertEqual(result['b']['d'], 3)
        self.assertEqual(result['e'], 4)

    def test_copy_option(self):
        """Test copy parameter behavior."""
        values = np.arange(4)
        self.dict1['b']['values'] = values
        self.dict1['b']['settings'] = {'location': 0.0}
        self.dict2['b']['settings'] = {'scale': 1.0}

        structural = concatenate([self.dict1, self.dict2], copy=False)
        self.assertNotIn('d', self.dict1['b'])
        self.assertNotIn('scale', self.dict1['b']['settings'])
        self.assertIsNot(structural['b'], self.dict1['b'])
        self.assertIsNot(structural['b'], self.dict2['b'])
        self.assertIsNot(
            structural['b']['settings'],
            self.dict1['b']['settings'],
        )
        self.assertIsNot(
            structural['b']['settings'],
            self.dict2['b']['settings'],
        )
        self.assertEqual(
            structural['b']['settings'],
            {'location': 0.0, 'scale': 1.0},
        )
        self.assertIs(structural['b']['values'], values)

        deep = concatenate([self.dict1, self.dict2], copy=True)
        self.assertIsNot(deep['b']['values'], values)

    def test_later_value_replaces_value_of_a_different_kind(self):
        result = concatenate([
            {'scalar': {'value': 1}, 'mapping': 2},
            {'scalar': 3, 'mapping': {'value': 4}},
        ])

        self.assertEqual(
            result,
            {'scalar': 3, 'mapping': {'value': 4}},
        )

    def test_none_handling(self):
        """Test handling of None values in input sequence."""
        result = concatenate([self.dict1, None, self.dict2])

        self.assertEqual(result['a'], 1)
        self.assertEqual(result['e'], 4)

    def test_empty_input(self):
        """Test concatenation with empty input."""
        result = concatenate([])
        self.assertEqual(result, {})

    def test_rejects_cyclic_mapping_structure(self):
        cyclic = {}
        cyclic['self'] = cyclic

        with self.assertRaisesRegex(
            ValueError,
            'cyclic mappings cannot be merged recursively',
        ):
            concatenate([cyclic])

    def test_concat_takes_a_node_as_component(self):
        tree = NamedTreeNode()
        tree['plot'] = {'marker': 'o'}
        tree['legend'] = {'loc': 'best'}
        tree['run2.plot'] = {'marker': 's'}

        merged = concat((tree, {'plot': {'lw': 2}}), copy=True)
        # first-level entries only, deep-merged with the plain dict
        self.assertEqual(merged, {'plot': {'marker': 'o', 'lw': 2},
                                  'legend': {'loc': 'best'}})
        # copy=True detaches the result from the stored entries
        self.assertIsNot(merged['legend'], tree.get('legend'))


class TestNestedDict(unittest.TestCase):
    """Test NestedDict class functionality."""

    def setUp(self):
        self.nested = NestedDict({'a': 1, 'b': {'c': 2, 'd': 3}})

    def test_merge_operators(self):
        """merge() and &= update the dictionary in place; & returns a new NestedDict."""
        other = {'b': {'e': 4}, 'f': 5}

        def merge(nested):
            nested.merge(other)
            return nested

        def and_(nested):
            return nested & other

        def iand(nested):
            nested &= other
            return nested

        cases = [
            ('merge', merge, True),
            ('and', and_, False),
            ('iand', iand, True),
        ]
        for label, operate, in_place in cases:
            with self.subTest(label):
                nested = NestedDict({'a': 1, 'b': {'c': 2, 'd': 3}})
                result = operate(nested)

                self.assertIsInstance(result, NestedDict)
                self.assertEqual(result['b'], {'c': 2, 'd': 3, 'e': 4})
                self.assertEqual(result['f'], 5)
                if in_place:
                    self.assertIs(result, nested)
                else:
                    self.assertIsNot(result, nested)
                    self.assertNotIn('e', nested['b'])
                    self.assertIsNot(result['b'], nested['b'])
                    self.assertIsNot(result['b'], other['b'])

    def test_merge_none(self):
        """Test merge with None."""
        original = deepcopy(self.nested)
        self.nested.merge(None)

        self.assertEqual(self.nested, original)

    def test_merge_rejects_a_non_mapping(self):
        """merge() and &= accept only a Mapping or None and otherwise leave the
        dictionary unchanged.
        """
        with self.assertRaisesRegex(TypeError, 'Expected Mapping, got list'):
            self.nested.merge([('b', 1)])
        self.assertEqual(self.nested, {'a': 1, 'b': {'c': 2, 'd': 3}})

        with self.assertRaisesRegex(TypeError, 'Expected Mapping'):
            self.nested &= 'x'

    def test_copy(self):
        """Test copy method."""
        # Shallow copy
        shallow = self.nested.copy()
        shallow['a'] = 100
        self.assertEqual(self.nested['a'], 1)
        shallow['b']['c'] = 200
        self.assertEqual(self.nested['b']['c'], 200)  # Nested dict is shared

        # Deep copy
        deep = self.nested.copy(deep=True)
        deep['b']['c'] = 300
        self.assertEqual(self.nested['b']['c'], 200)  # Nested dict is separate


class TestMergeClassAttr(unittest.TestCase):
    """Test merge_classattr functionality."""

    def setUp(self):
        class Base:
            data = {'a': 1}

        class Child(Base):
            data = {'b': 2}

        class GrandChild(Child):
            data = {'c': 3}

        self.Base = Base
        self.Child = Child
        self.GrandChild = GrandChild

    def test_attributes_merge_along_the_mro(self):
        """Bases contribute first and a subclass overrides the keys it redefines."""
        class Over(self.Child):
            data = {'a': 9}

        cases = [
            ('base', self.Base, {'a': 1}),
            ('child', self.Child, {'a': 1, 'b': 2}),
            ('grandchild', self.GrandChild, {'a': 1, 'b': 2, 'c': 3}),
            ('subclass-overrides', Over, {'a': 9, 'b': 2}),
        ]
        for label, cls, expected in cases:
            with self.subTest(label):
                self.assertEqual(merge_classattr(cls, 'data'), expected)

    def test_copy_option(self):
        """Test copy parameter behavior."""
        result = merge_classattr(self.Child, 'data', copy=True)
        self.Base.data['a'] = 100

        self.assertEqual(result['a'], 1)  # Should not be affected

        values = np.arange(4)

        class Base2:
            data = {'summary': {'values': values, 'location': 0.0}}

        class Child2(Base2):
            data = {'summary': {'scale': 1.0}}

        copied = merge_classattr(Child2, 'data', copy=True)
        self.assertIsNot(copied['summary']['values'], values)
        self.assertEqual(copied['summary']['values'].tolist(), [0, 1, 2, 3])
        self.assertEqual(
            set(copied['summary']),
            {'values', 'location', 'scale'},
        )

    def test_default_merge_owns_mapping_structure(self):
        values = np.arange(4)

        class Base:
            data = {'summary': {'values': values, 'location': 0.0}}

        class Child(Base):
            data = {'summary': {'scale': 1.0}}

        result = merge_classattr(Child, 'data')

        self.assertEqual(
            set(result['summary']),
            {'values', 'location', 'scale'},
        )
        self.assertEqual(result['summary']['location'], 0.0)
        self.assertEqual(result['summary']['scale'], 1.0)
        self.assertNotIn('scale', Base.data['summary'])
        self.assertIsNot(result['summary'], Base.data['summary'])
        self.assertIsNot(result['summary'], Child.data['summary'])
        self.assertIs(result['summary']['values'], values)

    def test_missing_attribute(self):
        """Test handling of missing attributes."""
        class Empty:
            pass

        result = merge_classattr(Empty, 'data')
        self.assertEqual(result, {})

    def test_custom_parser(self):
        """Test custom parser function."""
        def parser(data: dict[str, Any]) -> dict[str, Any]:
            return {k.upper(): v * 2 for k, v in data.items()}

        result = merge_classattr(self.Child, 'data', parse=parser)

        self.assertEqual(result['A'], 2)
        self.assertEqual(result['B'], 4)

if __name__ == '__main__':
    unittest.main()
