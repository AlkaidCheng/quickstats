"""Unit tests for core.trees module."""

import copy
import unittest
from dataclasses import FrozenInstanceError, replace
from typing import Optional, Any

from quickstats.core.trees import (
    DomainStore,
    NodeConfig,
    NamedTreeNode,
    ValidationError,
    DomainError,
    as_domains
)
from quickstats.core.typing import NOTSET

class TestNodeConfig(unittest.TestCase):
    """Test NodeConfig functionality."""

    def test_default_config(self):
        """Test default configuration values."""
        config = NodeConfig()

        self.assertEqual(config.separator, '.')
        self.assertTrue(config.allow_empty_data)
        self.assertFalse(config.validate_names)
        self.assertFalse(config.validate_data_type)
        self.assertEqual(config.name_pattern, r'^[a-zA-Z][a-zA-Z0-9_]*$')

    def test_config_is_frozen(self):
        """A config is a value: settings change by making a new one."""
        config = NodeConfig()
        with self.assertRaises(FrozenInstanceError):
            config.validate_names = True
        self.assertFalse(config.validate_names)
        self.assertTrue(replace(config, validate_names=True).validate_names)

class TestNamedTreeNode(unittest.TestCase):
    """Test NamedTreeNode functionality."""

    def setUp(self):
        self.root = NamedTreeNode[str]("root", "root_data")

    def test_basic_operations(self):
        """Test basic node operations."""
        # Add child
        child = NamedTreeNode("child1", "child1_data")
        self.root.add_child(child)

        self.assertEqual(self.root.get("child1"), "child1_data")
        self.assertEqual(len(list(self.root)), 1)

        # Remove child
        removed = self.root.remove_child("child1")
        self.assertEqual(removed.data, "child1_data")
        self.assertEqual(len(list(self.root)), 0)

    def test_domain_operations(self):
        """Test domain-style operations."""
        # Set with domain
        self.root.set("data1", "child1.grandchild1")
        self.root.set("data2", "child1.grandchild2")

        # Get with domain
        self.assertEqual(self.root.get("child1.grandchild1"), "data1")
        self.assertEqual(self.root.get("child1.grandchild2"), "data2")

        # Check domain exists
        self.assertTrue("child1.grandchild1" in self.root)
        self.assertFalse("invalid.path" in self.root)

    def test_traversal(self):
        """Test tree traversal."""
        # Setup tree
        self.root["a.b.c"] = "data1"
        self.root["a.b.d"] = "data2"

        # Test traverse method
        node = self.root.traverse("a", "b")
        self.assertIsNotNone(node)
        self.assertEqual(node.get("c"), "data1")
        self.assertEqual(node.get("d"), "data2")

        # Test traverse_domain method
        node = self.root.traverse_domain("a.b")
        self.assertIsNotNone(node)
        self.assertEqual(node.get("c"), "data1")

    def test_dict_operations(self):
        """Test dictionary-style operations."""
        # Dictionary update
        self.root |= {
            "name": "child1",
            "data": "child1_data",
            "children": {
                "grandchild1": {
                    "name": "grandchild1",
                    "data": "gc1_data"
                }
            }
        }

        self.assertEqual(self.root.get("child1.grandchild1"), "gc1_data")

    def test_validation(self):
        """Test node validation."""
        strict = replace(NamedTreeNode.DEFAULT_CONFIG, validate_names=True)

        # Valid name
        valid_node = NamedTreeNode("valid_name", "data", config=strict)
        self.root.add_child(valid_node)

        # Invalid name
        with self.assertRaises(ValidationError):
            NamedTreeNode("123invalid", "data", config=strict)

    def test_config_is_shared_until_customized(self):
        """Nodes share the default config; customizing one isolates it."""
        other = NamedTreeNode("other")
        self.assertIs(self.root.config, other.config)
        self.assertIs(self.root.config, NamedTreeNode.DEFAULT_CONFIG)

        self.root.configure(validate_names=True)
        self.assertTrue(self.root.config.validate_names)
        self.assertFalse(other.config.validate_names)
        self.assertFalse(NamedTreeNode.DEFAULT_CONFIG.validate_names)

    def test_config_cannot_be_mutated_in_place(self):
        """The shared default is frozen, so a stray write cannot go global."""
        with self.assertRaises(FrozenInstanceError):
            self.root.config.validate_names = True
        self.assertFalse(NamedTreeNode.DEFAULT_CONFIG.validate_names)

    def test_subtree_inherits_the_root_config(self):
        """Nodes created under a node adopt its config."""
        self.root.configure(validate_names=True)
        with self.assertRaises(DomainError):
            self.root["2sigma"] = 1

        permissive = NamedTreeNode("permissive")
        permissive["2sigma"] = 1
        self.assertEqual(permissive["2sigma"], 1)

    def test_copies_keep_their_config(self):
        """A copy resolves by the same rules as its original."""
        self.root.configure(validate_names=True)
        self.assertTrue(self.root.copy().config.validate_names)
        self.assertTrue(copy.deepcopy(self.root).config.validate_names)

    def test_type_validation(self):
        """Test data type validation."""
        typed_node = NamedTreeNode[int]("numbers")
        typed_node.configure(validate_data_type=True)

        # Valid type
        typed_node.set(42, "valid")

        # Invalid type
        with self.assertRaises(ValidationError):
            typed_node.set("not a number", "invalid")

    def test_copy_operations(self):
        """Test copy operations."""
        # Setup original
        self.root["a.b.c"] = "data1"

        # Shallow copy
        shallow = self.root.copy()
        shallow["a.b.c"] = "changed"
        self.assertEqual(self.root["a.b.c"], "data1")

        # Deep copy
        deep = self.root.copy(deep=True)
        deep["a.b.c"] = "changed"
        self.assertEqual(self.root["a.b.c"], "data1")

    def test_merge_operations(self):
        """Test merge operations."""
        # Setup trees
        tree1 = NamedTreeNode[str]("root")
        tree1["a.b"] = "data1"

        tree2 = NamedTreeNode[str]("root")
        tree2["a.c"] = "data2"

        # Test merge
        tree1.merge(tree2)
        self.assertEqual(tree1["a.b"], "data1")
        self.assertEqual(tree1["a.c"], "data2")

    def test_error_handling(self):
        """Test error handling."""
        # Invalid node type
        with self.assertRaises(TypeError):
            self.root.add_child("not a node")

        # Domain not found
        with self.assertRaises(KeyError):
            _ = self.root["invalid.path"]

        # Duplicate child name
        child = NamedTreeNode("child", "data")
        self.root.add_child(child)
        with self.assertRaises(ValidationError):
            self.root.add_child(child)

class TestTreeDataTypes(unittest.TestCase):
    """Test tree with different data types."""

    def test_int_tree(self):
        """Test tree with integer data."""
        tree = NamedTreeNode[int]("numbers")
        tree["a"] = 1
        tree["b"] = 2

        self.assertEqual(tree["a"], 1)
        self.assertIsInstance(tree["a"], int)

    def test_optional_data(self):
        """Test tree with optional data."""
        tree = NamedTreeNode[Optional[str]]("optional")
        tree["a"] = "data"
        tree["b"] = None

        self.assertEqual(tree["a"], "data")
        self.assertIsNone(tree["b"])

    def test_any_data(self):
        """Test tree with Any data type."""
        tree = NamedTreeNode[Any]("any")
        tree["a"] = 1
        tree["b"] = "string"
        tree["c"] = [1, 2, 3]

        self.assertEqual(tree["a"], 1)
        self.assertEqual(tree["b"], "string")
        self.assertEqual(tree["c"], [1, 2, 3])

class TestScopeResolution(unittest.TestCase):
    """A scope addresses a domain when it matches any suffix of it, with the
    wildcard matching characters within one component; specificity is how
    much of the domain the scope addresses."""

    def setUp(self):
        self.tree = NamedTreeNode[str]("root")

    def order(self, domain, scopes):
        return self.tree.matching_scopes(domain, scopes=scopes)

    # --- the ordering rule ---

    def test_scopes_order_by_structural_specificity(self):
        # the exact full scope wins; the same-depth wildcards follow, by
        # pinned literals; the bare leaf '1sigma' addresses least and
        # comes last
        scopes = ['1sigma', 'primary.*', 'primary.*sigma', 'primary.1sigma']
        self.assertEqual(
            self.order('primary.1sigma', scopes),
            ['primary.1sigma', 'primary.*sigma', 'primary.*', '1sigma'])

    def test_an_exact_scope_beats_a_same_depth_wildcard(self):
        self.assertEqual(
            self.order('alt.BM1.1sigma', ['alt.*.1sigma', 'alt.BM1.1sigma']),
            ['alt.BM1.1sigma', 'alt.*.1sigma'])

    def test_a_deeper_wildcard_beats_a_shallower_exact_scope(self):
        # addressing more components of the domain outranks exactness at
        # lesser depth
        self.assertEqual(
            self.order('alt.BM1.1sigma', ['alt.*.1sigma', 'BM1.1sigma']),
            ['alt.*.1sigma', 'BM1.1sigma'])

    def test_the_winning_scope_is_name_length_independent(self):
        # the winner must not flip on how long the middle component is named
        for name in ['BM1', 'kl1p0kt1p0', 'x', 'longbenchmarkname', 'k2v0']:
            order = self.order(f'alt.{name}.expected',
                               ['alt.*.expected', f'{name}.expected'])
            self.assertEqual(order[0], 'alt.*.expected')

    def test_a_wildcard_pinning_more_components_beats_a_bare_leaf(self):
        self.assertEqual(
            self.order('alt.BM1.expected', ['alt.*.expected', 'expected']),
            ['alt.*.expected', 'expected'])

    def test_the_full_mixed_cascade_order(self):
        scopes = ['alt.BM1.expected', 'alt.*.expected', 'BM1.expected',
                  'expected', '*.expected', 'alt.*', '*']
        self.assertEqual(
            self.order('alt.BM1.expected', scopes),
            ['alt.BM1.expected', 'alt.*.expected', 'BM1.expected',
             '*.expected', 'expected', '*'])

    def test_a_partial_wildcard_pins_more_than_a_bare_one(self):
        # within a component, the literal characters count: 'obs_*' pins the
        # 'obs_' prefix, a bare '*' pins nothing
        self.assertEqual(self.order('obs_a', ['obs_a', 'obs_*', '*']),
                         ['obs_a', 'obs_*', '*'])
        self.assertEqual(
            self.order('primary.1sigma', ['primary.*sigma', 'primary.*']),
            ['primary.*sigma', 'primary.*'])

    def test_partial_specificity_ignores_the_scope_length(self):
        # only literals *inside* the wildcard component count, never the
        # whole scope, so a longer exact prefix does not out-rank on length
        for name in ['a', 'longbenchmarkname']:
            self.assertEqual(
                self.order(f'{name}.obs_x', [f'{name}.obs_*', f'{name}.*']),
                [f'{name}.obs_*', f'{name}.*'])

    def test_a_wildcard_free_domain_orders_as_a_suffix_cascade(self):
        self.assertEqual(self.order('a.b.c', ['c', 'b.c', 'a.b.c']),
                         ['a.b.c', 'b.c', 'c'])

    def test_a_wildcard_stays_within_one_component(self):
        self.assertEqual(self.order('a.b', ['a.*']), ['a.*'])
        self.assertEqual(self.order('a.b.c', ['a.*']), [])
        self.assertEqual(self.order('a.b.c', ['a.*.*']), ['a.*.*'])
        self.assertEqual(self.order('obs_', ['obs_*']), ['obs_*'])

    def test_a_component_scope_may_match_a_domain_suffix(self):
        self.assertEqual(self.order('x.a.b', ['a.*']), ['a.*'])

    def test_repeated_wildcards_preserve_literal_order(self):
        self.assertEqual(self.order('a' * 24, ['*' * 10 + 'z']), [])
        self.assertEqual(self.order('ababac', ['*a*b*a*c']), ['*a*b*a*c'])

    def test_a_scope_matches_any_suffix_of_the_domain(self):
        self.assertEqual(self.order('a.b.c', ['c']), ['c'])

    def test_a_non_matching_scope_is_dropped(self):
        self.assertEqual(
            self.order('primary.1sigma', ['secondary.*', 'primary.expected']),
            [])

    def test_every_separator_in_a_domain_cascades(self):
        # nothing in a domain is atomic: each separator opens a scope
        self.assertEqual(
            self.order('secondary.quantile.obs', ['obs', 'quantile.obs']),
            ['quantile.obs', 'obs'])

    def test_only_the_wildcard_is_a_metacharacter(self):
        # a regex/glob metacharacter in a name matches itself, nothing else
        self.assertEqual(self.order('a[x]', ['a[x]']), ['a[x]'])
        self.assertEqual(self.order('ax', ['a[x]']), [])

    def test_the_order_is_total_for_equal_length_scopes(self):
        self.assertEqual(self.order('ab', ['*b', 'a*']), ['*b', 'a*'])

    # --- candidate domains ---

    def test_candidate_domains_break_a_specificity_tie(self):
        # equally specific scopes are separated by the order their domains
        # are given, so the first candidate outranks the second
        scopes = ['name', 'b.name', 'a.name']
        self.assertEqual(self.order(('b.name', 'a.name'), scopes),
                         ['b.name', 'a.name', 'name'])
        self.assertEqual(self.order(('a.name', 'b.name'), scopes),
                         ['a.name', 'b.name', 'name'])

    def test_candidate_priority_does_not_beat_specificity(self):
        # priority separates equals; it never lifts a less specific scope
        self.assertEqual(self.order(('name', 'a.name'), ['name', 'a.name']),
                         ['a.name', 'name'])

    def test_equal_scopes_order_by_the_earlier_candidate(self):
        self.assertEqual(self.order(('b.name', 'a.name'), ['name', 'b.*', 'a.*']),
                         ['b.*', 'a.*', 'name'])

    def test_the_tree_domains_are_the_default_scopes(self):
        for domain in ('a.name', 'b.name', 'name'):
            self.tree[domain] = domain
        self.assertEqual(self.tree.matching_scopes(('b.name', 'a.name')),
                         ['b.name', 'a.name', 'name'])

    def test_target_items_include_the_scope_and_stored_value(self):
        for domain, value in [('a.name', 'A'), ('b.name', 'B'),
                              ('name', 'default')]:
            self.tree[domain] = value
        self.assertEqual(
            list(self.tree.iter_target_items('name', ('b', 'a'))),
            [('b.name', 'B'), ('a.name', 'A'), ('name', 'default')],
        )

    def test_target_items_preserve_none_and_skip_dataless_nodes(self):
        tree = NamedTreeNode[Optional[str]]('root')
        tree['a.name.leaf'] = 'leaf'
        tree['b.name'] = None
        tree['name'] = 'default'
        self.assertEqual(
            list(tree.iter_target_items('name', 'a')),
            [('name', 'default')],
        )
        self.assertEqual(
            list(tree.iter_target_items('name', 'b')),
            [('b.name', None), ('name', 'default')],
        )

    def test_target_items_honor_exact_lookup_and_the_tree_separator(self):
        tree = NamedTreeNode[str]('root', separator='/')
        tree['a/name'] = 'scoped'
        tree['name'] = 'default'
        tree['*'] = 'wildcard'
        self.assertEqual(
            list(tree.iter_target_items('name', 'a', fallback=False)),
            [('a/name', 'scoped')],
        )
        self.assertEqual(
            list(tree.iter_target_items('name')),
            [('name', 'default')],
        )

    # --- the separator is the tree's own ---

    def test_matching_follows_the_tree_separator(self):
        tree = NamedTreeNode[str]("root", separator='/')
        self.assertTrue(tree.scope_matches('a/b', 'b'))
        self.assertEqual(
            tree.matching_scopes('a/b/c', ['c', 'b/c', 'a/*', 'a/*/*']),
            ['a/*/*', 'b/c', 'c'])

    def test_matching_supports_a_multicharacter_separator(self):
        tree = NamedTreeNode[str]("root", separator='::')
        self.assertTrue(tree.scope_matches('left:x::right', 'left:*::right'))
        self.assertFalse(tree.scope_matches('left:x::middle::right',
                                            'left:*::right'))

    def test_a_target_naming_no_domain_is_refused(self):
        # None means no target was given; an empty sequence was built and
        # asks to resolve against nothing, which is a caller error
        for empty in ([], ()):
            with self.assertRaises(ValidationError):
                self.tree.matching_scopes(empty)
        self.assertEqual(as_domains(None), ())

    def test_one_scope_may_be_given_on_its_own(self):
        # a bare string is one scope, not a sequence of characters
        self.assertEqual(self.tree.matching_scopes('a.b', scopes='a.b'), ['a.b'])
        self.assertEqual(self.tree.matching_scopes('a.b', scopes='b'), ['b'])
        self.assertEqual(self.tree.matching_scopes('a.b', scopes='c'), [])

    def test_no_scopes_to_consider_is_not_an_error(self):
        # unlike a target naming no domain, having nothing to match
        # against is an ordinary outcome of filtering
        self.assertEqual(self.tree.matching_scopes('a.b', scopes=[]), [])

    def test_candidates_must_carry_an_order(self):
        # priority is positional, so a container with no order cannot
        # express one
        for unordered in ({'a.name', 'b.name'}, iter(['a.name'])):
            with self.assertRaisesRegex(
                ValidationError,
                'string or ordered sequence of strings',
            ):
                as_domains(unordered)

    def test_candidates_must_be_strings(self):
        with self.assertRaises(ValidationError):
            as_domains([1])
        with self.assertRaises(ValidationError):
            as_domains(['a.name', None])

    def test_a_separator_carrying_the_wildcard_is_refused(self):
        # the two would be indistinguishable in a scope: a stored domain
        # 'a*b' would read as the wildcard and address the unrelated 'axb'
        with self.assertRaises(ValidationError):
            NamedTreeNode[str]("root", separator='*')
        with self.assertRaises(ValidationError):
            NamedTreeNode[str]("root", separator='.*')

    def test_a_dotted_name_is_atomic_under_another_separator(self):
        # with '/' separating, a '.' is an ordinary character in a name
        tree = NamedTreeNode[str]("root", separator='/')
        self.assertEqual(tree.matching_scopes('a.b', ['a.b']), ['a.b'])
        self.assertEqual(tree.matching_scopes('a.b', ['b']), [])


class TestToFlatDict(unittest.TestCase):
    """to_flat_dict flattens a subtree into dotted keys, optionally
    relative to the filtered domain and bounded in depth."""

    def setUp(self):
        self.tree = NamedTreeNode()
        for key, value in {'a.b1.c1': 'v1', 'a.b1.c2': 'v2',
                           'a.b2.c1': 'v3', 'x.b1.c1': 'v4'}.items():
            self.tree[key] = value

    def test_the_whole_tree_flattens_to_its_construction_mapping(self):
        self.assertEqual(self.tree.to_flat_dict(),
                         {'a.b1.c1': 'v1', 'a.b1.c2': 'v2',
                          'a.b2.c1': 'v3', 'x.b1.c1': 'v4'})

    def test_a_domain_filters_to_its_subtree(self):
        self.assertEqual(self.tree.to_flat_dict('a'),
                         {'a.b1.c1': 'v1', 'a.b1.c2': 'v2',
                          'a.b2.c1': 'v3'})
        self.assertEqual(self.tree.to_flat_dict('a.b1'),
                         {'a.b1.c1': 'v1', 'a.b1.c2': 'v2'})

    def test_relative_strips_the_domain_prefix(self):
        self.assertEqual(self.tree.to_flat_dict('a.b1', relative=True),
                         {'c1': 'v1', 'c2': 'v2'})

    def test_the_domain_nodes_own_data_keys_as_none(self):
        self.tree['a'] = {'own': 1}
        flat = self.tree.to_flat_dict('a', relative=True)
        self.assertEqual(flat[None], {'own': 1})
        self.assertEqual(self.tree.to_flat_dict('a')['a'], {'own': 1})

    def test_max_depth_bounds_the_levels(self):
        self.tree['a'] = {'own': 1}
        self.assertEqual(
            self.tree.to_flat_dict('a', relative=True, max_depth=0),
            {None: {'own': 1}})
        self.assertEqual(
            self.tree.to_flat_dict('a', relative=True, max_depth=1),
            {None: {'own': 1}})
        self.tree['a.direct'] = 'd'
        self.assertEqual(
            self.tree.to_flat_dict('a', relative=True, max_depth=1),
            {None: {'own': 1}, 'direct': 'd'})

    def test_the_relative_form_round_trips_through_from_mapping(self):
        self.tree['a'] = {'own': 1}
        rebuilt = NamedTreeNode.from_mapping(
            self.tree.to_flat_dict('a', relative=True))
        self.assertEqual(rebuilt.to_flat_dict(relative=True),
                         self.tree.to_flat_dict('a', relative=True))

    def test_values_are_the_stored_objects(self):
        payload = {'k': 1}
        self.tree['a.b1.c3'] = payload
        self.assertIs(self.tree.to_flat_dict('a.b1')['a.b1.c3'], payload)

    def test_data_on_an_intermediate_node_is_included(self):
        self.tree['a.b1'] = 'mid'
        flat = self.tree.to_flat_dict('a')
        self.assertEqual(flat['a.b1'], 'mid')
        self.assertEqual(flat['a.b1.c1'], 'v1')

    def test_wildcard_named_nodes_flatten_verbatim(self):
        self.tree['s.*.fill'] = 'w'
        self.assertEqual(self.tree.to_flat_dict('s'), {'s.*.fill': 'w'})

    def test_a_missing_domain_raises(self):
        with self.assertRaises(KeyError):
            self.tree.to_flat_dict('nope')

    def test_a_negative_max_depth_is_refused(self):
        with self.assertRaises(ValueError):
            self.tree.to_flat_dict(max_depth=-1)



class TestMappingProtocol(unittest.TestCase):
    """keys/items/values cover the first-level entries, dict() casts to
    them, and del removes a node by its domain path."""

    def setUp(self):
        self.tree = NamedTreeNode()
        self.tree['plot'] = {'marker': 'o'}
        self.tree['legend'] = {'loc': 'best'}
        self.tree['run2.plot'] = {'marker': 's'}

    def test_keys_lists_first_level_entries_only(self):
        # 'run2' is an intermediate node without data and is skipped
        self.assertEqual(sorted(self.tree.keys()), ['legend', 'plot'])

    def test_items_and_values_pair_with_keys(self):
        entries = dict(self.tree.items())
        self.assertEqual(entries['plot'], {'marker': 'o'})
        self.assertEqual(sorted(entries), sorted(self.tree.keys()))
        self.assertEqual(list(self.tree.values()),
                         [entries[key] for key in self.tree.keys()])

    def test_dict_cast(self):
        self.assertEqual(dict(self.tree),
                         {'plot': {'marker': 'o'}, 'legend': {'loc': 'best'}})

    def test_values_are_the_stored_objects(self):
        self.assertIs(dict(self.tree)['plot'], self.tree.get('plot'))

    def test_an_explicit_none_is_an_entry(self):
        self.tree['empty'] = None
        self.assertIn('empty', list(self.tree.keys()))
        self.assertIsNone(dict(self.tree)['empty'])

    def test_delitem_removes_a_nested_node(self):
        del self.tree['run2.plot']
        self.assertNotIn('run2.plot', self.tree)

    def test_delitem_keeps_entries_beneath_the_deleted_one(self):
        self.tree['plot.plot'] = {'lw': 9}
        del self.tree['plot']
        self.assertNotIn('plot', list(self.tree.keys()))
        self.assertEqual(self.tree.get('plot.plot'), {'lw': 9})

    def test_update_takes_an_entry_mapping(self):
        self.tree.update({'text': {'size': 10}, 'run3.plot': {'ms': 2},
                          None: 'own-data'})
        self.assertEqual(self.tree.get('text'), {'size': 10})
        self.assertEqual(self.tree.get('run3.plot'), {'ms': 2})
        self.assertEqual(self.tree.data, 'own-data')

    def test_ior_keeps_the_structured_form(self):
        node = NamedTreeNode('x')
        node |= {'name': 'x', 'data': 'new',
                 'children': {'c': {'name': 'c', 'data': 'cd'}}}
        self.assertEqual(node.data, 'new')
        self.assertEqual(node.get('c'), 'cd')

    def test_view_update_writes_through(self):
        self.tree.view(max_depth=1).update({'text': {'size': 8}})
        self.assertEqual(self.tree.get('text'), {'size': 8})

    def test_delitem_removes_a_first_level_entry(self):
        del self.tree['legend']
        self.assertNotIn('legend', list(self.tree.keys()))

    def test_delitem_missing_domain_raises(self):
        with self.assertRaises(KeyError):
            del self.tree['run3.plot']

    def test_concat_takes_a_node_as_component(self):
        from quickstats.core import mappings as mp
        merged = mp.concat((self.tree, {'plot': {'lw': 2}}), copy=True)
        # first-level entries only, deep-merged with the plain dict
        self.assertEqual(merged, {'plot': {'marker': 'o', 'lw': 2},
                                  'legend': {'loc': 'best'}})
        # copy=True detaches the result from the stored entries
        self.assertIsNot(merged['legend'], self.tree.get('legend'))


class TestNodeView(unittest.TestCase):
    """A view is a live, filtered mapping over the tree: reads reflect
    the tree, writes go to it, and keys outside the filter are refused."""

    def setUp(self):
        self.tree = NamedTreeNode()
        self.tree['plot'] = {'marker': 'o'}
        self.tree['legend'] = {'loc': 'best'}
        self.tree['run2.plot'] = {'marker': 's'}
        self.base = self.tree.view(max_depth=1)

    def test_the_view_lists_only_the_filtered_entries(self):
        self.assertEqual(sorted(self.base), ['legend', 'plot'])
        self.assertEqual(len(self.base), 2)
        self.assertNotIn('run2.plot', self.base)

    def test_reads_are_live(self):
        self.tree['text'] = {'fontsize': 10}
        self.assertEqual(self.base['text'], {'fontsize': 10})

    def test_writes_go_to_the_tree(self):
        self.base['hline'] = {'ls': ':'}
        self.assertEqual(self.tree.get('hline'), {'ls': ':'})
        del self.base['hline']
        self.assertNotIn('hline', self.tree)

    def test_a_key_outside_the_filter_is_refused(self):
        with self.assertRaises(KeyError):
            self.base['run3.plot'] = {}
        with self.assertRaises(KeyError):
            self.base['run2.plot']

    def test_dict_cast(self):
        self.assertEqual(dict(self.base),
                         {'plot': {'marker': 'o'}, 'legend': {'loc': 'best'}})

    def test_repr_shows_the_filtered_entries(self):
        self.assertEqual(
            repr(self.base),
            "NodeView({'plot': {'marker': 'o'}, 'legend': {'loc': 'best'}})")

    def test_a_domain_anchored_view(self):
        view = self.tree.view(domain='run2')
        self.assertEqual(dict(view), {'plot': {'marker': 's'}})
        view['fill'] = {'alpha': 0.5}
        self.assertEqual(self.tree.get('run2.fill'), {'alpha': 0.5})

    def test_a_missing_anchor_reads_empty(self):
        view = self.tree.view(domain='run3')
        self.assertEqual(dict(view), {})


class TestDomainStore(unittest.TestCase):
    """A domain store is a conventional mapping over every stored entry."""

    def setUp(self):
        self.store = DomainStore({
            'plot': {'marker': 'o'},
            'legend': {'loc': 'best'},
            'run2.plot': {'marker': 's'},
        })

    def test_mapping_surface_contains_every_entry_but_no_intermediate_node(self):
        self.assertEqual(
            dict(self.store),
            {
                'plot': {'marker': 'o'},
                'legend': {'loc': 'best'},
                'run2.plot': {'marker': 's'},
            },
        )
        self.assertEqual(len(self.store), 3)
        self.assertNotIn('run2', self.store)
        with self.assertRaises(KeyError):
            self.store['run2']

    def test_deleting_a_base_entry_preserves_its_scoped_descendant(self):
        self.store['plot.plot'] = {'marker': 'scoped'}
        del self.store['plot']
        self.assertNotIn('plot', self.store)
        self.assertEqual(
            self.store['plot.plot'],
            {'marker': 'scoped'},
        )

    def test_batch_update_is_atomic_when_a_domain_is_invalid(self):
        before = dict(self.store)
        with self.assertRaises(ValueError):
            self.store.update({
                'plot': {'marker': 'changed'},
                'invalid..plot': {'marker': 'x'},
            })
        self.assertEqual(dict(self.store), before)

    def test_a_write_preserves_existing_value_identity(self):
        plot_styles = self.store['plot']
        self.store['text'] = {'fontsize': 10}
        self.assertIs(self.store['plot'], plot_styles)

    def test_the_tree_missing_value_sentinel_cannot_be_stored(self):
        before = dict(self.store)
        with self.assertRaises(ValueError):
            self.store.update({'text': {'fontsize': 10}, 'missing': NOTSET})
        self.assertEqual(dict(self.store), before)

    def test_filtered_view_is_live_and_updates_atomically(self):
        base = self.store.view(max_depth=1)
        self.assertEqual(
            dict(base),
            {'plot': {'marker': 'o'}, 'legend': {'loc': 'best'}},
        )
        with self.assertRaises(KeyError):
            base.update({
                'text': {'fontsize': 10},
                'run3.plot': {'marker': 'x'},
            })
        self.assertNotIn('text', self.store)

        base['text'] = {'fontsize': 10}
        self.assertEqual(self.store['text'], {'fontsize': 10})

    def test_domain_view_uses_relative_keys(self):
        run2 = self.store.view('run2')
        self.assertEqual(dict(run2), {'plot': {'marker': 's'}})
        run2['fill'] = {'alpha': 0.5}
        self.assertEqual(self.store['run2.fill'], {'alpha': 0.5})

if __name__ == '__main__':
    unittest.main()
