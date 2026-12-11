"""Unit tests for core.trees module."""

import copy
import unittest
from dataclasses import FrozenInstanceError, replace
from typing import Optional

from quickstats.core.trees import (
    NodeConfig,
    NamedTreeNode,
    TraversalMode,
    ValidationError,
    DomainError,
    as_domains
)


def with_entries(node, entries):
    """Set ``entries`` on ``node`` by domain path and return the node."""
    for domain, value in entries.items():
        node[domain] = value
    return node


def sample_tree():
    """A ``str`` tree named 'root' holding 'root_data', 'a' and 'b.c'."""
    return with_entries(NamedTreeNode[str]("root", "root_data"),
                        {"a": "a_data", "b.c": "bc_data"})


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

        # Construction defaults
        node = NamedTreeNode[str]()
        self.assertEqual((node.name, node.data, len(node), node.separator),
                         ("root", None, 0, "."))
        custom = NamedTreeNode[str]("custom", "data", separator="|")
        self.assertEqual((custom.name, custom.data, custom.separator),
                         ("custom", "data", "|"))

        # Child lookup
        child = NamedTreeNode[str]("child", "data")
        self.root.add_child(child)
        self.assertIs(self.root.get_child("child"), child)
        self.assertIsNone(self.root.get_child("missing"))
        default = NamedTreeNode[str]("default")
        self.assertIs(self.root.get_child("missing", default), default)

        # Iteration yields the child nodes in insertion order
        self.root["second"] = "more"
        self.assertEqual([node.name for node in self.root], ["child", "second"])

        # Removing a child detaches it; a missing name removes nothing
        self.assertIsNone(self.root.remove_child("missing"))
        self.assertIsNone(self.root.remove_child("child").parent)
        self.assertNotIn("child", self.root)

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

        # Get without a domain reads the node's own data
        self.assertEqual(self.root.get(), "root_data")
        self.assertEqual(self.root.get("missing", default="default"), "default")
        with self.assertRaises(KeyError):
            self.root.get("missing", strict=True)

        # An empty domain addresses the node itself; empty components collapse
        self.root.set("data", "")
        self.assertEqual(self.root.data, "data")
        self.assertEqual(self.root.get(""), "data")
        self.root.set("nested", "a..b")
        self.assertEqual(self.root.get("a.b"), "nested")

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

        # A missing path is None unless created; empty components are skipped
        self.assertIsNone(self.root.traverse("a", "b", "missing"))
        self.assertEqual(self.root.traverse("new", "path", create=True).name, "path")
        self.assertIs(self.root.traverse("a", "", "b", "c"),
                      self.root.traverse("a", "b", "c"))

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

        # A union type has no __name__; the mismatch still names it
        union_node = NamedTreeNode[int | str]("values")
        union_node.configure(validate_data_type=True)
        with self.assertRaisesRegex(ValidationError, r"expected int \| str, got float"):
            union_node.set(1.5, "invalid")

    def test_copy_operations(self):
        """A deep copy is independent of the original; a shallow copy is a
        new root sharing the child nodes, so a nested write reaches the
        original while a new child does not."""
        self.root["a.b.c"] = "data1"

        deep = self.root.copy(deep=True)
        deep["a.b.c"] = "changed"
        deep["new"] = "n"
        self.assertEqual(self.root["a.b.c"], "data1")
        self.assertNotIn("new", self.root)

        shallow = self.root.copy()
        self.assertIsNot(shallow, self.root)
        self.assertEqual((shallow.name, shallow.data), ("root", "root_data"))
        self.assertIs(shallow.get_child("a"), self.root.get_child("a"))
        self.assertIs(copy.copy(self.root).get_child("a"), self.root.get_child("a"))
        shallow["a.b.c"] = "shared"
        self.assertEqual(self.root["a.b.c"], "shared")
        shallow["new"] = "n"
        self.assertNotIn("new", self.root)

    def test_merge_strategies(self):
        """merge takes another tree's entries: 'replace' lets the other tree
        win where both hold data, 'keep' keeps this tree's data and fills
        only what is unset; another strategy or a non-tree source is refused."""
        other = with_entries(NamedTreeNode[str]("root", "other_data"),
                             {"a": "other_a_data", "b.d": "bd_data"})
        cases = [
            # (label, tree, source, strategy, own data or error, entries)
            ("replace", sample_tree(), other, "replace", "other_data",
             {"a": "other_a_data", "b.c": "bc_data", "b.d": "bd_data"}),
            ("keep", sample_tree(), other, "keep", "root_data",
             {"a": "a_data", "b.c": "bc_data", "b.d": "bd_data"}),
            ("keep-fills-unset-data", NamedTreeNode[str]("root"), other, "keep",
             "other_data", {}),
            ("invalid", sample_tree(), other, "invalid", ValueError, None),
            ("replace-disjoint-subtrees",
             with_entries(NamedTreeNode[str]("root"), {"a.b": "data1"}),
             with_entries(NamedTreeNode[str]("root"), {"a.c": "data2"}),
             "replace", None, {"a.b": "data1", "a.c": "data2"}),
            ("non-node", sample_tree(), {"a": 1}, "replace", TypeError, None),
        ]
        for label, tree, source, strategy, outcome, entries in cases:
            with self.subTest(label):
                if isinstance(outcome, type):
                    with self.assertRaises(outcome):
                        tree.merge(source, strategy=strategy)
                    continue
                tree.merge(source, strategy=strategy)
                self.assertEqual(tree.data, outcome)
                for domain, value in entries.items():
                    self.assertEqual(tree[domain], value)

    def test_merge_keeps_data_the_other_tree_leaves_unset(self):
        """Under either strategy, data the other tree leaves unset replaces
        nothing, and data unset in both trees stays unset."""
        source = with_entries(NamedTreeNode[str]("other"), {"a": "new_a_data"})
        for strategy in ("replace", "keep"):
            with self.subTest(strategy):
                tree = sample_tree()
                tree.merge(source, strategy=strategy)
                empty = NamedTreeNode[str]("root")
                empty.merge(NamedTreeNode[str]("root"), strategy=strategy)
                self.assertEqual((tree.name, tree.data, empty.to_flat_dict()),
                                 ("root", "root_data", {}))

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

    def test_structure_properties(self):
        """depth, height, size, is_root/is_leaf, parent, children, path,
        namespaces and domains describe a node's place in its tree; the
        name is read-only."""
        tree = NamedTreeNode[int]("root", 0)
        tree["a.b"] = 10
        tree["a.c"] = 20
        tree["x"] = 10
        a = tree.get_child("a")
        b = tree.traverse_domain("a.b")

        self.assertEqual((tree.depth, a.depth, b.depth), (0, 1, 2))
        self.assertEqual((tree.height, a.height, b.height), (2, 1, 0))
        self.assertEqual((tree.size, a.size, b.size), (5, 3, 1))
        self.assertTrue(tree.is_root)
        self.assertFalse(tree.is_leaf)
        self.assertTrue(b.is_leaf)
        self.assertFalse(b.is_root)
        self.assertIsNone(tree.parent)
        self.assertIs(b.parent, a)
        self.assertEqual(sorted(tree.children), ["a", "x"])
        self.assertIsNot(tree.children, tree.children)
        self.assertEqual(len(tree), 2)
        self.assertEqual((tree.path, b.path), ("root", "root.a.b"))
        with self.assertRaises(AttributeError):
            tree.name = "renamed"

        self.root["child1"] = "data1"
        self.root["child2.grandchild"] = "data2"
        self.assertEqual(self.root.namespaces, ["child1", "child2"])
        self.assertEqual(self.root.domains, ["child1", "child2.grandchild"])
        self.root["a.b.c.d"] = "nested"
        self.assertIn("a.b.c.d", self.root.domains)
        self.assertEqual(NamedTreeNode().namespaces, [])

    def test_navigation_and_search(self):
        """find, find_all and get_leaf_nodes search in pre-order and
        iter_subtree walks in the requested order; get_root and
        get_ancestor climb, extract_subtree detaches a deep copy and
        clear detaches every child."""
        tree = NamedTreeNode[int]("root", 0)
        tree["a.b"] = 10
        tree["a.c"] = 20
        tree["x"] = 10
        a = tree.get_child("a")
        b = tree.traverse_domain("a.b")

        self.assertEqual(tree.find(lambda n: n.data == 10).path, "root.a.b")
        self.assertIsNone(tree.find(lambda n: n.data == 99))
        self.assertEqual([n.path for n in tree.find_all(lambda n: n.data == 10)],
                         ["root.a.b", "root.x"])
        self.assertEqual([n.path for n in tree.get_leaf_nodes()],
                         ["root.a.b", "root.a.c", "root.x"])
        self.assertEqual([n.name for n in tree.iter_subtree()],
                         ["root", "a", "b", "c", "x"])
        self.assertEqual([n.name for n in tree.iter_subtree("post_order")],
                         ["b", "c", "a", "x", "root"])
        self.assertEqual([n.name for n in tree.iter_subtree(TraversalMode.BREADTH_FIRST)],
                         ["root", "a", "x", "b", "c"])

        self.assertIs(b.get_root(), tree)
        self.assertIs(b.get_ancestor(), a)
        self.assertIs(b.get_ancestor(2), tree)
        self.assertIsNone(b.get_ancestor(3))
        self.assertIs(b.get_ancestor(0), b)

        subtree = a.extract_subtree()
        self.assertTrue(subtree.is_root)
        self.assertEqual(subtree.name, "a")
        self.assertEqual((subtree["b"], subtree["c"]), (10, 20))
        self.assertIsNot(subtree, a)
        self.assertIsNot(subtree.get_child("b"), b)
        self.assertIs(a.parent, tree)

        tree.clear()
        self.assertEqual(len(tree), 0)
        self.assertEqual(list(tree), [])
        self.assertEqual(tree.data, 0)
        self.assertIsNone(a.parent)

    def test_dict_and_mapping_serialization(self):
        """to_dict nests children under 'children' and omits the 'data' key
        of a dataless node; from_dict and from_mapping rebuild a tree from
        the nested and the flat form, keeping an explicit None."""
        structured = {
            "name": "root",
            "data": "root_data",
            "children": {
                "a": {"name": "a", "data": "a_data", "children": {}},
                "b": {
                    "name": "b",
                    "children": {
                        "c": {"name": "c", "data": "bc_data", "children": {}}
                    },
                },
            },
        }
        self.assertEqual(sample_tree().to_dict(), structured)

        rebuilt = NamedTreeNode[str].from_dict(structured)
        self.assertEqual((rebuilt.name, rebuilt.data), ("root", "root_data"))
        self.assertEqual(rebuilt["a"], "a_data")
        self.assertEqual(rebuilt["b.c"], "bc_data")
        self.assertIsNone(rebuilt.get("b"))
        self.assertEqual(
            NamedTreeNode[str].from_dict({"name": "b", "data": None}).to_dict(),
            {"name": "b", "data": None, "children": {}})
        for malformed in ([1], {"name": "r", "children": [1]}):
            with self.assertRaises(TypeError):
                NamedTreeNode[str].from_dict(malformed)

        flat = NamedTreeNode[str].from_mapping(
            {None: "root_data", "a": "a_data", "b.c": "bc_data"})
        self.assertEqual((flat.name, flat.data), ("root", "root_data"))
        self.assertEqual(flat["a"], "a_data")
        self.assertEqual(flat["b.c"], "bc_data")
        self.assertIsNone(NamedTreeNode[str].from_mapping({"a": 1}).data)

class TestScopeResolution(unittest.TestCase):
    """A scope addresses a domain when it matches any suffix of it, with the
    wildcard matching characters within one component; specificity is how
    much of the domain the scope addresses."""

    def setUp(self):
        self.tree = NamedTreeNode[str]("root")

    def order(self, domain, scopes):
        return self.tree.matching_scopes(domain, scopes=scopes)

    # --- the ordering rule ---

    def test_scopes_order_by_specificity(self):
        """Matching scopes order by depth, then by wildcard count, then by
        pinned literals, then lexically; a non-matching scope is dropped."""
        cases = [
            # (label, domain, candidate scopes, expected order)
            ('exact-then-wildcards-then-bare-leaf', 'primary.1sigma',
             ['1sigma', 'primary.*', 'primary.*sigma', 'primary.1sigma'],
             ['primary.1sigma', 'primary.*sigma', 'primary.*', '1sigma']),
            ('exact-beats-same-depth-wildcard', 'alt.BM1.1sigma',
             ['alt.*.1sigma', 'alt.BM1.1sigma'],
             ['alt.BM1.1sigma', 'alt.*.1sigma']),
            ('deeper-wildcard-beats-shallower-exact', 'alt.BM1.1sigma',
             ['alt.*.1sigma', 'BM1.1sigma'],
             ['alt.*.1sigma', 'BM1.1sigma']),
            *[(f'name-length-independent-{name}', f'alt.{name}.expected',
               ['alt.*.expected', f'{name}.expected'],
               ['alt.*.expected', f'{name}.expected'])
              for name in ('BM1', 'kl1p0kt1p0', 'x', 'longbenchmarkname', 'k2v0')],
            ('wildcard-pinning-more-beats-bare-leaf', 'alt.BM1.expected',
             ['alt.*.expected', 'expected'],
             ['alt.*.expected', 'expected']),
            ('full-mixed-cascade', 'alt.BM1.expected',
             ['alt.BM1.expected', 'alt.*.expected', 'BM1.expected',
              'expected', '*.expected', 'alt.*', '*'],
             ['alt.BM1.expected', 'alt.*.expected', 'BM1.expected',
              '*.expected', 'expected', '*']),
            ('partial-wildcard-pins-more-than-bare', 'obs_a',
             ['obs_a', 'obs_*', '*'],
             ['obs_a', 'obs_*', '*']),
            ('partial-wildcard-pins-more-nested', 'primary.1sigma',
             ['primary.*sigma', 'primary.*'],
             ['primary.*sigma', 'primary.*']),
            *[(f'partial-specificity-ignores-length-{name}', f'{name}.obs_x',
               [f'{name}.obs_*', f'{name}.*'],
               [f'{name}.obs_*', f'{name}.*'])
              for name in ('a', 'longbenchmarkname')],
            ('suffix-cascade', 'a.b.c', ['c', 'b.c', 'a.b.c'], ['a.b.c', 'b.c', 'c']),
            ('wildcard-within-component', 'a.b', ['a.*'], ['a.*']),
            ('wildcard-does-not-cross-separator', 'a.b.c', ['a.*'], []),
            ('two-wildcards-two-components', 'a.b.c', ['a.*.*'], ['a.*.*']),
            ('wildcard-matches-empty-run', 'obs_', ['obs_*'], ['obs_*']),
            ('wildcard-prefix-matches', 'obs_data', ['obs_*'], ['obs_*']),
            ('wildcard-prefix-is-anchored', 'data_obs', ['obs_*'], []),
            ('component-scope-matches-suffix', 'x.a.b', ['a.*'], ['a.*']),
            ('repeated-wildcards-need-the-literal', 'a' * 24, ['*' * 10 + 'z'], []),
            ('repeated-wildcards-preserve-order', 'ababac', ['*a*b*a*c'], ['*a*b*a*c']),
            ('bare-leaf-matches-suffix', 'a.b.c', ['c'], ['c']),
            ('non-matching-dropped', 'primary.1sigma',
             ['secondary.*', 'primary.expected'], []),
            ('every-separator-cascades', 'secondary.quantile.obs',
             ['obs', 'quantile.obs'], ['quantile.obs', 'obs']),
            ('bracket-is-literal', 'a[x]', ['a[x]'], ['a[x]']),
            ('bracket-is-not-a-class', 'ax', ['a[x]'], []),
            ('question-mark-is-literal', 'a?', ['a?'], ['a?']),
            ('question-mark-is-not-single-char', 'ab', ['a?'], []),
            ('lexical-tie-break', 'ab', ['*b', 'a*'], ['*b', 'a*']),
        ]
        for label, domain, scopes, expected in cases:
            with self.subTest(label):
                self.assertEqual(self.order(domain, scopes), expected)

    # --- candidate domains ---

    def test_candidate_domains_merge_into_one_order(self):
        """Scopes matching any candidate form one order: specificity first,
        the earlier candidate second; without explicit scopes the tree's
        own domains are the candidates."""
        for domain in ('run2.contour', 'dataset_2.contour', 'contour'):
            self.tree[domain] = domain
        scopes = ['contour', 'dataset_2.contour', 'run2.contour']
        cases = [
            # (label, candidate target, scopes, expected order)
            ('candidate-order-breaks-tie-run2-first',
             ('run2.contour', 'dataset_2.contour'), scopes,
             ['run2.contour', 'dataset_2.contour', 'contour']),
            ('candidate-order-breaks-tie-dataset2-first',
             ('dataset_2.contour', 'run2.contour'), scopes,
             ['dataset_2.contour', 'run2.contour', 'contour']),
            ('priority-does-not-beat-specificity',
             ('run2.contour', 'dataset_2.contour'), ['contour', 'dataset_2.contour'],
             ['dataset_2.contour', 'contour']),
            ('equal-scopes-by-earlier-candidate',
             ('run2.contour', 'dataset_2.contour'), ['contour', 'dataset_2.*', 'run2.*'],
             ['run2.*', 'dataset_2.*', 'contour']),
            ('tree-domains-are-default-scopes',
             ('run2.contour', 'dataset_2.contour'), None,
             ['run2.contour', 'dataset_2.contour', 'contour']),
        ]
        for label, target, candidates, expected in cases:
            with self.subTest(label):
                self.assertEqual(self.order(target, candidates), expected)

    def test_target_items_include_the_scope_and_stored_value(self):
        for domain, value in [
            ('run2.contour', 'dataset'),
            ('dataset_2.contour', 'position'),
            ('contour', 'default'),
        ]:
            self.tree[domain] = value
        self.assertEqual(
            list(self.tree.iter_target_items(
                'contour',
                ('run2', 'dataset_2'),
            )),
            [
                ('run2.contour', 'dataset'),
                ('dataset_2.contour', 'position'),
                ('contour', 'default'),
            ],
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

    def test_a_target_is_one_domain_or_an_ordered_sequence(self):
        """A target is None, one domain or an ordered sequence of domains
        that need not be aliases; an empty or unordered target and a
        non-string candidate are refused."""
        unordered = 'string or ordered sequence of strings'
        cases = [
            # (label, front door, target, result or error, message)
            ('none-is-no-target', as_domains, None, (), None),
            ('empty-list-refused', self.tree.matching_scopes, [], ValidationError, None),
            ('empty-tuple-refused', self.tree.matching_scopes, (), ValidationError, None),
            ('set-has-no-order', as_domains, {'a.name', 'b.name'}, ValidationError, unordered),
            ('iterator-has-no-order', as_domains, iter(['a.name']), ValidationError, unordered),
            ('non-string-candidate', as_domains, [1], ValidationError, None),
            ('none-candidate', as_domains, ['a.name', None], ValidationError, None),
            ('candidates-need-not-be-aliases', as_domains, ['2sigma', 'dataset_1.2sigma'],
             ('2sigma', 'dataset_1.2sigma'), None),
        ]
        for label, resolve, target, outcome, message in cases:
            with self.subTest(label):
                if not isinstance(outcome, type):
                    self.assertEqual(resolve(target), outcome)
                    continue
                with self.assertRaises(outcome) as raised:
                    resolve(target)
                if message:
                    self.assertRegex(str(raised.exception), message)

    def test_one_scope_may_be_given_on_its_own(self):
        # a bare string is one scope, not a sequence of characters
        self.assertEqual(self.tree.matching_scopes('a.b', scopes='a.b'), ['a.b'])
        self.assertEqual(self.tree.matching_scopes('a.b', scopes='b'), ['b'])
        self.assertEqual(self.tree.matching_scopes('a.b', scopes='c'), [])

    def test_no_scopes_to_consider_is_not_an_error(self):
        # unlike a target naming no domain, having nothing to match
        # against is an ordinary outcome of filtering
        self.assertEqual(self.tree.matching_scopes('a.b', scopes=[]), [])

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

    def test_flattening_follows_the_domain_and_relative_flags(self):
        """A domain filters to its subtree and relative=True strips the
        domain prefix from the keys."""
        cases = [
            # (label, domain, relative, expected mapping)
            ('whole-tree', None, False,
             {'a.b1.c1': 'v1', 'a.b1.c2': 'v2', 'a.b2.c1': 'v3', 'x.b1.c1': 'v4'}),
            ('domain-a', 'a', False,
             {'a.b1.c1': 'v1', 'a.b1.c2': 'v2', 'a.b2.c1': 'v3'}),
            ('domain-a.b1', 'a.b1', False, {'a.b1.c1': 'v1', 'a.b1.c2': 'v2'}),
            ('relative-a.b1', 'a.b1', True, {'c1': 'v1', 'c2': 'v2'}),
        ]
        for label, domain, relative, expected in cases:
            with self.subTest(label):
                self.assertEqual(self.tree.to_flat_dict(domain, relative=relative),
                                 expected)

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

    def test_max_depth_bounds_absolute_keys_too(self):
        """max_depth counts levels below the domain, or below the root when
        no domain is given, in the absolute form as well."""
        self.tree['a'] = {'own': 1}
        self.tree['a.direct'] = 'd'
        self.assertEqual(self.tree.to_flat_dict('a', max_depth=0), {'a': {'own': 1}})
        self.assertEqual(self.tree.to_flat_dict('a', max_depth=1),
                         {'a': {'own': 1}, 'a.direct': 'd'})
        self.assertEqual(self.tree.to_flat_dict(max_depth=1), {'a': {'own': 1}})
        self.assertEqual(self.tree.to_flat_dict(max_depth=2),
                         {'a': {'own': 1}, 'a.direct': 'd'})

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
        self.assertIsNone(self.tree['empty'])

    def test_delitem_removes_an_entry_by_domain(self):
        """del removes the entry at a first-level or a nested domain and
        raises KeyError for a domain that is not there."""
        cases = [
            # (label, domain, error)
            ('nested', 'run2.plot', None),
            ('first-level', 'legend', None),
            ('missing', 'run3.plot', KeyError),
        ]
        for label, domain, error in cases:
            with self.subTest(label):
                if error is not None:
                    with self.assertRaises(error):
                        del self.tree[domain]
                    continue
                del self.tree[domain]
                self.assertNotIn(domain, self.tree)
                self.assertNotIn(domain, list(self.tree.keys()))

    def test_delitem_keeps_entries_beneath_the_deleted_one(self):
        self.tree['plot.plot'] = {'lw': 9}
        del self.tree['plot']
        self.assertNotIn('plot', list(self.tree.keys()))
        self.assertEqual(self.tree.get('plot.plot'), {'lw': 9})

    def test_update_from_a_mapping_or_a_tree(self):
        """A mapping updates entry by entry, a None key setting the node's
        own data, and another tree merges structurally; either way an
        existing entry is replaced and an untouched sibling kept. Any other
        source is a TypeError."""
        other = with_entries(NamedTreeNode[str]('root', 'other_data'),
                             {'a': 'other_a_data', 'x': 'x_data'})
        cases = [
            # (label, tree, source, own data or error, entries)
            ('mapping-source', sample_tree(),
             {None: 'new_data', 'a': 'new_a_data', 'd': 'd_data'},
             'new_data', {'a': 'new_a_data', 'd': 'd_data', 'b.c': 'bc_data'}),
            ('tree-source', sample_tree(), other,
             'other_data', {'a': 'other_a_data', 'x': 'x_data', 'b.c': 'bc_data'}),
            ('entry-mapping-with-nested-and-none-key', self.tree,
             {'text': {'size': 10}, 'run3.plot': {'ms': 2}, None: 'own-data'},
             'own-data', {'text': {'size': 10}, 'run3.plot': {'ms': 2}}),
            ('invalid-source', sample_tree(), 'x', TypeError, None),
        ]
        for label, tree, source, outcome, entries in cases:
            with self.subTest(label):
                if isinstance(outcome, type):
                    with self.assertRaises(outcome):
                        tree.update(source)
                    continue
                tree.update(source)
                self.assertEqual(tree.data, outcome)
                for domain, value in entries.items():
                    self.assertEqual(tree.get(domain), value)

    def test_update_from_a_tree_keeps_the_name_and_set_data(self):
        """A node updated from another tree keeps its name, so its parent
        still finds it under that name, and keeps its data where the other
        tree's data is unset."""
        root = sample_tree()
        child = root.get_child('a')
        child.update(NamedTreeNode[str]('renamed', 'new_a_data'))
        root.update(with_entries(NamedTreeNode[str]('other'), {'x': 'x_data'}))
        self.assertEqual((child.name, root.get('a'), root.get('renamed')),
                         ('a', 'new_a_data', None))
        self.assertEqual((root.name, root.data, root.get('x')),
                         ('root', 'root_data', 'x_data'))

    def test_or_operators_combine_a_tree_with_a_mapping_or_tree(self):
        """``tree | other`` builds a new tree and ``tree |= other`` updates
        the tree itself, both as update does, and ``mapping | tree`` lets
        the tree's entries win; the result keeps the tree's name. Any other
        operand is a TypeError."""
        mapping = {None: 'new_data', 'a': 'new_a_data', 'x': 'x_data'}
        other = with_entries(NamedTreeNode[str]('other', 'other_data'),
                             {'x': 'x_data'})
        sample = {None: 'root_data', 'a': 'a_data', 'b.c': 'bc_data'}
        from_mapping = {None: 'new_data', 'a': 'new_a_data', 'b.c': 'bc_data',
                        'x': 'x_data'}
        from_tree = {None: 'other_data', 'a': 'a_data', 'b.c': 'bc_data',
                     'x': 'x_data'}
        over_mapping = {None: 'root_data', 'a': 'a_data', 'b.c': 'bc_data',
                        'x': 'x_data'}

        def updated(node, operand):
            node |= operand
            return node

        cases = [
            # (label, combination, entries or error)
            ('or-mapping', lambda node: node | mapping, from_mapping),
            ('or-tree', lambda node: node | other, from_tree),
            ('or-invalid', lambda node: node | 'invalid', TypeError),
            ('ior-mapping', lambda node: updated(node, mapping), from_mapping),
            ('ior-tree', lambda node: updated(node, other), from_tree),
            ('ior-invalid', lambda node: updated(node, 'invalid'), TypeError),
            ('ror-mapping', lambda node: mapping | node, over_mapping),
        ]
        for label, combine, outcome in cases:
            with self.subTest(label):
                node = sample_tree()
                if isinstance(outcome, type):
                    with self.assertRaises(outcome):
                        combine(node)
                    continue
                result = combine(node)
                self.assertIsInstance(result, NamedTreeNode)
                self.assertEqual((result.name, result.to_flat_dict()), ('root', outcome))
                if result is not node:
                    self.assertEqual((node.name, node.to_flat_dict()), ('root', sample))

    def test_view_update_writes_through(self):
        self.tree.view(max_depth=1).update({'text': {'size': 8}})
        self.assertEqual(self.tree.get('text'), {'size': 8})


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
        self.assertEqual(dict(self.base),
                         {'plot': {'marker': 'o'}, 'legend': {'loc': 'best'}})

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

    def test_repr_shows_the_filtered_entries(self):
        self.assertEqual(
            repr(self.base),
            "NodeView({'plot': {'marker': 'o'}, 'legend': {'loc': 'best'}})")

    def test_a_domain_anchored_view(self):
        view = self.tree.view(domain='run2')
        self.assertEqual(dict(view), {'plot': {'marker': 's'}})
        view['fill'] = {'alpha': 0.5}
        self.assertEqual(self.tree.get('run2.fill'), {'alpha': 0.5})

    def test_a_depth_bounded_domain_view(self):
        """A view anchored at a domain and bounded in depth lists the
        anchor's direct entries only and refuses deeper keys."""
        self.tree['run2.panel.plot'] = {'marker': 'p'}
        self.tree['run2'] = 'own'
        view = self.tree.view(domain='run2', max_depth=1)
        self.assertEqual(dict(view), {'plot': {'marker': 's'}})
        self.assertIn('plot', view)
        self.assertNotIn('panel.plot', view)
        with self.assertRaises(KeyError):
            view['panel.plot']
        with self.assertRaises(KeyError):
            view['panel.plot'] = 1
        view['fill'] = {'alpha': 0.5}
        self.assertEqual(self.tree.get('run2.fill'), {'alpha': 0.5})
        self.assertEqual(len(view), 2)
        self.assertNotIn('', view)
        self.assertEqual(
            repr(view),
            "NodeView({'plot': {'marker': 's'}, 'fill': {'alpha': 0.5}})")

    def test_a_missing_anchor_reads_empty(self):
        view = self.tree.view(domain='run3')
        self.assertEqual(dict(view), {})


if __name__ == '__main__':
    unittest.main()
