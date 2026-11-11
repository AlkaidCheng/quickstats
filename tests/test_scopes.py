"""Tests for scope mappings and domain resolution."""

import copy
import pickle
import unittest
from operator import add

from quickstats.core.scopes import (
    ScopeMap,
    normalize_domains,
    rank_matching_scopes,
    scope_applies_to,
)


class TestDomainNormalization(unittest.TestCase):

    def test_primary_domain_and_ordered_aliases_are_normalized(self):
        self.assertEqual(normalize_domains('a.b'), ('a.b',))
        self.assertEqual(
            normalize_domains('b.name', aliases=('a.name',)),
            ('b.name', 'a.name'),
        )

    def test_domains_are_concrete_and_well_formed(self):
        for domain in (None, [], (), '', 'a..b', 'a.*'):
            with self.subTest(domain=domain):
                with self.assertRaises((TypeError, ValueError)):
                    normalize_domains(domain)

    def test_aliases_are_an_ordered_sequence_of_concrete_domains(self):
        for aliases in (None, 'a', {'a', 'b'}, iter(['a']), ('a', None)):
            with self.subTest(aliases=aliases):
                with self.assertRaises(TypeError):
                    normalize_domains('primary', aliases=aliases)
        for alias in ('', 'a..b', 'a.*'):
            with self.subTest(alias=alias):
                with self.assertRaises(ValueError):
                    normalize_domains('primary', aliases=(alias,))

    def test_aliases_have_the_same_depth_as_the_primary_domain(self):
        for alias in ('contour', 'region.dataset_2.contour'):
            with self.subTest(alias=alias):
                with self.assertRaisesRegex(
                    ValueError,
                    'must have depth 2.*got depth',
                ):
                    normalize_domains(
                        'run2.contour',
                        aliases=(alias,),
                    )

    def test_multicomponent_aliases_share_the_final_component(self):
        with self.assertRaisesRegex(
            ValueError,
            "must have final component 'contour'",
        ):
            normalize_domains(
                'run2.contour',
                aliases=('dataset_2.expected',),
            )

    def test_single_component_aliases_may_have_different_names(self):
        self.assertEqual(
            normalize_domains('run2', aliases=('dataset_2',)),
            ('run2', 'dataset_2'),
        )

    def test_separator_is_validated(self):
        self.assertEqual(
            normalize_domains(
                'run2/contour',
                aliases=('dataset_2/contour',),
                separator='/',
            ),
            ('run2/contour', 'dataset_2/contour'),
        )
        for separator in ('', '*', '.*'):
            with self.subTest(separator=separator):
                with self.assertRaises(ValueError):
                    normalize_domains('a', separator=separator)
        with self.assertRaises(TypeError):
            normalize_domains('a', separator=None)


class TestScopeMatching(unittest.TestCase):

    def test_a_scope_matches_a_domain_suffix(self):
        self.assertTrue(scope_applies_to('b.c', 'a.b.c'))
        self.assertTrue(scope_applies_to('c', 'a.b.c'))
        self.assertFalse(scope_applies_to('a.b', 'a.b.c'))

    def test_custom_separator_is_used_for_matching(self):
        self.assertTrue(
            scope_applies_to(
                'left/*/right',
                'left/middle/right',
                separator='/',
            )
        )

    def test_ties_break_by_alias_order_then_lexically(self):
        """A specificity tie is broken by primary-before-alias order, then lexically."""
        scopes = ('contour', 'dataset_2.contour', 'run2.contour')
        cases = [
            (
                'alias-order-run2-first',
                'run2.contour',
                scopes,
                ('dataset_2.contour',),
                ('run2.contour', 'dataset_2.contour', 'contour'),
            ),
            (
                'alias-order-dataset2-first',
                'dataset_2.contour',
                scopes,
                ('run2.contour',),
                ('dataset_2.contour', 'run2.contour', 'contour'),
            ),
            ('lexical-tie-break-a*-listed-first', 'ab', ('a*', '*b'), (), ('*b', 'a*')),
            ('lexical-tie-break-*b-listed-first', 'ab', ('*b', 'a*'), (), ('*b', 'a*')),
        ]
        for label, domain, candidates, aliases, expected in cases:
            with self.subTest(label):
                self.assertEqual(
                    rank_matching_scopes(domain, candidates, aliases=aliases),
                    expected,
                )

    def test_rank_matching_scopes_validates_its_arguments(self):
        """A non-string domain or a malformed scope is rejected."""
        cases = [
            (
                'domain-is-a-tuple',
                ('run2.contour', 'dataset_2.contour'),
                ('run2.contour', 'dataset_2.contour'),
                TypeError,
                'domain must be a string',
            ),
            ('scope-is-none', 'a.b', ('a', None), (TypeError, ValueError), None),
            ('scope-has-empty-component', 'a.b', ('a..b',), (TypeError, ValueError), None),
        ]
        for label, domain, scopes, error, message in cases:
            with self.subTest(label):
                with self.assertRaises(error) as raised:
                    rank_matching_scopes(domain, scopes)
                if message is not None:
                    self.assertRegex(str(raised.exception), message)


class LimitedScopeMap(ScopeMap[int]):

    def _validate_item(self, scope: str, value: int) -> None:
        if not isinstance(value, int):
            raise TypeError(f'{scope!r} must hold an integer')

    def _validate_state(self, values_by_scope) -> None:
        if sum(values_by_scope.values()) > 10:
            raise ValueError('scope values must sum to at most 10')


class RequiredScopeMap(ScopeMap[int]):

    def _validate_state(self, values_by_scope) -> None:
        if 'required' not in values_by_scope:
            raise ValueError("scope 'required' must be retained")


class TestScopeMap(unittest.TestCase):

    def setUp(self):
        self.scopes = ScopeMap({
            'plot': {'marker': 'o'},
            'run2.plot': {'marker': 's'},
            '*.text': None,
        })

    def test_mapping_methods_describe_the_same_items(self):
        self.assertEqual(
            dict(self.scopes),
            {
                'plot': {'marker': 'o'},
                'run2.plot': {'marker': 's'},
                '*.text': None,
            },
        )
        self.assertEqual(len(self.scopes), 3)
        self.assertIn('run2.plot', self.scopes)
        self.assertNotIn('run2', self.scopes)
        self.assertIsNone(self.scopes['*.text'])
        with self.assertRaises(KeyError):
            self.scopes['run2']

    def test_membership_is_false_for_values_outside_the_key_grammar(self):
        for scope in (None, 1, '', 'a..b'):
            with self.subTest(scope=scope):
                self.assertNotIn(scope, self.scopes)

    def test_lookup_reports_wrong_types_and_malformed_scopes(self):
        with self.assertRaises(TypeError):
            self.scopes[1]
        with self.assertRaises(ValueError):
            self.scopes['a..b']

    def test_deleting_one_scope_preserves_qualified_scopes(self):
        del self.scopes['plot']
        self.assertNotIn('plot', self.scopes)
        self.assertEqual(self.scopes['run2.plot'], {'marker': 's'})

    def test_clear_removes_every_item(self):
        """clear() empties the mapping."""
        scopes = ScopeMap({'a': 1, 'b.c': 2})
        scopes.clear()
        self.assertEqual(dict(scopes), {})
        self.assertEqual(len(scopes), 0)

    def test_iteration_preserves_insertion_order(self):
        scopes = ScopeMap({'b': 1, 'a.x': 2, 'a': 3, 'c': 4})
        self.assertEqual(list(scopes), ['b', 'a.x', 'a', 'c'])
        scopes['a.x'] = 5
        self.assertEqual(list(scopes), ['b', 'a.x', 'a', 'c'])
        del scopes['a.x']
        scopes['a.x'] = 6
        self.assertEqual(list(scopes), ['b', 'a', 'c', 'a.x'])
        self.assertEqual(list(reversed(scopes)), ['a.x', 'c', 'a', 'b'])

    def test_update_accepts_mapping_iterable_and_keyword_forms(self):
        scopes = ScopeMap({'a': 1})
        scopes.update({'b': 2})
        scopes.update([('c', 3)])
        scopes.update(d=4)
        self.assertEqual(dict(scopes), {'a': 1, 'b': 2, 'c': 3, 'd': 4})

    def test_join_uses_the_configured_separator_and_trims_boundaries(self):
        scopes = ScopeMap(separator='::')
        self.assertEqual(
            scopes.join('::bootstrap::', '::standard_error::'),
            'bootstrap::standard_error',
        )
        self.assertEqual(scopes.join('', 'bootstrap'), 'bootstrap')
        with self.assertRaises(ValueError):
            scopes.join('', '::')
        with self.assertRaises(TypeError):
            scopes.join('bootstrap', None)

    def test_split_returns_the_parent_and_final_component(self):
        scopes = ScopeMap(separator='/')
        self.assertEqual(
            scopes.split('bootstrap/standard_error'),
            ('bootstrap', 'standard_error'),
        )
        self.assertEqual(scopes.split('standard_error'), (None, 'standard_error'))
        for scope in ('standard_error', 'bootstrap/standard_error'):
            with self.subTest(scope=scope):
                self.assertEqual(scopes.join(*scopes.split(scope)), scope)

    def test_split_domain_preserves_alias_identity(self):
        self.assertEqual(
            self.scopes.split_domain(
                'bootstrap.standard_error',
                aliases=('resampling.standard_error',),
            ),
            (('bootstrap', 'resampling'), 'standard_error'),
        )
        self.assertEqual(
            self.scopes.split_domain('bootstrap', aliases=('resampling',)),
            (None, None),
        )
        self.assertEqual(
            self.scopes.split_domain('bootstrap'),
            (None, 'bootstrap'),
        )

    def test_merge_combines_existing_values_and_inserts_new_values(self):
        def merge_strategy(current, incoming):
            return {**current, **incoming}

        scopes = ScopeMap(
            {'mean': {'value': 2.0}},
            merge_strategy=merge_strategy,
        )
        median = {'value': 1.8}
        scopes.merge(
            {
                'mean': {'standard_error': 0.2},
                'median': median,
            },
        )
        self.assertIs(scopes.merge_strategy, merge_strategy)
        self.assertEqual(
            scopes['mean'],
            {'value': 2.0, 'standard_error': 0.2},
        )
        self.assertIs(scopes['median'], median)

    def test_default_merge_strategy_replaces_existing_values(self):
        scopes = ScopeMap({'mean': {'value': 2.0}})
        mean_replacement = {'value': 2.1}
        scopes.merge({'mean': mean_replacement})
        self.assertIs(scopes['mean'], mean_replacement)

        scopes.merge_nested({
            'bootstrap': {'standard_error': {'method': 'basic'}},
        })
        nested_replacement = {'method': 'percentile'}
        scopes.merge_nested({
            'bootstrap': {'standard_error': nested_replacement},
        })
        self.assertIs(
            scopes['bootstrap.standard_error'],
            nested_replacement,
        )

    def test_merge_strategy_is_validated(self):
        with self.assertRaisesRegex(TypeError, 'must be callable or None'):
            ScopeMap(merge_strategy='replace')

    def test_update_nested_replaces_values_at_the_requested_depth(self):
        scopes = ScopeMap()
        standard_error = {'method': 'percentile'}
        scopes.update_nested({
            'bootstrap': {'standard_error': standard_error},
        })
        self.assertIs(scopes['bootstrap.standard_error'], standard_error)

        scopes.update_nested({
            'bootstrap': {'standard_error': {'confidence_level': 0.95}},
        })
        self.assertEqual(
            scopes['bootstrap.standard_error'],
            {'confidence_level': 0.95},
        )

        scopes.update_nested({
            'study': {'bootstrap': {'bias': 0.1}},
        }, depth=2)
        self.assertEqual(scopes['study.bootstrap.bias'], 0.1)

    def test_merge_nested_uses_the_strategy_at_the_requested_depth(self):
        merge_scopes = ScopeMap(
            {'bootstrap.standard_error': {'method': 'percentile'}},
            merge_strategy=lambda current, incoming: {
                **current, **incoming,
            },
        )
        merge_scopes.merge_nested(
            {'bootstrap': {'standard_error': {'confidence_level': 0.95}}},
        )
        self.assertEqual(
            merge_scopes['bootstrap.standard_error'],
            {'method': 'percentile', 'confidence_level': 0.95},
        )

    def test_update_nested_depth_zero_preserves_top_level_values(self):
        scopes = ScopeMap()
        summary = {'value': 2.0, 'standard_error': 0.2}
        scopes.update_nested({'mean': summary}, depth=0)
        self.assertIs(scopes['mean'], summary)

    def test_flatten_nested_returns_items_without_updating_the_map(self):
        scopes = ScopeMap()
        summary = {'method': 'percentile'}

        flattened = scopes.flatten_nested({
            'bootstrap': {'standard_error': summary},
        }, depth=1)

        self.assertEqual(flattened, {
            'bootstrap.standard_error': summary,
        })
        self.assertIs(flattened['bootstrap.standard_error'], summary)
        self.assertEqual(dict(scopes), {})

    def test_flatten_nested_depth_zero_returns_values_verbatim(self):
        """flatten_nested(depth=0) returns the items as given; deeper levels must be mappings."""
        scopes = ScopeMap()
        self.assertEqual(
            scopes.flatten_nested({'a': 1, 'b.c': [2]}, depth=0),
            {'a': 1, 'b.c': [2]},
        )
        self.assertEqual(dict(scopes), {})
        with self.assertRaisesRegex(TypeError, 'must be a mapping'):
            scopes.flatten_nested({'a': 1}, depth=1)

    def test_update_nested_uses_the_configured_separator(self):
        scopes = ScopeMap(separator='/')
        scopes.update_nested({
            '/bootstrap/': {'/standard_error/': 0.2},
        })
        self.assertEqual(scopes['bootstrap/standard_error'], 0.2)

    def test_update_nested_rejects_invalid_arguments(self):
        for depth in (True, 1.5):
            with self.subTest(depth=depth):
                with self.assertRaisesRegex(TypeError, 'must be an integer'):
                    self.scopes.update_nested({}, depth=depth)
        with self.assertRaisesRegex(ValueError, 'must be non-negative'):
            self.scopes.update_nested({}, depth=-1)
        with self.assertRaisesRegex(TypeError, 'nested must be a mapping'):
            self.scopes.update_nested([], depth=0)

    def test_invalid_batch_mutations_leave_the_mapping_unchanged(self):
        """A rejected mutation raises before any write and never calls the strategy."""
        calls = []

        def recording_add(current, incoming):
            calls.append((current, incoming))
            return current + incoming

        def limited_after_merge():
            scopes = LimitedScopeMap({'a': 3}, merge_strategy=add)
            scopes.merge({'a': 2, 'b': 1})
            return scopes

        def set_item(scopes):
            scopes['b'] = 'x'

        def delete_required(scopes):
            del scopes['required']

        def update_depth_view(scopes):
            scopes.view(max_depth=1).update(
                {'legend': 'legend', 'run4.plot': 'run4 plot'},
            )

        base_items = dict(self.scopes)
        owner_items = {
            'plot': 'base plot',
            'text': 'base text',
            'run2': 'run2 item',
            'run2.plot': 'run2 plot',
            'run2.panel.plot': 'run2 panel plot',
            'run3.plot': 'run3 plot',
        }
        cases = [
            (
                'merge-malformed-later-key',
                lambda: ScopeMap({'mean': 2.0}, merge_strategy=recording_add),
                lambda scopes: scopes.merge(
                    [('mean', 0.2), ('invalid..scope', 1.0)],
                ),
                ValueError,
                None,
                {'mean': 2.0},
            ),
            (
                'merge-state-hook-rejects-result',
                limited_after_merge,
                lambda scopes: scopes.merge({'a': 6, 'c': 1}),
                ValueError,
                None,
                {'a': 5, 'b': 1},
            ),
            (
                'merge_nested-malformed-later-key',
                lambda: ScopeMap(
                    {'run3.plot': 1.0},
                    merge_strategy=recording_add,
                ),
                lambda scopes: scopes.merge_nested(
                    {'run3': {'plot': 2.0, 'invalid..scope': 3.0}},
                ),
                ValueError,
                None,
                {'run3.plot': 1.0},
            ),
            (
                'update_nested-malformed-key',
                self.scopes.copy,
                lambda scopes: scopes.update_nested({
                    'run3': {
                        'plot': {'marker': 'D'},
                        'invalid..scope': {'marker': 'x'},
                    },
                }),
                ValueError,
                None,
                base_items,
            ),
            (
                'update_nested-non-mapping-before-depth',
                self.scopes.copy,
                lambda scopes: scopes.update_nested({'run3': 'not a mapping'}),
                TypeError,
                None,
                base_items,
            ),
            (
                'update-malformed-later-key',
                self.scopes.copy,
                lambda scopes: scopes.update({'new': 1, 'invalid..scope': 2}),
                ValueError,
                None,
                base_items,
            ),
            (
                'update-item-hook-rejects-later-value',
                lambda: LimitedScopeMap({'a': 3}),
                lambda scopes: scopes.update({'b': 2, 'c': 'invalid'}),
                TypeError,
                None,
                {'a': 3},
            ),
            (
                'update-state-hook-rejects-result',
                lambda: LimitedScopeMap({'a': 3}),
                lambda scopes: scopes.update({'b': 4, 'c': 5}),
                ValueError,
                None,
                {'a': 3},
            ),
            (
                'update-hooks-accept-valid-batch',
                lambda: LimitedScopeMap({'a': 3}),
                lambda scopes: scopes.update({'b': 4}),
                None,
                None,
                {'a': 3, 'b': 4},
            ),
            (
                'setitem-item-hook',
                lambda: LimitedScopeMap({'a': 3}),
                set_item,
                TypeError,
                None,
                {'a': 3},
            ),
            (
                'delitem-state-hook-rejects-removal',
                lambda: RequiredScopeMap({'required': 1, 'other': 2}),
                delete_required,
                ValueError,
                "'required' must be retained",
                {'required': 1, 'other': 2},
            ),
            (
                'clear-state-hook-rejects-empty-state',
                lambda: RequiredScopeMap({'required': 1, 'other': 2}),
                RequiredScopeMap.clear,
                ValueError,
                'must be retained',
                {'required': 1, 'other': 2},
            ),
            (
                'view-update-out-of-depth-key',
                lambda: ScopeMap(owner_items),
                update_depth_view,
                KeyError,
                None,
                owner_items,
            ),
        ]
        for label, build, mutate, error, message, expected in cases:
            with self.subTest(label):
                calls.clear()
                scopes = build()
                if error is None:
                    mutate(scopes)
                else:
                    with self.assertRaises(error) as raised:
                        mutate(scopes)
                    if message is not None:
                        self.assertRegex(str(raised.exception), message)
                self.assertEqual(calls, [])
                self.assertEqual(dict(scopes), expected)

    def test_copies_preserve_configuration_and_isolate_the_mapping(self):
        """Every copy protocol yields an independent ScopeMap with the same configuration."""
        cases = [
            ('copy()', ScopeMap.copy, True),
            ('copy.copy', copy.copy, True),
            ('copy.deepcopy', copy.deepcopy, False),
        ]
        for label, copier, shares_values in cases:
            with self.subTest(label):
                copied = copier(self.scopes)
                self.assertIsInstance(copied, ScopeMap)
                self.assertEqual(copied.separator, self.scopes.separator)
                self.assertIs(copied.merge_strategy, self.scopes.merge_strategy)
                self.assertEqual(copied['plot'], self.scopes['plot'])
                if shares_values:
                    self.assertIs(copied['plot'], self.scopes['plot'])
                else:
                    self.assertIsNot(copied['plot'], self.scopes['plot'])
                copied['other'] = {}
                self.assertNotIn('other', self.scopes)

    def test_mapping_equality_uses_scope_value_items(self):
        self.assertEqual(self.scopes, dict(self.scopes))

    def test_pickle_round_trip_preserves_items_and_configuration(self):
        default_scopes = ScopeMap({'a': 1})
        default_restored = pickle.loads(pickle.dumps(default_scopes))
        default_restored.merge({'a': 2})
        self.assertEqual(default_restored['a'], 2)

        scopes = ScopeMap(
            {'a/b': 1},
            separator='/',
            merge_strategy=add,
        )
        restored = pickle.loads(pickle.dumps(scopes))
        self.assertIsInstance(restored, ScopeMap)
        self.assertEqual(restored, scopes)
        self.assertEqual(restored.separator, '/')
        self.assertIs(restored.merge_strategy, add)
        restored.merge({'a/b': 2})
        self.assertEqual(restored['a/b'], 3)

    def test_popitem_is_last_in_first_out(self):
        scope, value = self.scopes.popitem()
        self.assertEqual((scope, value), ('*.text', None))
        self.assertNotIn('*.text', self.scopes)

    def test_popitem_on_an_empty_map_raises_key_error(self):
        """popitem() on an empty mapping raises KeyError."""
        with self.assertRaises(KeyError):
            ScopeMap().popitem()

    def test_resolution_orders_items_and_resolve_takes_the_first(self):
        """Resolved items are most specific first; resolve() returns the first or the default."""
        scopes = ScopeMap({
            'expected': 'default',
            'run2.*': 'run2 objects',
            'run2.expected': 'exact',
        })
        self.assertEqual(
            list(scopes.iter_resolved_items('run2.expected')),
            [
                ('run2.expected', 'exact'),
                ('run2.*', 'run2 objects'),
                ('expected', 'default'),
            ],
        )
        self.assertEqual(
            list(scopes.iter_resolved_items(
                'missing',
                aliases=('expected',),
                fallback=False,
            )),
            [('expected', 'default')],
        )
        self.assertEqual(
            scopes.resolve('run2', domain_suffix='expected'),
            'exact',
        )
        self.assertEqual(
            scopes.resolve('run3', domain_suffix='expected'),
            'default',
        )
        self.assertEqual(
            scopes.resolve(
                'run3',
                domain_suffix='expected',
                fallback=False,
                default='missing',
            ),
            'missing',
        )

    def test_resolution_merges_primary_domain_and_alias_matches(self):
        scopes = ScopeMap({
            'contour': 'default',
            'dataset_2.contour': 'position',
            'run2.contour': 'dataset',
        })
        self.assertEqual(
            scopes.matching_scopes(
                'run2.contour',
                aliases=('dataset_2.contour',),
            ),
            ('run2.contour', 'dataset_2.contour', 'contour'),
        )
        self.assertEqual(
            list(scopes.iter_resolved_items(
                'run2.contour',
                aliases=('dataset_2.contour',),
            )),
            [
                ('run2.contour', 'dataset'),
                ('dataset_2.contour', 'position'),
                ('contour', 'default'),
            ],
        )
        self.assertEqual(
            scopes.resolve('run2.contour', aliases=('dataset_2.contour',)),
            'dataset',
        )
        self.assertEqual(
            scopes.resolve('run3.contour', aliases=('dataset_2.contour',)),
            'position',
        )
        self.assertEqual(
            scopes.resolve('run3.contour', aliases=('dataset_3.contour',)),
            'default',
        )
        self.assertEqual(
            scopes.resolve(
                'run3.contour',
                aliases=('dataset_2.contour',),
                fallback=False,
            ),
            'position',
        )
        self.assertEqual(
            scopes.resolve(
                'run3.contour',
                aliases=('dataset_3.contour',),
                fallback=False,
                default='absent',
            ),
            'absent',
        )

    def test_resolution_can_append_a_separator_aware_domain_suffix(self):
        scopes = ScopeMap({
            'estimate': 'default',
            'bootstrap/estimate': 'bootstrap',
            'study/bootstrap/estimate': 'study',
        }, separator='/')
        self.assertEqual(
            list(scopes.iter_resolved_items(
                'study/bootstrap',
                domain_suffix='/estimate/',
            )),
            [
                ('study/bootstrap/estimate', 'study'),
                ('bootstrap/estimate', 'bootstrap'),
                ('estimate', 'default'),
            ],
        )

    def test_resolve_without_domain_is_an_exact_lookup(self):
        scopes = ScopeMap({
            'estimate': 'default',
            'suppressed': None,
            '*': 'wildcard',
        }, separator='/')

        for fallback in (True, False):
            with self.subTest(fallback=fallback):
                self.assertEqual(
                    scopes.resolve(
                        None,
                        domain_suffix='/estimate/',
                        fallback=fallback,
                    ),
                    'default',
                )
                self.assertEqual(
                    list(scopes.iter_resolved_items(
                        None,
                        domain_suffix='/estimate/',
                        fallback=fallback,
                    )),
                    [('estimate', 'default')],
                )
                self.assertEqual(
                    scopes.resolve(
                        None,
                        domain_suffix='*',
                        fallback=fallback,
                    ),
                    'wildcard',
                )
                self.assertEqual(
                    scopes.resolve(
                        None,
                        domain_suffix='missing',
                        fallback=fallback,
                        default='absent',
                    ),
                    'absent',
                )
                self.assertIsNone(
                    scopes.resolve(
                        None,
                        domain_suffix='suppressed',
                        fallback=fallback,
                        default='absent',
                    )
                )

    def test_resolve_without_domain_rejects_aliases_and_missing_suffix(self):
        scopes = ScopeMap()

        with self.assertRaisesRegex(ValueError, 'aliases require a target'):
            scopes.resolve(
                None,
                aliases=('bootstrap',),
                domain_suffix='estimate',
            )
        with self.assertRaisesRegex(ValueError, 'domain_suffix is required'):
            scopes.resolve(None)

    def test_resolution_rejects_structurally_incompatible_aliases(self):
        with self.assertRaisesRegex(ValueError, 'must have depth 2'):
            self.scopes.matching_scopes(
                'run2.plot',
                aliases=('plot',),
            )
        with self.assertRaisesRegex(ValueError, 'final component'):
            list(self.scopes.iter_resolved_items(
                'run2.plot',
                aliases=('dataset_2.text',),
                fallback=False,
            ))

    def test_repr_records_nondefault_syntax(self):
        self.assertEqual(repr(ScopeMap({'a': 1})), "ScopeMap({'a': 1})")

        scopes = ScopeMap(
            {'a/b': 1},
            separator='/',
            merge_strategy=add,
        )
        self.assertEqual(
            repr(scopes),
            "ScopeMap({'a/b': 1}, separator='/', "
            'merge_strategy=<built-in function add>)',
        )


class TestDomainSpecificValues(unittest.TestCase):
    """A value is specific to a domain when the scope it resolves from does
    not also apply to the key alone."""

    def setUp(self):
        self.colors = ScopeMap({
            'expected': 'black',
            'run2.expected': 'red',
            'dataset_2.expected': 'blue',
            'contour.1_sigma': 'gray',
            'b.contour.1_sigma': 'green',
        })

    def test_an_entry_naming_the_domain_is_specific(self):
        self.assertTrue(self.colors.is_domain_specific('run2', 'expected'))

    def test_an_entry_naming_an_alias_is_specific(self):
        self.assertTrue(self.colors.is_domain_specific(
            'run3', 'expected', aliases=('dataset_2',)))

    def test_a_bare_entry_is_not_specific(self):
        self.assertFalse(self.colors.is_domain_specific('run3', 'expected'))

    def test_a_dotted_key_is_specific_only_beyond_its_own_entry(self):
        self.assertTrue(self.colors.is_domain_specific('b', 'contour.1_sigma'))
        self.assertFalse(self.colors.is_domain_specific('d', 'contour.1_sigma'))

    def test_no_entry_and_no_domain_are_not_specific(self):
        self.assertFalse(self.colors.is_domain_specific('run2', 'observed'))
        self.assertFalse(self.colors.is_domain_specific(None, 'expected'))


class TestScopeMapView(unittest.TestCase):

    def setUp(self):
        self.scopes = ScopeMap({
            'plot': 'base plot',
            'text': 'base text',
            'run2': 'run2 item',
            'run2.plot': 'run2 plot',
            'run2.panel.plot': 'run2 panel plot',
            'run3.plot': 'run3 plot',
        })

    def test_depth_view_contains_only_direct_scopes(self):
        base = self.scopes.view(max_depth=1)
        self.assertEqual(
            dict(base),
            {
                'plot': 'base plot',
                'text': 'base text',
                'run2': 'run2 item',
            },
        )

    def test_a_depth_bounded_prefix_view_hides_deeper_scopes(self):
        """max_depth bounds the visible scopes both with and without a prefix."""
        base = self.scopes.view(max_depth=1)
        self.assertIn('run2.plot', self.scopes)
        self.assertNotIn('run2.plot', base)
        self.assertNotIn(1, base)
        with self.assertRaises(KeyError):
            base['run2.plot']

        combo = self.scopes.view('run2', max_depth=1)
        self.assertEqual(dict(combo), {'plot': 'run2 plot'})
        self.assertEqual(len(combo), 1)
        self.assertIn('plot', combo)
        self.assertNotIn('panel.plot', combo)
        self.assertEqual(combo['plot'], 'run2 plot')
        self.assertEqual(combo.prefix, 'run2')
        self.assertEqual(combo.max_depth, 1)
        with self.assertRaises(KeyError):
            combo['panel.plot']

    def test_prefix_view_uses_relative_keys_and_excludes_the_prefix_item(self):
        run2 = self.scopes.view('run2')
        self.assertEqual(
            dict(run2),
            {
                'plot': 'run2 plot',
                'panel.plot': 'run2 panel plot',
            },
        )
        self.assertNotIn('', run2)

    def test_prefix_view_is_live_and_writes_through(self):
        run2 = self.scopes.view('run2')
        self.scopes['run2.fill'] = 'fill'
        self.assertEqual(run2['fill'], 'fill')
        run2['line'] = 'line'
        self.assertEqual(self.scopes['run2.line'], 'line')
        del run2['line']
        self.assertNotIn('run2.line', self.scopes)

    def test_missing_prefix_starts_empty_and_accepts_descendants(self):
        run4 = self.scopes.view('run4')
        self.assertEqual(dict(run4), {})
        run4['plot'] = 'run4 plot'
        self.assertEqual(self.scopes['run4.plot'], 'run4 plot')

    def test_max_depth_is_positive_and_keyword_only(self):
        for max_depth in (0, -1):
            with self.subTest(max_depth=max_depth):
                with self.assertRaises(ValueError):
                    self.scopes.view(max_depth=max_depth)
        for max_depth in (True, 1.5):
            with self.subTest(max_depth=max_depth):
                with self.assertRaises(TypeError):
                    self.scopes.view(max_depth=max_depth)
        with self.assertRaises(TypeError):
            self.scopes.view('run2', 1)

    def test_clear_removes_visible_items_only(self):
        run2 = self.scopes.view('run2', max_depth=1)
        run2.clear()
        self.assertIn('run2', self.scopes)
        self.assertNotIn('run2.plot', self.scopes)
        self.assertIn('run2.panel.plot', self.scopes)
        self.assertIn('run3.plot', self.scopes)

    def test_iteration_detects_size_changes_in_the_owner(self):
        run2 = self.scopes.view('run2')
        iterator = iter(run2)
        next(iterator)
        self.scopes['run2.fill'] = 'fill'
        with self.assertRaises(RuntimeError):
            next(iterator)

    def test_repr_shows_the_visible_items(self):
        base = self.scopes.view(max_depth=1)
        self.assertEqual(
            repr(base),
            "ScopeMapView({'plot': 'base plot', 'text': 'base text', "
            "'run2': 'run2 item'})",
        )


if __name__ == '__main__':
    unittest.main()
