"""Tests for scope mappings and domain resolution."""

import copy
import pickle
import unittest
from operator import add
from typing import get_type_hints

from quickstats.core import ScopeMap as ExportedScopeMap
from quickstats.core.scopes import (
    ScopeMap,
    ScopeMapView,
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

    def test_a_wildcard_stays_within_one_component(self):
        self.assertTrue(scope_applies_to('a.*', 'a.b'))
        self.assertFalse(scope_applies_to('a.*', 'a.b.c'))
        self.assertTrue(scope_applies_to('a.*.*', 'a.b.c'))
        self.assertTrue(scope_applies_to('obs_*', 'obs_data'))
        self.assertFalse(scope_applies_to('obs_*', 'data_obs'))

    def test_only_the_wildcard_is_a_metacharacter(self):
        self.assertTrue(scope_applies_to('a[x]', 'a[x]'))
        self.assertFalse(scope_applies_to('a[x]', 'ax'))
        self.assertTrue(scope_applies_to('a?', 'a?'))
        self.assertFalse(scope_applies_to('a?', 'ab'))

    def test_custom_separator_is_used_for_matching(self):
        self.assertTrue(
            scope_applies_to(
                'left/*/right',
                'left/middle/right',
                separator='/',
            )
        )

    def test_matching_scopes_rank_by_structure(self):
        scopes = (
            'alt.BM1.expected',
            'alt.*.expected',
            'BM1.expected',
            'expected',
            '*.expected',
            'alt.*',
            '*',
        )
        self.assertEqual(
            rank_matching_scopes('alt.BM1.expected', scopes),
            (
                'alt.BM1.expected',
                'alt.*.expected',
                'BM1.expected',
                '*.expected',
                'expected',
                '*',
            ),
        )

    def test_alias_order_breaks_a_specificity_tie(self):
        scopes = ('contour', 'dataset_2.contour', 'run2.contour')
        self.assertEqual(
            rank_matching_scopes(
                'run2.contour',
                scopes,
                aliases=('dataset_2.contour',),
            ),
            ('run2.contour', 'dataset_2.contour', 'contour'),
        )
        self.assertEqual(
            rank_matching_scopes(
                'dataset_2.contour',
                scopes,
                aliases=('run2.contour',),
            ),
            ('dataset_2.contour', 'run2.contour', 'contour'),
        )

    def test_domain_is_one_concrete_name(self):
        with self.assertRaisesRegex(TypeError, 'domain must be a string'):
            rank_matching_scopes(
                ('run2.contour', 'dataset_2.contour'),
                ('run2.contour', 'dataset_2.contour'),
            )

    def test_scopes_must_be_strings_with_nonempty_components(self):
        for scopes in [('a', None), ('a..b',)]:
            with self.subTest(scopes=scopes):
                with self.assertRaises((TypeError, ValueError)):
                    rank_matching_scopes('a.b', scopes)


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

    def test_join_reconstructs_scopes_returned_by_split(self):
        scopes = ScopeMap(separator='/')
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

    def test_merge_validates_before_calling_the_strategy_or_writing(self):
        calls = []

        def merge_strategy(current, incoming):
            calls.append((current, incoming))
            return current + incoming

        scopes = ScopeMap({'mean': 2.0}, merge_strategy=merge_strategy)
        with self.assertRaises(ValueError):
            scopes.merge(
                [('mean', 0.2), ('invalid..scope', 1.0)],
            )

        self.assertEqual(calls, [])
        self.assertEqual(dict(scopes), {'mean': 2.0})

    def test_merge_validates_the_complete_result_before_writing(self):
        scopes = LimitedScopeMap({'a': 3}, merge_strategy=add)
        scopes.merge({'a': 2, 'b': 1})
        self.assertEqual(dict(scopes), {'a': 5, 'b': 1})

        with self.assertRaises(ValueError):
            scopes.merge({'a': 6, 'c': 1})
        self.assertEqual(dict(scopes), {'a': 5, 'b': 1})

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

    def test_update_nested_uses_the_configured_separator(self):
        scopes = ScopeMap(separator='/')
        scopes.update_nested({
            '/bootstrap/': {'/standard_error/': 0.2},
        })
        self.assertEqual(scopes['bootstrap/standard_error'], 0.2)

    def test_update_nested_validates_before_writing(self):
        before = dict(self.scopes)
        with self.assertRaises(ValueError):
            self.scopes.update_nested({
                'run3': {
                    'plot': {'marker': 'D'},
                    'invalid..scope': {'marker': 'x'},
                },
            })
        self.assertEqual(dict(self.scopes), before)

        with self.assertRaises(TypeError):
            self.scopes.update_nested({'run3': 'not a mapping'})
        self.assertEqual(dict(self.scopes), before)

    def test_update_nested_rejects_invalid_arguments(self):
        for depth in (True, 1.5):
            with self.subTest(depth=depth):
                with self.assertRaisesRegex(TypeError, 'must be an integer'):
                    self.scopes.update_nested({}, depth=depth)
        with self.assertRaisesRegex(ValueError, 'must be non-negative'):
            self.scopes.update_nested({}, depth=-1)
        with self.assertRaisesRegex(TypeError, 'nested must be a mapping'):
            self.scopes.update_nested([], depth=0)

    def test_invalid_batch_update_leaves_the_mapping_unchanged(self):
        before = dict(self.scopes)
        with self.assertRaises(ValueError):
            self.scopes.update({'new': 1, 'invalid..scope': 2})
        self.assertEqual(dict(self.scopes), before)

    def test_item_and_state_hooks_validate_before_writing(self):
        scopes = LimitedScopeMap({'a': 3})
        with self.assertRaises(TypeError):
            scopes.update({'b': 2, 'c': 'invalid'})
        self.assertEqual(dict(scopes), {'a': 3})
        with self.assertRaises(ValueError):
            scopes.update({'b': 4, 'c': 5})
        self.assertEqual(dict(scopes), {'a': 3})
        scopes.update({'b': 4})
        self.assertEqual(dict(scopes), {'a': 3, 'b': 4})

    def test_state_hook_validates_removals_before_writing(self):
        scopes = RequiredScopeMap({'required': 1, 'other': 2})
        with self.assertRaisesRegex(ValueError, "'required' must be retained"):
            del scopes['required']
        self.assertEqual(dict(scopes), {'required': 1, 'other': 2})

    def test_copy_preserves_type_configuration_and_value_identity(self):
        value = self.scopes['plot']
        copied = self.scopes.copy()
        self.assertIsInstance(copied, ScopeMap)
        self.assertEqual(copied.separator, self.scopes.separator)
        self.assertIs(copied['plot'], value)
        copied['other'] = {}
        self.assertNotIn('other', self.scopes)

    def test_copy_protocols_preserve_mapping_independence(self):
        shallow = copy.copy(self.scopes)
        deep = copy.deepcopy(self.scopes)
        shallow['shallow'] = {}
        deep['deep'] = {}
        self.assertNotIn('shallow', self.scopes)
        self.assertNotIn('deep', self.scopes)
        self.assertIs(shallow['plot'], self.scopes['plot'])
        self.assertIsNot(deep['plot'], self.scopes['plot'])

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

    def test_scope_map_is_exported_from_the_core_package(self):
        self.assertIs(ExportedScopeMap, ScopeMap)

    def test_popitem_is_last_in_first_out(self):
        scope, value = self.scopes.popitem()
        self.assertEqual((scope, value), ('*.text', None))
        self.assertNotIn('*.text', self.scopes)

    def test_resolution_returns_scopes_and_values_in_order(self):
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

    def test_resolve_returns_the_first_applicable_value_or_default(self):
        scopes = ScopeMap({
            'estimate': 'default',
            'run2.*': 'run2 object',
            'run2.estimate': 'exact',
        })

        self.assertEqual(
            scopes.resolve('run2', domain_suffix='estimate'),
            'exact',
        )
        self.assertEqual(
            scopes.resolve('run3', domain_suffix='estimate'),
            'default',
        )
        self.assertEqual(
            scopes.resolve(
                'run3',
                domain_suffix='estimate',
                fallback=False,
                default='missing',
            ),
            'missing',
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

    def test_public_type_hints_resolve(self):
        for public_callable in (
            normalize_domains,
            rank_matching_scopes,
            ScopeMap.__init__,
            ScopeMap.join,
            ScopeMap.split,
            ScopeMap.split_domain,
            ScopeMap.merge,
            ScopeMap.update_nested,
            ScopeMap.merge_nested,
            ScopeMap.matching_scopes,
            ScopeMap.iter_resolved_items,
            ScopeMap.resolve,
            ScopeMap.view,
            ScopeMapView.__init__,
        ):
            with self.subTest(name=public_callable.__qualname__):
                self.assertTrue(get_type_hints(public_callable))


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

    def test_view_update_validates_every_relative_key_before_writing(self):
        base = self.scopes.view(max_depth=1)
        with self.assertRaises(KeyError):
            base.update({'legend': 'legend', 'run4.plot': 'run4 plot'})
        self.assertNotIn('legend', self.scopes)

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
