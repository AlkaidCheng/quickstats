"""Store scoped values and resolve them for concrete domains.

A domain is a concrete, separator-delimited name that describes a lookup
context, such as ``'bootstrap.standard_error'``. A scope is a selector that
describes which domains a value applies to, such as ``'standard_error'`` or
``'*.standard_error'``. A scope applies to a domain when its components match
the same-length suffix of the domain. Domains cannot contain wildcards;
``'*'`` in a scope matches characters only within one component.

For example, the scopes ``'bootstrap.standard_error'``,
``'*.standard_error'``, and ``'standard_error'`` all apply to the domain
``'bootstrap.standard_error'``. The first is an exact match, while the latter
two provide progressively broader fallbacks.
A lookup may supply aliases when the same context has alternative domain
names. Every alias has the same component depth as the primary domain. For a
multi-component domain, every alias also has the same final component, so all
identities address the same object. The primary domain and aliases contribute
one merged scope order; their order breaks ties only between equally specific
scopes.
"""

from __future__ import annotations

import copy
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
)
from functools import lru_cache
from types import MappingProxyType
from typing import Any, Generic, TypeAlias, TypeVar


Domain: TypeAlias = str
Scope: TypeAlias = str
ValueT = TypeVar('ValueT')
DefaultT = TypeVar('DefaultT')
_WILDCARD = '*'

__all__ = [
    'Domain',
    'Scope',
    'ScopeMap',
    'ScopeMapView',
    'normalize_domains',
    'rank_matching_scopes',
    'scope_applies_to',
]


def _replace_existing_value(_existing: ValueT, incoming: ValueT) -> ValueT:
    """Return the incoming value for a merge collision."""
    return incoming


def _validate_separator(separator: str) -> None:
    if not isinstance(separator, str):
        raise TypeError(
            f'separator must be a string, got {type(separator).__name__}'
        )
    if not separator:
        raise ValueError('separator must not be empty')
    if _WILDCARD in separator:
        raise ValueError(f'separator must not contain {_WILDCARD!r}')


def _validate_path(
    candidate: object,
    *,
    kind: str,
    separator: str,
    allow_wildcard: bool,
) -> str:
    if not isinstance(candidate, str):
        raise TypeError(
            f'{kind} must be a string, got {type(candidate).__name__}'
        )
    if not candidate:
        raise ValueError(f'{kind} must not be empty')
    if any(not component for component in candidate.split(separator)):
        raise ValueError(
            f'{kind} components must not be empty: {candidate!r}'
        )
    if not allow_wildcard and _WILDCARD in candidate:
        raise ValueError(
            f'{kind} must not contain the wildcard {_WILDCARD!r}'
        )
    return candidate


def normalize_domains(
    domain: Domain,
    *,
    aliases: Sequence[Domain] = (),
    separator: str = '.',
) -> tuple[Domain, ...]:
    """Validate a primary domain and its ordered aliases.

    Parameters
    ----------
    domain : str
        Primary concrete domain for a lookup.
    aliases : sequence of str, optional
        Alternative concrete domains for the same lookup, in priority order
        after `domain`. Each alias must have the same component depth as
        `domain`. If `domain` has multiple components, each alias must also
        have the same final component.
    separator : str, default='.'
        Separator between domain components.

    Returns
    -------
    tuple[str, ...]
        The validated primary domain followed by its aliases.

    Raises
    ------
    TypeError
        If `domain` is not a string or `aliases` is not an ordered sequence
        of strings.
    ValueError
        If a domain is malformed or an alias does not preserve the required
        depth or final component.

    Examples
    --------
    >>> normalize_domains(
    ...     'maximum_likelihood.estimate',
    ...     aliases=('mle.estimate',),
    ... )
    ('maximum_likelihood.estimate', 'mle.estimate')
    """
    _validate_separator(separator)
    validated_domain = _validate_path(
        domain,
        kind='domain',
        separator=separator,
        allow_wildcard=False,
    )
    if isinstance(aliases, str) or not isinstance(aliases, Sequence):
        raise TypeError(
            'aliases must be an ordered sequence of strings, '
            f'got {type(aliases).__name__}'
        )
    domain_components = tuple(validated_domain.split(separator))
    domain_depth = len(domain_components)
    final_component = domain_components[-1]
    validated_aliases = []
    for alias in aliases:
        validated_alias = _validate_path(
            alias,
            kind='domain alias',
            separator=separator,
            allow_wildcard=False,
        )
        alias_components = tuple(validated_alias.split(separator))
        alias_depth = len(alias_components)
        if alias_depth != domain_depth:
            raise ValueError(
                f'domain alias {validated_alias!r} must have depth '
                f'{domain_depth} to match domain {validated_domain!r}; '
                f'got depth {alias_depth}'
            )
        if (
            domain_depth > 1
            and alias_components[-1] != final_component
        ):
            raise ValueError(
                f'domain alias {validated_alias!r} must have final component '
                f'{final_component!r} to match domain '
                f'{validated_domain!r}'
            )
        validated_aliases.append(validated_alias)
    return (validated_domain, *validated_aliases)


@lru_cache(maxsize=512)
def _parse_scope(
    scope: Scope,
    separator: str,
) -> tuple[tuple[tuple[str, ...], ...], tuple[int, int, int, str]]:
    components = scope.split(separator)
    patterns = tuple(
        tuple(component.split(_WILDCARD)) for component in components
    )
    wildcard_count = sum(_WILDCARD in component for component in components)
    pinned_count = sum(
        len(component.replace(_WILDCARD, ''))
        for component in components
        if _WILDCARD in component
    )
    specificity = (
        -len(components),
        wildcard_count,
        -pinned_count,
        scope,
    )
    return patterns, specificity


def _wildcard_matches(component: str, pattern: tuple[str, ...]) -> bool:
    if not component.startswith(pattern[0]):
        return False
    position = len(pattern[0])
    for literal in pattern[1:-1]:
        position = component.find(literal, position)
        if position < 0:
            return False
        position += len(literal)
    return component.endswith(pattern[-1], position)


def _parsed_scope_applies_to(
    domain: tuple[str, ...],
    scope: tuple[tuple[str, ...], ...],
) -> bool:
    if len(scope) > len(domain):
        return False
    offset = len(domain) - len(scope)
    for index, pattern in enumerate(scope):
        component = domain[offset + index]
        if len(pattern) == 1:
            if component != pattern[0]:
                return False
        elif not _wildcard_matches(component, pattern):
            return False
    return True


def scope_applies_to(
    scope: Scope,
    domain: Domain,
    *,
    separator: str = '.',
) -> bool:
    """Return whether a scope applies to a concrete domain.

    A scope matches an equal-length suffix of the domain. ``'*'`` matches
    characters within one component and never consumes the separator.

    Parameters
    ----------
    scope : str
        Scope to test. A scope may contain ``'*'`` wildcards.
    domain : str
        Concrete domain being addressed. Domains cannot contain wildcards.
    separator : str, default='.'
        Separator between components.

    Returns
    -------
    bool
        Whether the scope applies to the domain.

    Examples
    --------
    A scope matches a suffix, while ``'*'`` stays within one component:

    >>> scope_applies_to('bootstrap.*', 'study.bootstrap.standard_error')
    True
    >>> scope_applies_to(
    ...     'bootstrap.*',
    ...     'study.bootstrap.bias.standard_error',
    ... )
    False
    """
    _validate_separator(separator)
    validated_scope = _validate_path(
        scope,
        kind='scope',
        separator=separator,
        allow_wildcard=True,
    )
    validated_domain = _validate_path(
        domain,
        kind='domain',
        separator=separator,
        allow_wildcard=False,
    )
    scope_pattern, _ = _parse_scope(validated_scope, separator)
    return _parsed_scope_applies_to(
        tuple(validated_domain.split(separator)),
        scope_pattern,
    )


def _rank_scopes_for_domains(
    domains: Sequence[Domain],
    scopes: Iterable[Scope],
    *,
    separator: str = '.',
) -> tuple[Scope, ...]:
    """Rank scopes across preordered domains without alias constraints."""
    _validate_separator(separator)
    lookup_domains = tuple(
        _validate_path(
            domain,
            kind='domain',
            separator=separator,
            allow_wildcard=False,
        )
        for domain in domains
    )
    available_scopes = (scopes,) if isinstance(scopes, str) else tuple(scopes)
    parsed_scopes = {}
    for scope in available_scopes:
        validated_scope = _validate_path(
            scope,
            kind='scope',
            separator=separator,
            allow_wildcard=True,
        )
        parsed_scopes[validated_scope] = _parse_scope(validated_scope, separator)

    ranked: dict[Scope, tuple[int, int, int, int, str]] = {}
    for priority, lookup_domain in enumerate(lookup_domains):
        domain_components = tuple(lookup_domain.split(separator))
        for scope, (scope_pattern, specificity) in parsed_scopes.items():
            if scope in ranked:
                continue
            if not _parsed_scope_applies_to(domain_components, scope_pattern):
                continue
            ranked[scope] = (*specificity[:-1], priority, specificity[-1])
    return tuple(sorted(ranked, key=ranked.__getitem__))


def rank_matching_scopes(
    domain: Domain,
    scopes: Iterable[Scope],
    *,
    aliases: Sequence[Domain] = (),
    separator: str = '.',
) -> tuple[Scope, ...]:
    """Return scopes matching a domain or its aliases in precedence order.

    Scope specificity is determined by component depth, the number of
    wildcard-bearing components, and the number of literal characters in
    wildcard components, in that order. Each matching scope appears once.
    For scopes with equal specificity, the domain matched earliest in
    ``(domain, *aliases)`` ranks first. Lexical scope order breaks any
    remaining tie.

    Parameters
    ----------
    domain : str
        Primary concrete domain for the lookup.
    scopes : iterable of str
        Scopes to rank.
    aliases : sequence of str, optional
        Alternative concrete domains for the same lookup, in priority order
        after `domain`. Each alias must have the same component depth as
        `domain`. Multi-component aliases must also have the same final
        component.
    separator : str, default='.'
        Separator between components.

    Returns
    -------
    tuple[str, ...]
        Matching scopes from most to least specific.

    Examples
    --------
    Deeper scopes rank ahead of shallower scopes. At equal depth, scopes with
    fewer wildcard-bearing components rank first:

    >>> scopes = ('variance', '*.variance', 'median.variance',
    ...           'bootstrap.*.variance')
    >>> rank_matching_scopes('bootstrap.median.variance', scopes)
    ('bootstrap.*.variance', 'median.variance', '*.variance', 'variance')

    Aliases let one lookup use alternative identities. Here the descriptive
    estimator name is preferred to its abbreviation, while ``'estimate'`` is
    a shared fallback:

    >>> scopes = ('estimate', 'mle.estimate',
    ...           'maximum_likelihood.estimate')
    >>> rank_matching_scopes(
    ...     'maximum_likelihood.estimate',
    ...     scopes,
    ...     aliases=('mle.estimate',),
    ... )
    ('maximum_likelihood.estimate', 'mle.estimate', 'estimate')
    """
    lookup_domains = normalize_domains(
        domain,
        aliases=aliases,
        separator=separator,
    )
    return _rank_scopes_for_domains(
        lookup_domains,
        scopes,
        separator=separator,
    )


class ScopeMap(MutableMapping[Scope, ValueT], Generic[ValueT]):
    """Map scope selectors to values and resolve them against domains.

    Scopes are selectors stored as mapping keys. A resolution supplies one
    primary domain and may supply ordered aliases for the same lookup. Aliases
    preserve the domain depth and, for multi-component domains, the final
    component. The mapping surface follows normal mutable-mapping semantics.
    Structural prefixes are not keys, explicit ``None`` values are retained,
    and iteration follows insertion order. Batch updates are all-or-nothing if
    validation fails. Stored values are not copied, and the mapping is not
    thread-safe. The ``'*'`` wildcard matches characters within one scope
    component.

    `update` and `update_nested` replace values at existing scopes and never
    invoke the merge strategy. `merge` and `merge_nested` apply the merge
    strategy when an incoming scope already exists. The default strategy
    selects the incoming value, so both method families produce the same
    contents unless a custom strategy is configured.

    Parameters
    ----------
    initial : mapping or iterable of tuple[str, ValueT], optional
        Initial scope-value items.
    separator : str, default='.'
        Separator between scope and domain components.
    merge_strategy : callable, optional
        Function receiving the existing and incoming values for a shared
        scope and returning the value stored by `merge` and `merge_nested`.
        By default, the incoming value replaces the existing value.

    Examples
    --------
    >>> scopes = ScopeMap({
    ...     'estimator': 'mean',
    ...     'robust.estimator': 'median',
    ... })
    >>> dict(scopes)
    {'estimator': 'mean', 'robust.estimator': 'median'}
    >>> scopes.matching_scopes('robust.estimator')
    ('robust.estimator', 'estimator')
    """

    def __init__(
        self,
        initial: Mapping[Scope, ValueT]
        | Iterable[tuple[Scope, ValueT]]
        | None = None,
        *,
        separator: str = '.',
        merge_strategy: Callable[[ValueT, ValueT], ValueT] | None = None,
    ) -> None:
        _validate_separator(separator)
        if merge_strategy is not None and not callable(merge_strategy):
            raise TypeError(
                'merge_strategy must be callable or None, got '
                f'{type(merge_strategy).__name__}'
            )
        self._separator = separator
        self._merge_strategy = (
            _replace_existing_value
            if merge_strategy is None
            else merge_strategy
        )
        self._values_by_scope: dict[Scope, ValueT] = {}
        if initial is not None:
            self.update(initial)

    @property
    def separator(self) -> str:
        """Separator between scope and domain components."""
        return self._separator

    @property
    def merge_strategy(self) -> Callable[[ValueT, ValueT], ValueT]:
        """Function used when a merge encounters an existing scope."""
        return self._merge_strategy

    def join(
        self,
        first: str | None,
        /,
        *parts: str,
    ) -> Scope:
        """Join scope fragments with this map's separator.

        Leading and trailing separators are removed from each fragment.
        Empty fragments are ignored, while empty components inside a fragment
        remain invalid. A first fragment of ``None`` represents an absent
        parent, as returned by :meth:`split` for a first-level scope.

        Parameters
        ----------
        first : str or None
            First scope fragment. ``None`` represents an absent parent.
        *parts : str
            Remaining scope fragments to join.

        Returns
        -------
        str
            The joined, validated scope.

        Raises
        ------
        TypeError
            If `first` is neither a string nor ``None``, or a remaining
            fragment is not a string.
        ValueError
            If no nonempty scope remains or an interior component is empty.

        Examples
        --------
        >>> scopes = ScopeMap(separator='/')
        >>> scopes.join('/bootstrap/', '/standard_error/')
        'bootstrap/standard_error'
        >>> scopes.join(*scopes.split('standard_error'))
        'standard_error'
        """
        normalized_parts = []
        fragments = parts if first is None else (first, *parts)
        for part in fragments:
            if not isinstance(part, str):
                raise TypeError(
                    'scope fragments must be strings, got '
                    f'{type(part).__name__}'
                )
            while part.startswith(self.separator):
                part = part[len(self.separator):]
            while part.endswith(self.separator):
                part = part[:-len(self.separator)]
            if part:
                normalized_parts.append(part)
        return self._validate_scope(self.separator.join(normalized_parts))

    def split(self, scope: Scope) -> tuple[Scope | None, str]:
        """Split a scope into its parent path and final component.

        A first-level scope has no parent and returns ``None`` for its first
        element.

        Examples
        --------
        >>> ScopeMap().split('bootstrap.standard_error')
        ('bootstrap', 'standard_error')
        >>> ScopeMap().split('standard_error')
        (None, 'standard_error')
        """
        validated_scope = self._validate_scope(scope)
        parent, separator, component = validated_scope.rpartition(
            self.separator
        )
        return (parent if separator else None), component

    def split_domain(
        self,
        domain: Domain,
        *,
        aliases: Sequence[Domain] = (),
    ) -> tuple[tuple[Domain, ...] | None, str | None]:
        """Split compatible domain identities at their final component.

        Multi-component identities are split at their final component. For
        one-component identities, a common name is returned only when every
        identity is identical; different names represent whole-domain aliases.

        Parameters
        ----------
        domain : str
            Primary concrete domain.
        aliases : sequence of str, optional
            Alternative identities for the same lookup.

        Returns
        -------
        tuple[tuple[str, ...] or None, str or None]
            Parent domains and the common final component. Parent domains are
            ``None`` for one-component identities; the final component is
            also ``None`` when those whole-domain identities have different
            names.

        Examples
        --------
        >>> scopes = ScopeMap()
        >>> scopes.split_domain(
        ...     'bootstrap.standard_error',
        ...     aliases=('resampling.standard_error',),
        ... )
        (('bootstrap', 'resampling'), 'standard_error')
        >>> scopes.split_domain('bootstrap', aliases=('resampling',))
        (None, None)
        """
        domains = normalize_domains(
            domain,
            aliases=aliases,
            separator=self.separator,
        )
        split_domains = tuple(self.split(candidate) for candidate in domains)
        parents = tuple(parent for parent, _ in split_domains)
        components = tuple(component for _, component in split_domains)
        if parents[0] is None:
            component = (
                components[0] if len(set(components)) == 1 else None
            )
            return None, component
        parent_domains = tuple(
            parent for parent in parents if parent is not None
        )
        return parent_domains, components[0]

    def _validate_scope(self, scope: object) -> str:
        return _validate_path(
            scope,
            kind='scope',
            separator=self.separator,
            allow_wildcard=True,
        )

    def _validate_item(self, scope: Scope, value: ValueT) -> None:
        """Validate one pending scope-value item."""

    def _validate_state(self, values_by_scope: Mapping[Scope, ValueT]) -> None:
        """Validate the complete proposed state."""

    @staticmethod
    def _coerce_updates(
        *args: Any,
        **kwargs: ValueT,
    ) -> dict[Scope, ValueT]:
        return dict(*args, **kwargs)

    def _validate_proposed_change(
        self,
        updates: Mapping[Scope, ValueT],
        removals: Iterable[Scope] = (),
    ) -> tuple[Scope, ...]:
        """Validate a proposed mutation and return materialized removals."""
        for scope, value in updates.items():
            self._validate_scope(scope)
            self._validate_item(scope, value)
        validated_removals = tuple(removals)
        for scope in validated_removals:
            self._validate_scope(scope)
            if scope not in self._values_by_scope:
                raise KeyError(scope)

        proposed_values_by_scope = self._values_by_scope.copy()
        for scope in validated_removals:
            del proposed_values_by_scope[scope]
        proposed_values_by_scope.update(updates)
        self._validate_state(MappingProxyType(proposed_values_by_scope))
        return validated_removals

    def _remove_scopes(self, scopes: Iterable[Scope]) -> None:
        validated_removals = self._validate_proposed_change({}, scopes)
        for scope in validated_removals:
            del self._values_by_scope[scope]

    def __getitem__(self, scope: Scope) -> ValueT:
        validated_scope = self._validate_scope(scope)
        return self._values_by_scope[validated_scope]

    def __setitem__(self, scope: Scope, value: ValueT) -> None:
        self.update({scope: value})

    def __delitem__(self, scope: Scope) -> None:
        self._remove_scopes((scope,))

    def __contains__(self, scope: object) -> bool:
        try:
            validated_scope = self._validate_scope(scope)
        except (TypeError, ValueError):
            return False
        return validated_scope in self._values_by_scope

    def __iter__(self) -> Iterator[Scope]:
        return iter(self._values_by_scope)

    def __reversed__(self) -> Iterator[Scope]:
        return reversed(self._values_by_scope)

    def __len__(self) -> int:
        return len(self._values_by_scope)

    def update(self, *args: Any, **kwargs: ValueT) -> None:
        """Replace existing scope values and insert new ones atomically.

        This method follows normal mutable-mapping semantics and never invokes
        `merge_strategy`. Use `merge` to apply the configured strategy when an
        incoming scope already exists.
        """
        updates = self._coerce_updates(*args, **kwargs)
        self._validate_proposed_change(updates)
        self._values_by_scope.update(updates)

    def merge(
        self,
        other: Mapping[Scope, ValueT] | Iterable[tuple[Scope, ValueT]],
        /,
    ) -> None:
        """Insert new scope values and merge values at existing scopes.

        Incoming values at new scopes are stored directly. For a scope that
        already exists, ``merge_strategy(existing, incoming)`` returns the
        value to store. With the default replacement strategy, the resulting
        contents are the same as calling `update` with the same input. All
        incoming scopes are validated before the strategy is invoked, and the
        complete result is validated before internal storage is updated.

        Parameters
        ----------
        other : mapping or iterable of tuple[str, ValueT]
            Incoming scope-value items.

        Notes
        -----
        Side effects performed by the merge strategy cannot be rolled back. To
        preserve all-or-nothing behavior for mutable values, the strategy must
        return a new value instead of modifying either argument.

        Examples
        --------
        The default strategy replaces values at matching scopes:

        >>> estimates = ScopeMap({'mean': 2.1})
        >>> estimates.merge({'mean': 2.2})
        >>> estimates['mean']
        2.2

        A custom strategy can combine the existing and incoming values:

        >>> summaries = ScopeMap(
        ...     {'estimate': {'value': 2.1}},
        ...     merge_strategy=lambda current, incoming: {
        ...         **current, **incoming,
        ...     },
        ... )
        >>> summaries.merge({'estimate': {'standard_error': 0.3}})
        >>> summaries['estimate']
        {'value': 2.1, 'standard_error': 0.3}
        """
        merge_strategy = self.merge_strategy
        incoming = self._coerce_updates(other)
        for scope in incoming:
            self._validate_scope(scope)
        updates = {
            scope: (
                merge_strategy(self._values_by_scope[scope], value)
                if scope in self._values_by_scope
                else value
            )
            for scope, value in incoming.items()
        }
        self.update(updates)

    def update_nested(
        self,
        nested: Mapping[str, Any],
        /,
        *,
        depth: int = 1,
    ) -> None:
        """Flatten nested items and replace existing scope values atomically.

        Each top-level key is the first scope component. `depth` gives the
        number of additional mapping levels whose keys become scope
        components. Values reached at exactly that depth are stored unchanged,
        including values that are themselves mappings. After flattening,
        new scopes are inserted directly and incoming values replace existing
        values without invoking `merge_strategy`.

        Parameters
        ----------
        nested : mapping
            Nested scope fragments and values.
        depth : int, default=1
            Number of mapping levels after each top-level key to flatten.

        Raises
        ------
        TypeError
            If `nested` is not a mapping, `depth` is not an integer, a mapping
            is missing before the requested depth.
        ValueError
            If `depth` is negative or a flattened scope is malformed.

        Examples
        --------
        With the default ``depth=1``, two key levels form each scope:

        >>> scopes = ScopeMap()
        >>> scopes.update_nested({
        ...     'bootstrap': {'standard_error': {'method': 'percentile'}},
        ... })
        >>> scopes['bootstrap.standard_error']
        {'method': 'percentile'}

        Increasing the depth includes another key level:

        >>> scopes.update_nested({
        ...     'study': {'bootstrap': {'bias': 0.1}},
        ... }, depth=2)
        >>> scopes['study.bootstrap.bias']
        0.1
        """
        self.update(self.flatten_nested(nested, depth=depth))

    def merge_nested(
        self,
        nested: Mapping[str, Any],
        /,
        *,
        depth: int = 1,
    ) -> None:
        """Flatten nested items and merge values at existing scopes atomically.

        Flattening follows the same depth rules as `update_nested`. After
        flattening, new scopes are inserted directly and values at existing
        scopes are combined through `merge_strategy`. With the default
        replacement strategy, the resulting contents are the same as calling
        `update_nested` with the same input and depth.

        Parameters
        ----------
        nested : mapping
            Nested scope fragments and values.
        depth : int, default=1
            Number of mapping levels after each top-level key to flatten.

        Raises
        ------
        TypeError
            If `nested` is not a mapping, `depth` is not an integer, or a
            mapping is missing before the requested depth.
        ValueError
            If `depth` is negative or a flattened scope is malformed.

        Notes
        -----
        Side effects performed by the merge strategy cannot be rolled back. To
        preserve all-or-nothing behavior for mutable values, the strategy must
        return a new value instead of modifying either argument.

        Examples
        --------
        >>> summaries = ScopeMap(
        ...     {'bootstrap.standard_error': {'method': 'basic'}},
        ...     merge_strategy=lambda current, incoming: {
        ...         **current, **incoming,
        ...     },
        ... )
        >>> summaries.merge_nested({
        ...     'bootstrap': {'standard_error': {'confidence_level': 0.95}},
        ... })
        >>> summaries['bootstrap.standard_error']
        {'method': 'basic', 'confidence_level': 0.95}
        """
        self.merge(self.flatten_nested(nested, depth=depth))

    def flatten_nested(
        self,
        nested: Mapping[str, Any],
        *,
        depth: int = 1,
    ) -> dict[Scope, ValueT]:
        """Return a flat scope mapping built from nested keys.

        Each top-level key is the first part of a scope. `depth` gives the
        number of additional mapping levels whose keys are joined to that
        scope. Values reached at exactly that depth are returned unchanged.
        This map is not modified.

        Parameters
        ----------
        nested : mapping
            Nested scope fragments and values.
        depth : int, default=1
            Number of mapping levels after each top-level key to flatten.

        Returns
        -------
        dict[str, ValueT]
            New mapping from complete scopes to the values in `nested`.

        Raises
        ------
        TypeError
            If `nested` is not a mapping, `depth` is not an integer, or a
            mapping is missing before the requested depth.
        ValueError
            If `depth` is negative or a resulting scope is malformed.

        Examples
        --------
        >>> scopes = ScopeMap()
        >>> scopes.flatten_nested({
        ...     'bootstrap': {'standard_error': {'method': 'percentile'}},
        ... }, depth=1)
        {'bootstrap.standard_error': {'method': 'percentile'}}
        >>> dict(scopes)
        {}
        """
        if not isinstance(nested, Mapping):
            raise TypeError(
                f'nested must be a mapping, got {type(nested).__name__}'
            )
        if not isinstance(depth, int) or isinstance(depth, bool):
            raise TypeError(
                f'depth must be an integer, got {type(depth).__name__}'
            )
        if depth < 0:
            raise ValueError(f'depth must be non-negative, got {depth}')

        flattened_items: dict[Scope, ValueT] = {}

        def collect(
            mapping: Mapping[str, Any],
            remaining_depth: int,
            prefix: tuple[str, ...] = (),
        ) -> None:
            for fragment, value in mapping.items():
                path = (*prefix, fragment)
                scope = self.join(*path)
                if remaining_depth == 0:
                    flattened_items[scope] = value
                    continue
                if not isinstance(value, Mapping):
                    raise TypeError(
                        f'nested value at {scope!r} must be a mapping '
                        f'for depth {depth}'
                    )
                collect(value, remaining_depth - 1, path)

        collect(nested, depth)
        return flattened_items

    def _compose_lookup_domains(
        self,
        domain: Domain | None,
        *,
        aliases: Sequence[Domain],
        domain_suffix: str | None,
    ) -> tuple[Domain, ...]:
        """Compose validated lookup domains with an optional path suffix."""
        if domain is None:
            if isinstance(aliases, str) or not isinstance(aliases, Sequence):
                raise TypeError(
                    'aliases must be an ordered sequence of strings, '
                    f'got {type(aliases).__name__}'
                )
            if aliases:
                raise ValueError('aliases require a target domain')
            if domain_suffix is None:
                raise ValueError(
                    'domain_suffix is required when domain is None'
                )
            exact_scope = self.join(None, domain_suffix)
            return (exact_scope,)

        base_domains = normalize_domains(
            domain,
            aliases=aliases,
            separator=self.separator,
        )
        if domain_suffix is None:
            return base_domains
        validated_domain_suffix = _validate_path(
            self.join(domain_suffix),
            kind='domain suffix',
            separator=self.separator,
            allow_wildcard=False,
        )
        lookup_domains = tuple(
            self.join(candidate, validated_domain_suffix)
            for candidate in base_domains
        )
        return normalize_domains(
            lookup_domains[0],
            aliases=lookup_domains[1:],
            separator=self.separator,
        )

    def clear(self) -> None:
        """Remove every scope-value item after validating the empty state."""
        self._validate_state(MappingProxyType({}))
        self._values_by_scope.clear()

    def popitem(self) -> tuple[Scope, ValueT]:
        """Remove and return the most recently inserted item."""
        if not self._values_by_scope:
            raise KeyError('ScopeMap is empty')
        scope = next(reversed(self._values_by_scope))
        value = self._values_by_scope[scope]
        del self[scope]
        return scope, value

    def copy(self) -> ScopeMap[ValueT]:
        """Return a shallow copy preserving the concrete mapping type."""
        return self.__copy__()

    def __copy__(self) -> ScopeMap[ValueT]:
        copied = type(self).__new__(type(self))
        copied.__dict__ = self.__dict__.copy()
        copied._values_by_scope = self._values_by_scope.copy()
        return copied

    def __deepcopy__(self, memo: dict[int, Any]) -> ScopeMap[ValueT]:
        copied = type(self).__new__(type(self))
        memo[id(self)] = copied
        copied.__dict__ = copy.deepcopy(self.__dict__, memo)
        return copied

    def matching_scopes(
        self,
        domain: Domain,
        scopes: Iterable[Scope] | None = None,
        *,
        aliases: Sequence[Domain] = (),
        domain_suffix: str | None = None,
    ) -> tuple[Scope, ...]:
        """Return scopes matching a domain or its aliases.

        Matches across all supplied domain identities are merged into one
        precedence order, with each scope returned once.

        Parameters
        ----------
        domain : str
            Primary concrete domain for the lookup.
        scopes : iterable of str, optional
            Scopes to rank. The mapping's keys are used by default.
        aliases : sequence of str, optional
            Alternative concrete domains for the same lookup, in priority
            order after `domain`. Each alias must have the same component
            depth as `domain`. Multi-component aliases must also have the same
            final component.
        domain_suffix : str, optional
            Concrete path fragment appended to the domain and every alias
            before matching.

        Returns
        -------
        tuple[str, ...]
            Matching scopes in precedence order.

        Examples
        --------
        >>> scopes = ScopeMap({
        ...     'estimate': 'generic',
        ...     'mle.estimate': 'abbreviation',
        ...     'maximum_likelihood.estimate': 'descriptive name',
        ... })
        >>> scopes.matching_scopes(
        ...     'maximum_likelihood.estimate',
        ...     aliases=('mle.estimate',),
        ... )
        ('maximum_likelihood.estimate', 'mle.estimate', 'estimate')
        >>> scopes.matching_scopes(
        ...     'maximum_likelihood',
        ...     aliases=('mle',),
        ...     domain_suffix='estimate',
        ... )
        ('maximum_likelihood.estimate', 'mle.estimate', 'estimate')
        """
        available_scopes = self if scopes is None else scopes
        lookup_domains = self._compose_lookup_domains(
            domain,
            aliases=aliases,
            domain_suffix=domain_suffix,
        )
        return _rank_scopes_for_domains(
            lookup_domains,
            available_scopes,
            separator=self.separator,
        )

    def iter_resolved_items(
        self,
        domain: Domain | None,
        *,
        aliases: Sequence[Domain] = (),
        domain_suffix: str | None = None,
        fallback: bool = True,
    ) -> Iterator[tuple[Scope, ValueT]]:
        """Yield matching scope-value items in resolution order.

        Parameters
        ----------
        domain : str or None
            Primary concrete domain for the lookup. If ``None``,
            `domain_suffix` is the complete scope to look up exactly.
        aliases : sequence of str, optional
            Alternative concrete domains for the same lookup, in priority
            order after `domain`. Each alias must have the same component
            depth as `domain`. Multi-component aliases must also have the same
            final component. Must be empty when `domain` is ``None``.
        domain_suffix : str, optional
            Concrete path fragment appended to the domain and every alias
            before resolution. When `domain` is ``None``, it is required and
            is treated as a stored scope rather than a concrete domain.
        fallback : bool, default=True
            Resolve suffix and wildcard scopes. If false, yield only exact
            keys for `domain` and its aliases. Ignored when `domain` is
            ``None``.

        Yields
        ------
        tuple[str, ValueT]
            Matching scope and stored value in resolution order.

        Raises
        ------
        TypeError
            If a domain, alias, or suffix has an invalid type.
        ValueError
            If a domain is malformed, an alias is incompatible, aliases are
            given without a domain, or both `domain` and `domain_suffix` are
            ``None``.

        Examples
        --------
        >>> scopes = ScopeMap({
        ...     'critical_value': 1.960,
        ...     'one_sided.critical_value': 1.645,
        ... })
        >>> list(scopes.iter_resolved_items('one_sided.critical_value'))
        [('one_sided.critical_value', 1.645), ('critical_value', 1.96)]
        >>> list(scopes.iter_resolved_items(
        ...     'one_sided',
        ...     domain_suffix='critical_value',
        ... ))
        [('one_sided.critical_value', 1.645), ('critical_value', 1.96)]
        >>> list(scopes.iter_resolved_items(
        ...     None,
        ...     domain_suffix='critical_value',
        ...     fallback=False,
        ... ))
        [('critical_value', 1.96)]
        """
        lookup_domains = self._compose_lookup_domains(
            domain,
            aliases=aliases,
            domain_suffix=domain_suffix,
        )
        if domain is not None and fallback:
            resolved_scopes = self.matching_scopes(
                lookup_domains[0],
                aliases=lookup_domains[1:],
            )
        else:
            resolved_scopes = tuple(dict.fromkeys(lookup_domains))
        for scope in resolved_scopes:
            if scope in self._values_by_scope:
                yield scope, self._values_by_scope[scope]

    def is_domain_specific(
        self,
        domain: Domain | None,
        key: str,
        *,
        aliases: Sequence[Domain] = (),
    ) -> bool:
        """Return whether the value of `key` under `domain` is specific to it.

        The value resolved for ``'<domain>.<key>'`` comes from the first
        matching scope. It is specific to the domain when that scope does
        not also apply to `key` on its own: an entry naming the domain or
        one of its aliases is, a bare ``'<key>'`` entry is not.

        Parameters
        ----------
        domain : str or None
            Concrete domain of the lookup. ``None`` names no domain, so no
            value is specific to it.
        key : str
            Path resolved under the domain, which may be dotted.
        aliases : sequence of str, optional
            Alternative concrete domains, as in :meth:`iter_resolved_items`.

        Returns
        -------
        bool
            True when the resolved value comes from a scope that does not
            apply to `key` alone; False when it does, when no scope
            matches, or when `domain` is ``None``.

        Examples
        --------
        >>> colors = ScopeMap({'expected': 'black', 'run2.expected': 'red'})
        >>> colors.is_domain_specific('run2', 'expected')
        True
        >>> colors.is_domain_specific('run3', 'expected')
        False
        """
        if domain is None:
            return False
        for scope, _ in self.iter_resolved_items(
            domain,
            aliases=aliases,
            domain_suffix=key,
        ):
            return not scope_applies_to(scope, key, separator=self.separator)
        return False

    def resolve(
        self,
        domain: Domain | None,
        *,
        aliases: Sequence[Domain] = (),
        domain_suffix: str | None = None,
        fallback: bool = True,
        default: DefaultT | None = None,
    ) -> ValueT | DefaultT | None:
        """Return the first value for a domain or exact scope.

        When `domain` is ``None``, `domain_suffix` is looked up as an exact
        scope. In that case aliases are invalid and `fallback` has no effect.

        Parameters
        ----------
        domain : str or None
            Primary concrete domain for the lookup. If ``None``,
            `domain_suffix` is the complete scope to look up exactly.
        aliases : sequence of str, optional
            Alternative concrete domains for the same lookup, in priority
            order after `domain`. Must be empty when `domain` is ``None``.
        domain_suffix : str, optional
            Concrete path fragment appended to `domain` and every alias. It
            is required when `domain` is ``None``, where it is treated as a
            stored scope rather than a concrete domain.
        fallback : bool, default=True
            Resolve suffix and wildcard scopes. If false, consider only exact
            keys for `domain` and its aliases. Ignored when `domain` is
            ``None``.
        default : Any, optional
            Value returned when no stored scope applies.

        Returns
        -------
        ValueT or Any
            The first applicable stored value, or `default`.

        Raises
        ------
        TypeError
            If a domain, alias, or suffix has an invalid type.
        ValueError
            If a domain is malformed, an alias is incompatible, aliases are
            given without a domain, or both `domain` and `domain_suffix` are
            ``None``.

        Examples
        --------
        >>> critical_values = ScopeMap({
        ...     'critical_value': 1.960,
        ...     'one_sided.critical_value': 1.645,
        ... })
        >>> critical_values.resolve(
        ...     'one_sided', domain_suffix='critical_value')
        1.645
        >>> critical_values.resolve(
        ...     None, domain_suffix='critical_value', fallback=False)
        1.96
        """
        for _, value in self.iter_resolved_items(
            domain,
            aliases=aliases,
            domain_suffix=domain_suffix,
            fallback=fallback,
        ):
            return value
        return default

    def view(
        self,
        prefix: Scope | None = None,
        *,
        max_depth: int | None = None,
    ) -> ScopeMapView[ValueT]:
        """Return a live mapping view filtered by prefix and relative depth."""
        return ScopeMapView(self, prefix=prefix, max_depth=max_depth)

    def __repr__(self) -> str:
        parameters = [repr(self._values_by_scope)]
        if self.separator != '.':
            parameters.append(f'separator={self.separator!r}')
        if self.merge_strategy is not _replace_existing_value:
            parameters.append(f'merge_strategy={self.merge_strategy!r}')
        return f'{type(self).__name__}({", ".join(parameters)})'


class ScopeMapView(MutableMapping[Scope, ValueT], Generic[ValueT]):
    """Provide a live, write-through view of a filtered :class:`ScopeMap`.

    Keys are relative to `prefix`. The item at `prefix` itself is excluded,
    because an empty relative scope is invalid. `max_depth` limits the number
    of components in each relative key.

    Parameters
    ----------
    owner : ScopeMap[ValueT]
        Mapping that owns the values.
    prefix : str, optional
        Structural scope prefix. Keys in the view are relative to it.
    max_depth : int, optional
        Maximum number of relative components. Must be positive.
    """

    def __init__(
        self,
        owner: ScopeMap[ValueT],
        *,
        prefix: Scope | None = None,
        max_depth: int | None = None,
    ) -> None:
        if not isinstance(owner, ScopeMap):
            raise TypeError(
                f'owner must be a ScopeMap, got {type(owner).__name__}'
            )
        if prefix is not None:
            owner._validate_scope(prefix)
        if max_depth is not None:
            if not isinstance(max_depth, int) or isinstance(max_depth, bool):
                raise TypeError(
                    'max_depth must be an integer or None, '
                    f'got {type(max_depth).__name__}'
                )
            if max_depth < 1:
                raise ValueError(
                    f'max_depth must be positive, got {max_depth}'
                )
        self._owner = owner
        self._prefix = prefix
        self._max_depth = max_depth

    @property
    def prefix(self) -> Scope | None:
        """Structural prefix omitted from view keys."""
        return self._prefix

    @property
    def max_depth(self) -> int | None:
        """Maximum number of components in a view key."""
        return self._max_depth

    def _validate_relative_scope(self, scope: object) -> str:
        validated_scope = self._owner._validate_scope(scope)
        if self.max_depth is not None:
            depth = validated_scope.count(self._owner.separator) + 1
            if depth > self.max_depth:
                raise KeyError(
                    f'{validated_scope!r} is outside this view '
                    f'(max_depth={self.max_depth})'
                )
        return validated_scope

    def _qualify(self, relative_scope: Scope) -> Scope:
        if self.prefix is None:
            return relative_scope
        return self._owner.join(self.prefix, relative_scope)

    def _relative_scopes(self) -> Iterator[Scope]:
        prefix = (
            f'{self.prefix}{self._owner.separator}'
            if self.prefix is not None
            else ''
        )
        for scope in self._owner:
            if prefix:
                if not scope.startswith(prefix):
                    continue
                relative_scope = scope[len(prefix):]
            else:
                relative_scope = scope
            if self.max_depth is not None:
                depth = relative_scope.count(self._owner.separator) + 1
                if depth > self.max_depth:
                    continue
            yield relative_scope

    def __getitem__(self, scope: Scope) -> ValueT:
        relative_scope = self._validate_relative_scope(scope)
        return self._owner[self._qualify(relative_scope)]

    def __setitem__(self, scope: Scope, value: ValueT) -> None:
        relative_scope = self._validate_relative_scope(scope)
        self._owner[self._qualify(relative_scope)] = value

    def __delitem__(self, scope: Scope) -> None:
        relative_scope = self._validate_relative_scope(scope)
        del self._owner[self._qualify(relative_scope)]

    def __contains__(self, scope: object) -> bool:
        try:
            relative_scope = self._validate_relative_scope(scope)
        except (TypeError, ValueError, KeyError):
            return False
        return self._qualify(relative_scope) in self._owner

    def __iter__(self) -> Iterator[Scope]:
        return self._relative_scopes()

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def update(self, *args: Any, **kwargs: ValueT) -> None:
        """Update relative items atomically through the owning mapping."""
        updates = self._owner._coerce_updates(*args, **kwargs)
        qualified_updates = {}
        for scope, value in updates.items():
            relative_scope = self._validate_relative_scope(scope)
            qualified_updates[self._qualify(relative_scope)] = value
        self._owner.update(qualified_updates)

    def clear(self) -> None:
        """Remove every item currently visible through the view."""
        self._owner._remove_scopes(
            self._qualify(relative_scope)
            for relative_scope in tuple(self)
        )

    def __repr__(self) -> str:
        return f'{type(self).__name__}({dict(self)!r})'
