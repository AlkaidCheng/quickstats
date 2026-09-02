"""Scope-keyed mappings and domain resolution."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Iterator, Mapping, MutableMapping, Sequence
from functools import lru_cache
from types import MappingProxyType
from typing import Any, Generic, TypeAlias, TypeVar


Domain: TypeAlias = str
Scope: TypeAlias = str
DomainCandidates: TypeAlias = Domain | Sequence[Domain]
ValueT = TypeVar('ValueT')

__all__ = [
    'Domain',
    'DomainCandidates',
    'Scope',
    'ScopeMap',
    'ScopeMapView',
    'normalize_domains',
    'rank_matching_scopes',
    'scope_applies_to',
]


def _validate_syntax(separator: str, wildcard: str) -> None:
    if not isinstance(separator, str):
        raise TypeError(
            f'separator must be a string, got {type(separator).__name__}'
        )
    if not separator:
        raise ValueError('separator must not be empty')
    if not isinstance(wildcard, str):
        raise TypeError(
            f'wildcard must be a string, got {type(wildcard).__name__}'
        )
    if not wildcard:
        raise ValueError('wildcard must not be empty')
    if separator in wildcard or wildcard in separator:
        raise ValueError('separator and wildcard must not contain one another')


def _validate_path(
    path: object,
    *,
    kind: str,
    separator: str,
    wildcard: str,
    allow_wildcard: bool,
) -> str:
    if not isinstance(path, str):
        raise TypeError(f'{kind} must be a string, got {type(path).__name__}')
    if not path:
        raise ValueError(f'{kind} must not be empty')
    if any(not component for component in path.split(separator)):
        raise ValueError(f'{kind} components must not be empty: {path!r}')
    if not allow_wildcard and wildcard in path:
        raise ValueError(f'{kind} must not contain the wildcard {wildcard!r}')
    return path


def normalize_domains(
    domains: DomainCandidates,
    *,
    separator: str = '.',
    wildcard: str = '*',
) -> tuple[Domain, ...]:
    """Normalize one domain or an ordered sequence of domains.

    Parameters
    ----------
    domains : str or sequence of str
        One concrete domain or candidate domains in priority order.
    separator : str, default='.'
        Separator between domain components.
    wildcard : str, default='*'
        Token reserved for wildcard matching in scopes.

    Returns
    -------
    tuple[str, ...]
        Validated domains in priority order.

    Raises
    ------
    TypeError
        If the input is not a string or ordered sequence of strings.
    ValueError
        If no domain is supplied or a domain is malformed.
    """
    _validate_syntax(separator, wildcard)
    if isinstance(domains, str):
        candidates = (domains,)
    elif isinstance(domains, Sequence):
        candidates = tuple(domains)
    else:
        raise TypeError(
            'domains must be a string or ordered sequence of strings, '
            f'got {type(domains).__name__}'
        )
    if not candidates:
        raise ValueError('domains must contain at least one domain')
    return tuple(
        _validate_path(
            domain,
            kind='domain',
            separator=separator,
            wildcard=wildcard,
            allow_wildcard=False,
        )
        for domain in candidates
    )


@lru_cache(maxsize=512)
def _parse_scope(
    scope: Scope,
    separator: str,
    wildcard: str,
) -> tuple[tuple[tuple[str, ...], ...], tuple[int, int, int, str]]:
    components = scope.split(separator)
    patterns = tuple(
        tuple(component.split(wildcard)) for component in components
    )
    wildcard_count = sum(wildcard in component for component in components)
    pinned_count = sum(
        len(component.replace(wildcard, ''))
        for component in components
        if wildcard in component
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
    wildcard: str = '*',
) -> bool:
    """Return whether a scope applies to a concrete domain.

    A scope matches an equal-length suffix of the domain. The wildcard matches
    characters within one component and never consumes the separator.

    Parameters
    ----------
    scope : str
        Scope to test. A scope may contain the wildcard token.
    domain : str
        Concrete domain being addressed. Domains cannot contain wildcards.
    separator : str, default='.'
        Separator between components.
    wildcard : str, default='*'
        Wildcard token used in scopes.

    Returns
    -------
    bool
        Whether the scope applies to the domain.
    """
    _validate_syntax(separator, wildcard)
    validated_scope = _validate_path(
        scope,
        kind='scope',
        separator=separator,
        wildcard=wildcard,
        allow_wildcard=True,
    )
    validated_domain = _validate_path(
        domain,
        kind='domain',
        separator=separator,
        wildcard=wildcard,
        allow_wildcard=False,
    )
    scope_pattern, _ = _parse_scope(validated_scope, separator, wildcard)
    return _parsed_scope_applies_to(
        tuple(validated_domain.split(separator)),
        scope_pattern,
    )


def rank_matching_scopes(
    domains: DomainCandidates,
    scopes: Iterable[Scope],
    *,
    separator: str = '.',
    wildcard: str = '*',
) -> tuple[Scope, ...]:
    """Return matching scopes from most to least specific.

    Scope specificity is determined by component depth, the number of
    wildcard-bearing components, and the number of literal characters in
    wildcard components, in that order. Candidate-domain priority and then
    lexical scope order resolve otherwise equal matches.

    Parameters
    ----------
    domains : str or sequence of str
        One concrete domain or candidate domains in priority order.
    scopes : iterable of str
        Scopes to rank.
    separator : str, default='.'
        Separator between components.
    wildcard : str, default='*'
        Wildcard token used in scopes.

    Returns
    -------
    tuple[str, ...]
        Matching scopes from most to least specific.
    """
    candidates = normalize_domains(
        domains,
        separator=separator,
        wildcard=wildcard,
    )
    available_scopes = (scopes,) if isinstance(scopes, str) else tuple(scopes)
    parsed_scopes = {}
    for scope in available_scopes:
        validated_scope = _validate_path(
            scope,
            kind='scope',
            separator=separator,
            wildcard=wildcard,
            allow_wildcard=True,
        )
        parsed_scopes[validated_scope] = _parse_scope(
            validated_scope,
            separator,
            wildcard,
        )

    ranked: dict[Scope, tuple[int, int, int, int, str]] = {}
    for priority, candidate in enumerate(candidates):
        domain_components = tuple(candidate.split(separator))
        for scope, (scope_pattern, specificity) in parsed_scopes.items():
            if scope in ranked:
                continue
            if not _parsed_scope_applies_to(domain_components, scope_pattern):
                continue
            ranked[scope] = (*specificity[:-1], priority, specificity[-1])
    return tuple(sorted(ranked, key=ranked.__getitem__))


class ScopeMap(MutableMapping[Scope, ValueT], Generic[ValueT]):
    """Map scope selectors to values and resolve them against domains.

    The mapping surface follows normal mutable-mapping semantics. Structural
    prefixes are not keys, explicit ``None`` values are retained, and iteration
    follows insertion order. Batch updates are all-or-nothing if validation
    fails. Stored values are not copied, and the mapping is not thread-safe.

    Parameters
    ----------
    initial : mapping or iterable of tuple[str, ValueT], optional
        Initial scope-value items.
    separator : str, default='.'
        Separator between scope and domain components.
    wildcard : str, default='*'
        Wildcard token used in scopes.

    Examples
    --------
    >>> scopes = ScopeMap({'expected': 'black', 'run2.expected': 'blue'})
    >>> dict(scopes)
    {'expected': 'black', 'run2.expected': 'blue'}
    >>> scopes.matching_scopes('run2.expected')
    ('run2.expected', 'expected')
    """

    def __init__(
        self,
        initial: Mapping[Scope, ValueT]
        | Iterable[tuple[Scope, ValueT]]
        | None = None,
        *,
        separator: str = '.',
        wildcard: str = '*',
    ) -> None:
        _validate_syntax(separator, wildcard)
        self._separator = separator
        self._wildcard = wildcard
        self._values_by_scope: dict[Scope, ValueT] = {}
        if initial is not None:
            self.update(initial)

    @property
    def separator(self) -> str:
        """Separator between scope and domain components."""
        return self._separator

    @property
    def wildcard(self) -> str:
        """Wildcard token used in scopes."""
        return self._wildcard

    def _validate_scope(self, scope: object) -> str:
        return _validate_path(
            scope,
            kind='scope',
            separator=self.separator,
            wildcard=self.wildcard,
            allow_wildcard=True,
        )

    def _validate_item(self, scope: Scope, value: ValueT) -> None:
        """Validate one pending scope-value item."""

    def _validate_state(self, values_by_scope: Mapping[Scope, ValueT]) -> None:
        """Validate the complete candidate state."""

    @staticmethod
    def _coerce_updates(
        *args: Any,
        **kwargs: ValueT,
    ) -> dict[Scope, ValueT]:
        return dict(*args, **kwargs)

    def _validate_candidate(
        self,
        updates: Mapping[Scope, ValueT],
        removals: Iterable[Scope] = (),
    ) -> tuple[Scope, ...]:
        for scope, value in updates.items():
            self._validate_scope(scope)
            self._validate_item(scope, value)
        removed_scopes = tuple(removals)
        for scope in removed_scopes:
            self._validate_scope(scope)
            if scope not in self._values_by_scope:
                raise KeyError(scope)

        candidate = self._values_by_scope.copy()
        for scope in removed_scopes:
            del candidate[scope]
        candidate.update(updates)
        self._validate_state(MappingProxyType(candidate))
        return removed_scopes

    def _remove_scopes(self, scopes: Iterable[Scope]) -> None:
        removed_scopes = self._validate_candidate({}, scopes)
        for scope in removed_scopes:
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
        """Update scope-value items after validating the complete result."""
        updates = self._coerce_updates(*args, **kwargs)
        self._validate_candidate(updates)
        self._values_by_scope.update(updates)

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
        domains: DomainCandidates,
        scopes: Iterable[Scope] | None = None,
    ) -> tuple[Scope, ...]:
        """Return matching scopes from most to least specific."""
        available_scopes = self if scopes is None else scopes
        return rank_matching_scopes(
            domains,
            available_scopes,
            separator=self.separator,
            wildcard=self.wildcard,
        )

    def iter_resolved_items(
        self,
        domains: DomainCandidates,
        *,
        fallback: bool = True,
    ) -> Iterator[tuple[Scope, ValueT]]:
        """Yield matching scope-value items in resolution order.

        Parameters
        ----------
        domains : str or sequence of str
            One concrete domain or candidate domains in priority order.
        fallback : bool, default=True
            Resolve suffix and wildcard scopes. If false, yield only exact
            candidate-domain keys.

        Yields
        ------
        tuple[str, ValueT]
            Matching scope and stored value in resolution order.
        """
        candidates = normalize_domains(
            domains,
            separator=self.separator,
            wildcard=self.wildcard,
        )
        if fallback:
            resolved_scopes = self.matching_scopes(candidates)
        else:
            resolved_scopes = tuple(dict.fromkeys(candidates))
        for scope in resolved_scopes:
            if scope in self._values_by_scope:
                yield scope, self._values_by_scope[scope]

    def view(
        self,
        prefix: Scope | None = None,
        *,
        max_depth: int | None = None,
    ) -> ScopeMapView[ValueT]:
        """Return a live mapping view filtered by prefix and relative depth."""
        return ScopeMapView(self, prefix=prefix, max_depth=max_depth)

    def __repr__(self) -> str:
        options = ''
        if self.separator != '.' or self.wildcard != '*':
            options = (
                f', separator={self.separator!r}, wildcard={self.wildcard!r}'
            )
        return f'{type(self).__name__}({self._values_by_scope!r}{options})'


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
        return f'{self.prefix}{self._owner.separator}{relative_scope}'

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
