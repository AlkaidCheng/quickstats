"""
A module providing a flexible tree data structure with named nodes.

This module implements a tree structure where each node has a name, optional data,
and can have multiple children. Nodes can be accessed using domain-style notation
(e.g., 'parent.child.grandchild') and support dict-like operations.

Examples
--------
>>> # Create a basic tree
>>> root = NamedTreeNode("root", data="root_data")
>>> root.add_child(NamedTreeNode("child1", "child1_data"))
>>> print(root)
root: 'root_data'
    child1: 'child1_data'

>>> # Use domain notation
>>> root.set("new_data", domain="child1")
>>> print(root.get(domain="child1"))
'new_data'

>>> # Use dictionary updates
>>> root |= {"name": "child2", "data": "child2_data", "children": {}}
>>> print(root)
root: 'root_data'
    child1: 'new_data'
    child2: 'child2_data'
"""
from __future__ import annotations

from typing import (
    Any, Optional, Union, TypeVar, Generic, ClassVar
)
from collections.abc import (
    Iterable, Iterator, Mapping, MutableMapping, Sequence
)
from dataclasses import dataclass, replace
from functools import lru_cache
import copy
import re

from .enums import DescriptiveEnum
from .typing import NOTSET, generic_args
from .type_validation import check_type

# Type variables and aliases
T = TypeVar('T')
DomainType = Optional[str]
# a resolution target: one domain, or candidate domains in order of priority
ScopeTarget = Union[Sequence[str], str]


@lru_cache(maxsize=512)
def _parse_scope(
    scope: str,
    separator: str,
    wildcard: str,
) -> tuple[tuple[tuple[str, ...], ...], tuple[int, int, int, str]]:
    """Parse a scope into component patterns and its specificity."""
    components = scope.split(separator)
    patterns = tuple(tuple(component.split(wildcard))
                     for component in components)
    wildcard_count = sum(wildcard in component for component in components)
    pinned = sum(len(component.replace(wildcard, '')) for component in components
                 if wildcard in component)
    specificity = (
        -len(components),
        wildcard_count,
        -pinned,
        scope,
    )
    return patterns, specificity


def _wildcard_matches(value: str, pattern: tuple[str, ...]) -> bool:
    """Match one component against a split wildcard pattern."""
    assert len(pattern) > 1, 'pattern must contain a wildcard'
    if not value.startswith(pattern[0]):
        return False
    position = len(pattern[0])
    for literal in pattern[1:-1]:
        position = value.find(literal, position)
        if position < 0:
            return False
        position += len(literal)
    return value.endswith(pattern[-1], position)


def _parsed_scope_matches(
    domain: tuple[str, ...],
    scope: tuple[tuple[str, ...], ...],
) -> bool:
    """Match a parsed scope against an equal-length domain suffix."""
    if len(scope) > len(domain):
        return False
    offset = len(domain) - len(scope)
    for index, pattern in enumerate(scope):
        value = domain[offset + index]
        if len(pattern) == 1:
            if value != pattern[0]:
                return False
        elif not _wildcard_matches(value, pattern):
            return False
    return True


def as_domains(domain: Optional[ScopeTarget]) -> tuple[str, ...]:
    """Return the candidate domains of a resolution target in priority order.

    Parameters
    ----------
    domain : Optional[str or sequence of str]
        One domain, or candidate domains in order of priority. None means
        no target was given.

    Returns
    -------
    Tuple[str, ...]
        The candidates in priority order; empty for None.

    Raises
    ------
    ValidationError
        If `domain` is not a string or ordered sequence of strings, or if
        the sequence is empty.

    Examples
    --------
    >>> as_domains("a")
    ('a',)
    >>> as_domains(["b.name", "a.name"])
    ('b.name', 'a.name')
    >>> as_domains(None)
    ()
    """
    if domain is None:
        return ()
    if isinstance(domain, str):
        return (domain,)
    if not isinstance(domain, Sequence):
        raise ValidationError(
            'candidate domains must be a string or ordered sequence of '
            f'strings, got {type(domain).__name__}'
        )
    candidates = tuple(domain)
    if not candidates:
        raise ValidationError(
            'a resolution target names no domain; pass None to resolve '
            'without one'
        )
    invalid = [candidate for candidate in candidates
               if not isinstance(candidate, str)]
    if invalid:
        raise ValidationError(
            f'candidate domains must be strings, got {invalid!r}'
        )
    return candidates


NodeData = TypeVar('NodeData')

class TraversalMode(DescriptiveEnum):
    """Traversal modes for tree iteration."""
    PRE_ORDER = (0, "Visit node, then children")
    POST_ORDER = (1, "Visit children, then node")
    BREADTH_FIRST = (2, "Visit level by level")

class TreeError(Exception):
    """Base exception for tree-related errors."""
    pass

class InvalidNodeError(TreeError):
    """Exception raised for invalid node operations."""
    pass

class DomainError(TreeError):
    """Exception raised for invalid domain operations."""
    pass

class ValidationError(TreeError):
    """Exception raised for data validation errors."""
    pass

@dataclass(frozen=True)
class NodeConfig:
    """Configuration for tree nodes.

    Parameters
    ----------
    separator : str, default='.'
        Separator used for domain paths
    allow_empty_data : bool, default=True
        Whether to allow empty data
    validate_names : bool, default=False
        Whether to validate node names against pattern
    validate_data_type : bool, default=False
        Whether to validate data against the node's type parameter
    name_pattern : str, default=r'^[a-zA-Z][a-zA-Z0-9_]*$'
        Pattern for valid node names if validate_names is True
    """
    separator: str = '.'
    allow_empty_data: bool = True
    validate_names: bool = False  # Default to False for performance
    validate_data_type: bool = False  # Default to False for performance
    name_pattern: str = r'^[a-zA-Z][a-zA-Z0-9_]*$'

class NamedTreeNode(Generic[NodeData]):
    """
    A tree node with a name, optional data, and child nodes.

    This class implements a flexible tree structure where each node has:
    - A unique name within its parent's scope
    - Optional data of any type
    - Zero or more child nodes
    - Support for domain-style access (e.g., 'parent.child.grandchild')
    - Bidirectional traversal with parent references

    Attributes
    ----------
    name : str
        The name of the node
    data : Optional[NodeData]
        The data stored in the node
    children : Dict[str, NamedTreeNode]
        Dictionary of child nodes keyed by their names
    parent : Optional[NamedTreeNode]
        Reference to parent node or None if root

    Examples
    --------
    >>> # Create a basic tree
    >>> root = NamedTreeNode[str]("root", "root_data")
    >>> root.add_child(NamedTreeNode("child1", "child1_data"))
    >>> root["child2"] = "child2_data"

    >>> # Access data
    >>> print(root.get("child1"))
    'child1_data'
    >>> print(root["child2"])
    'child2_data'

    >>> # Update with dictionary
    >>> root |= {
    ...     "name": "child3",
    ...     "data": "child3_data",
    ...     "children": {}
    ... }

    >>> # Traverse the tree
    >>> for node in root.iter_subtree(mode=TraversalMode.PRE_ORDER):
    ...     print(node.name)
    """

    # Shared default. Frozen, so every node can point at this one instance
    # without a copy; a node that needs different settings assigns its own.
    DEFAULT_CONFIG: ClassVar[NodeConfig] = NodeConfig()

    # the one character a scope may use to stand for any run of characters
    # within one domain component.
    # Part of the addressing grammar rather than a per-tree setting, unlike
    # the separator, so a scope reads the same whatever a tree is keyed by
    WILDCARD: ClassVar[str] = '*'

    def __init__(
        self,
        name: str = 'root',
        data: NodeData = NOTSET,
        separator: Optional[str] = None,
        parent: Optional[NamedTreeNode] = None,
        config: Optional[NodeConfig] = None
    ) -> None:
        """
        Initialize a named tree node.

        Parameters
        ----------
        name : str, default 'root'
            The name of the node. Must be a valid identifier.
        data : NodeData, default NOTSET
            The data to store in the node.
        separator : Optional[str], default None
            The separator to use for domain strings. If None, uses class default.
        parent : Optional[NamedTreeNode], default None
            Parent node reference for bidirectional traversal.

        Raises
        ------
        ValidationError
            If the name is invalid or data validation fails.
        """
        if config is not None:
            self._config = config
        elif parent is not None:
            self._config = parent.config      # a subtree shares its root's settings
        else:
            self._config = type(self).DEFAULT_CONFIG
        self._validate_name(name)
        self._name = name
        self._data = data
        self._children = {}
        self._parent = parent
        self._data_type = None
        self._separator = separator or self.config.separator
        if self.WILDCARD in self._separator:
            # the two would be indistinguishable in a scope: a stored domain
            # 'a*b' would read as the wildcard and address 'axb'
            raise ValidationError(
                f"Separator {self._separator!r} contains the scope wildcard "
                f"{self.WILDCARD!r}, which would make a domain ambiguous"
            )

    @property
    def config(self) -> NodeConfig:
        """This node's configuration; the shared default unless one was set."""
        return self._config

    @config.setter
    def config(self, value: NodeConfig) -> None:
        self._config = value

    def configure(self, **options: Any) -> None:
        """Give this node its own configuration, copied from its current one."""
        self._config = replace(self._config, **options)

    def _validate_name(self, name: str) -> None:
        """
        Validate node name.

        Parameters
        ----------
        name : str
            The name to validate

        Raises
        ------
        ValidationError
            If the name is invalid
        """
        if not isinstance(name, str):
            raise ValidationError(f"Name must be a string, got {type(name)}")

        if not name:
            raise ValidationError("Name cannot be empty")

        if self.config.validate_names:
            if not re.match(self.config.name_pattern, name):
                raise ValidationError(
                    f"Invalid name '{name}'. Must match pattern: {self.config.name_pattern}"
                )

    def _validate_data(self, data: Optional[NodeData]) -> Optional[NodeData]:
        """
        Validate node data.

        Parameters
        ----------
        data : Optional[NodeData]
            Data to validate

        Returns
        -------
        Optional[NodeData]
            Validated data

        Raises
        ------
        ValidationError
            If data validation fails
        """
        # Handle None data
        if data is NOTSET:
            if not self.config.allow_empty_data:
                raise ValidationError("Empty data not allowed")
            return NOTSET

        # Perform type validation if enabled and type is known
        if self.config.validate_data_type and self.data_type is not None:
            if not check_type(data, self.data_type):
                raise ValidationError(
                    f"Data type mismatch: expected {self._data_type.__name__}, "
                    f"got {type(data).__name__}"
                )

        return data

    @lru_cache(maxsize=128)
    def _split_domain(self, domain: Optional[str] = None) -> Tuple[str, ...]:
        """Split domain string into components."""
        if not domain:
            return tuple()

        if not isinstance(domain, str):
            domain = str(domain)

        return tuple(domain.split(self.separator))

    def __setitem__(self, domain: str, data: NodeData) -> None:
        """
        Set data for a node at the specified domain.

        Parameters
        ----------
        domain : str
            The domain path to the node
        data : NodeData
            The data to set

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root["child.grandchild"] = "data"
        >>> print(root["child.grandchild"])
        'data'
        """
        try:
            self.set(data=data, domain=domain)
        except Exception as e:
            raise DomainError(f"Failed to set item at '{domain}': {str(e)}") from e

    def __getitem__(self, domain: str) -> Optional[NodeData]:
        """
        Get data from a node at the specified domain.

        Parameters
        ----------
        domain : str
            The domain path to the node

        Returns
        -------
        NodeData
            The data at the specified domain

        Raises
        ------
        KeyError
            If the domain doesn't exist

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root["child"] = "data"
        >>> print(root["child"])
        'data'
        """
        return self.get(domain=domain, default=None, strict=True)

    def __or__(self, other: Union[NamedTreeNode[NodeData], dict[str, Any]]) -> NamedTreeNode[NodeData]:
        """
        Combine this node with another node or dictionary.

        Parameters
        ----------
        other : Union[NamedTreeNode[NodeData], Dict[str, Any]]
            The other node or dictionary to combine with

        Returns
        -------
        NamedTreeNode[NodeData]
            A new node combining both trees

        Examples
        --------
        >>> node1 = NamedTreeNode[str]("node1", "data1")
        >>> node2 = NamedTreeNode[str]("node2", "data2")
        >>> combined = node1 | node2
        >>> print(combined.name)
        'node2'
        """
        if isinstance(other, dict):
            other = self.from_dict(other)
        elif not isinstance(other, NamedTreeNode):
            raise TypeError("Can only combine with another NamedTreeNode or dict")

        new_node = self.create(self._name, self._data)
        new_node.update(self)
        new_node.update(other)
        return new_node

    def __ior__(self, other: Union[NamedTreeNode[NodeData], dict[str, Any]]) -> NamedTreeNode[NodeData]:
        """
        Update this node with another node or dictionary in-place.

        Parameters
        ----------
        other : Union[NamedTreeNode[NodeData], Dict[str, Any]]
            The other node or dictionary to update with

        Returns
        -------
        NamedTreeNode[NodeData]
            This node, updated

        Examples
        --------
        >>> node = NamedTreeNode[str]("node", "old_data")
        >>> node |= {"name": "node", "data": "new_data"}
        >>> print(node.data)
        'new_data'
        """
        if isinstance(other, dict):
            other = self.from_dict(other)
        self.update(other)
        return self

    def __ror__(self, other: dict[str, Any]) -> NamedTreeNode[NodeData]:
        """
        Combine a dictionary with this node.

        Parameters
        ----------
        other : Dict[str, Any]
            The dictionary to combine with

        Returns
        -------
        NamedTreeNode[NodeData]
            A new node combining both
        """
        new_node = self.from_dict(other)
        return new_node | self

    def __contains__(self, domain: str) -> bool:
        """
        Check if a domain exists in the tree.

        Parameters
        ----------
        domain : str
            The domain to check for

        Returns
        -------
        bool
            True if the domain exists

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root["child"] = "data"
        >>> print("child" in root)
        True
        """
        try:
            return self.traverse_domain(domain, create=False) is not None
        except DomainError:
            return False

    def __copy__(self) -> NamedTreeNode[NodeData]:
        """Create a shallow copy."""
        new_node = self.create(self._name, self._data)
        new_node._children = self._children.copy()
        return new_node

    def __deepcopy__(self, memo: dict[int, Any]) -> NamedTreeNode[NodeData]:
        """Create a deep copy."""
        new_node = self.create(self._name, copy.deepcopy(self._data, memo))
        new_node._children = {
            name: copy.deepcopy(child, memo)
            for name, child in self._children.items()
        }
        return new_node

    def __repr__(self, level: int = 0) -> str:
        """
        Create a string representation of the tree.

        Parameters
        ----------
        level : int, default 0
            The current indentation level

        Returns
        -------
        str
            A formatted string representation
        """
        indent = "  " * level
        data_str = "" if self._data is NOTSET else repr(self._data)
        result = [f"{indent}{self._name}: {data_str}"]

        for child in self._children.values():
            result.append(child.__repr__(level + 1))

        return "\n".join(result)

    def __iter__(self) -> Iterator[NamedTreeNode[NodeData]]:
        """
        Iterate over child nodes.

        Yields
        ------
        NamedTreeNode[NodeData]
            Each child node

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root["child1"] = "data1"
        >>> root["child2"] = "data2"
        >>> for child in root:
        ...     print(child.name)
        child1
        child2
        """
        return iter(self._children.values())

    def __len__(self) -> int:
        """Return number of direct children."""
        return len(self._children)

    def __delitem__(self, domain: str) -> None:
        """
        Remove the entry at a domain.

        The node's data is cleared and the node pruned when no deeper
        domains hang off it, so deleting an entry never removes another
        entry's scope; a whole subtree is removed with
        :meth:`remove_child`.

        Parameters
        ----------
        domain : str
            Domain path of the entry to remove

        Raises
        ------
        KeyError
            If the domain holds no entry

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root["a.b"] = "data"
        >>> del root["a.b"]
        >>> print("a.b" in root)
        False
        """
        try:
            node = self.traverse_domain(domain, create=False)
        except DomainError:
            node = None
        if node is None or node is self or node._data is NOTSET:
            raise KeyError(domain)
        node._data = NOTSET
        current = node
        while (current._parent is not None and not current._children
               and current._data is NOTSET):
            parent = current._parent
            parent.remove_child(current.name)
            current = parent

    def keys(self) -> Iterator[str]:
        """
        Iterate over the names of the direct data-bearing children.

        Together with :meth:`items` and :meth:`values`, this gives a node
        the mapping protocol over its first-level entries, so
        ``dict(node)`` builds the ``{name: data}`` dict of them. Children
        without data (intermediate nodes of deeper domains) are skipped.

        Yields
        ------
        str
            Each data-bearing child's name

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root["a"] = "data"
        >>> root["b.c"] = "nested"
        >>> print(dict(root))
        {'a': 'data'}
        """
        for name, child in self._children.items():
            if child._data is not NOTSET:
                yield name

    def values(self) -> Iterator[NodeData]:
        """
        Iterate over the data of the direct data-bearing children.

        Yields
        ------
        NodeData
            Each data-bearing child's data
        """
        for name in self.keys():
            yield self._children[name].data

    def items(self) -> Iterator[tuple[str, NodeData]]:
        """
        Iterate over the direct data-bearing children as (name, data) pairs.

        Yields
        ------
        tuple[str, NodeData]
            Each data-bearing child's name and data
        """
        for name in self.keys():
            yield name, self._children[name].data

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any]
    ) -> NamedTreeNode[NodeData]:
        """
        Create a new tree from a dictionary.

        Parameters
        ----------
        data : Dict[str, Any]
            Dictionary containing node data and children

        Returns
        -------
        NamedTreeNode[NodeData]
            A new tree node

        Examples
        --------
        >>> data = {
        ...     "name": "root",
        ...     "data": "root_data",
        ...     "children": {
        ...         "child1": {
        ...             "name": "child1",
        ...             "data": "child1_data"
        ...         }
        ...     }
        ... }
        >>> root = NamedTreeNode[str].from_dict(data)
        """
        if not isinstance(data, dict):
            raise TypeError("Expected dictionary input")

        name = data.get('name', 'root')
        node_data = data.get('data', NOTSET)
        node = cls(name, node_data)

        children = data.get('children', {})
        if not isinstance(children, dict):
            raise TypeError("Children must be a dictionary")

        for child_name, child_data in children.items():
            child_node = cls.from_dict(child_data)
            child_node._parent = node
            node.add_child(child_node)

        return node

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, NodeData]
    ) -> NamedTreeNode[NodeData]:
        """
        Create a new tree from a mapping.

        Parameters
        ----------
        data : Mapping[str, NodeData]
            Mapping containing node data

        Returns
        -------
        NamedTreeNode[NodeData]
            A new tree node

        Examples
        --------
        >>> data = {
        ...     None: "root_data",
        ...     "child1": "child1_data",
        ...     "child2": "child2_data"
        ... }
        >>> root = NamedTreeNode[str].from_mapping(data)
        """
        node = cls()
        node.set(data.get(None, NOTSET))

        for name, value in data.items():
            if name is not None:
                node[name] = value

        return node

    def create(
        self,
        name: str,
        data: NodeData = NOTSET
    ) -> NamedTreeNode[NodeData]:
        """
        Create a new tree node sharing this node's settings.

        Nodes made under an existing node — intermediate nodes along a
        domain, copies — inherit its configuration and separator, so a
        subtree resolves by one set of rules.

        Parameters
        ----------
        name : str
            Name for the node
        data : NodeData, default = NOTSET
            Data for the node

        Returns
        -------
        NamedTreeNode[NodeData]
            A new tree node
        """
        return type(self)(name, data, separator=self._separator,
                          config=self._config)

    @property
    def name(self) -> str:
        """Get the node's name."""
        return self._name

    @property
    def data(self) -> Optional[NodeData]:
        """
        Get the node's data.

        Returns
        -------
        Optional[NodeData]
            The data value or None if unset

        Notes
        -----
        This property returns None for both uninitialized nodes and nodes with
        an explicit None value. To distinguish between them, check self._data is NOTSET.
        """
        return self._data if self._data is not NOTSET else None

    @data.setter
    def data(self, value: NodeData) -> None:
        """Set the node's data."""
        self._data = self._validate_data(value)

    @property
    def separator(self) -> str:
        return self._separator

    @property
    def data_type(self) -> type[NodeData]:
        """
        Concrete generic parameter or ``Any`` when the node was created
        without one (``TreeData()``).
        """
        if self._data_type is None:
            type_args = generic_args(self)
            self._data_type = type_args[0] if type_args else Any
        return self._data_type

    @property
    def parent(self) -> Optional[NamedTreeNode]:
        """
        Get the node's parent.

        Returns
        -------
        Optional[NamedTreeNode]
            The parent node or None if root
        """
        return self._parent

    @property
    def children(self) -> dict[str, NamedTreeNode[NodeData]]:
        """
        Get the node's children.

        Returns
        -------
        Dict[str, NamedTreeNode[NodeData]]
            Dictionary of child nodes
        """
        return self._children.copy()

    @property
    def is_root(self) -> bool:
        """
        Check if node is a root node.

        Returns
        -------
        bool
            True if node has no parent
        """
        return self._parent is None

    @property
    def is_leaf(self) -> bool:
        """
        Check if node is a leaf node.

        Returns
        -------
        bool
            True if node has no children
        """
        return len(self._children) == 0

    @property
    def depth(self) -> int:
        """
        Get the depth of the node in the tree.

        Returns
        -------
        int
            Depth of the node (0 for root)
        """
        if self.is_root:
            return 0
        return 1 + self.parent.depth

    @property
    def height(self) -> int:
        """
        Get the height of the subtree rooted at this node.

        Returns
        -------
        int
            Height of the subtree (0 for leaf nodes)
        """
        if not self._children:
            return 0
        return 1 + max(child.height for child in self._children.values())

    @property
    def size(self) -> int:
        """
        Get the total number of nodes in the subtree.

        Returns
        -------
        int
            Number of nodes (1 for leaf nodes)
        """
        return 1 + sum(child.size for child in self._children.values())

    @property
    def namespaces(self) -> list[str]:
        """
        Get list of immediate child names.

        Returns
        -------
        List[str]
            List of child names
        """
        return list(self._children.keys())

    @property
    def domains(self) -> list[str]:
        """
        Get list of all domain paths in the tree.

        Returns
        -------
        List[str]
            List of domain paths

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root["a.b"] = "data1"
        >>> root["a.c"] = "data2"
        >>> print(root.domains)
        ['a.b', 'a.c']
        """
        result = []
        for namespace, node in self._children.items():
            subdomains = node.domains
            if node._data is not NOTSET:
                result.append(namespace)
            # Add any subdomains
            if subdomains:
                result.extend([
                    self.format(namespace, subdomain)
                    for subdomain in subdomains
                ])
        return result

    def format(self, *components: Optional[str]) -> str:
        """
        Format domain components into a domain string.

        Parameters
        ----------
        *components : Optional[str]
            Domain components

        Returns
        -------
        str
            Formatted domain string

        Examples
        --------
        >>> root = NamedTreeNode("root")
        >>> print(root.format("a", "b", "c"))
        'a.b.c'
        """
        return self._separator.join(comp for comp in components if comp)

    def scope_matches(self, domain: str, scope: str) -> bool:
        """Return whether `scope` addresses `domain`.

        A scope matches an equal-length suffix of the domain. The wildcard
        stands for any run of characters within one component and never
        consumes the separator.

        Parameters
        ----------
        domain : str
            The domain being addressed.
        scope : str
            The scope to test, which may contain the wildcard.

        Returns
        -------
        bool
            Whether the scope addresses the domain.

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root.scope_matches("a.b.c", "b.c")
        True
        >>> root.scope_matches("a.b.c", "a.*")
        False
        >>> root.scope_matches("a.b.c", "a.*.*")
        True
        >>> root.scope_matches("a.b.c", "a.b")
        False
        """
        scope_pattern, _ = _parse_scope(scope, self.separator, self.WILDCARD)
        return _parsed_scope_matches(
            tuple(domain.split(self.separator)),
            scope_pattern,
        )

    def _scope_specificity(self, scope: str) -> tuple[int, int, int, str]:
        """
        The sort key ordering scopes most-specific first.

        Specificity is structural, compared in order:

        1. more components, so a deeper scope wins before any comparison of
           its spelling;
        2. then fewer **wildcard** components, so an exact scope beats a
           wildcard at the same depth (``'a.b.c'`` over ``'a.*.c'``);
        3. then more literal characters *inside* the wildcard components, so
           a partial wildcard pins more than a bare one (``'obs_*'`` over
           ``'*'``);
        4. then the scope itself, so the order is total.

        A wildcard-free scope set therefore orders as a plain suffix cascade
        (``'a.b.c'`` before ``'b.c'`` before ``'c'``), and a wildcard pinning
        more components beats a bare leaf (``'a.*.c'`` over ``'c'``). Only
        whole-component structure and the literals within a wildcard
        component enter the key, so two scopes order by their shape rather
        than by the particular names filling their exact components.

        Parameters
        ----------
        scope : str
            The scope to score.

        Returns
        -------
        tuple
            A sort key ordering scopes most-specific first.
        """
        return _parse_scope(scope, self.separator, self.WILDCARD)[1]

    def matching_scopes(
        self,
        domain: ScopeTarget,
        scopes: Optional[Iterable[str]] = None,
    ) -> list[str]:
        """
        Those scopes that address `domain`, most specific first.

        `domain` may be several candidate domains rather than one, given in
        order of priority. A scope ranks by its specificity first and by the
        earliest candidate it addresses second, so candidates
        ``('b.name', 'a.name')`` order ``'b.name'`` above ``'a.name'`` — the
        two are equally specific, and the first candidate outranks the
        second — while the less specific ``'name'``, which both candidates
        address, stays below them. Priority separates equals; it never lifts
        a less specific scope over a more specific one.

        Parameters
        ----------
        domain : str or sequence of str
            The domain being addressed, or candidate domains in order of
            priority.
        scopes : str or Iterable[str], optional
            The scopes to consider, one scope or many; the tree's own
            domains by default.

        Raises
        ------
        ValidationError
            If `domain` is not one domain or an ordered, non-empty
            sequence of domains (see :func:`as_domains`).

        Returns
        -------
        List[str]
            The matching scopes, most specific first.

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root["a.name"] = "1"
        >>> root["b.name"] = "2"
        >>> root["name"] = "3"
        >>> root.matching_scopes(("b.name", "a.name"))
        ['b.name', 'a.name', 'name']
        """
        candidates = as_domains(domain)
        if scopes is None:
            scopes = self.domains
        # one scope may be given on its own, as one domain may
        scopes = [scopes] if isinstance(scopes, str) else list(scopes)
        parsed_scopes = {
            scope: _parse_scope(scope, self.separator, self.WILDCARD)
            for scope in scopes
        }
        ranked: dict[str, tuple[int, int, int, int, str]] = {}
        for priority, candidate in enumerate(candidates):
            components = tuple(candidate.split(self.separator))
            for scope, (scope_pattern, specificity) in parsed_scopes.items():
                if scope in ranked or not _parsed_scope_matches(
                    components,
                    scope_pattern,
                ):
                    continue
                ranked[scope] = (*specificity[:-1], priority, specificity[-1])
        return sorted(ranked, key=ranked.__getitem__)

    def iter_target_items(
        self,
        name: str,
        target: Optional[ScopeTarget] = None,
        fallback: bool = True,
    ) -> Iterator[tuple[str, NodeData]]:
        """Yield value-bearing scopes for an object, most specific first.

        `name` is appended to each candidate target before matching. With no
        target, only the bare `name` is consulted. Each result carries its
        scope as well as its value so callers that depend on where a value came
        from do not need to repeat the tree lookup.

        Parameters
        ----------
        name : str
            The object name stored at the rightmost end of a domain.
        target : str or sequence of str, optional
            One target domain, or candidate domains in priority order.
        fallback : bool, default True
            Whether to include matching suffix and wildcard scopes.

        Yields
        ------
        tuple[str, NodeData]
            The matching scope and its stored value. An explicit ``None`` is
            a stored value and is yielded.
        """
        if target is None:
            scopes = (name,)
        else:
            candidates = tuple(
                self.format(domain, name) for domain in as_domains(target)
            )
            scopes = self.matching_scopes(candidates) if fallback else candidates
        for scope in scopes:
            value = self.get(scope, NOTSET)
            if value is not NOTSET:
                yield scope, value

    @property
    def path(self) -> str:
        """
        Get the full path from root to this node.

        Returns
        -------
        str
            Full path from root

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> child = root.traverse_domain("a.b.c", create=True)
        >>> print(child.path)
        'root.a.b.c'
        """
        if self.is_root:
            return self.name

        path_components = []
        current = self
        while current is not None:
            path_components.append(current.name)
            current = current.parent

        return self.format(*reversed(path_components))

    def copy(self, deep: bool = False) -> NamedTreeNode[NodeData]:
        """
        Create a copy of the tree.

        Parameters
        ----------
        deep : bool, default False
            If True, creates a deep copy

        Returns
        -------
        NamedTreeNode[NodeData]
            A copy of the tree

        Examples
        --------
        >>> root = NamedTreeNode[str]("root", "data")
        >>> root["child"] = "child_data"
        >>> copy1 = root.copy()  # Shallow copy
        >>> copy2 = root.copy(deep=True)  # Deep copy
        """
        return self.__deepcopy__({}) if deep else self.__copy__()

    def add_child(self, child_node: NamedTreeNode[NodeData]) -> None:
        """
        Add a child node to the tree.

        Parameters
        ----------
        child_node : NamedTreeNode[NodeData]
            The child node to add

        Raises
        ------
        TypeError
            If child_node is not a NamedTreeNode
        ValidationError
            If child node validation fails

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> child = NamedTreeNode("child", "data")
        >>> root.add_child(child)
        """
        if not isinstance(child_node, NamedTreeNode):
            raise TypeError("Child must be a NamedTreeNode instance")

        self._validate_child(child_node)
        self._children[child_node.name] = child_node
        child_node._parent = self

    def _validate_child(self, child: NamedTreeNode[NodeData]) -> None:
        """
        Validate a child node before adding.

        Parameters
        ----------
        child : NamedTreeNode[NodeData]
            Child node to validate

        Raises
        ------
        ValidationError
            If validation fails
        """
        if child.name in self._children:
            raise ValidationError(f"Child name '{child.name}' already exists")

    def get_child(
        self,
        name: str,
        default: Optional[NamedTreeNode[NodeData]] = None
    ) -> Optional[NamedTreeNode[NodeData]]:
        """
        Get a child node by name.

        Parameters
        ----------
        name : str
            Name of the child node
        default : Optional[NamedTreeNode[NodeData]], default None
            Value to return if child doesn't exist

        Returns
        -------
        Optional[NamedTreeNode[NodeData]]
            The child node or default value

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root["child"] = "data"
        >>> child = root.get_child("child")
        >>> print(child.data)
        'data'
        """
        return self._children.get(name, default)

    def remove_child(self, name: str) -> Optional[NamedTreeNode[NodeData]]:
        """
        Remove and return a child node.

        Parameters
        ----------
        name : str
            Name of the child to remove

        Returns
        -------
        Optional[NamedTreeNode[NodeData]]
            The removed child node, or None if not found

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root["child"] = "data"
        >>> removed = root.remove_child("child")
        >>> print(removed.data)
        'data'
        """
        child = self._children.pop(name, None)
        if child is not None:
            child._parent = None
        return child

    def find(
        self,
        predicate: Callable[[NamedTreeNode[NodeData]], bool]
    ) -> Optional[NamedTreeNode[NodeData]]:
        """
        Find first node that matches a predicate.

        Parameters
        ----------
        predicate : Callable[[NamedTreeNode[NodeData]], bool]
            Function that tests each node

        Returns
        -------
        Optional[NamedTreeNode[NodeData]]
            First node that matches or None

        Examples
        --------
        >>> root = NamedTreeNode[int]("root", 0)
        >>> root["a.b"] = 10
        >>> root["a.c"] = 20
        >>> node = root.find(lambda n: n.data == 10)
        >>> print(node.path)
        'root.a.b'
        """
        if predicate(self):
            return self

        for child in self._children.values():
            found = child.find(predicate)
            if found is not None:
                return found

        return None

    def find_all(
        self,
        predicate: Callable[[NamedTreeNode[NodeData]], bool]
    ) -> list[NamedTreeNode[NodeData]]:
        """
        Find all nodes that match a predicate.

        Parameters
        ----------
        predicate : Callable[[NamedTreeNode[NodeData]], bool]
            Function that tests each node

        Returns
        -------
        List[NamedTreeNode[NodeData]]
            All nodes that match

        Examples
        --------
        >>> root = NamedTreeNode[int]("root", 0)
        >>> root["a.b"] = 10
        >>> root["a.c"] = 10
        >>> nodes = root.find_all(lambda n: n.data == 10)
        >>> print(len(nodes))
        2
        """
        result = []

        if predicate(self):
            result.append(self)

        for child in self._children.values():
            result.extend(child.find_all(predicate))

        return result

    def get_leaf_nodes(self) -> list[NamedTreeNode[NodeData]]:
        """
        Get all leaf nodes in the tree.

        Returns
        -------
        List[NamedTreeNode[NodeData]]
            List of leaf nodes

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root["a.b"] = "data1"
        >>> root["a.c"] = "data2"
        >>> leaves = root.get_leaf_nodes()
        >>> print(len(leaves))
        2
        """
        return self.find_all(lambda n: n.is_leaf)

    def traverse(
        self,
        *namespaces: str,
        create: bool = False
    ) -> Optional[NamedTreeNode[NodeData]]:
        """
        Traverse the tree through multiple namespaces.

        Parameters
        ----------
        *namespaces : str
            Sequence of namespace names to traverse
        create : bool, default False
            Whether to create missing nodes during traversal

        Returns
        -------
        Optional[NamedTreeNode[NodeData]]
            The final node or None if not found

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> node = root.traverse("a", "b", "c", create=True)
        >>> node.data = "data"
        >>> print(root["a.b.c"])
        'data'
        """
        node = self
        for namespace in namespaces:
            if not namespace:
                continue

            subnode = node._children.get(namespace)
            if subnode is None:
                if create:
                    subnode = self.create(namespace)
                    node.add_child(subnode)
                else:
                    return None
            node = subnode
        return node

    def traverse_domain(
        self,
        domain: Optional[str] = None,
        create: bool = False
    ) -> Optional[NamedTreeNode[NodeData]]:
        """
        Traverse the tree using a domain string.

        Parameters
        ----------
        domain : Optional[str]
            Domain path (e.g., "parent.child.grandchild")
        create : bool, default False
            Whether to create missing nodes during traversal

        Returns
        -------
        Optional[NamedTreeNode[NodeData]]
            The final node or None if not found

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> node = root.traverse_domain("a.b.c", create=True)
        >>> node.data = "data"
        >>> print(root.get("a.b.c"))
        'data'
        """
        components = self._split_domain(domain)
        return self.traverse(*components, create=create)

    def iter_subtree(
        self,
        mode: str = TraversalMode.PRE_ORDER
    ) -> Iterator[NamedTreeNode[NodeData]]:
        """
        Iterate through all nodes in the subtree.

        Parameters
        ----------
        mode : str
            Traversal mode (pre_order, post_order, breadth_first)

        Yields
        ------
        NamedTreeNode[NodeData]
            Each node in the subtree

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root["a.b"] = "data1"
        >>> root["a.c"] = "data2"
        >>> for node in root.iter_subtree():
        ...     print(node.name)
        root
        a
        b
        c
        """
        mode = TraversalMode.parse(mode)
        if mode == TraversalMode.PRE_ORDER:
            yield self
            for child in self._children.values():
                yield from child.iter_subtree(mode)
        elif mode == TraversalMode.POST_ORDER:
            for child in self._children.values():
                yield from child.iter_subtree(mode)
            yield self
        elif mode == TraversalMode.BREADTH_FIRST:
            queue = [self]
            while queue:
                node = queue.pop(0)
                yield node
                queue.extend(node._children.values())
        else:
            raise ValueError(f"Invalid traversal mode: {mode}")

    def extract_subtree(self) -> NamedTreeNode[NodeData]:
        """
        Extract this node and its descendants as a new tree.

        Returns
        -------
        NamedTreeNode[NodeData]
            A new tree with this node as the root
        """
        new_tree = self.copy(deep=True)
        new_tree._parent = None
        return new_tree

    def get_ancestor(self, levels: int = 1) -> Optional[NamedTreeNode[NodeData]]:
        """Get ancestor node n levels up."""
        if levels <= 0:
            return self

        current = self.parent
        for _ in range(1, levels):
            if current is None:
                return None
            current = current.parent

        return current

    def get_root(self) -> NamedTreeNode[NodeData]:
        """Get the root node of this tree."""
        current = self
        while current.parent is not None:
            current = current.parent
        return current

    def get(
        self,
        domain: Optional[str] = None,
        default: Any = None,
        strict: bool = False
    ) -> Optional[NodeData]:
        """
        Get data from a node at the specified domain.

        Parameters
        ----------
        domain : Optional[str]
            Domain path to the node
        default : Any, default None
            Value to return if node not found or node has no data
        strict : bool, default False
            If True, raises KeyError for missing nodes

        Returns
        -------
        Optional[NodeData]
            The node's data or default value

        Raises
        ------
        KeyError
            If strict=True and node not found

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root["a.b"] = "data"
        >>> print(root.get("a.b"))
        'data'
        >>> print(root.get("x.y", default="not found"))
        'not found'
        """
        node = self.traverse_domain(domain)
        if strict and node is None:
            raise KeyError(f"Domain not found: '{domain}'")
        if (node is None) or (node._data is NOTSET):
            return default
        return node.data

    def set(
        self,
        data: NodeData,
        domain: Optional[str] = None
    ) -> None:
        """
        Set data for a node at the specified domain.

        Parameters
        ----------
        data : NodeData
            The data to set
        domain : Optional[str]
            Domain path to the node

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root.set("data", "a.b.c")
        >>> print(root.get("a.b.c"))
        'data'
        """
        node = self.traverse_domain(domain, create=True)
        if node is not None:
            node._data = self._validate_data(data)

    def update(
        self,
        other: Union[NamedTreeNode[NodeData], Mapping[str, Any]]
    ) -> None:
        """
        Update the tree with another tree, or with a mapping of entries.

        A mapping updates entry by entry, like ``dict.update``: each key
        is a domain path whose entry is set to the value, and a ``None``
        key sets this node's own data (the :meth:`from_mapping`
        convention). Another tree merges structurally, children included.

        Parameters
        ----------
        other : Union[NamedTreeNode[NodeData], Mapping[str, Any]]
            The source to update from

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root.update({"child": "child_data", "a.b": "nested"})
        >>> root.get("a.b")
        'nested'
        """
        if isinstance(other, Mapping):
            for key, value in other.items():
                if key is None:
                    self.set(value)
                else:
                    self[key] = value
            return
        if not isinstance(other, NamedTreeNode):
            raise TypeError(
                "Expected NamedTreeNode or Mapping, "
                f"got {type(other).__name__}"
            )

        # Update name and data
        self._name = other.name
        self._data = self._validate_data(other.data)

        # Update children
        for name, child in other._children.items():
            if name in self._children:
                self._children[name].update(child)
            else:
                new_child = child.copy(deep=True)
                new_child._parent = self
                self._children[name] = new_child

    def to_flat_dict(
        self,
        domain: Optional[str] = None,
        relative: bool = False,
        max_depth: Optional[int] = None
    ) -> dict[Optional[str], NodeData]:
        """
        Flatten a subtree into a mapping of dotted domain paths to data.

        Every node at or below `domain` that holds data contributes one
        entry, in depth-first order. Keys are dotted domain paths:
        absolute by default, or relative to `domain` with
        ``relative=True``, where the `domain` node's own data appears
        under the ``None`` key (the convention :meth:`from_mapping`
        reads). Values are the stored data objects, not copies.

        With no depth bound the relative form round-trips:
        ``NamedTreeNode.from_mapping(node.to_flat_dict(relative=True))``
        reconstructs the subtree. A depth-limited dump is a projection
        of the subtree, not a round-trip of it.

        Parameters
        ----------
        domain : Optional[str], default None
            The subtree to flatten; None flattens the whole tree.
        relative : bool, default False
            Return keys relative to `domain` instead of full paths.
        max_depth : Optional[int], default None
            How many levels below `domain` to include: 0 keeps only the
            `domain` node's own data, 1 adds its direct children, and
            None puts no bound.

        Returns
        -------
        Dict[Optional[str], NodeData]
            The flattened mapping.

        Raises
        ------
        KeyError
            If `domain` names no node.
        ValueError
            If `max_depth` is negative.

        Examples
        --------
        >>> root = NamedTreeNode[str]()
        >>> root["a.b1.c1"] = "v1"
        >>> root["a.b1.c2"] = "v2"
        >>> root["a.b2.c1"] = "v3"
        >>> root["x.b1.c1"] = "v4"
        >>> root.to_flat_dict("a.b1")
        {'a.b1.c1': 'v1', 'a.b1.c2': 'v2'}
        >>> root.to_flat_dict("a.b1", relative=True)
        {'c1': 'v1', 'c2': 'v2'}
        >>> root.to_flat_dict("a.b1", relative=True, max_depth=0)
        {}
        """
        if max_depth is not None and max_depth < 0:
            raise ValueError(f"max_depth must be non-negative, got {max_depth}")
        node = self if not domain else self.traverse_domain(domain)
        if node is None:
            raise KeyError(f"domain not found: '{domain}'")

        separator = self._separator
        # each node's key is built by one concatenation from its
        # parent's; values are the stored objects, never copies
        prefix = '' if relative or not domain else f'{domain}{separator}'
        root_key = None if relative or not domain else domain
        result: dict[Optional[str], NodeData] = {}

        def visit(current: NamedTreeNode[NodeData],
                  key: Optional[str], level: int) -> None:
            if current._data is not NOTSET:
                result[root_key if key is None else key] = current._data
            if max_depth is None or level < max_depth:
                base = prefix if key is None else key + separator
                for name, child in current._children.items():
                    visit(child, base + name, level + 1)

        visit(node, None, 0)
        return result

    def view(
        self,
        domain: Optional[str] = None,
        max_depth: Optional[int] = None
    ) -> NodeView[NodeData]:
        """
        Create a live, filtered mapping view of the tree's entries.

        The view references this node — never a copy — and exposes the
        data-bearing domains within `max_depth` of `domain` as a mapping
        keyed by relative path: reads reflect the tree's current state,
        and writes go to the tree, so ``view[key] = value`` is the same
        write as ``self['<domain>.<key>'] = value``. A key outside the
        view's filter is refused.

        Parameters
        ----------
        domain : Optional[str], default None
            Domain to anchor the view on; None anchors it here.
        max_depth : Optional[int], default None
            Include only domains within this many levels of the anchor;
            None includes every level.

        Returns
        -------
        NodeView
            The view.

        Examples
        --------
        >>> root = NamedTreeNode()
        >>> root['plot'] = {'marker': 'o'}
        >>> root['run2.plot'] = {'marker': 's'}
        >>> base = root.view(max_depth=1)
        >>> base
        NodeView({'plot': {'marker': 'o'}})
        >>> base['legend'] = {'loc': 1}
        >>> root.get('legend')
        {'loc': 1}
        """
        if max_depth is not None and max_depth < 0:
            raise ValueError(f"max_depth must be non-negative, got {max_depth}")
        return NodeView(self, domain=domain, max_depth=max_depth)

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the tree to a dictionary representation.

        Returns
        -------
        Dict[str, Any]
            Dictionary representation of the tree

        Examples
        --------
        >>> root = NamedTreeNode[str]("root", "data")
        >>> root["child"] = "child_data"
        >>> dict_repr = root.to_dict()
        >>> print(dict_repr['children']['child']['data'])
        'child_data'
        """
        result = {
            'name': self._name
        }
        if (self._data is not NOTSET):
            result['data'] = self._data
        result['children'] = {
            name: child.to_dict()
            for name, child in self._children.items()
        }
        return result

    def clear(self) -> None:
        """
        Remove all children from the tree.

        Examples
        --------
        >>> root = NamedTreeNode[str]("root")
        >>> root["a"] = "data1"
        >>> root["b"] = "data2"
        >>> root.clear()
        >>> print(len(root.children))
        0
        """
        for child in self._children.values():
            child._parent = None
        self._children.clear()

    def merge(
        self,
        other: NamedTreeNode[NodeData],
        strategy: str = 'replace'
    ) -> None:
        """
        Merge another tree into this one.

        Parameters
        ----------
        other : NamedTreeNode[NodeData]
            The tree to merge from
        strategy : str, default 'replace'
            Merge strategy ('replace' or 'keep')

        Examples
        --------
        >>> tree1 = NamedTreeNode[str]("root")
        >>> tree1["a"] = "data1"
        >>> tree2 = NamedTreeNode[str]("root")
        >>> tree2["b"] = "data2"
        >>> tree1.merge(tree2)
        """
        if not isinstance(other, NamedTreeNode):
            raise TypeError("Can only merge with another NamedTreeNode")

        if strategy not in {'replace', 'keep'}:
            raise ValueError(
                "Invalid merge strategy. Must be 'replace' or 'keep'"
            )

        # Merge data if needed
        if strategy == 'replace' or self._data is NOTSET:
            self._data = self._validate_data(other.data)

        # Merge children
        for name, other_child in other._children.items():
            if name in self._children:
                self._children[name].merge(other_child, strategy)
            else:
                new_child = other_child.copy(deep=True)
                new_child._parent = self
                self._children[name] = new_child


class NodeView(Generic[NodeData]):
    """
    A live, filtered mapping view of a :class:`NamedTreeNode`'s entries.

    Created by :meth:`NamedTreeNode.view`. The view holds a reference to
    the tree, so reads always reflect its current state and writes go to
    it; nothing is copied. Keys are paths relative to the view's anchor
    domain, restricted to `max_depth` levels; a key outside that filter
    is refused rather than silently passed through.

    Examples
    --------
    >>> root = NamedTreeNode()
    >>> root['plot'] = {'marker': 'o'}
    >>> root['run2.plot'] = {'marker': 's'}
    >>> base = root.view(max_depth=1)
    >>> 'plot' in base, 'run2.plot' in base
    (True, False)
    >>> dict(base)
    {'plot': {'marker': 'o'}}
    """

    def __init__(
        self,
        node: NamedTreeNode[NodeData],
        domain: Optional[str] = None,
        max_depth: Optional[int] = None
    ) -> None:
        self._node = node
        self._domain = domain or None
        self._max_depth = max_depth

    def _check_key(self, key: str) -> None:
        if not isinstance(key, str) or not key:
            raise KeyError(key)
        if (self._max_depth is not None
                and key.count(self._node.separator) >= self._max_depth):
            raise KeyError(
                f'{key!r} is outside this view (max_depth='
                f'{self._max_depth}); address it through the tree node'
            )

    def _path(self, key: str) -> str:
        return self._node.format(self._domain, key) if self._domain else key

    def _entries(self) -> dict[str, NodeData]:
        try:
            entries = self._node.to_flat_dict(
                self._domain, relative=True, max_depth=self._max_depth
            )
        except KeyError:
            return {}
        entries.pop(None, None)
        return entries

    def __getitem__(self, key: str) -> NodeData:
        self._check_key(key)
        value = self._node.get(self._path(key), NOTSET)
        if value is NOTSET:
            raise KeyError(key)
        return value

    def __setitem__(self, key: str, value: NodeData) -> None:
        self._check_key(key)
        self._node[self._path(key)] = value

    def __delitem__(self, key: str) -> None:
        self._check_key(key)
        try:
            del self._node[self._path(key)]
        except KeyError:
            raise KeyError(key) from None

    def __contains__(self, key: object) -> bool:
        try:
            self._check_key(key)  # type: ignore[arg-type]
        except KeyError:
            return False
        return self._node.get(self._path(key), NOTSET) is not NOTSET

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def update(self, *args, **kwargs) -> None:
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def keys(self) -> Iterator[str]:
        yield from self._entries()

    def values(self) -> Iterator[NodeData]:
        yield from self._entries().values()

    def items(self) -> Iterator[tuple[str, NodeData]]:
        yield from self._entries().items()

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries())

    def __len__(self) -> int:
        return len(self._entries())

    def __repr__(self) -> str:
        entries = ', '.join(f'{key!r}: {value!r}'
                            for key, value in self._entries().items())
        return f'{type(self).__name__}({{{entries}}})'


class DomainStore(MutableMapping[str, NodeData], Generic[NodeData]):
    """A mutable mapping of domain paths backed by a private named tree.

    The mapping surface contains every data-bearing path, including scoped
    entries such as ``'run2.plot'``. Intermediate tree nodes are an internal
    implementation detail and never appear as keys. Batch updates are
    transactional: all entries are validated and written to a candidate tree
    before that tree replaces the current state.

    Parameters
    ----------
    data : Mapping[str, NodeData], optional
        Initial domain entries.
    separator : str, default '.'
        Separator between domain components.

    Examples
    --------
    >>> store = DomainStore({'plot': {'marker': 'o'},
    ...                      'run2.plot': {'marker': 's'}})
    >>> dict(store)
    {'plot': {'marker': 'o'}, 'run2.plot': {'marker': 's'}}
    >>> 'run2' in store
    False
    >>> dict(store.view(max_depth=1))
    {'plot': {'marker': 'o'}}
    """

    def __init__(
        self,
        data: Optional[Mapping[str, NodeData]] = None,
        separator: str = '.',
    ) -> None:
        self._tree: NamedTreeNode[NodeData] = NamedTreeNode(
            separator=separator
        )
        if data:
            self.update(data)

    @property
    def separator(self) -> str:
        """The separator between domain components."""
        return self._tree.separator

    @property
    def domains(self) -> list[str]:
        """All stored domain paths, in tree traversal order."""
        return self._tree.domains

    def format(self, *components: Optional[str]) -> str:
        """Join non-empty domain components with the store separator."""
        return self._tree.format(*components)

    def _check_key(self, key: object) -> None:
        if not isinstance(key, str):
            raise TypeError(
                f'domain keys must be strings, got {type(key).__name__}'
            )
        if not key:
            raise ValueError('domain keys must not be empty')
        if any(not component for component in key.split(self.separator)):
            raise ValueError(f'domain components must not be empty: {key!r}')

    def _validate_updates(self, entries: Mapping[str, NodeData]) -> None:
        """Validate a complete update before a candidate tree is built.

        Subclasses may override this hook to enforce store-specific rules.
        """
        pass

    @staticmethod
    def _coerce_updates(
        *args: Any,
        **kwargs: NodeData,
    ) -> dict[str, NodeData]:
        if len(args) == 1 and isinstance(args[0], NamedTreeNode):
            entries = args[0].to_flat_dict()
            entries.update(kwargs)
            return entries
        return dict(*args, **kwargs)

    def _commit(
        self,
        updates: Optional[Mapping[str, NodeData]] = None,
        deletions: Iterable[str] = (),
    ) -> None:
        pending = dict(updates or {})
        for key in pending:
            self._check_key(key)
        if any(value is NOTSET for value in pending.values()):
            raise ValueError('NOTSET is reserved for missing store entries')
        removed = tuple(deletions)
        for key in removed:
            self._check_key(key)

        self._validate_updates(pending)
        entries = self._tree.to_flat_dict()
        for key in removed:
            if key not in entries:
                raise KeyError(key)
            del entries[key]
        entries.update(pending)

        candidate: NamedTreeNode[NodeData] = NamedTreeNode(
            separator=self.separator,
            config=self._tree.config,
        )
        candidate.update(entries)
        self._tree = candidate

    def __getitem__(self, key: str) -> NodeData:
        self._check_key(key)
        value = self._tree.get(key, NOTSET)
        if value is NOTSET:
            raise KeyError(key)
        return value

    def __setitem__(self, key: str, value: NodeData) -> None:
        self._commit({key: value})

    def __delitem__(self, key: str) -> None:
        self._commit(deletions=(key,))

    def __iter__(self) -> Iterator[str]:
        return iter(self.domains)

    def __len__(self) -> int:
        return len(self.domains)

    def update(self, *args: Any, **kwargs: NodeData) -> None:
        """Atomically update entries using standard mapping semantics."""
        self._commit(self._coerce_updates(*args, **kwargs))

    def clear(self) -> None:
        """Remove every entry from the store."""
        self._commit(deletions=tuple(self))

    def copy(self) -> dict[str, NodeData]:
        """Return a shallow plain-dict copy of every stored entry."""
        return dict(self)

    def matching_scopes(
        self,
        domain: ScopeTarget,
        scopes: Optional[Iterable[str]] = None,
    ) -> list[str]:
        """Return matching scopes ordered from most to least specific."""
        return self._tree.matching_scopes(domain, scopes=scopes)

    def scope_matches(self, domain: str, scope: str) -> bool:
        """Return whether `scope` addresses `domain`."""
        return self._tree.scope_matches(domain, scope)

    def iter_target_items(
        self,
        name: str,
        target: Optional[ScopeTarget] = None,
        fallback: bool = True,
    ) -> Iterator[tuple[str, NodeData]]:
        """Yield matching scope-value pairs in resolution order."""
        yield from self._tree.iter_target_items(name, target, fallback)

    def view(
        self,
        domain: Optional[str] = None,
        max_depth: Optional[int] = None,
    ) -> DomainStoreView[NodeData]:
        """Return a live, filtered mapping view of this store."""
        if max_depth is not None and max_depth < 0:
            raise ValueError(f'max_depth must be non-negative, got {max_depth}')
        if domain:
            self._check_key(domain)
        return DomainStoreView(self, domain=domain, max_depth=max_depth)

    def __repr__(self) -> str:
        return f'{type(self).__name__}({dict(self)!r})'


class DomainStoreView(MutableMapping[str, NodeData], Generic[NodeData]):
    """A live mapping view over a filtered region of a :class:`DomainStore`.

    Keys are relative to `domain` and limited to `max_depth`. All writes are
    delegated to the owning store, including its validation and atomic update
    behavior.
    """

    def __init__(
        self,
        store: DomainStore[NodeData],
        domain: Optional[str] = None,
        max_depth: Optional[int] = None,
    ) -> None:
        self._store = store
        self._domain = domain or None
        self._max_depth = max_depth

    def _check_key(self, key: object) -> None:
        self._store._check_key(key)
        if (self._max_depth is not None
                and key.count(self._store.separator) >= self._max_depth):
            raise KeyError(
                f'{key!r} is outside this view '
                f'(max_depth={self._max_depth})'
            )

    def _path(self, key: str) -> str:
        if self._domain:
            return self._store.format(self._domain, key)
        return key

    def _entries(self) -> dict[str, NodeData]:
        prefix = (
            f'{self._domain}{self._store.separator}'
            if self._domain else ''
        )
        entries: dict[str, NodeData] = {}
        for path, value in self._store.items():
            if prefix:
                if not path.startswith(prefix):
                    continue
                relative = path[len(prefix):]
            else:
                relative = path
            if (self._max_depth is not None
                    and relative.count(self._store.separator)
                    >= self._max_depth):
                continue
            entries[relative] = value
        return entries

    def __getitem__(self, key: str) -> NodeData:
        self._check_key(key)
        return self._store[self._path(key)]

    def __setitem__(self, key: str, value: NodeData) -> None:
        self._check_key(key)
        self._store[self._path(key)] = value

    def __delitem__(self, key: str) -> None:
        self._check_key(key)
        del self._store[self._path(key)]

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries())

    def __len__(self) -> int:
        return len(self._entries())

    def update(self, *args: Any, **kwargs: NodeData) -> None:
        """Atomically update entries after checking every view-relative key."""
        entries = self._store._coerce_updates(*args, **kwargs)
        for key in entries:
            self._check_key(key)
        self._store.update({self._path(key): value
                            for key, value in entries.items()})

    def clear(self) -> None:
        """Atomically remove every entry visible through the view."""
        self._store._commit(
            deletions=(self._path(key) for key in tuple(self))
        )

    def __repr__(self) -> str:
        return f'{type(self).__name__}({dict(self)!r})'
