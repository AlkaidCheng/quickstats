from __future__ import annotations

import weakref
import abc
from collections.abc import MutableSequence, MutableMapping
from typing import (
    Any, Generic, TypeVar, Optional, Union
)
from collections.abc import Callable, Iterator, Iterable

from quickstats.core.datatypes import OwnedProtocol

__all__ = ['ManagedList', 'ManagedDict']

T_Owner = TypeVar('T_Owner')
T_Item = TypeVar('T_Item', bound=OwnedProtocol)
K = TypeVar('K')


class _Transaction:
    """Context manager to suppress change events during bulk operations."""
    __slots__ = ('_collection',)

    def __init__(self, collection: Any):
        self._collection = collection

    def __enter__(self) -> None:
        self._collection._in_transaction = True

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._collection._in_transaction = False
        if exc_type is None:
            self._collection._trigger_change()


class ManagedCollection(Generic[T_Item, T_Owner], metaclass=abc.ABCMeta):
    """
    Abstract base class for containers that manage Owned items.
    Handles owner weakrefs, validation, transactions, and callbacks.
    """

    __slots__ = (
        '_owner_ref', '_specific_type',
        '_on_add', '_on_remove', '_on_change',
        '_in_transaction', '_type_checker'
    )

    def __init__(
        self,
        owner: Optional[T_Owner] = None,
        item_type: Optional[type] = None,
        on_add: Optional[Callable[[Any], None]] = None,
        on_remove: Optional[Callable[[Any], None]] = None,
        on_change: Optional[Callable[[], None]] = None,
    ):
        self._owner_ref = weakref.ref(owner) if owner else None
        self._specific_type = item_type
        self._on_add = on_add
        self._on_remove = on_remove
        self._on_change = on_change
        self._in_transaction = False

        self._type_checker = self._make_type_checker(item_type)

    @staticmethod
    def _make_type_checker(item_type: Optional[type]) -> Callable[[Any], None]:
        """Creates a specialized type checker function."""
        if item_type:
            def _check_strict(item: Any) -> None:
                if not isinstance(item, OwnedProtocol):
                    raise TypeError(f"Item {item!r} must implement OwnedProtocol.")
                if not isinstance(item, item_type):
                    raise TypeError(f"Item must be {item_type.__name__}, got {type(item).__name__}")
            return _check_strict
        else:
            def _check_protocol(item: Any) -> None:
                if not isinstance(item, OwnedProtocol):
                    raise TypeError(f"Item {item!r} must implement OwnedProtocol.")
            return _check_protocol

    def _validate(self, item: Any) -> None:
        self._type_checker(item)

        my_owner = self._owner
        if my_owner is not None:
            current_owner = item.owner
            if current_owner is not None and current_owner is not my_owner:
                raise ValueError(
                    f"Item {item!r} is already owned by {current_owner!r}. "
                    "You must remove it from its current owner before adding it here."
                )

    @property
    def _owner(self) -> Optional[T_Owner]:
        return self._owner_ref() if self._owner_ref else None

    def transaction(self) -> _Transaction:
        """Start a transaction block to defer on_change callbacks."""
        return _Transaction(self)

    @abc.abstractmethod
    def _iter_items(self) -> Iterator[T_Item]:
        """Yield all currently stored items. Implemented by subclasses."""
        pass

    def set_owner(self, owner: Optional[T_Owner] = None) -> None:
        """
        Set or clear the container owner.

        If owner is provided, links all items to it.
        If owner is None, unlinks all items from the previous owner.
        """
        if owner is not None:
            self._owner_ref = weakref.ref(owner)
            for item in self._iter_items():
                self._link(item)
        else:
            self._owner_ref = None
            for item in self._iter_items():
                self._unlink(item)

    def _link(self, item: T_Item) -> None:
        o = self._owner
        if o is not None:
            item.set_owner(o)

    def _unlink(self, item: T_Item) -> None:
        item.unset_owner()

    def _trigger_change(self) -> None:
        if self._on_change and not self._in_transaction:
            self._on_change()


class ManagedList(ManagedCollection[T_Item, T_Owner], MutableSequence[T_Item]):
    """
    A list that acts as an owning container.

    Enforces that all items implement OwnedProtocol, automatically manages
    owner linkages, and triggers callbacks on mutation.

    Parameters
    ----------
    iterable : Iterable[T_Item], optional
        Initial items to populate the list.
    owner : T_Owner, optional
        The owner of this list.
    item_type : type, optional
        Specific class constraint for items.
    on_add : callable, optional
        Callback(item) invoked after addition.
    on_remove : callable, optional
        Callback(item) invoked before removal.
    on_change : callable, optional
        Callback() invoked after structural changes.

    Examples
    --------
    >>> class Node(Owned['Graph']):
    ...     def __init__(self, name):
    ...         super().__init__()
    ...         self.name = name
    ...     def __repr__(self): return f"Node({self.name})"

    >>> class Graph:
    ...     def __init__(self):
    ...         self.nodes = ManagedList(
    ...             owner=self,
    ...             on_add=lambda n: print(f"Linked {n.name}"),
    ...             on_remove=lambda n: print(f"Unlinked {n.name}")
    ...         )

    >>> g = Graph()
    >>> n1 = Node("A")
    >>>
    >>> # Adding triggers callbacks and sets owner
    >>> g.nodes.append(n1)
    Linked A
    >>> n1.owner is g
    True
    >>>
    >>> # Removing clears owner
    >>> g.nodes.remove(n1)
    Unlinked A
    >>> n1.owner is None
    True
    """

    __slots__ = ('_items',)

    def __init__(
        self,
        iterable: Iterable[T_Item] = (),
        owner: Optional[T_Owner] = None,
        item_type: Optional[type] = None,
        on_add: Optional[Callable[[T_Item], None]] = None,
        on_remove: Optional[Callable[[T_Item], None]] = None,
        on_change: Optional[Callable[[], None]] = None,
    ):
        super().__init__(owner, item_type, on_add, on_remove, on_change)
        self._items: list[T_Item] = []

        if iterable:
            self.extend(iterable)

    def _iter_items(self) -> Iterator[T_Item]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: Union[int, slice]) -> Any:
        return self._items[index]

    def _attempt_add(
        self,
        item: T_Item,
        action: Callable[[], None],
        rollback: Callable[[], None]
    ) -> None:
        """
        Execute an add operation with automatic rollback on callback failure.

        Parameters
        ----------
        item : T_Item
            The item to add.
        action : Callable
            The lambda function performing the list mutation (append/insert).
        rollback : Callable
            The lambda function to reverse the mutation if the callback fails.
        """
        self._validate(item)

        action()

        self._link(item)

        if self._on_add:
            try:
                self._on_add(item)
            except Exception:
                rollback()
                self._unlink(item)
                raise

        self._trigger_change()

    def __setitem__(self, index: Union[int, slice], item: Any) -> None:
        if isinstance(index, slice):
            raise TypeError("ManagedList does not support slice assignment")
        self._validate(item)
        old_item = self._items[index]

        if self._on_remove:
            self._on_remove(old_item)
        self._unlink(old_item)

        self._items[index] = item
        self._link(item)

        if self._on_add:
            try:
                self._on_add(item)
            except Exception:
                # Rollback: restore old item
                self._items[index] = old_item
                self._unlink(item)
                self._link(old_item)
                raise
        self._trigger_change()

    def __delitem__(self, index: Union[int, slice]) -> None:
        items = self._items[index] if isinstance(index, slice) else [self._items[index]]
        if self._on_remove:
            for item in items:
                self._on_remove(item)
        del self._items[index]
        for item in items:
            self._unlink(item)
        self._trigger_change()

    def insert(self, index: int, item: T_Item) -> None:
        # list.insert clamps the index; the rollback must pop where the item went
        position = slice(index, None).indices(len(self._items))[0]
        self._attempt_add(
            item,
            action=lambda: self._items.insert(position, item),
            rollback=lambda: self._items.pop(position)
        )

    def append(self, item: T_Item) -> None:
        self._attempt_add(
            item,
            action=lambda: self._items.append(item),
            rollback=lambda: self._items.pop()
        )

    def extend(self, iterable: Iterable[T_Item]) -> None:
        with self.transaction():
            for item in iterable:
                self.append(item)

    def remove(self, item: T_Item) -> None:
        if item not in self._items:
            raise ValueError(f"{item!r} not in list")
        if self._on_remove:
            self._on_remove(item)
        self._items.remove(item)
        self._unlink(item)
        self._trigger_change()

    def clear(self) -> None:
        if not self._items:
            return
        with self.transaction():
            for item in list(self._items):
                self.remove(item)

    def sort(self, *, key=None, reverse=False) -> None:
        self._items.sort(key=key, reverse=reverse)
        self._trigger_change()

    def reverse(self) -> None:
        self._items.reverse()
        self._trigger_change()

    def __repr__(self) -> str:
        return f"ManagedList({self._items!r})"


class ManagedDict(ManagedCollection[T_Item, T_Owner], MutableMapping[K, T_Item]):
    """
    A dictionary that acts as an owning container.

    Enforces OwnedProtocol on values (keys can be any hashable).

    Parameters
    ----------
    owner : T_Owner, optional
        The owner of this dictionary.
    item_type : type, optional
        Specific class constraint for values.
    on_add : callable, optional
        Callback invoked as on_add(key, value).
    on_remove : callable, optional
        Callback invoked as on_remove(key, value).
    on_change : callable, optional
        Callback invoked as on_change().

    Examples
    --------
    >>> class Button(Owned['Window']):
    ...     pass

    >>> class Window:
    ...     def __init__(self):
    ...         self.widgets = ManagedDict(owner=self)

    >>> win = Window()
    >>> btn = Button()
    >>>
    >>> # Setting item links owner
    >>> win.widgets['ok_btn'] = btn
    >>> btn.owner is win
    True
    >>>
    >>> # Popping unlinks owner
    >>> popped_btn = win.widgets.pop('ok_btn')
    >>> popped_btn.owner is None
    True
    """

    __slots__ = ('_items',)

    def __init__(
        self,
        data: Union[dict[K, T_Item], Iterable, None] = None,
        owner: Optional[T_Owner] = None,
        item_type: Optional[type] = None,
        on_add: Optional[Callable[[K, T_Item], None]] = None,
        on_remove: Optional[Callable[[K, T_Item], None]] = None,
        on_change: Optional[Callable[[], None]] = None,
        **kwargs: Any
    ):
        super().__init__(owner, item_type, on_add, on_remove, on_change)
        self._items: dict[K, T_Item] = {}

        initial_data = data or {}
        if initial_data or kwargs:
            self.update(initial_data, **kwargs)

    def _iter_items(self) -> Iterator[T_Item]:
        return iter(self._items.values())

    def __getitem__(self, key: K) -> T_Item:
        return self._items[key]

    def __setitem__(self, key: K, item: T_Item) -> None:
        self._validate(item)

        if key in self._items:
            old_item = self._items[key]
            if self._on_remove:
                self._on_remove(key, old_item)
            self._unlink(old_item)

        self._items[key] = item
        self._link(item)

        if self._on_add:
            self._on_add(key, item)
        self._trigger_change()

    def __delitem__(self, key: K) -> None:
        item = self._items[key]
        if self._on_remove:
            self._on_remove(key, item)
        del self._items[key]
        self._unlink(item)
        self._trigger_change()

    def __iter__(self) -> Iterator[K]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def update(self, *args: Any, **kwargs: Any) -> None:
        with self.transaction():
            super().update(*args, **kwargs)

    def clear(self) -> None:
        if not self._items:
            return
        with self.transaction():
            for key in list(self._items.keys()):
                del self[key]

    def pop(self, key: K, default: Any = ...) -> T_Item:  # type: ignore
        if key in self._items:
            item = self._items[key]
            if self._on_remove:
                self._on_remove(key, item)
            del self._items[key]
            self._unlink(item)
            self._trigger_change()
            return item
        elif default is not ...:
            return default
        else:
            raise KeyError(key)

    def __repr__(self) -> str:
        return f"ManagedDict({self._items!r})"
