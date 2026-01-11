from __future__ import annotations
import weakref
from typing import Any, Generic, Optional, Protocol, TypeVar, runtime_checkable

__all__ = ['OwnedProtocol', 'Owned']

T_Owner = TypeVar('T_Owner')

@runtime_checkable
class OwnedProtocol(Protocol):
    """Protocol for objects that have a strict single owner."""
    
    def set_owner(self, owner: Any) -> None: 
        ...
        
    def unset_owner(self) -> None: 
        ...

class Owned(Generic[T_Owner]):
    """
    Base class for objects that belong to a specific owner.
    
    Enforces a single-owner relationship using weak references to prevent
    lifecycle cycles.
    
    Usage:
        >>> class Task(Owned['Project']):
        ...     pass
    """
    #__slots__ = ('_owner_ref',)

    def __init__(self) -> None:
        self._owner_ref: Optional[weakref.ReferenceType[T_Owner]] = None

    @property
    def owner(self) -> Optional[T_Owner]:
        """Return the owner object or None if unowned/garbage collected."""
        return self._owner_ref() if self._owner_ref is not None else None

    @property
    def is_owned(self) -> bool:
        """Return True if currently linked to a live owner."""
        return self.owner is not None

    def set_owner(self, owner: T_Owner) -> None:
        """
        Assign ownership to a specific object.
        Internal use by ManagedCollections.
        """
        self._owner_ref = weakref.ref(owner)

    def unset_owner(self) -> None:
        """
        Release ownership.
        Internal use by ManagedCollections.
        """
        self._owner_ref = None