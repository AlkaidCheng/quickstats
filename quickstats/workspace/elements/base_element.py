from __future__ import annotations
from typing import Any, Optional, TypeVar, Union

from pydantic import BaseModel, ConfigDict, PrivateAttr

from quickstats import FlexibleDumper, Logger
from quickstats.interface.pydantic.alias_generators import to_pascal
from quickstats.core.datatypes import Owned
from quickstats.core.containers import ManagedCollection

__all__ = ['BaseElement']

_dumper: FlexibleDumper = FlexibleDumper(max_depth=3, max_iteration=3, max_line=100, max_len=100)
_stdout: Logger = Logger('INFO')

T = TypeVar("T", bound="BaseElement")


class BaseElement(BaseModel, Owned['BaseElement']):
    """
    Base class for workspace elements providing ownership and validation logic.

    Inherits from Pydantic's BaseModel for schema validation and the Owned
    protocol for lifecycle management.
    """

    model_config = ConfigDict(
        populate_by_name=True,
        use_enum_values=True,
        validate_default=True,
        arbitrary_types_allowed=True,
        alias_generator=to_pascal
    )

    _translated: bool = PrivateAttr(False)

    def __init__(self, **data: Any):
        super().__init__(**data)
        Owned.__init__(self)

    def model_post_init(self, __context: Any) -> None:
        """
        Perform post-initialization tasks.

        This includes connecting managed containers to the current instance
        and binding relevant event callbacks.
        """
        # Initialize the Owned mixin if skipped by Pydantic validation
        if not hasattr(self, '_owner_ref'):
            Owned.__init__(self)
        for name, value in self.__dict__.items():
            if isinstance(value, ManagedCollection):
                self._wire_managed_collection(name, value)
            elif isinstance(value, BaseElement):
                value.set_owner(self)

    def _wire_managed_collection(self, name: str, collection: ManagedCollection) -> None:
        """Connects a managed collection and its callbacks to this element."""
        collection.set_owner(self)

        # Bind callbacks if defined on the instance (e.g., _on_add_samples)
        for event_type in ('add', 'remove', 'change'):
            method_name = f"_on_{event_type}_{name}"
            handler = getattr(self, method_name, None)
            
            if handler:
                setattr(collection, f"_on_{event_type}", handler)
                
                # Sync existing items immediately for 'add' events
                if event_type == 'add':
                    for item in collection._iter_items():
                        handler(item)

    #def __repr__(self) -> str:
    #    return _dumper.dump(self.model_dump())

    @property
    def parent(self) -> Optional[BaseElement]:
        """Alias for the element's owner."""
        return self.owner

    @property
    def linked(self) -> bool:
        """Returns True if the element is attached to an owner."""
        return self.is_owned

    @property
    def translated(self) -> bool:
        """Returns True if the element has been translated."""
        return self._translated

    @property
    def stdout(self) -> Logger:
        """Returns the shared logger instance."""
        return _stdout

    def set_verbosity(self, verbosity: Union[int, str]) -> None:
        """Sets the verbosity level for the shared logger."""
        _stdout.verbosity = verbosity

    def configure_dumper(self, **kwargs: Any) -> None:
        """Configures the global dumper settings."""
        _dumper.configure(**kwargs)

    def translate(self, *args: Any, **kwargs: Any) -> None:
        """Marks the element as translated."""
        self._translated = True

    def copy(self, update: Optional[Dict[str, Any]] = None) -> "BaseElement":
        """
        Creates a deep copy of the element by serializing and re-validating.

        This mechanism ensures that:
        1. The new object is fully detached from the original's owner (owner=None).
        2. All 'ManagedList' containers are re-initialized and properly wired.
        3. 'frozen=True' fields can be effectively "updated" by reconstructing the object.

        Parameters
        ----------
        update : Optional[Dict[str, Any]]
            A dictionary of values to change in the copy. 
            Keys should match the internal field names (e.g., 'name', 'model') 
            or aliases (e.g., 'Name', 'Model') since populate_by_name=True.

        Returns
        -------
        BaseElement
            A fully validated, independent copy of the element.
        """
        # 1. Dump to internal python types (dict/list) using internal field names
        # We use by_alias=False so the dictionary keys match standard attribute names
        # (e.g., 'name' instead of 'Name'), which makes 'update' usage more intuitive.
        exclude = None if update is None else set(update)
        data = self.model_dump(mode='json', exclude=exclude, by_alias=False)

        # 2. Apply updates if provided
        if update:
            data.update(update)

        # 3. Re-validate to create the new instance
        # This runs the full lifecycle: validation -> __new__ -> model_post_init
        # triggering the Owned wiring logic we fixed earlier.
        return self.__class__.model_validate(data)