from __future__ import annotations
from typing import Any, Generic, TypeVar
from collections.abc import Callable
from pydantic_core import core_schema

from quickstats.core.datatypes import OwnedProtocol
from quickstats.core.containers import ManagedList, ManagedDict

__all__ = ['PydanticManagedList', 'PydanticManagedDict']

T_Owner = TypeVar('T_Owner')
T_Item = TypeVar('T_Item', bound=OwnedProtocol)
K = TypeVar('K')


class PydanticManagedList(ManagedList[T_Item, T_Owner]):
    """
    ManagedList with Pydantic V2 schema support.

    It validates input data as a standard list first, then instantiates the
    ManagedList container. NOTE: You must link the owner manually in
    `model_post_init` because the owner instance does not exist during validation.

    Examples
    --------
    >>> from pydantic import BaseModel
    >>> from quickstats.core.datatypes import Owned
    >>>
    >>> # 1. Define the Item
    >>> class Task(Owned['Project']):
    ...     def __init__(self, name: str):
    ...         super().__init__()
    ...         self.name = name
    ...     def __repr__(self): return f"Task({self.name})"
    >>>
    >>> # 2. Define the Owner Model
    >>> class Project(BaseModel):
    ...     name: str
    ...     # Use PydanticManagedList as the type annotation
    ...     tasks: PydanticManagedList[Task, 'Project']
    ...
    ...     # 3. Link Owner in post_init
    ...     def model_post_init(self, __context):
    ...         self.tasks.set_owner(self)
    >>>
    >>> # 4. Usage
    >>> data = {"name": "Apollo", "tasks": [{"name": "Launch"}, {"name": "Land"}]}
    >>> p = Project(**data)
    >>>
    >>> # Verify container type and owner linkage
    >>> assert isinstance(p.tasks, PydanticManagedList)
    >>> assert p.tasks[0].owner is p
    """

    @classmethod
    def __get_pydantic_core_schema__(
        cls,
        source_type: Any,
        handler: Callable[[Any], core_schema.CoreSchema]
    ) -> core_schema.CoreSchema:
        """
        Generates the validation and serialization schema.
        1. Validates input as a standard List[T]
        2. Converts the list into PydanticManagedList(iterable=list)
        3. Serializes back to a standard list
        """
        # Attempt to extract the generic type arg (T_Item)
        item_schema = None
        if hasattr(source_type, '__args__') and source_type.__args__:
            item_schema = handler(source_type.__args__[0])

        return core_schema.no_info_after_validator_function(
            function=lambda x: cls(iterable=x),
            schema=core_schema.list_schema(items_schema=item_schema),
            serialization=core_schema.plain_serializer_function_ser_schema(
                function=lambda x: list(x),
                info_arg=False,
                return_schema=core_schema.list_schema(items_schema=item_schema)
            ),
        )


class PydanticManagedDict(ManagedDict[T_Item, T_Owner, K], Generic[K, T_Item, T_Owner]):
    """
    ManagedDict with Pydantic V2 schema support.

    It validates input data as a standard dict first, then instantiates the
    ManagedDict container. NOTE: You must link the owner manually in
    `model_post_init`.

    Examples
    --------
    >>> from pydantic import BaseModel
    >>> from quickstats.core.datatypes import Owned
    >>>
    >>> # 1. Define the Item
    >>> class ConfigItem(Owned['Settings']):
    ...     def __init__(self, value: int):
    ...         super().__init__()
    ...         self.value = value
    >>>
    >>> # 2. Define the Owner Model
    >>> class Settings(BaseModel):
    ...     env: str
    ...     # Use PydanticManagedDict as the type annotation
    ...     configs: PydanticManagedDict[str, ConfigItem, 'Settings']
    ...
    ...     # 3. Link Owner in post_init
    ...     def model_post_init(self, __context):
    ...         self.configs.set_owner(self)
    >>>
    >>> # 4. Usage
    >>> data = {"env": "prod", "configs": {"retries": {"value": 3}}}
    >>> s = Settings(**data)
    >>>
    >>> # Verify owner linkage
    >>> assert s.configs['retries'].owner is s
    """

    @classmethod
    def __get_pydantic_core_schema__(
        cls,
        source_type: Any,
        handler: Callable[[Any], core_schema.CoreSchema]
    ) -> core_schema.CoreSchema:
        """
        Generates the validation schema.
        1. Validates input as a standard Dict[K, V]
        2. Converts the dict into PydanticManagedDict(data=dict)
        """
        # source_type.__args__ should be (K, T_Item, T_Owner)
        key_schema = None
        val_schema = None

        if hasattr(source_type, '__args__') and len(source_type.__args__) >= 2:
            key_schema = handler(source_type.__args__[0])
            val_schema = handler(source_type.__args__[1])

        return core_schema.no_info_after_validator_function(
            function=lambda x: cls(data=x),
            schema=core_schema.dict_schema(
                keys_schema=key_schema,
                values_schema=val_schema
            ),
            serialization=core_schema.plain_serializer_function_ser_schema(
                function=lambda x: dict(x),
                info_arg=False,
                return_schema=core_schema.dict_schema(
                    keys_schema=key_schema,
                    values_schema=val_schema
                )
            ),
        )
