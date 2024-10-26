"""
Type validation utilities for Python type hints.

This module provides utilities for runtime validation of objects against type hints,
including support for generics, unions, and other complex type hints. Compatible with
Python 3.8+.

Features:
- Cached type validators
- Support for generic types (List, Dict, etc.)
- Union type validation
- Literal type support (when available)
- Detailed type hint string representation
- Custom validation error messages
"""

from collections import abc
from functools import lru_cache
import types
from typing import (
    Any, Callable, Dict, List, Tuple, Union, Optional,
    get_args, get_origin, TypeVar, Generic
)
try:
    from typing import Literal
    has_literal = True
except ImportError:
    try:
        from typing_extensions import Literal
        has_literal = True
    except ImportError:
        Literal = None
        has_literal = False

# Custom type aliases
ValidatorFunc = Callable[[Any], bool]
TypeHint = Any  # Type hint can be any type specification

class ValidationError(TypeError):
    """Exception raised for type validation errors."""
    pass

class ValidatorFactory:
    """
    Factory for creating type validators with improved caching and error handling.
    
    Examples
    --------
    >>> validator = ValidatorFactory.get_validator(List[int])
    >>> validator([1, 2, 3])  # Returns True
    >>> validator(['a', 'b'])  # Returns False
    
    >>> dict_validator = ValidatorFactory.get_validator(Dict[str, int])
    >>> dict_validator({'a': 1, 'b': 2})  # Returns True
    """
    
    @staticmethod
    def _is_optional(type_hint: TypeHint) -> bool:
        """Check if type hint is Optional[T]."""
        origin = get_origin(type_hint)
        if origin is Union:
            args = get_args(type_hint)
            return type(None) in args
        return False

    @staticmethod
    @lru_cache(maxsize=None)
    def create_union_validator(type_args: Tuple) -> ValidatorFunc:
        """Create a validator for Union types."""
        # Separate simple types from generic types
        simple_types = tuple(
            arg for arg in type_args 
            if not get_args(arg) and not isinstance(arg, TypeVar)
        )
        generic_validators = [
            ValidatorFactory.get_validator(arg) 
            for arg in type_args 
            if get_args(arg) or isinstance(arg, TypeVar)
        ]
        
        def validate(source: Any) -> bool:
            return (
                isinstance(source, simple_types) or 
                any(validator(source) for validator in generic_validators)
            )
            
        return validate

    @staticmethod
    @lru_cache(maxsize=None)
    def create_sequence_validator(
        type_arg: Tuple,
        container_type: Tuple = (list, tuple)
    ) -> ValidatorFunc:
        """Create a validator for sequence types."""
        item_validator = (
            ValidatorFactory.get_validator(type_arg[0])
            if type_arg else lambda x: True
        )
        
        def validate(source: Any) -> bool:
            if not isinstance(source, container_type):
                return False
            return all(item_validator(item) for item in source)
            
        return validate

    @staticmethod
    @lru_cache(maxsize=None)
    def create_dict_validator(type_args: Tuple) -> ValidatorFunc:
        """Create a validator for dictionary types."""
        if not type_args:
            return lambda source: isinstance(source, dict)
            
        key_validator, value_validator = map(
            ValidatorFactory.get_validator,
            type_args
        )
        
        def validate(source: Any) -> bool:
            if not isinstance(source, dict):
                return False
            return all(
                key_validator(k) and value_validator(v)
                for k, v in source.items()
            )
            
        return validate

    @staticmethod
    @lru_cache(maxsize=None)
    def create_tuple_validator(type_args: Tuple) -> ValidatorFunc:
        """Create a validator for tuple types."""
        if not type_args:
            return lambda source: isinstance(source, tuple)
            
        # Handle variable-length tuples (e.g., Tuple[int, ...])
        if len(type_args) == 2 and type_args[1] is Ellipsis:
            item_validator = ValidatorFactory.get_validator(type_args[0])
            return lambda source: (
                isinstance(source, tuple) and 
                all(item_validator(item) for item in source)
            )
            
        # Handle fixed-length tuples
        validators = [
            ValidatorFactory.get_validator(arg)
            for arg in type_args
        ]
        
        def validate(source: Any) -> bool:
            if not isinstance(source, tuple):
                return False
            if len(source) != len(validators):
                return False
            return all(
                validator(item)
                for validator, item in zip(validators, source)
            )
            
        return validate

    @staticmethod
    @lru_cache(maxsize=None)
    def create_literal_validator(type_args: Tuple) -> ValidatorFunc:
        """Create a validator for Literal types."""
        literal_values = frozenset(type_args)  # Immutable for caching
        return lambda source: source in literal_values

    @staticmethod
    @lru_cache(maxsize=None)
    def get_validator(type_hint: TypeHint) -> ValidatorFunc:
        """
        Get a validator function for a type hint.
        
        Parameters
        ----------
        type_hint : TypeHint
            Type hint to validate against
            
        Returns
        -------
        ValidatorFunc
            Function that validates objects against the type hint
            
        Examples
        --------
        >>> validate_int_list = ValidatorFactory.get_validator(List[int])
        >>> validate_int_list([1, 2, 3])
        True
        >>> validate_int_list(['a', 'b'])
        False
        """
        origin = get_origin(type_hint)
        args = get_args(type_hint)
        
        # Handle basic types
        if type_hint == Any:
            return lambda _: True
            
        # Handle Optional types specially
        if ValidatorFactory._is_optional(type_hint):
            return lambda x: x is None or any(
                ValidatorFactory.get_validator(arg)(x)
                for arg in args
                if arg is not type(None)
            )
            
        # Handle different type categories
        if origin in (list, abc.Sequence) and not issubclass(
            origin if origin else type, tuple
        ):
            return ValidatorFactory.create_sequence_validator(args)
        elif origin == dict:
            return ValidatorFactory.create_dict_validator(args)
        elif origin == Union:
            return ValidatorFactory.create_union_validator(args)
        elif origin == tuple:
            return ValidatorFactory.create_tuple_validator(args)
        elif has_literal and origin == Literal:  # Only handle Literal if available
            return ValidatorFactory.create_literal_validator(args)
        
        # Default case: direct isinstance check
        return lambda source: isinstance(source, type_hint)
        
get_type_validator = ValidatorFactory.get_validator

def check_type(obj: Any, type_hint: TypeHint, raise_error: bool = False) -> bool:
    """
    Check if an object matches a type hint.
    
    Parameters
    ----------
    obj : Any
        Object to validate
    type_hint : TypeHint
        Type hint to validate against
    raise_error : bool, optional
        If True, raises ValidationError on type mismatch
        
    Returns
    -------
    bool
        True if object matches type hint
        
    Raises
    ------
    ValidationError
        If raise_error is True and validation fails
        
    Examples
    --------
    >>> check_type([1, 2, 3], List[int])
    True
    >>> check_type({'a': 1}, Dict[str, int])
    True
    >>> check_type('not a list', List[int])
    False
    """
    validator = ValidatorFactory.get_validator(type_hint)
    result = validator(obj)
    
    if not result and raise_error:
        raise ValidationError(
            f"Expected type '{get_type_hint_str(type_hint)}', "
            f"got '{type(obj).__name__}'"
        )
    return result


@lru_cache(maxsize=None)
def get_type_hint_str(type_hint: TypeHint) -> str:
    """
    Get string representation of a type hint.
    
    Parameters
    ----------
    type_hint : TypeHint
        Type hint to convert to string
        
    Returns
    -------
    str
        String representation of type hint
        
    Examples
    --------
    >>> get_type_hint_str(List[int])
    'List[int]'
    >>> get_type_hint_str(Dict[str, Optional[int]])
    'Dict[str, Optional[int]]'
    """
    origin = get_origin(type_hint)
    if origin is None:
        return getattr(type_hint, '__name__', str(type_hint))
        
    args = get_args(type_hint)
    if not args:
        return origin.__name__
        
    if origin == Union:
        # Handle Optional types specially
        non_none_args = [
            arg for arg in args
            if arg is not type(None)
        ]
        args_str = " | ".join(map(get_type_hint_str, non_none_args))
        return (
            f"Optional[{args_str}]"
            if type(None) in args
            else args_str
        )
        
    args_str = ", ".join(map(get_type_hint_str, args))
    return f"{origin.__name__}[{args_str}]"


# Alias for backward compatibility
get_annotation_str = get_type_hint_str

# Expose main functionality
__all__ = [
    'ValidatorFactory',
    'check_type',
    'get_type_hint_str',
    'get_annotation_str',
    'get_type_validator',
    'ValidationError',
]