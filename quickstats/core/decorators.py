"""
Function and class decorators for enhanced functionality.

This module provides decorators for type checking, timing, and dataclass enhancements.
"""

from __future__ import annotations

__all__ = [
    "semistaticmethod",
    "hybridproperty",
    "cls_method_timer",
    "timer",
    "type_check",
    "strongdataclass",
    "enhanced_dataclass",
    "is_enhanced_dataclass"
]

import inspect
import time
import copy
import sys
import dataclasses
from dataclasses import dataclass, fields, Field, MISSING
from collections import OrderedDict
from functools import partial, wraps
from typing import (
    Any, Callable, Optional, Dict, Type, TypeVar, Union,
    get_type_hints, cast, Generic
)

from .type_validation import check_type, get_type_hint_str, ValidationError
from .typing import NOTSET

T = TypeVar('T')
F = TypeVar('F', bound=Callable[..., Any])

class semistaticmethod(Generic[F]):
    """
    Descriptor for static methods that can access instance when called from instance.
    
    Parameters
    ----------
    func : Callable
        The function to be converted into a semi-static method
        
    Examples
    --------
    >>> class MyClass:
    ...     @semistaticmethod
    ...     def my_method(self_or_cls):
    ...         return self_or_cls
    ...
    >>> MyClass.my_method()  # Returns class
    >>> obj = MyClass()
    >>> obj.my_method()  # Returns instance
    """

    def __init__(self, func: F) -> None:
        self.func = func

    def __get__(
        self,
        obj: Optional[Any],
        cls: Optional[Type[Any]] = None
    ) -> Callable[..., Any]:
        if obj is None and cls is not None:
            return partial(self.func, cls)
        if obj is not None:
            return partial(self.func, obj)
        return self.func

    @property
    def __func__(self) -> F:
        """Get the original function."""
        return self.func


class hybridproperty(Generic[T]):
    """
    Decorator for properties that work at both class and instance level.
    
    This decorator allows defining different behaviors for when the property
    is accessed at the class level versus the instance level.

    Parameters
    ----------
    fcls : Callable
        Function to call for class-level access
    finst : Optional[Callable]
        Function to call for instance-level access
        If None, uses class-level implementation
    """
    
    def __init__(
        self,
        fcls: Callable[..., T],
        finst: Optional[Callable[..., T]] = None
    ) -> None:
        self.fcls = fcls
        self.finst = finst or fcls

    def __get__(
        self,
        instance: Optional[Any],
        cls: Optional[Type] = None
    ) -> T:
        if instance is None and cls is not None:
            return self.fcls(cls)
        if instance is not None:
            return self.finst(instance)
        raise TypeError("Cannot access property from neither instance nor class")

    def instance(self, finst: Callable[..., T]) -> hybridproperty[T]:
        """Decorator to set the instance-level implementation."""
        return type(self)(self.fcls, finst)


def cls_method_timer(func: F) -> F:
    """
    Time execution of class methods.
    
    Parameters
    ----------
    func : Callable
        The class method to time
        
    Returns
    -------
    Callable
        Wrapped method that prints execution time
        
    Examples
    --------
    >>> class MyClass:
    ...     @cls_method_timer
    ...     def my_method(self):
    ...         time.sleep(1)
    """
    
    @wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        t1 = time.time()
        result = func(self, *args, **kwargs)
        t2 = time.time()
        
        method_name = f"{type(self).__name__}::{func.__name__}"
        self.stdout.info(
            f'Task {method_name!r} executed in {(t2 - t1):.3f} s'
        )
        return result

    return cast(F, wrapper)


class timer:
    """
    Context manager for timing code blocks.
    
    Measures both real time and CPU time elapsed.
    
    Examples
    --------
    >>> with timer() as t:
    ...     time.sleep(1)
    >>> print(f"{t.real_time_elapsed:.1f}s")
    1.0s
    """

    def __init__(self) -> None:
        self.start_real: float = 0.0
        self.start_cpu: float = 0.0
        self.end_real: float = 0.0
        self.end_cpu: float = 0.0
        self.interval: float = 0.0
        self.real_time_elapsed: float = 0.0
        self.cpu_time_elapsed: float = 0.0

    def __enter__(self) -> timer:
        """Start timing."""
        self.start_real = time.time()
        self.start_cpu = time.process_time()
        return self

    def __exit__(self, *args: Any) -> None:
        """Stop timing and compute intervals."""
        self.end_cpu = time.process_time()
        self.end_real = time.time()
        self.interval = self.end_real - self.start_real
        self.real_time_elapsed = self.interval
        self.cpu_time_elapsed = self.end_cpu - self.start_cpu


def type_check(func: F) -> F:
    """
    Decorator for runtime type checking of function arguments.
    
    Parameters
    ----------
    func : Callable
        Function to add type checking to
        
    Returns
    -------
    Callable
        Wrapped function that validates argument types
        
    Raises
    ------
    TypeError
        If an argument's type doesn't match its annotation
        
    Examples
    --------
    >>> @type_check
    ... def greet(name: str, count: int) -> str:
    ...     return name * count
    >>> greet("hi", 3)
    'hihihi'
    >>> greet("hi", "3")  # Raises TypeError
    """
    
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        sig = inspect.signature(func)
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        
		# Check each argument against its type hint
        for name, value in bound.arguments.items():
            param = sig.parameters.get(name)
            if param is None or param.annotation is param.empty:
                continue
            
            if not check_type(value, param.annotation):
                type_hint_str = get_type_hint_str(param.annotation)
                raise TypeError(
                    f'Type check failed for function "{func.__qualname__}". '
                    f'Argument "{name}" must be of type {type_hint_str}, '
                    f'got {type(value).__name__}'
                )
                
        return func(*args, **kwargs)
        
    return cast(F, wrapper)


def strongdataclass(
    cls: Optional[Type[T]] = None,
    *,
    init: bool = True,
    repr: bool = True,
    eq: bool = True,
    order: bool = False,
    unsafe_hash: bool = False,
    frozen: bool = False,
) -> Union[Callable[[Type[T]], Type[T]], Type[T]]:
    """
    Create a dataclass with runtime type checking.
    
    Parameters
    ----------
    cls : Optional[Type]
        Class to decorate
    init, repr, eq, order, unsafe_hash, frozen : bool
        Standard dataclass parameters
        
    Returns
    -------
    Union[Callable[[Type], Type], Type]
        Decorated class with type checking
        
    Examples
    --------
    >>> @strongdataclass
    ... class Person:
    ...     name: str
    ...     age: int
    >>> p = Person("Alice", 30)  # OK
    >>> p = Person("Alice", "30")  # Raises TypeError
    """
    
    def wrap(cls: Type[T]) -> Type[T]:
        cls = dataclass(
            cls,
            init=init,
            repr=repr,
            eq=eq,
            order=order,
            unsafe_hash=unsafe_hash,
            frozen=frozen
        )
        
        type_hints = get_type_hints(cls)
        
        for field in fields(cls):
            private_name = f"_{field.name}"
            public_name = field.name
            type_hint = type_hints.get(field.name, NOTSET)

            def getter(
                self: Any,
                private_name: str = private_name
            ) -> Any:
                return getattr(self, private_name)

            def setter(
                self: Any,
                value: Any,
                private_name: str = private_name,
                type_hint: Any = type_hint
            ) -> None:
                if (
                    type_hint is not NOTSET and
                    not check_type(value, type_hint)
                ):
                    public_name = private_name.lstrip('_')
                    type_hint_str = get_type_hint_str(type_hint)
                    raise TypeError(
                        f'`{public_name}` expects type {type_hint_str}, '
                        f'got {type(value).__name__}'
                    )
                setattr(self, private_name, value)
            
            setattr(cls, public_name, property(getter, setter))
            
        return cls

    if cls is None:
        return wrap
        
    return wrap(cls)

_DEFAULT_FACTORY_PLACEHOLDER = object()

def is_enhanced_dataclass(obj: Any) -> bool:
    """
    Return True if obj is an enhanced_dataclass class or an instance of one.

    This serves as a reliable runtime check for objects created with the
    `@enhanced_dataclass` decorator.

    Parameters
    ----------
    obj : Any
        The object or class to check.

    Returns
    -------
    bool
        True if the object was decorated with `@enhanced_dataclass`.
    """
    return dataclasses.is_dataclass(obj) and getattr(obj, '_IS_ENHANCED_DATACLASS', False)

def enhanced_dataclass(
    _cls=None,
    *,
    frozen: bool = False,
    slots: bool = False,
    kw_only: bool = False,
    validate_on_init: bool = True,
    validate_on_set: bool = True,
    **kwargs
):
    """A decorator that extends the standard python dataclasses with additional features.

    The additional features include:
    - Optional runtime type validation
    - Enhanced docstring and help message for class attributes
    - A backport of `kw_only` for Python versions before 3.10

    It should be used as a direct replacement for `@dataclasses.dataclass`.

    Parameters
    ----------
    frozen : bool, optional
        If True, instances will be immutable. This uses the standard library's
        `frozen=True` implementation. Defaults to False.
    slots : bool, optional
        If True, new attributes cannot be added to instances. This uses the
        standard library's `slots=True` implementation for memory
        optimization. This option is only available on Python 3.10+.
        Defaults to False.
    kw_only : bool, optional
        If True, all fields in `__init__` must be specified by keyword.
        On Python 3.10+, this uses the native implementation. On older
        versions, a backport is used. Defaults to False.
    validate_on_init : bool, optional
        If True, all fields are type-checked after the instance is
        initialized. Defaults to True.
    validate_on_set : bool, optional
        If True, a field's type is checked whenever it is modified. This
        has no effect if `frozen=True`. Defaults to True.
    **kwargs
        Other keyword arguments from the standard `@dataclasses.dataclass`
        decorator (e.g., `init`, `repr`, `eq`) are also supported.

    Examples
    --------
    >>> from dataclasses import field
    >>>
    >>> @enhanced_dataclass(frozen=True)
    ... class FitResult:
    ...     '''Holds the results of a statistical fit.'''
    ...     status: int = field(
    ...         metadata={'description': 'The fit status code.'}
    ...     )
    ...     chi2: float = field(
    ...         metadata={'description': 'The final chi-squared value.'}
    ...     )
    ...
    >>> FitResult.help()
    Holds the results of a statistical fit.

    Attributes
    ----------
    status : int
        The fit status code.
    chi2 : float
        The final chi-squared value.
    >>>
    >>> result = FitResult(status=0, chi2=12.3)
    >>> result.status = 1  # Raises dataclasses.FrozenInstanceError
    """
    def wrapper(cls):

        native_kwargs = {"frozen": frozen, **kwargs}

        if sys.version_info >= (3, 10):
            native_kwargs['slots'] = slots
            native_kwargs['kw_only'] = kw_only
        elif slots:
            raise TypeError("The 'slots' argument is only supported on Python 3.10 and greater.")

        use_kw_only_backport = sys.version_info < (3, 10) and kw_only

        if use_kw_only_backport:
            native_kwargs['init'] = False
            dataclass_cls = dataclasses.dataclass(cls, **native_kwargs)
            # If the user has already defined an __init__, do not override it.
            if '__init__' not in dataclass_cls.__dict__:
                init_fields = [f for f in dataclasses.fields(dataclass_cls) if f.init]

                # Build a new signature with all fields as keyword-only (except 'self').
                params = [inspect.Parameter('self', inspect.Parameter.POSITIONAL_OR_KEYWORD)]
                for f in init_fields:
                    default = f.default if f.default is not dataclasses.MISSING else \
                              _DEFAULT_FACTORY_PLACEHOLDER if f.default_factory is not dataclasses.MISSING else \
                              inspect.Parameter.empty
                    
                    params.append(inspect.Parameter(
                        f.name,
                        kind=inspect.Parameter.KEYWORD_ONLY,
                        default=default,
                        annotation=f.type
                    ))
                
                sig = inspect.Signature(params)

                def __init__(self, **kwargs):
                    bound = sig.bind(self, **kwargs)
                    bound.apply_defaults()
                    for f in init_fields:
                        value = bound.arguments[f.name]
                        if value is _DEFAULT_FACTORY_PLACEHOLDER:
                            value = f.default_factory()
                        setattr(self, f.name, value)
                    if hasattr(self, '__post_init__'):
                        self.__post_init__()

                __init__.__signature__ = sig
                setattr(dataclass_cls, '__init__', __init__)
        else:
            dataclass_cls = dataclasses.dataclass(cls, **native_kwargs)

        fields = dataclasses.fields(dataclass_cls)
        field_names = {f.name for f in fields}
        field_descriptions = {}
        fields_to_skip_validation = set()

        try:
            all_resolved_types = get_type_hints(dataclass_cls)
            field_types = {
                name: typ for name, typ in all_resolved_types.items() if name in field_names
            }
        except NameError as e:
            # If get_type_hints fails, it's due to an unresolvable forward reference.
            # Identify all string-based hints and raise an error.
            annotations = getattr(cls, '__annotations__', {})
            unresolved_fields = [
                name for name, hint in annotations.items()
                if isinstance(hint, str) and name in field_names
            ]
            if unresolved_fields:
                raise RuntimeError(
                    f"Could not resolve forward reference for fields: {', '.join(unresolved_fields)}. "
                    "Please make the type available in the module scope or disable runtime validation."
                )
            raise RuntimeError('Unexpected error from `get_type_hints`.') from e

        attribute_docs = []
        for f in fields:
            description = f.metadata.get('description')
            if description:
                field_descriptions[f.name] = description
            if f.metadata.get('type_check') is False:
                fields_to_skip_validation.add(f.name)
            resolved_type = field_types.get(f.name, f.type)
            doc_entry = _format_attribute_docstring(f.name, resolved_type, description)
            attribute_docs.append(doc_entry)

        if attribute_docs:
            original_doc = dataclass_cls.__doc__.strip() if dataclass_cls.__doc__ else ''
            attributes_section = '\n\nAttributes\n----------\n' + '\n'.join(attribute_docs)
            dataclass_cls.__doc__ = original_doc + attributes_section
        
        setattr(dataclass_cls, '_FIELD_NAMES_CACHE', field_names)
        setattr(dataclass_cls, '_FIELD_TYPES_CACHE', field_types)
        setattr(dataclass_cls, '_FIELD_DESCRIPTIONS_CACHE', field_descriptions)
        setattr(dataclass_cls, '_FIELDS_TO_SKIP_VALIDATION', fields_to_skip_validation)
        setattr(dataclass_cls, '_IS_ENHANCED_DATACLASS', True)

        field_decoders = {f.name: f.metadata['decoder'] for f in fields if 'decoder' in f.metadata}
        field_encoders = {f.name: f.metadata['encoder'] for f in fields if 'encoder' in f.metadata}
        setattr(dataclass_cls, '_FIELD_DECODERS_CACHE', field_decoders)
        setattr(dataclass_cls, '_FIELD_ENCODERS_CACHE', field_encoders)

        if not frozen:
            final_setattr = getattr(dataclass_cls, '__setattr__', object.__setattr__)

            if validate_on_set:
                setter_to_validate = final_setattr
                def validate_wrapper(self, name:str, value: Any) -> None:
                    setter_to_validate(self, name, value)
                    if name in self.__class__._FIELD_NAMES_CACHE and name not in self.__class__._FIELDS_TO_SKIP_VALIDATION:
                        field_type = self.__class__._FIELD_TYPES_CACHE.get(name)
                        if field_type and not check_type(value, field_type, raise_error=False):
                            raise ValidationError(
                                f"Type mismatch for field '{name}'",
                                expected_type=field_type,
                                received_type=type(value),
                                value=value
                            )
                final_setattr = validate_wrapper

            if field_decoders:
                setter_to_decode = final_setattr
                def decode_wrapper(self, name:str, value: Any) -> None:
                    decoders = self.__class__._FIELD_DECODERS_CACHE
                    if name in decoders:
                        value = decoders[name](value)
                    setter_to_decode(self, name, value)
                final_setattr = decode_wrapper

            setattr(dataclass_cls, '__setattr__', final_setattr)

        if field_decoders or validate_on_init:
            
            final_post_init = getattr(dataclass_cls, '__post_init__', lambda self: None)

            if validate_on_init:
                user_post_init = final_post_init
                def validate_wrapper(self):
                    user_post_init(self)
                    for field_name, field_type in self.__class__._FIELD_TYPES_CACHE.items():
                        if field_name in self.__class__._FIELDS_TO_SKIP_VALIDATION:
                            continue
                        value = getattr(self, field_name)
                        if not check_type(value, field_type, raise_error=False):
                            raise ValidationError(
                                f"Type mismatch for field '{field_name}'",
                                expected_type=field_type,
                                received_type=type(value),
                                value=value
                            )
                final_post_init = validate_wrapper

            if field_decoders:
                user_post_init = final_post_init
                def decode_wrapper(self) -> None:
                    decoders = self.__class__._FIELD_DECODERS_CACHE
                    for name, decoder_func in decoders.items():
                        raw_value = getattr(self, name)
                        object.__setattr__(self, name, decoder_func(raw_value))
                    user_post_init(self)
                final_post_init = decode_wrapper

            setattr(dataclass_cls, '__post_init__', final_post_init)

        def update(self, **kwargs: Any) -> None:
            """Update multiple attributes at once with validation."""
            for name, value in kwargs.items():
                setattr(self, name, value)

        def dump(self) -> Dict[str, Any]:
            """
            Dumps the dataclass instance to a dictionary.

            This method creates a deep copy of the instance's data, recursively
            calling `dump()` on any nested enhanced_dataclass instances.

            Returns
            -------
            Dict[str, Any]
                A dictionary representation of the dataclass instance.
            """
            def _dump_value(value: Any) -> Any:
                if is_enhanced_dataclass(value):
                    return value.dump()
                elif isinstance(value, list):
                    return [_dump_value(item) for item in value]
                elif isinstance(value, dict):
                    return {k: _dump_value(v) for k, v in value.items()}
                else:
                    return copy.deepcopy(value)
            data = {}
            encoders = self.__class__._FIELD_ENCODERS_CACHE
            for name in self.__class__._FIELD_NAMES_CACHE:
                value = getattr(self, name)
                if name in encoders:
                    data[name] = encoders[name](value)
                else:
                    data[name] = _dump_value(value)
            return data

        def dump(self) -> Dict[str, Any]:
            """Dumps the dataclass instance to a dictionary using custom encoders."""
            data = {}
            encoders = self.__class__._FIELD_ENCODERS_CACHE
            for name in self.__class__._FIELD_NAMES_CACHE:
                value = getattr(self, name)
                if name in encoders:
                    data[name] = encoders[name](value)
                else:
                    data[name] = _dump_value(value)
            return data            

        def copy_instance(self, deep: bool = True) -> Any:
            """
            Creates a copy of the dataclass instance.

            Parameters
            ----------
            deep : bool, optional
                Whether to create a deep copy.

            Returns
            -------
            Any
                A new instance of the same class.
            """
            if deep:
                return copy.deepcopy(self)
            return copy.copy(self)

        def __copy__(self):
            init_data = {
                name: getattr(self, name)
                for name in self.__class__._FIELD_NAMES_CACHE
            }
            return self.__class__(**init_data)

        def __deepcopy__(self, memo=None):
            if memo is None:
                memo = {}
                
            if id(self) in memo:
                return memo[id(self)]
                
            new_instance = self.__class__.__new__(self.__class__)
            memo[id(self)] = new_instance

            for name in self.__class__._FIELD_NAMES_CACHE:
                value = getattr(self, name)
                setattr(new_instance, name, copy.deepcopy(value, memo))
            
            return new_instance

        @classmethod
        def get_field_descriptions(cls) -> Dict[str, str]:
            """Return a copy of the cached field descriptions."""
            return cls._FIELD_DESCRIPTIONS_CACHE.copy()

        @classmethod
        def has_field(cls, name: str) -> bool:
            """
            Checks if a field with the given name is defined on the dataclass.

            Parameters
            ----------
            name : str
                The name of the field to check.

            Returns
            -------
            bool
                True if a field with the given name exists, False otherwise.
            """
            return name in cls._FIELD_NAMES_CACHE            

        @classmethod
        def help(cls, attribute: Optional[str] = None) -> None:
            """Prints help documentation for the class or a specific attribute."""
            if attribute is None:
                if cls.__doc__:
                    print(cls.__doc__.strip())
                else:
                    print(f"No docstring available for class '{cls.__name__}'.")
                return

            if attribute not in cls._FIELD_NAMES_CACHE:
                print(f"Error: No attribute named '{attribute}' found in '{cls.__name__}'.")
                return

            description = cls._FIELD_DESCRIPTIONS_CACHE.get(attribute)
            field_type = cls._FIELD_TYPES_CACHE[attribute]
            doc_entry = _format_attribute_docstring(attribute, field_type, description)
            print(doc_entry.strip())

        setattr(dataclass_cls, 'update', update)
        setattr(dataclass_cls, 'dump', dump)
        setattr(dataclass_cls, 'copy', copy_instance)
        setattr(dataclass_cls, '__copy__', __copy__)
        setattr(dataclass_cls, '__deepcopy__', __deepcopy__)
        setattr(dataclass_cls, 'get_field_descriptions', get_field_descriptions)
        setattr(dataclass_cls, 'has_field', has_field)
        setattr(dataclass_cls, 'help', help)

        return dataclass_cls

    if _cls is None:
        return wrapper
    return wrapper(_cls)

def _format_attribute_docstring(
    name: str,
    type_hint: Any,
    description: Optional[str] = None
) -> str:
    """Formats the docstring for a single attribute."""
    if description is None:
        description = "No description provided."
    type_hint_str = get_type_hint_str(type_hint)
    header = f"{name} : {type_hint_str}"
    lines = description.strip().split('\n')
    indented_desc = "\n        ".join(lines)
    return f"    {header}\n        {indented_desc}"