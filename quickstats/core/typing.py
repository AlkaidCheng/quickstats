import inspect
import numbers
from functools import cache
from collections.abc import Mapping, Sequence
from typing import (
    Union, final, Any, TypeVar, Optional
)

import numpy as np

from .modules import get_module_version, resolve_fully_qualified_name
if get_module_version('python') >= (3, 9, 0):
    from collections.abc import (
        Iterable,
        Mapping,
        MutableMapping,
        Generator,
    )
else:
    from collections.abc import Iterable, Mapping, MutableMapping, Generator

try:                                     # 3.8+
    from typing import get_origin, get_args
except ImportError:                      # 3.7
    try:
        from typing import get_origin, get_args
    except ModuleNotFoundError:          # no typing-extensions
        def get_origin(tp):
            return getattr(tp, "__origin__", None)

        def get_args(tp):
            return getattr(tp, "__args__", ())

__all__ = ["Numeric", "Scalar", "Real", "ArrayLike", "Array1D", "ARRAY_TYPES",
           "NOTSET", "NOTSETTYPE", "T", "LazyType", "Iterable", "Mapping",
           "MutableMapping", "Generator", "is_container", "is_hashable",
           "is_iterable", "is_class", "is_function", "is_indexable_sequence",
           "get_origin", "get_args"]

Numeric = Union[int, float]
BoolOrInt = Union[int, bool]

Scalar = Numeric

Real = numbers.Real

ArrayType = Union[np.ndarray, list[float], tuple[float, ...]]

#: Concrete container types accepted as array-like input, for ``isinstance`` checks;
#: the runtime companion of the ``ArrayType`` alias. Deliberately excludes ``str`` /
#: ``bytes`` (which are sequences) and scalars.
ARRAY_TYPES: tuple[type, ...] = (list, tuple, np.ndarray)

@final
class NOTSETTYPE:
    """A type used as a sentinel for unspecified values."""

    def __copy__(self):
        return self

    def __deepcopy__(self, memo: Any):
        return self

    def __reduce__(self):
        return "NOTSET"

NOTSET = NOTSETTYPE()

T = TypeVar('T')

def is_container(obj: Any) -> bool:
    return hasattr(obj, '__contains__')

def is_hashable(obj: Any) -> bool:
    return hasattr(obj, '__hash__')

def is_iterable(obj: Any) -> bool:
    return hasattr(obj, '__iter__')

def is_class(obj: Any) -> bool:
    return inspect.isclass(obj)

def is_function(obj: Any) -> bool:
    return inspect.isfunction(obj)

def is_lambda(obj: Any) -> bool:
    return inspect.isfunction(obj) and obj.__name__ == "<lambda>"

def is_indexable_sequence(obj: Any) -> bool:
    """
    Return True if `obj` behaves like a sequence (supports iteration, indexing, and len())
    but is NOT a mapping, string, bytes, set, or generator.

    This will catch things like:
      - list, tuple
      - numpy.ndarray
      - custom sequence types implementing __iter__, __getitem__, and __len__

    And will exclude:
      - dict or other Mapping
      - str, bytes
      - set
      - generators, iterators without __len__ or __getitem__

    Parameters
    ----------
    obj : Any
        The object to test.

    Returns
    -------
    bool
        True if `obj` is a pure indexable sequence; False otherwise.
    """
    return (
        hasattr(obj, '__iter__')
        and hasattr(obj, '__getitem__')
        and hasattr(obj, '__len__')
        and not isinstance(obj, (str, bytes, Mapping))
    )

def generic_args(
    instance: object,
    generic_base: Optional[type[Any]] = None,
) -> Optional[list[type]]:
    """
    Return a list of concrete type arguments with which a generic base
    of ``instance`` was instantiated. Returns None if no arguments can be found.

    Parameters
    ----------
    instance : object
        The object whose generic type parameters are to be extracted.

    generic_base : Optional[Type[Any]]
        The unparameterized generic base class to search for. If not given,
        the function attempts to infer it from the instance's __orig_class__.

    Returns
    -------
    Optional[list[type]]
        A list of generic type arguments, or None if none are found.

    Examples
    --------
    >>> class Pair(Generic[T, U]): ...
    >>> p = Pair[int, str]()
    >>> generic_args(p)
    [<class 'int'>, <class 'str'>]

    >>> class MyPair(Pair[int, str]): ...
    >>> generic_args(MyPair())
    [<class 'int'>, <class 'str'>]

    >>> generic_args(Pair())
    None
    """
    oc = getattr(instance, "__orig_class__", None)

    if generic_base is None:
        generic_base = get_origin(oc) or instance.__class__

    if oc and get_origin(oc) is generic_base:
        args = get_args(oc)
        return list(args) if args else None

    for base in getattr(instance.__class__, "__orig_bases__", ()):
        if get_origin(base) is generic_base:
            args = get_args(base)
            return list(args) if args else None

    return None

class _GenericProtocol:
    """A private helper class to represent a generic protocol."""
    def __init__(self, origin, args):
        self.__origin__ = origin
        self.__args__ = args

    def __mro_entries__(self, bases):
        return (self.__origin__,)

    def __repr__(self):
        type_names = ', '.join(getattr(t, '__name__', str(t)) for t in self.__args__)
        return f"{self.__origin__.__name__}[{type_names}]"

    def __call__(self, *args, **kwargs):
        return self.__origin__(*args, **kwargs)

    def __hash__(self):
        return hash((self.__origin__, self.__args__))

    def __eq__(self, other):
        if isinstance(other, _GenericProtocol):
            return self.__origin__ == other.__origin__ and self.__args__ == other.__args__
        return NotImplemented

class GenericProtocolMixin:
    """A mixin to make a class a generic protocol."""
    @classmethod
    def __class_getitem__(cls, item: Any):
        """Makes the class generic, returning an object that `get_origin` and `get_args` understand."""
        args = (item,) if not isinstance(item, tuple) else item
        return _GenericProtocol(cls, args)

class ArrayLikeMeta(type):
    """Metaclass for the ArrayLike protocol to enable runtime isinstance()."""
    def __instancecheck__(cls, obj: Any) -> bool:
        """
        Implement the `isinstance(obj, ArrayLike)` check for the base type.
        This handles the non-generic case, checking only the structure.
        """
        if isinstance(obj, (str, bytes)):
            return False
        return hasattr(obj, '__array__') or isinstance(obj, Sequence) or np.isscalar(obj)

class ArrayLike(GenericProtocolMixin, metaclass=ArrayLikeMeta):
    """A protocol for objects that conform to the array-like interface.

    This type can be used for runtime structural checks and as a generic
    type hint.

    An object is considered array-like if it is a standard sequence
    (excluding strings and bytes), a NumPy array, or a scalar value.

    Examples
    --------
    >>> from typing import get_origin, get_args
    >>> get_origin(ArrayLike[float])
    <class 'ArrayLike'>
    >>> get_args(ArrayLike[float])
    (<class 'float'>,)
    """
    pass

class Array1DMeta(type):
    """Metaclass for the Array1D protocol."""
    def __instancecheck__(cls, obj: Any) -> bool:
        """Implement the `isinstance(obj, Array1D)` check for 1D structure."""
        # A valid 1D array must first be structurally array-like.
        if not isinstance(obj, ArrayLike):
            return False
        # Scalars are 0-dimensional, so they are not 1D arrays.
        if np.isscalar(obj):
            return False
        # Check the dimension.
        try:
            return np.ndim(obj) == 1
        except (TypeError, ValueError):
            # np.ndim can fail on some non-numerical sequences.
            return False

class Array1D(GenericProtocolMixin, metaclass=Array1DMeta):
    """A protocol for objects that conform to the 1D array-like interface.

    This type can be used for runtime structural checks for one-dimensional
    arrays and as a generic type hint.

    An object is considered a 1D array if it is array-like and has a
    single dimension (`np.ndim(obj) == 1`). Scalars are not considered
    1D arrays.
    """
    pass

class LazyTypeMeta(type):
    """Metaclass that overrides isinstance() for our dynamic types."""
    _resolved_cache: dict[str, type] = {}

    def __instancecheck__(cls, instance: Any) -> bool:
        fqn = cls._fully_qualified_name
        if fqn not in cls._resolved_cache:
            resolved_type = resolve_fully_qualified_name(fqn)
            cls._resolved_cache[fqn] = resolved_type

        resolved_type = cls._resolved_cache[fqn]
        return isinstance(instance, resolved_type)

# TODO: make class final and not initializable
class LazyType:
    """
    A class-based placeholder for a type that will be resolved lazily.
    """
    @classmethod
    @cache
    def __class_getitem__(cls, fqn: str) -> type:
        """
        Creates and caches a unique type that uses LazyTypeMeta.
        """
        return LazyTypeMeta(
            f"LazyType[{fqn}]",
            (),
            {"_fully_qualified_name": fqn}
        )

ArrayContainer = Union[tuple[ArrayLike, ...], list[ArrayLike], np.ndarray]
