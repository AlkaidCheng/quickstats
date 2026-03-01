from __future__ import annotations

from typing import Any, Optional, Union, List, Tuple

import ctypes

import cppyy
import cppyy.ll
import numpy as np

from quickstats.core.type_map import DTYPE_TO_CPP, DTYPE_TO_CTYPES, FORMAT_TO_CPP, FORMAT_TO_DTYPE

LowLevelView = Any

_STRING_KINDS = frozenset(("U", "O", "S"))

def _require_contiguous(arr: np.ndarray) -> np.ndarray:
    """Return a C-contiguous copy of *arr* if it is not already contiguous."""
    return arr if arr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(arr)


def _cpp_type_for_dtype(dtype: np.dtype) -> str:
    cpp_type = DTYPE_TO_CPP.get(dtype)
    if cpp_type is None:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    return cpp_type


def _cpp_type_for_typecode(typecode: str) -> str:
    cpp_type = FORMAT_TO_CPP.get(typecode)
    if cpp_type is None:
        raise ValueError(f"Unsupported typecode: {typecode!r}")
    return cpp_type


def _reject_string_dtype(arr: np.ndarray, fn: str) -> None:
    """Raise ``TypeError`` if *arr* holds string data.

    Parameters
    ----------
    arr : np.ndarray
        Array to check.
    fn : str
        Caller's name, used in the error message.

    Raises
    ------
    TypeError
        If *arr* has a string-like dtype (Unicode, object, or byte-string).
    """
    if arr.dtype.kind in _STRING_KINDS:
        raise TypeError(
            f"{fn}() requires a numeric array; got dtype {arr.dtype!r}. "
            "String arrays cannot be represented as a C pointer or LowLevelView. "
            "Convert to std::vector<std::string> with array_to_vec() instead."
        )


def _cpp_type_for_element(element: Any) -> str:
    """Infer the C++ type string for a ``std::vector`` from a sample element.

    Resolution order:

    1. Python built-in scalars (``bool`` checked before ``int`` because
       ``bool`` is a subclass of ``int``).
    2. NumPy scalar types, looked up via ``np.dtype(type(element))``.

    Parameters
    ----------
    element : Any
        A representative element from the list.

    Returns
    -------
    str
        A C++ type string accepted by cppyy (e.g. ``"int"``,
        ``"std::string"``).

    Raises
    ------
    TypeError
        If the element type cannot be mapped to any known C++ type.
    """
    # bool must precede int because bool is a subclass of int and
    # isinstance(True, int) is True.
    if isinstance(element, bool):
        return "bool"
    if isinstance(element, int):
        return "int"
    if isinstance(element, float):
        return "double"
    if isinstance(element, str):
        return "std::string"

    # Fall back to NumPy scalar types (e.g. np.int32, np.float64).
    try:
        dtype = np.dtype(type(element))
        cpp_type = DTYPE_TO_CPP.get(dtype)
        if cpp_type is not None:
            return cpp_type
    except TypeError:
        pass

    raise TypeError(
        f"list_to_vec() cannot infer a C++ type for element of type "
        f"{type(element).__name__!r}. Supported types are Python bool, int, "
        f"float, str, and NumPy scalar types."
    )    


def array_to_ptr(arr: np.ndarray) -> ctypes.POINTER:
    """Return a ctypes pointer to the underlying memory of a NumPy array.

    Parameters
    ----------
    arr : np.ndarray
        Input array of a supported numeric dtype.

    Returns
    -------
    ctypes.POINTER
        Pointer to the array's data buffer.

    Raises
    ------
    TypeError
        If *arr* has a string-like dtype.
    ValueError
        If *arr* has an unsupported numeric dtype.
    """
    _reject_string_dtype(arr, "array_to_ptr")
    arr = _require_contiguous(arr)
    ctype = DTYPE_TO_CTYPES.get(arr.dtype)
    if ctype is None:
        raise ValueError(f"Unsupported dtype: {arr.dtype!r}")
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


def array_to_view(arr: np.ndarray) -> LowLevelView:
    """Convert a NumPy array to a cppyy ``LowLevelView``.

    The view points directly into *arr*'s memory buffer (zero-copy).

    Parameters
    ----------
    arr : np.ndarray
        Input array of a supported numeric dtype.

    Returns
    -------
    cppyy.LowLevelView
        Typed pointer into the array's memory, shaped to ``(arr.size,)``.

    Raises
    ------
    TypeError
        If *arr* has a string-like dtype.
    ValueError
        If *arr* has an unsupported numeric dtype.

    Warnings
    --------
    The returned view is only valid while *arr* is alive and not resized.
    """
    _reject_string_dtype(arr, "array_to_view")
    arr = _require_contiguous(arr)
    cpp_type = _cpp_type_for_dtype(arr.dtype)
    view = cppyy.ll.cast[f"{cpp_type}*"](arr.ctypes.data)
    view.reshape((arr.size,))
    return view


def view_to_array(
    view: LowLevelView,
    size: int,
    shape: Optional[Tuple[int, ...]] = None,
    copy: bool = True,
) -> np.ndarray:
    """Convert a cppyy ``LowLevelView`` to a NumPy array.

    Parameters
    ----------
    view : cppyy.LowLevelView
        Low-level memory view returned by cppyy.
    size : int
        Number of elements to read from *view*.
    shape : tuple of int, optional
        If provided, reshape the resulting array to this shape.
        The total number of elements must match *size*.
    copy : bool, optional
        When ``True`` (default) return an independent copy of the data.
        When ``False`` return a writable alias into the C++ memory; the
        array is only valid while the underlying C++ object is alive and
        not reallocated.

    Returns
    -------
    np.ndarray
        Array containing the view's data.

    Raises
    ------
    ValueError
        If *view* has an unsupported typecode or *shape* is incompatible
        with *size*.
    """
    dtype = FORMAT_TO_DTYPE.get(view.typecode)
    if dtype is None:
        raise ValueError(f"Unsupported typecode: {view.typecode!r}")

    view.reshape((size,))
    arr = np.frombuffer(view, dtype=dtype, count=size)

    if shape is not None:
        arr = arr.reshape(shape)

    return arr.copy() if copy else arr
    

def array_to_vec(arr: np.ndarray) -> cppyy.gbl.std.vector:
    """Convert a 1-D NumPy array to a C++ ``std::vector`` (copy).

    Parameters
    ----------
    arr : np.ndarray
        1-D input array. Numeric dtypes are converted via a direct memory
        cast. Unicode (``dtype='<U...'``), byte-string (``dtype='|S...'``),
        and object arrays are converted element-wise to
        ``std::vector<std::string>``.

    Returns
    -------
    cppyy.gbl.std.vector
        A typed C++ vector containing a copy of *arr*'s data.

    Raises
    ------
    ValueError
        If *arr* is not 1-D or has an unsupported numeric dtype.
    TypeError
        If *arr* is an object array whose elements cannot be converted to
        ``std::string``.
    """
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1-D array; got shape {arr.shape}.")

														   
    if arr.dtype.kind in _STRING_KINDS:
        return cppyy.gbl.std.vector["std::string"](arr.tolist())

    arr = _require_contiguous(arr)
    cpp_type = _cpp_type_for_dtype(arr.dtype)
    view = cppyy.ll.cast[f"{cpp_type}*"](arr.ctypes.data)
    view.reshape((arr.size,))
    return cppyy.gbl.std.vector[cpp_type](view)

def vec_to_array(vec: cppyy.gbl.std.vector) -> np.ndarray:
    """Convert a C++ ``std::vector`` to a NumPy array (copy).

    Parameters
    ----------
    vec : cppyy.gbl.std.vector
        A cppyy-bound C++ vector instance. ``std::vector<bool>`` and
        ``std::vector<std::string>`` are supported alongside all numeric
        specialisations.

    Returns
    -------
    np.ndarray
        A NumPy array containing a copy of *vec*'s data.
        String vectors yield ``dtype=object``; bool vectors yield
        ``dtype=bool``; numeric vectors yield the matching NumPy dtype.
    """
    # std::vector<bool> is a bitfield specialisation: it has no .value_type
    # and no .data(). np.array() handles iteration correctly.
    if not hasattr(vec, "value_type"):
        return np.array(vec)

    if vec.value_type == "std::string":
        return np.array([str(v) for v in vec], dtype=object)

    # BUG: np.array(vec) failed for int8
    return np.array(vec.data())


def vec_to_view(vec: cppyy.gbl.std.vector) -> LowLevelView:
    """Return a writable ``LowLevelView`` into a C++ ``std::vector``'s buffer.

    Parameters
    ----------
    vec : cppyy.gbl.std.vector
        A cppyy-bound C++ vector of a numeric type.

    Returns
    -------
    cppyy.LowLevelView
        A zero-copy, writable view into *vec*'s internal contiguous buffer,
        shaped to ``(vec.size(),)``.

    Raises
    ------
    TypeError
        If *vec* is a ``std::vector<bool>`` (bitfield specialisation with no
        contiguous data pointer) or a ``std::vector<std::string>`` (elements
        are not a contiguous block of a single numeric type).

    Warnings
    --------
    The view is only valid while *vec* is alive and not resized or
    reallocated. Any mutation that triggers reallocation (e.g. ``push_back``
    beyond capacity) will silently invalidate the view, and accessing it
    afterwards causes undefined behaviour.
    """
    # std::vector<bool> is a bitfield and exposes no .data().
    if not hasattr(vec, "value_type"):
        return array_to_view(vec_to_array(vec))

    if vec.value_type == "std::string":
        raise TypeError(
            "vec_to_view() does not support std::vector<std::string>: string "
            "elements are not a contiguous block of a single numeric type."
        )

    view = vec.data()
    view.reshape((vec.size(),))
    return view


def view_to_vec(view: LowLevelView, size: int) -> cppyy.gbl.std.vector:
    """Convert a cppyy ``LowLevelView`` to a C++ ``std::vector`` (copy).

    Parameters
    ----------
    view : cppyy.LowLevelView
        Low-level memory view returned by cppyy.
    size : int
        Number of elements to copy into the vector.

    Returns
    -------
    cppyy.gbl.std.vector
        A new C++ vector containing a copy of the view's data.

    Raises
    ------
    ValueError
        If *view* has an unsupported typecode.
    """
    cpp_type = _cpp_type_for_typecode(view.typecode)
    view.reshape((size,))
    return cppyy.gbl.std.vector[cpp_type](view)


def list_to_vec(data: list[Any]) -> cppyy.gbl.std.vector:
    """Convert a Python list to a C++ ``std::vector``.

    cppyy infers the element type from the list contents. An empty list
    produces a ``std::vector<double>``.

    Note: np.uint32 and np.uint64 types will fail in cppyy version 1.x
    due to a bug from cppyy

    Parameters
    ----------
    data : list
        A (possibly empty) list whose elements have a uniform type.
        Supported element types are Python ``bool``, ``int``, ``float``,
        ``str``, and any NumPy scalar type (e.g. ``np.float32``).

    Raises
    ------
    TypeError
        If the element type of the first element cannot be mapped to a known
        C++ type, or if not all list elements share the same type.

    Examples
    --------
    >>> list_to_vec([1.0, 2.5, 3.7])
    <cppyy.gbl.std.vector<double> ...>
    >>> list_to_vec([np.float32(1.0), np.float32(2.0)])
    <cppyy.gbl.std.vector<float> ...>
    """
    if not data:
        return cppyy.gbl.std.vector["double"]()

    # Modern cppyy (>= ~2.x) can infer the vector type from the list directly.
    try:
        return cppyy.gbl.std.vector(data)
    except Exception:
        pass

    # Older cppyy requires an explicit type specifier: infer from first element.
    cpp_type = _cpp_type_for_element(data[0])

    try:
        return cppyy.gbl.std.vector[cpp_type](data)
    except Exception as exc:
        raise TypeError(
            f"list_to_vec() failed to construct std::vector<{cpp_type}> from "
            f"the provided list. Ensure all elements share the same type "
            f"({type(data[0]).__name__!r}). Original error: {exc}"
        ) from exc