"""Errors on a set of values, kept as a (low, high) pair of arrays."""
from __future__ import annotations

from typing import TypeAlias

import numpy as np

from quickstats.core.typing import ArrayLike
from .masking import Selection, select_entries

__all__ = ["ErrorInput", "Errors", "bounds_to_errors", "regularize_errors", "select_errors"]

#: Errors as given: none, one symmetric error for every value, an array of
#: symmetric errors, a ``(low, high)`` pair of arrays, or a ``2 x n`` array.
ErrorInput: TypeAlias = float | ArrayLike | tuple[ArrayLike, ArrayLike] | None
#: Errors as kept: a ``(low, high)`` pair of arrays, or none.
Errors: TypeAlias = tuple[np.ndarray, np.ndarray] | None


def regularize_errors(
    errors: ErrorInput,
    size: int | None = None,
    name: str | None = None,
    *,
    finite: bool = True,
) -> Errors:
    """Return errors as a ``(low, high)`` pair of float arrays.

    Parameters
    ----------
    errors : ErrorInput
        None, a number (one symmetric error for every value), an array of
        symmetric errors, a ``(low, high)`` pair of numbers or of arrays,
        or a ``2 x n`` array of low and high errors.
    size : int, optional
        The number of values. Required to spread a number over them;
        checked against the length of arrays when given.
    name : str, optional
        What the errors are called in an error message, ``'errors'`` by
        default.
    finite : bool, default True
        Refuse an error that is not finite. Values that carry NaN or
        infinite errors, such as the ratio of two histograms over an
        empty bin, pass with ``finite=False``.

    Returns
    -------
    Errors
        The ``(low, high)`` pair, or None for none.

    Raises
    ------
    ValueError
        If the low and high errors are not both numbers or both
        one-dimensional arrays of the same length, a number comes without
        `size`, arrays do not have `size` entries, an error is negative,
        or an error is not finite while `finite` is set.

    Examples
    --------
    >>> regularize_errors(0.5, size=2)
    (array([0.5, 0.5]), array([0.5, 0.5]))
    >>> regularize_errors(([1, 2], [3, 4]))
    (array([1., 2.]), array([3., 4.]))
    """
    name = name or "errors"
    if errors is None:
        return None
    low, high = _split_errors(errors, name)
    if low.ndim > 1 or high.ndim > 1:
        raise ValueError(f"the low and high {name} must be numbers or one-dimensional arrays, "
                         f"got shapes {low.shape} and {high.shape}")
    if low.ndim != high.ndim:
        raise ValueError(f"the low and high {name} must both be numbers or both be arrays, "
                         f"got shapes {low.shape} and {high.shape}")
    if low.ndim == 0:
        if size is None:
            raise ValueError(f"{name} given as numbers need the size option, "
                             "the number of values to spread them over")
        low, high = np.full(size, low), np.full(size, high)
    else:
        if low.size != high.size:
            raise ValueError(f"the low and high {name} differ in length, {low.size} and {high.size}")
        if size is not None and low.size != size:
            raise ValueError(f"{name} must have one entry per value ({size}), got {low.size}")
        low, high = low.copy(), high.copy()
    for part in (low, high):
        if finite and not np.all(np.isfinite(part)):
            raise ValueError(f"{name} must be finite")
        if np.any(part < 0):
            raise ValueError(f"{name} must be non-negative")
    return low, high


def _split_errors(errors: ErrorInput, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The low and high errors of an error input, as float arrays of the
    dimension they were given in."""
    if isinstance(errors, tuple):
        if len(errors) != 2:
            raise ValueError(f"{name} given as a tuple must be a (low, high) pair, got {len(errors)} entries")
        return np.asarray(errors[0], dtype=float), np.asarray(errors[1], dtype=float)
    try:
        values = np.asarray(errors, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number, an array of numbers, a (low, high) pair "
                         f"or a 2 x n array, got {errors!r}") from error
    if values.ndim == 2 and values.shape[0] == 2:
        return values[0], values[1]
    return values, values


def bounds_to_errors(
    values: ArrayLike,
    low: ArrayLike | None,
    high: ArrayLike | None,
    name: str | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the ``(low, high)`` error offsets of bounds around values.

    Parameters
    ----------
    values : array-like
        The values the bounds enclose.
    low, high : array-like, optional
        The positions of the lower and upper bound at each value; both or
        neither.
    name : str, optional
        What the values are called in an error message, ``'values'`` by
        default.

    Returns
    -------
    tuple[np.ndarray, np.ndarray] or None
        ``(values - low, high - values)``, or None for no bounds. A bound
        past its value gives a negative offset, which
        :func:`regularize_errors` refuses.

    Raises
    ------
    ValueError
        If only one bound of the pair is given.

    Examples
    --------
    >>> bounds_to_errors([1.0, 2.0], [0.5, 1.0], [1.5, 3.0])
    (array([0.5, 1. ]), array([0.5, 1. ]))
    """
    if low is None and high is None:
        return None
    if low is None or high is None:
        raise ValueError(f"the {name or 'values'} bounds must be given as a pair, low and high")
    values = np.asarray(values, dtype=float)
    return values - np.asarray(low, dtype=float), np.asarray(high, dtype=float) - values


def select_errors(errors: Errors, selection: Selection) -> Errors:
    """Return the entries of a ``(low, high)`` error pair picked by an index
    or boolean selection, as new arrays; None for no errors."""
    if errors is None:
        return None
    return select_entries(errors[0], selection), select_entries(errors[1], selection)
