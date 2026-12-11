"""Boolean masks over a set of points from a condition."""
from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

import numpy as np

from quickstats.core.typing import ArrayLike

__all__ = ["MaskCondition", "Selection", "get_mask", "get_runs", "select_entries"]

#: A mask condition: a ``(xmin, xmax)`` or ``(xmin, xmax, ymin, ymax)`` range
#: masking the points strictly inside it, a predicate ``f(x)`` or ``f(x, y)``
#: returning a boolean array over the points, or the boolean mask itself.
MaskCondition: TypeAlias = ArrayLike | Callable[..., ArrayLike]
#: An index or boolean selection of a set of points.
Selection: TypeAlias = slice | ArrayLike


def get_mask(
    x: ArrayLike,
    condition: MaskCondition,
    y: ArrayLike | None = None,
) -> np.ndarray:
    """Return the boolean mask a condition selects over a set of points.

    Parameters
    ----------
    x : array-like
        The first coordinate of the points, one-dimensional.
    condition : MaskCondition
        A ``(xmin, xmax)`` range masking the points with `x` strictly
        inside it, a ``(xmin, xmax, ymin, ymax)`` range masking the points
        with `x` and `y` strictly inside it, a predicate ``f(x)`` or
        ``f(x, y)`` returning a boolean array over the points, or the
        boolean mask itself.
    y : array-like, optional
        The second coordinate of the points, of the shape of `x`; needed
        for a four-bound range and passed to a predicate when given.

    Returns
    -------
    np.ndarray
        The boolean mask, of the shape of `x`.

    Raises
    ------
    ValueError
        If `y` does not match `x`, a range has neither two nor four
        bounds, a four-bound range comes without `y`, or the mask returned
        or given does not have the shape of `x`.
    TypeError
        If `condition` is neither a range, a predicate nor a boolean array.

    Examples
    --------
    >>> x = np.array([1.0, 2.0, 3.0, 4.0])
    >>> get_mask(x, (1.5, 3.5))
    array([False,  True,  True, False])
    >>> get_mask(x, lambda x: x > 3)
    array([False, False, False,  True])
    >>> get_mask(x, [True, False, False, True])
    array([ True, False, False,  True])
    """
    x = np.asarray(x)
    if y is not None:
        y = np.asarray(y)
        if y.shape != x.shape:
            raise ValueError(f"y must have the shape of x, {x.shape}, got {y.shape}")
    if callable(condition):
        mask = np.asarray(condition(x) if y is None else condition(x, y))
    else:
        mask = _mask_from_array(x, y, np.asarray(condition))
    if mask.dtype != bool or mask.shape != x.shape:
        raise ValueError(f"the mask must be boolean and have the shape of x, {x.shape}, "
                         f"got {mask.dtype} of shape {mask.shape}")
    return mask


def _mask_from_array(x: np.ndarray, y: np.ndarray | None, condition: np.ndarray) -> np.ndarray:
    """The mask of a range of two or four bounds, or the boolean mask itself."""
    if condition.dtype == bool:
        return condition
    if not np.issubdtype(condition.dtype, np.number):
        raise TypeError(f"invalid mask condition: {condition!r}")
    if condition.shape == (2,):
        xmin, xmax = condition
        return (x > xmin) & (x < xmax)
    if condition.shape == (4,):
        if y is None:
            raise ValueError("a (xmin, xmax, ymin, ymax) range needs y")
        xmin, xmax, ymin, ymax = condition
        return (x > xmin) & (x < xmax) & (y > ymin) & (y < ymax)
    raise ValueError("a range condition must be (xmin, xmax) or (xmin, xmax, ymin, ymax), "
                     f"got shape {condition.shape}")


def get_runs(mask: ArrayLike) -> list[slice]:
    """Return the slices of the contiguous runs of True in a boolean mask.

    Parameters
    ----------
    mask : array-like of bool
        The flags, one per point.

    Returns
    -------
    list[slice]
        One slice per run, in order; empty when nothing is flagged.

    Examples
    --------
    >>> get_runs([False, True, True, False, True])
    [slice(1, 3, None), slice(4, 5, None)]
    """
    flags = np.asarray(mask, dtype=bool)
    boundaries = np.flatnonzero(np.diff(np.concatenate(([False], flags, [False]))))
    return [slice(int(start), int(stop)) for start, stop in zip(boundaries[::2], boundaries[1::2])]


def select_entries(values: np.ndarray, selection: Selection) -> np.ndarray:
    """Return the entries of an array picked by an index or boolean selection
    as an array that shares no memory with it."""
    if isinstance(selection, slice):
        return values[selection].copy()
    index = np.asarray(selection)
    if index.size == 0:
        # an empty list converts to floats, which NumPy refuses as an index
        index = index.astype(np.intp)
    return values[index]
