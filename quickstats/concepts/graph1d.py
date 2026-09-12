"""A function sampled at points, y = f(x), with optional errors on x and y."""
from __future__ import annotations

from typing import TypeAlias

import numpy as np

from quickstats.core.typing import ArrayLike
from quickstats.maths.interpolation import InterpolationMethod, Interpolator, interpolate_1d
from quickstats.maths.masking import MaskCondition, get_mask

__all__ = ["Graph1D", "ErrorInput", "Errors", "Points", "regularize_errors", "select_errors"]

#: Errors as given: none, one symmetric error for every point, an array of
#: symmetric errors, a ``(low, high)`` pair of arrays, or a ``2 x n`` array.
ErrorInput: TypeAlias = float | ArrayLike | tuple[ArrayLike, ArrayLike] | None
#: Errors as kept: a ``(low, high)`` pair of arrays, or none.
Errors: TypeAlias = tuple[np.ndarray, np.ndarray] | None
#: A selection of the points: the parameters, the values and the errors on each.
Points: TypeAlias = tuple[np.ndarray, np.ndarray, Errors, Errors]
#: An index or boolean selection of the points.
Selection: TypeAlias = slice | ArrayLike


def select_errors(errors: Errors, selection: Selection) -> Errors:
    """Return the entries of a ``(low, high)`` error pair picked by an index
    or boolean selection, as new arrays; None for no errors."""
    if errors is None:
        return None
    return _pick(errors[0], selection), _pick(errors[1], selection)


def _pick(values: np.ndarray, selection: Selection) -> np.ndarray:
    """The entries of `values` picked by a selection, as an array that does
    not share memory with `values`."""
    picked = values[selection]
    return picked.copy() if isinstance(selection, slice) else picked


def regularize_errors(
    errors: ErrorInput,
    size: int | None = None,
    name: str | None = None,
) -> Errors:
    """Return errors as a ``(low, high)`` pair of float arrays.

    Parameters
    ----------
    errors : ErrorInput
        None, a number (one symmetric error for every point), an array of
        symmetric errors, a ``(low, high)`` pair of numbers or of arrays,
        or a ``2 x n`` array of low and high errors.
    size : int, optional
        The number of points. Required to spread a number over them;
        checked against the length of arrays when given.
    name : str, optional
        What the errors are called in an error message, ``'errors'`` by
        default.

    Returns
    -------
    Errors
        The ``(low, high)`` pair, or None for none.

    Raises
    ------
    ValueError
        If the low and high errors are not both numbers or both
        one-dimensional arrays of the same length, a number comes without
        `size`, arrays do not have `size` entries, or an error is negative
        or not finite.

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
                             "the number of points to spread them over")
        low, high = np.full(size, low), np.full(size, high)
    else:
        if low.size != high.size:
            raise ValueError(f"the low and high {name} differ in length, {low.size} and {high.size}")
        if size is not None and low.size != size:
            raise ValueError(f"{name} must have one entry per point ({size}), got {low.size}")
        low, high = low.copy(), high.copy()
    for part in (low, high):
        if not np.all(np.isfinite(part)):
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


class Graph1D:
    """A function sampled at points, y = f(x), with optional errors.

    The points are kept sorted by `x`, the parameter, which must be finite
    and without duplicates; `y` is the value of the function at each point.
    Errors on either coordinate are optional and kept as a ``(low, high)``
    pair, whether given symmetric or not. A mask blinds a set of points:
    their values and errors read as `masked_fill` through `y` and `yerr`
    while `y_raw` and `yerr_raw` keep the data.

    Parameters
    ----------
    x : array-like
        The parameter at each point, one-dimensional, finite, no duplicates.
        The points are sorted by it.
    y : array-like
        The value at each point, of the shape of `x`.
    xerr, yerr : ErrorInput, optional
        The errors on `x` and `y`: a number or an array of symmetric errors,
        a ``(low, high)`` pair of arrays, or a ``2 x n`` array. None for no
        errors.
    masked_fill : float, optional
        What a masked point reads as; :attr:`MASKED_FILL` by default.

    Raises
    ------
    ValueError
        If the shapes disagree, `x` is not finite or has duplicates, or an
        error is negative or not finite.

    Examples
    --------
    >>> graph = Graph1D([3, 1, 2], [30, 10, 20], yerr=1.0)
    >>> graph.x
    array([1., 2., 3.])
    >>> graph.interpolate(2.5)
    array([25.])
    >>> graph.mask([1.5, 3.5])
    >>> graph.y
    array([10., nan, nan])
    """

    #: The default value a masked point reads as through `y` and `yerr`.
    MASKED_FILL: float = np.nan

    def __init__(
        self,
        x: ArrayLike,
        y: ArrayLike,
        xerr: ErrorInput = None,
        yerr: ErrorInput = None,
        *,
        masked_fill: float | None = None,
    ) -> None:
        x = np.array(x, dtype=float)
        y = np.array(y, dtype=float)
        if x.ndim != 1:
            raise ValueError(f"x must be one-dimensional, got shape {x.shape}")
        if y.shape != x.shape:
            raise ValueError(f"y must have the shape of x, {x.shape}, got {y.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("x must be finite")
        xerr = regularize_errors(xerr, x.size, "xerr")
        yerr = regularize_errors(yerr, x.size, "yerr")
        steps = np.diff(x)
        if np.any(steps < 0):
            # the arrays were copied above and by regularize_errors, so the
            # reordering is the only extra pass, taken for unsorted input only
            order = np.argsort(x, kind="stable")
            x, y = x[order], y[order]
            xerr = None if xerr is None else (xerr[0][order], xerr[1][order])
            yerr = None if yerr is None else (yerr[0][order], yerr[1][order])
            steps = np.diff(x)
        if np.any(steps == 0):
            raise ValueError("x must not have duplicates")
        self._init_normalized(x, y, xerr, yerr, None,
                              self.MASKED_FILL if masked_fill is None else float(masked_fill))

    def _init_normalized(
        self,
        x: np.ndarray,
        y: np.ndarray,
        xerr: Errors,
        yerr: Errors,
        masked: np.ndarray | None,
        masked_fill: float,
    ) -> None:
        """Take ownership of arrays already normalised: sorted, validated,
        not shared with anyone else."""
        self._x = x
        self._y = y
        self._xerr = xerr
        self._yerr = yerr
        self._masked = masked
        #: The value a masked point reads as through `y` and `yerr`.
        self.masked_fill: float = masked_fill

    @classmethod
    def _from_normalized(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        xerr: Errors,
        yerr: Errors,
        masked: np.ndarray | None,
        masked_fill: float,
    ) -> Graph1D:
        """A graph over arrays already normalised, skipping the constructor's
        copies and checks; the arrays must not be shared with anyone else."""
        graph = cls.__new__(cls)
        graph._init_normalized(x, y, xerr, yerr, masked, masked_fill)
        return graph

    # ------------------------------------------------------------------ data

    @property
    def x(self) -> np.ndarray:
        """A copy of the parameter at each point, sorted."""
        return self._x.copy()

    @property
    def y(self) -> np.ndarray:
        """A copy of the values, the masked points reading as `masked_fill`."""
        return self._blind(self._y.copy())

    @property
    def y_raw(self) -> np.ndarray:
        """A copy of the values, the mask ignored."""
        return self._y.copy()

    @property
    def xerr(self) -> Errors:
        """A copy of the ``(low, high)`` errors on `x`, or None."""
        return self._copy_errors(self._xerr)

    @property
    def yerr(self) -> Errors:
        """A copy of the ``(low, high)`` errors on `y`, the masked points
        reading as `masked_fill`, or None."""
        if self._yerr is None:
            return None
        return self._blind(self._yerr[0].copy()), self._blind(self._yerr[1].copy())

    @property
    def yerr_raw(self) -> Errors:
        """A copy of the ``(low, high)`` errors on `y`, the mask ignored, or None."""
        return self._copy_errors(self._yerr)

    @property
    def size(self) -> int:
        """The number of points."""
        return self._x.size

    def __len__(self) -> int:
        return self.size

    @property
    def has_xerr(self) -> bool:
        """Whether the points carry errors on `x`."""
        return self._xerr is not None

    @property
    def has_yerr(self) -> bool:
        """Whether the points carry errors on `y`."""
        return self._yerr is not None

    @property
    def x_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The ``(x - low, x + high)`` extent of the points; `x` twice without errors."""
        return self._bounds(self._x, self._xerr)

    @property
    def y_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The ``(y - low, y + high)`` band of the values, the masked points
        reading as `masked_fill`; `y` twice without errors."""
        return self.band()

    def take(self, selection: Selection = slice(None), *, raw: bool = False) -> Points:
        """Return ``(x, y, xerr, yerr)`` over a selection of the points.

        Parameters
        ----------
        selection : slice or array-like, default all
            An index or boolean selection of the points.
        raw : bool, default False
            Read the values and errors as given; otherwise the masked
            points read as `masked_fill`, as `y` and `yerr` do.

        Returns
        -------
        Points
            New arrays; the errors as ``(low, high)`` pairs, or None.
        """
        x = _pick(self._x, selection)
        y = _pick(self._y, selection)
        xerr = select_errors(self._xerr, selection)
        yerr = select_errors(self._yerr, selection)
        if not raw and self._masked is not None:
            masked = self._masked[selection]
            y[masked] = self.masked_fill
            if yerr is not None:
                yerr[0][masked] = self.masked_fill
                yerr[1][masked] = self.masked_fill
        return x, y, xerr, yerr

    def band(self, selection: Selection = slice(None), *, raw: bool = False
             ) -> tuple[np.ndarray, np.ndarray]:
        """Return the ``(y - low, y + high)`` band of the values over a
        selection of the points, the values twice without errors. The
        masked points read as `masked_fill` on both sides unless `raw`."""
        _, y, _, yerr = self.take(selection, raw=True)
        low, high = self._bounds(y, yerr)
        if not raw and self._masked is not None:
            masked = self._masked[selection]
            low[masked] = self.masked_fill
            high[masked] = self.masked_fill
        return low, high

    # ------------------------------------------------------------------ mask

    def mask(self, condition: MaskCondition) -> None:
        """Blind the points selected by a condition, replacing any mask.

        Parameters
        ----------
        condition : MaskCondition
            A ``[min, max]`` range of `x` masking the points strictly inside
            it, a predicate ``f(x, y)`` returning a boolean mask over the
            points, or the boolean mask itself (see
            :func:`~quickstats.maths.masking.get_mask`).
        """
        self._masked = get_mask(self._x, condition, self._y)

    def unmask(self) -> None:
        """Remove the mask; the data are untouched."""
        self._masked = None

    def is_masked(self) -> bool:
        """Whether a mask applies, even one masking no point."""
        return self._masked is not None

    @property
    def masked(self) -> np.ndarray:
        """The boolean mask of the blinded points, all False without a mask."""
        if self._masked is None:
            return np.zeros(self._x.shape, dtype=bool)
        return self._masked.copy()

    @property
    def visible(self) -> np.ndarray:
        """The boolean mask of the points not blinded."""
        if self._masked is None:
            return np.ones(self._x.shape, dtype=bool)
        return ~self._masked

    @property
    def fully_masked(self) -> bool:
        """Whether every point is masked; False without a mask."""
        return self._masked is not None and bool(self._masked.all())

    def runs(self, masked: bool = False) -> list[slice]:
        """Return the slices of the contiguous runs of visible points, or of
        masked points with `masked`, in order of `x`."""
        if self._masked is None:
            return [] if masked else [slice(0, self.size)]
        flags = self._masked if masked else ~self._masked
        boundaries = np.flatnonzero(np.diff(np.concatenate(([False], flags, [False]))))
        return [slice(int(start), int(stop)) for start, stop in zip(boundaries[::2], boundaries[1::2])]

    # ------------------------------------------------------------- selection

    def select(self, selection: Selection) -> Graph1D:
        """Return the points picked by an index or boolean selection as a new
        graph, with their errors, their mask and the masked fill. The points
        keep their order, so the selection needs no sorting or checking."""
        if isinstance(selection, slice):
            if selection.step is not None and selection.step < 0:
                raise ValueError("a selection must keep the order of the points")
            def take(values: np.ndarray) -> np.ndarray:
                return values[selection].copy()
        else:
            index = np.asarray(selection)
            if index.dtype != bool and index.size > 1 and np.any(np.diff(index) <= 0):
                raise ValueError("a selection must keep the order of the points, "
                                 "increasing without repeats")
            def take(values: np.ndarray) -> np.ndarray:
                return values[index]
        return self._from_normalized(
            take(self._x), take(self._y),
            None if self._xerr is None else (take(self._xerr[0]), take(self._xerr[1])),
            None if self._yerr is None else (take(self._yerr[0]), take(self._yerr[1])),
            None if self._masked is None else take(self._masked),
            self.masked_fill,
        )

    def __getitem__(self, selection: Selection) -> Graph1D:
        return self.select(selection)

    # --------------------------------------------------------- interpolation

    def interpolate(
        self,
        x_new: ArrayLike,
        method: InterpolationMethod | str | Interpolator = InterpolationMethod.LINEAR,
        *,
        respect_mask: bool = True,
    ) -> np.ndarray:
        """Return the values at new parameters, interpolated between the points.

        Parameters
        ----------
        x_new : array-like
            The parameters to evaluate at.
        method : InterpolationMethod, str or Interpolator, default LINEAR
            A :class:`~quickstats.maths.interpolation.InterpolationMethod`
            or its name (``'linear'``, ``'nearest'``, ``'previous'``,
            ``'next'``, ``'cubic'``), or a callable ``f(x_new, x, y)``.
            Outside the sampled range the named strategies hold the value
            of the nearest end point.
        respect_mask : bool, default True
            Treat the masked points as absent, interpolating between the
            visible points only, as a selection of them would; otherwise
            interpolate the raw data, the mask ignored.

        Returns
        -------
        np.ndarray
            The values at `x_new`, as one array even for a single parameter.

        Raises
        ------
        ValueError
            If fewer than two points take part.
        """
        points = self._points_for_interpolation(respect_mask)
        return interpolate_1d(x_new, points._x, points._y, method)

    def interpolate_bounds(
        self,
        x_new: ArrayLike,
        method: InterpolationMethod | str | Interpolator = InterpolationMethod.LINEAR,
        *,
        respect_mask: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the ``(low, high)`` band of the values at new parameters,
        each bound interpolated as :meth:`interpolate` does, over the
        visible points with `respect_mask` or over the raw data without."""
        points = self._points_for_interpolation(respect_mask)
        low, high = points._bounds(points._y, points._yerr)
        return interpolate_1d(x_new, points._x, low, method), interpolate_1d(x_new, points._x, high, method)

    def _points_for_interpolation(self, respect_mask: bool) -> Graph1D:
        """The graph interpolation runs over: the visible points alone when
        the mask is respected, else this graph with its raw data. The
        visible points are indexed once, without copies or checks."""
        if not respect_mask or self._masked is None or not self._masked.any():
            return self
        return self.select(~self._masked)

    # ------------------------------------------------------------------ misc

    def copy(self) -> Graph1D:
        """Return an independent copy, mask and masked fill included."""
        return self._from_normalized(
            self._x.copy(), self._y.copy(),
            self._copy_errors(self._xerr), self._copy_errors(self._yerr),
            None if self._masked is None else self._masked.copy(),
            self.masked_fill,
        )

    def __repr__(self) -> str:
        parts = [f"size={self.size}", f"xerr={self.has_xerr}", f"yerr={self.has_yerr}"]
        if self.is_masked():
            parts.append(f"masked={int(self._masked.sum())}")
        return f"{type(self).__name__}({', '.join(parts)})"

    # --------------------------------------------------------------- helpers

    def _blind(self, values: np.ndarray) -> np.ndarray:
        """Write the masked fill over the masked entries of `values`, in place."""
        if self._masked is not None:
            values[self._masked] = self.masked_fill
        return values

    @staticmethod
    def _bounds(center: np.ndarray, errors: Errors) -> tuple[np.ndarray, np.ndarray]:
        """New arrays of the center minus the low and plus the high errors."""
        if errors is None:
            return center.copy(), center.copy()
        return center - errors[0], center + errors[1]

    @staticmethod
    def _copy_errors(errors: Errors) -> Errors:
        if errors is None:
            return None
        return errors[0].copy(), errors[1].copy()

