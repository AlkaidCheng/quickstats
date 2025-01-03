from __future__ import annotations

from typing import Union, TypeVar, Generic
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike

T = TypeVar('T', bound=Real)

def validate_ranges(
    min_values: ArrayLike,
    max_values: ArrayLike,
    lbounds: Union[bool, ArrayLike] = True,
    rbounds: Union[bool, ArrayLike] = True,
    min_size: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Validate and standardize ranges with their inclusivity bounds.
    """
    min_values = np.asarray(min_values, dtype=float)
    max_values = np.asarray(max_values, dtype=float)

    if isinstance(lbounds, bool):
        lbounds = np.full_like(min_values, lbounds, dtype=bool)
    else:
        lbounds = np.asarray(lbounds, dtype=bool)

    if isinstance(rbounds, bool):
        rbounds = np.full_like(max_values, rbounds, dtype=bool)
    else:
        rbounds = np.asarray(rbounds, dtype=bool)

    if not (
        min_values.ndim == max_values.ndim ==
        lbounds.ndim == rbounds.ndim == 1
    ):
        raise ValueError("All input arrays must have the same size and be one-dimensional.")
    if len(min_values) < min_size:
        raise ValueError(f"All input arrays must have at least {min_size} elements.")
    if np.any(min_values > max_values):
        raise ValueError("Each min value must be less than or equal to its corresponding max value.")

    if np.any(np.isnan(min_values)) or np.any(np.isnan(max_values)):
        raise ValueError("Range values cannot be NaN.")

    return min_values, max_values, lbounds, rbounds


def sort_ranges(
    min_values: ArrayLike,
    max_values: ArrayLike,
    lbounds: Union[bool, ArrayLike] = True,
    rbounds: Union[bool, ArrayLike] = True,
    validate: bool = True,
    sort_by_max: bool = False,
    sort_by_bounds: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Sort ranges by `min_values` and optionally by `max_values`, `lbounds`, and `rbounds`.
    """
    if validate:
        min_values, max_values, lbounds, rbounds = validate_ranges(min_values, max_values, lbounds, rbounds)

    keys = [min_values]
    if sort_by_max:
        keys.append(max_values)
    if sort_by_bounds:
        keys.extend([lbounds, rbounds])

    sorted_indices = np.lexsort(tuple(reversed(keys)))

    return (
        min_values[sorted_indices],
        max_values[sorted_indices],
        lbounds[sorted_indices],
        rbounds[sorted_indices],
    )


def overlapped_ranges(
    min_values: ArrayLike,
    max_values: ArrayLike,
    lbounds: Union[bool, ArrayLike] = True,
    rbounds: Union[bool, ArrayLike] = True
) -> bool:
    """
    Check if any ranges overlap, considering inclusivity of bounds.
    """
    min_values, max_values, lbounds, rbounds = validate_ranges(min_values, max_values, lbounds, rbounds, min_size=2)

    if len(min_values) == 2:
        return _check_overlap(
            min_values[0], max_values[0], lbounds[0], rbounds[0],
            min_values[1], max_values[1], lbounds[1], rbounds[1]
        )

    min_values, max_values, lbounds, rbounds = sort_ranges(min_values, max_values, lbounds, rbounds, validate=False)

    diff = max_values[:-1] - min_values[1:]
    return np.any((diff > 0) | ((diff == 0) & rbounds[:-1] & lbounds[1:]))


def _check_overlap(
    min1: T, max1: T, lbound1: bool, rbound1: bool,
    min2: T, max2: T, lbound2: bool, rbound2: bool
) -> bool:
    """
    Check if two ranges overlap, considering inclusivity of bounds.
    """
    if max1 < min2:
        return False
    if max1 == min2:
        return rbound1 and lbound2
    if min1 > max2:
        return False
    if min1 == max2:
        return lbound1 and rbound2
    return True

def _get_indices(
    indices: Union[int, slice, Sequence[int], np.ndarray], size: int
) -> np.ndarray:
    """
    Handle indexing logic for both single and multiple indices.

    Parameters
    ----------
    indices : Union[int, slice, Sequence[int], np.ndarray]
        Indices to retrieve.
    size : int
        Size of the array.

    Returns
    -------
    np.ndarray
        Array of indices to retrieve.
    """
    if isinstance(indices, int):
        if indices < 0 or indices >= size:
            raise IndexError(f"Index {indices} is out of range for array of size {size}.")
        return np.array([indices])
    elif isinstance(indices, slice):
        return np.arange(size)[indices]
    elif isinstance(indices, (Sequence, np.ndarray)):
        indices = np.asarray(indices)
        if np.any(indices < 0) or np.any(indices >= size):
            raise IndexError("Some indices are out of range.")
        return indices
    else:
        raise TypeError("Indices must be an integer, slice, or sequence of integers.")


class Range:
    """
    A class representing a range with named attributes `min` and `max`,
    along with options to indicate whether the bounds are inclusive.

    Attributes
    ----------
    min : Real
        The lower bound of the range.
    max : Real
        The upper bound of the range.
    lbound : bool
        Indicates if the lower bound is inclusive. Defaults to True.
    rbound : bool
        Indicates if the upper bound is inclusive. Defaults to True.

    Raises
    ------
    ValueError
        If min is greater than max during initialization.
    """

    __slots__ = ('_min', '_max', '_lbound', '_rbound')

    def __init__(self, min: T, max: T, lbound: bool = True, rbound: bool = True) -> None:
        if min > max:
            raise ValueError("`min` must be less than or equal to `max`")
        self._min = min
        self._max = max
        self._lbound = lbound
        self._rbound = rbound

    @property
    def min(self) -> Real:
        """The lower bound of the range."""
        return self._min

    @property
    def max(self) -> Real:
        """The upper bound of the range."""
        return self._max

    @property
    def lbound(self) -> bool:
        """Whether the lower bound is inclusive."""
        return self._lbound

    @property
    def rbound(self) -> bool:
        """Whether the upper bound is inclusive."""
        return self._rbound

    def __getitem__(self, index: int) -> Real:
        """
        Access range values by index.

        Parameters
        ----------
        index : int
            The index to access (0 for min, 1 for max).

        Returns
        -------
        Real
            The value at the specified index.

        Raises
        ------
        IndexError
            If the index is out of range.
        """
        if index == 0:
            return self._min
        elif index == 1:
            return self._max
        raise IndexError("Range index out of range. Valid indices are 0 and 1.")

    def __len__(self) -> int:
        """
        Return the length of the range (always 2).

        Returns
        -------
        int
            The length of the range.
        """
        return 2

    def __iter__(self):
        """
        Allow unpacking of the range as a tuple (min, max).

        Returns
        -------
        iterator
            An iterator over (min, max).
        """
        return iter((self._min, self._max))

    def __eq__(self, other: object) -> bool:
        """
        Check equality with another Range.

        Parameters
        ----------
        other : object
            The object to compare.

        Returns
        -------
        bool
            True if the other object is a Range with the same min, max,
            lbound, and rbound.
        """
        if not isinstance(other, Range):
            return False
        return (
            self._min == other._min and
            self._max == other._max and
            self._lbound == other._lbound and
            self._rbound == other._rbound
        )

    def __repr__(self) -> str:
        """
        String representation of the Range.

        Returns
        -------
        str
            A string representation of the Range.
        """
        return f"{self.__class__.__name__}(min={self._min!r}, max={self._max!r}, lbound={self._lbound!r}, rbound={self._rbound!r})"

    def __contains__(self, value: Real) -> bool:
        """
        Check if a value is within the range, considering the inclusivity
        of the bounds.

        Parameters
        ----------
        value : Real
            The value to check.

        Returns
        -------
        bool
            True if the value is within the range, False otherwise.
        """
        if self._lbound and self._rbound:
            return self._min <= value <= self._max
        if self._lbound:
            return self._min <= value < self._max
        if self._rbound:
            return self._min < value <= self._max
        return self._min < value < self._max

    def overlap_with(self, other: Range, ignore_boundary: bool = False) -> bool:
        """
        Check whether this range overlaps with another range.

        Parameters
        ----------
        other : Range
            Another Range object to check for overlap.
        ignore_boundary : bool, optional
            If True, boundaries are ignored when checking for overlap.
            Defaults to False.

        Returns
        -------
        bool
            True if the ranges overlap, False otherwise.
        """
        if not isinstance(other, Range):
            raise TypeError("`other` must be an instance of Range")
        if ignore_boundary:
            return self._min < other._max and other._min < self._max
        return _check_overlap(
            self._min, self._max, self._lbound, self._rbound,
            other._min, other._max, other._lbound, other._rbound,
        )

class MultiRange:
    """
    A class to represent multiple ranges with inclusivity options for bounds.
    """

    def __init__(
        self,
        min_values: ArrayLike,
        max_values: ArrayLike,
        lbounds: Union[bool, ArrayLike] = True,
        rbounds: Union[bool, ArrayLike] = True,
    ):
        self.min_values, self.max_values, self.lbounds, self.rbounds = validate_ranges(
            min_values, max_values, lbounds, rbounds
        )

    def __len__(self) -> int:
        return len(self.min_values)

    def __getitem__(self, indices: Union[int, slice, Sequence[int], np.ndarray]) -> Union[Range, MultiRange]:
        """
        Access a range or a slice of ranges.

        Parameters
        ----------
        indices : Union[int, slice, Sequence[int], np.ndarray]
            Indices to access.

        Returns
        -------
        Union[Range, MultiRange]
            A `Range` object if a single index is requested, or a `MultiRange` for multiple indices.
        """
        indices = _get_indices(indices, len(self.min_values))
        if not len(indices):
            raise ValueError('`indices` can not be empty.')
        elif len(indices) == 1:
            idx = indices[0]
            return Range(
                self.min_values[idx],
                self.max_values[idx],
                self.lbounds[idx],
                self.rbounds[idx],
            )
        return MultiRange(
            self.min_values[indices],
            self.max_values[indices],
            self.lbounds[indices],
            self.rbounds[indices],
        )

    def __iter__(self) -> Iterable[Range]:
        """
        Make MultiRange iterable.

        Yields
        ------
        Range
            Each range as a `Range` object.
        """
        for i in range(len(self.min_values)):
            yield Range(
                self.min_values[i],
                self.max_values[i],
                self.lbounds[i],
                self.rbounds[i],
            )

    def __repr__(self) -> str:
        return (
            f"MultiRange("
            f"min_values={self.min_values}, max_values={self.max_values}, "
            f"lbounds={self.lbounds}, rbounds={self.rbounds})"
        )

    @classmethod
    def from_list(cls, ranges: Iterable[Union[Tuple, Range]]) -> MultiRange:
        """
        Create a MultiRange instance from an iterable of ranges.

        Parameters
        ----------
        ranges : Iterable[Union[Tuple, Range]]
            An iterable where each element can be a Range object, a 2-tuple, or a 4-tuple.

        Returns
        -------
        MultiRange
            A new MultiRange instance.
        """
        min_values, max_values, lbounds, rbounds = [], [], [], []

        for value in ranges:
            if isinstance(value, Range):
                min_values.append(value.min)
                max_values.append(value.max)
                lbounds.append(value.lbound)
                rbounds.append(value.rbound)
            elif isinstance(value, tuple):
                if len(value) == 2:
                    min_values.append(value[0])
                    max_values.append(value[1])
                    lbounds.append(True)
                    rbounds.append(True)
                elif len(value) == 4:
                    min_values.append(value[0])
                    max_values.append(value[1])
                    lbounds.append(value[2])
                    rbounds.append(value[3])
                else:
                    raise ValueError(f"Expected a 2-tuple or 4-tuple for range, but got: {value}")
            else:
                raise ValueError(f"Invalid range format: {value}")

        return cls(min_values, max_values, lbounds, rbounds)

    def to_list(self, orient: str = "tuple") -> List[Union[Tuple, Range]]:
        """
        Convert the MultiRange instance to a list.

        Parameters
        ----------
        orient : str, optional
            Specifies the format of the list entries. Can be either "tuple" or "range".
            Defaults to "tuple".

        Returns
        -------
        List[Union[Tuple, Range]]
            A list of ranges in the specified format.
        """
        if orient == "tuple":
            return [
                (self.min_values[i], self.max_values[i], self.lbounds[i], self.rbounds[i])
                for i in range(len(self.min_values))
            ]
        elif orient == "range":
            return [
                Range(self.min_values[i], self.max_values[i], self.lbounds[i], self.rbounds[i])
                for i in range(len(self.min_values))
            ]
        else:
            raise ValueError("Invalid orient value. Must be 'tuple' or 'range'.")

    def sort(self, sort_by_max: bool = False, sort_by_bounds: bool = False):
        """
        Sort ranges by `min_values` and optionally by `max_values`, `lbounds`, and `rbounds`.

        Parameters
        ----------
        sort_by_max : bool, optional
            Whether to sort by `max_values` in case of ties in `min_values`. Defaults to False.
        sort_by_bounds : bool, optional
            Whether to sort by `lbounds` and `rbounds` in case of further ties. Defaults to False.
        """
        self.min_values, self.max_values, self.lbounds, self.rbounds = sort_ranges(
            self.min_values, 
            self.max_values, 
            self.lbounds, 
            self.rbounds,
            validate=False
        )
        return self

    def select(self, indices: Union[int, slice, Sequence[int], np.ndarray]) -> Union[Range, MultiRange]:
        """
        Select specific ranges by indices.

        Parameters
        ----------
        indices : Union[int, Sequence[int]]
            An integer or sequence of integers representing the indices to select.

        Returns
        -------
        MultiRange
            A new MultiRange instance with the selected ranges.
        """
        return self[indices]

    def is_contiguous(
        self,
        ignore_boundary: bool = False,
        allow_double_boundary: bool = False,
    ) -> bool:
        """
        Check if ranges form a continuous sequence without gaps.
        
        A sequence of ranges is considered contiguous if:
        1. There are no gaps between ranges
        2. There are no overlaps between ranges
        3. A point where two ranges meet has compatible boundary conditions
           (depending on ignore_boundary and allow_double_boundary parameters)
        
        Parameters
        ----------
        ignore_boundary : bool, optional
            If True, skip checking boundary conditions between ranges.
            Defaults to False.
        allow_double_boundary : bool, optional
            If True, allows both bounds to be inclusive at meeting points.
            Ignored if ignore_boundary is True.
            Defaults to False.
        
        Returns
        -------
        bool
            True if ranges form a continuous sequence, False otherwise.
    
        Examples
        --------
        >>> mr = MultiRange([1, 3, 5], [2, 4, 6])  # Gaps between ranges
        >>> mr.is_contiguous()
        False
        
        >>> mr = MultiRange([1, 2, 3], [2, 3, 4])  # Contiguous ranges
        >>> mr.is_contiguous()
        True
        
        >>> mr = MultiRange([1, 2], [2, 3], [True, True], [True, True])
        >>> mr.is_contiguous()  # Double counting point 2
        False
        >>> mr.is_contiguous(allow_double_boundary=True)  # Allowing double boundary
        True
        >>> mr.is_contiguous(ignore_boundary=True)  # Ignoring boundary conditions
        True
        """
        if len(self) <= 1:
            return True
            
        min_values, max_values, lbounds, rbounds = sort_ranges(
            self.min_values, 
            self.max_values, 
            self.lbounds, 
            self.rbounds,
            validate=False
        )
        
        diff = min_values[1:] - max_values[:-1]
        
        if np.any(diff != 0):
            return False

        if not ignore_boundary:
            if allow_double_boundary:
                # At least one bound must be inclusive at meeting points
                boundary_valid = rbounds[:-1] | lbounds[1:]
            else:
                # Only one bound should be inclusive at meeting points
                boundary_valid = rbounds[:-1] ^ lbounds[1:]
    
            return np.all(boundary_valid)
            
        return True

class NamedRanges(MultiRange):
    """
    A class to represent multiple named ranges with inclusivity options for bounds.
    Inherits from MultiRange and adds the capability to associate ranges with unique names.
    """

    def __init__(
        self,
        names: ArrayLike,
        min_values: ArrayLike,
        max_values: ArrayLike,
        lbounds: Union[bool, ArrayLike] = True,
        rbounds: Union[bool, ArrayLike] = True,
    ):
        super().__init__(min_values, max_values, lbounds, rbounds)
        self.names = np.asarray(names, dtype=str)

        if len(self.names) != len(self.min_values):
            raise ValueError("Names array must have the same size as the ranges.")
        if len(set(self.names)) != len(self.names):
            raise ValueError("Names must be unique.")

        self._name_to_index = {name: idx for idx, name in enumerate(self.names)}
    
    def __iter__(self) -> Iterable[Tuple[str, Range]]:
        """
        Make NamedRanges iterable.
    
        Yields
        ------
        Tuple[str, Range]
            Each range as a tuple of (name, Range object).
        """
        for name, min_val, max_val, lbound, rbound in zip(
            self.names, self.min_values, self.max_values, self.lbounds, self.rbounds
        ):
            yield name, Range(min_val, max_val, lbound, rbound)

    def __getitem__(self, names: Union[str, Sequence[str], np.ndarray]) -> Union[Range, NamedRanges]:
        """
        Access a named range or a selection of named ranges.

        Parameters
        ----------
        names : Union[str, Sequence[str], np.ndarray]
            The name(s) of the range(s) to access.

        Returns
        -------
        Union[Range, NamedRanges]
            A `Range` object if a single name is requested, or a `NamedRanges` for multiple names.
        """
        if isinstance(names, str):
            names = [names]
        if not len(names):
            raise ValueError('`names` can not be empty.')
        indices = []
        for name in names:
            if name not in self._name_to_index:
                raise KeyError(f"Range with name '{name}' not found. Available names: {list(self._name_to_index.keys())}")
            indices.append(self._name_to_index[name])

        indices = np.asarray(indices)
        if len(indices) == 1:
            idx = indices[0]
            return Range(
                self.min_values[idx],
                self.max_values[idx],
                self.lbounds[idx],
                self.rbounds[idx],
            )
        return NamedRanges(
            self.names[indices],
            self.min_values[indices],
            self.max_values[indices],
            self.lbounds[indices],
            self.rbounds[indices],
        )

    def __repr__(self) -> str:
        """
        String representation of the NamedRanges object.

        Returns
        -------
        str
            A string representation of the NamedRanges object.
        """
        ranges = [
            f"{self.names[i]}: ({self.min_values[i]}, {self.max_values[i]}, "
            f"lbound={self.lbounds[i]}, rbound={self.rbounds[i]})"
            for i in range(len(self))
        ]
        return f"NamedRanges({', '.join(ranges)})"

    @classmethod
    def from_dict(cls, ranges_dict: Dict[str, Union[Tuple, Range]]) -> NamedRanges:
        """
        Create a NamedRanges instance from a dictionary.

        Parameters
        ----------
        ranges_dict : Dict[str, Union[Tuple, Range]]
            A dictionary where the keys are names of the ranges and the values
            are tuples or Range objects defining the range.

        Returns
        -------
        NamedRanges
            A new NamedRanges instance.
        """
        names = []
        min_values = []
        max_values = []
        lbounds = []
        rbounds = []

        for name, value in ranges_dict.items():
            if isinstance(value, Range):
                min_values.append(value.min)
                max_values.append(value.max)
                lbounds.append(value.lbound)
                rbounds.append(value.rbound)
            elif isinstance(value, tuple):
                if len(value) == 2:
                    min_values.append(value[0])
                    max_values.append(value[1])
                    lbounds.append(True)
                    rbounds.append(True)
                elif len(value) == 4:
                    min_values.append(value[0])
                    max_values.append(value[1])
                    lbounds.append(value[2])
                    rbounds.append(value[3])
                else:
                    raise ValueError(f"Invalid tuple format for range: {value}")
            else:
                raise ValueError(f"Invalid range format for {name}: {value}")

            names.append(name)

        return cls(names, min_values, max_values, lbounds, rbounds)

    def to_dict(self, orient: str = "tuple") -> Dict[str, Union[Tuple, Range]]:
        """
        Convert the NamedRanges instance to a dictionary.
    
        Parameters
        ----------
        orient : str, optional
            Specifies the format of the dictionary values. Can be either "tuple" or "range".
            Defaults to "tuple".
    
        Returns
        -------
        Dict[str, Union[Tuple, Range]]
            A dictionary of ranges in the specified format.
        """
        if orient not in {"tuple", "range"}:
            raise ValueError("Invalid orient value. Must be 'tuple' or 'range'.")
    
        if orient == "tuple":
            return {
                name: (min_val, max_val, lbound, rbound)
                for name, min_val, max_val, lbound, rbound in zip(
                    self.names, self.min_values, self.max_values, self.lbounds, self.rbounds
                )
            }
        elif orient == "range":
            return {
                name: Range(min_val, max_val, lbound, rbound)
                for name, min_val, max_val, lbound, rbound in zip(
                    self.names, self.min_values, self.max_values, self.lbounds, self.rbounds
                )
            }

    def select(self, names: Union[str, Sequence[str], np.ndarray]) -> NamedRanges:
        """
        Select specific ranges by names.

        Parameters
        ----------
        names : Union[str, Sequence[str]]
            A string (comma-delimited) or sequence of strings representing the names to select.

        Returns
        -------
        NamedRanges
            A new NamedRanges instance with the selected ranges.
        """
        names = np.asarray(names)
        if len(np.unique(names)) != len(names):
            raise ValueError("Duplicate names are not allowed in select.")
        return self.__getitem__(names)