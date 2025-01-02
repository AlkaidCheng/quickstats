from typing import Any

class Range:
    """
    A class representing a range with named attributes `min` and `max`,
    along with options to indicate whether the bounds are inclusive.

    Attributes
    ----------
    min : Any
        The lower bound of the range.
    max : Any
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

    def __init__(self, min: Any, max: Any, lbound: bool = True, rbound: bool = True) -> None:
        if min > max:
            raise ValueError("`min` must be less than or equal to `max`")
        self._min = min
        self._max = max
        self._lbound = lbound
        self._rbound = rbound

    @property
    def min(self) -> Any:
        """The lower bound of the range."""
        return self._min

    @property
    def max(self) -> Any:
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

    def __getitem__(self, index: int) -> Any:
        """
        Access range values by index.

        Parameters
        ----------
        index : int
            The index to access (0 for min, 1 for max).

        Returns
        -------
        Any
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
        else:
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
        return (
            f"{self.__class__.__name__}(min={self._min!r}, max={self._max!r}, "
            f"lbound={self._lbound!r}, rbound={self._rbound!r})"
        )

    def __contains__(self, item: Any) -> bool:
        """
        Check if an item is within the range, considering the inclusivity
        of the bounds.

        Parameters
        ----------
        item : Any
            The item to check.

        Returns
        -------
        bool
            True if the item is within the range, False otherwise.
        """
        if self._lbound and self._rbound:
            return self._min <= item <= self._max
        elif self._lbound:
            return self._min <= item < self._max
        elif self._rbound:
            return self._min < item <= self._max
        else:
            return self._min < item < self._max