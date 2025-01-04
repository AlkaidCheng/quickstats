from typing import Any, Optional, Callable, List, Dict, Container, Union, Tuple
import math

import numpy as np

from quickstats import NamedObject
from quickstats.core.typing import is_container, ArrayLike
from .ranges import Range, NamedRanges


class Variable(NamedObject):
    """
    Base class for mathematical variables.

    Attributes
    ----------
    name : str
        The name of the variable.
    value : Any
        The current value of the variable.
    unit : Optional[str]
        The unit of the variable (e.g., meters, seconds).
    domain : Optional[Union[Callable[[Any], bool], Container]]
        A function or container that checks whether the value lies within the domain.
    description : Optional[str]
        A short description or metadata for the variable.
    tags : Optional[List[str]]
        A list of tags for the object.
    verbosity : str, default='INFO'
        The verbosity level for logging or diagnostics.
    constraints : Optional[List[Callable[[Any], bool]]]
        A list of additional constraints for the variable.
    """

    def __init__(
        self,
        name: Optional[str] = None,
        value: Any = None,
        unit: Optional[str] = None,
        domain: Optional[Union[Callable[[Any], bool], Container]] = None,
        constraints: Optional[List[Callable[[Any], bool]]] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        verbosity: str = 'INFO',
        **kwargs
    ):
        super().__init__(name=name, tags=tags, verbosity=verbosity, **kwargs)

        self.unit = unit
        self.domain = domain
        self.constraints = constraints or []
        self.description = description
        self.value = value

    @property
    def value(self) -> Any:
        """The current value of the variable."""
        return self._value

    @value.setter
    def value(self, value: Any) -> None:
        if not self.validate_value(value):
            raise ValueError("The value does not satisfy the domain or constraints.")
        self._value = value

    @property
    def unit(self) -> Optional[str]:
        """The unit of the variable."""
        return self._unit

    @unit.setter
    def unit(self, value: Optional[str]) -> None:
        self._unit = value

    @property
    def domain(self) -> Optional[Union[Callable[[Any], bool], Container]]:
        """The domain of the variable."""
        return self._domain

    @domain.setter
    def domain(self, value: Optional[Union[Callable[[Any], bool], Container]]) -> None:
        if value is not None and not is_container(value) and not callable(value):
            raise TypeError("`domain` must be a callable or implement the container protocol.")
        self._domain = value

    def validate_value(self, value: Any) -> bool:
        """
        Validate the value against the domain and constraints.

        Parameters
        ----------
        value : Any
            The value to validate.

        Returns
        -------
        bool
            True if the value satisfies all constraints, False otherwise.
        """
        if self.domain is not None:
            if callable(self.domain) and not self.domain(value):
                return False
            if not callable(self.domain) and value not in self.domain:
                return False
        if any(not constraint(value) for constraint in self.constraints):
            return False
        return True

    def __repr__(self) -> str:
        """
        Returns a string representation of the variable.
    
        Returns
        -------
        str
            A string representation of the variable showing only name, value, and description.
        """
        return (
            f"{self.__class__.__name__}(name={self.name!r}, value={self.value!r}, "
            f"description={self.description!r}, unit={self.unit!r})"
        )

class RealVariable(Variable):

    def __init__(
        self,
        name: Optional[str] = None,
        value: Any = None,
        errors: Optional[ArrayLike] = None,
        range: Optional[Union[Range, ArrayLike]] = None,
        named_ranges: Optional[Union[NamedRanges, dict]] = None,
        unit: Optional[str] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        verbosity: str = 'INFO',
        **kwargs
    ):
        super().__init__(
            name=name,
            value=value,
            unit=unit,
            description=description,
            tags=tags,
            verbosity=verbosity,
            **kwargs
        )
        self.errors = errors
        self.range = range
        self.named_ranges = named_ranges

    @property
    def errors(self) -> Optional[Tuple[float, float]]:
        if self._errors is None:
            return None
        # create a copy
        return np.array(self.errors)

    @errors.setter
    def errors(self, value: Optional[ArrayLike]) -> None:
        if value is None:
            self._errors = None
        else:
            value = np.asarray(value, dtype=float)
            if value.ndim == 0:
                self._errors = np.array([value, value], dtype=float)
            elif value.ndim == 1 and len(value) in (1, 2):
                self._errors = np.tile(value, 2) if len(value) == 1 else value
            else:
                raise ValueError("`errors` must be a scalar, 1-element array, or 2-element array.")

    @property
    def error(self) -> Optional[float]:
        """The maximum error."""
        return None if self._errors is None else np.max(self._errors)

    @property
    def errlo(self) -> Optional[float]:
        """The lower error."""
        return None if self._errors is None else self._errors[0]

    @property
    def errhi(self) -> Optional[float]:
        """The upper error."""
        return None if self._errors is None else self._errors[1]

    @property
    def range(self) -> Range:
        """The range of allowable values for the variable."""
        return self._range

    @range.setter
    def range(self, value: Any) -> None:
        self._range = Range.create(value)

    @property
    def named_ranges(self) -> NamedRanges:
        """A set of named ranges for the variable."""
        return self._named_ranges

    @named_ranges.setter
    def named_ranges(self, value: Any) -> None:
        value = value or {}
        self._named_ranges = NamedRanges.create(value)