from __future__ import annotations

from typing import Any, Optional, Union
from collections.abc import Callable, Container
from numbers import Real
import re

import numpy as np

from quickstats import NamedObject, cached_import
from quickstats.core.typing import is_container, ArrayLike, NOTSET
from quickstats.utils.string_utils import PlainStr
from .binning import Binning
from .arguments import Argument, ArgumentSet
from .ranges import Range, NamedRanges
from .mixins import ROOTObjectMixin

class Variable(Argument):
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
        A list of tags for the variable.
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
        constraints: Optional[list[Callable[[Any], bool]]] = None,
        description: Optional[str] = None,
        tags: Optional[list[str]] = None,
        verbosity: Optional[str] = None,
        **kwargs
    ):
        NamedObject.__init__(
            self,
            name=name,
            tags=tags,
            description=description,
            verbosity=verbosity,
            **kwargs
        )
        self.unit = unit
        self.domain = domain
        self.constraints = constraints or []
        self.value = value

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

    def satisfy_domain(self, value: Any) -> bool:
        if self.domain is not None:
            if callable(self.domain) and not self.domain(value):
                return False
            if not callable(self.domain) and value not in self.domain:
                return False
        return True

    def satisfy_constraints(self, value: Any) -> bool:
        if any(not constraint(value) for constraint in self.constraints):
            return False
        return True

    def validate_value(self, value: Any) -> bool:
        if not self.satisfy_domain(value):
            raise ValueError('`value` is outside the domain of the variable')
        if not self.satisfy_constraints(value):
            raise ValueError('`value` does not satisfy one or more of the constraints of the variable')
        return value

    def _repr_dict_(self) -> dict[str, Optional[str]]:
        repr_items = super()._repr_dict_()
        repr_items.update({
            "value": self.value,
        })
        return repr_items

class RealVariable(Variable, ROOTObjectMixin):
    """
    A variable representing real numbers with additional properties such as errors and ranges.

    Attributes
    ----------
    errors : Optional[Tuple[float, float]]
        The lower and upper errors of the variable.
    error : Optional[float]
        The maximum error (computed from `errors`).
    errlo : Optional[float]
        The lower error.
    errhi : Optional[float]
        The upper error.
    range : Range
        The range of allowable values for the variable.
    named_ranges : NamedRanges
        A set of named ranges for the variable.
    """

    _FACTORY_PATTERN = re.compile(r"^\s*([a-zA-Z0-9_]+)\s*\[(.*)\]\s*$")

    def __init__(
        self,
        name: Optional[str] = None,
        value: Optional[Real] = None,
        errors: Optional[ArrayLike] = None,
        range: Optional[Union[Range, ArrayLike]] = None,
        named_ranges: Optional[Union[NamedRanges, dict[str, Any]]] = None,
        unit: Optional[str] = None,
        nbins: Optional[int] = None,
        description: Optional[str] = None,
        tags: Optional[list[str]] = None,
        verbosity: Optional[str] = None,
        **kwargs
    ):
        self._value = NOTSET
        # RooRealVar behavior
        self._is_constant = range is None
        super().__init__(
            name=name,
            value=value,
            domain=range,
            unit=unit,
            description=description,
            tags=tags,
            verbosity=verbosity,
            **kwargs
        )
        self.errors = errors
        self.nbins = nbins
        self.named_ranges = named_ranges
        self._snapshots: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_expression(cls, expression: str) -> RealVariable:
        """
        Create a RealVariable from a RooFit-style factory expression.

        Formats:
        - "Name[Value]": Constant variable with fixed value.
        - "Name[Min, Max]": Floating variable with range (Min, Max).
        - "Name[Value, Min, Max]": Floating variable with initial Value and range (Min, Max).

        Parameters
        ----------
        expression : str
            The factory string expression.

        Returns
        -------
        RealVariable
            The constructed variable.
        """
        match = cls._FACTORY_PATTERN.match(expression)
        if not match:
            raise ValueError(f"Invalid factory expression format: '{expression}'. Expected 'Name[...]'")

        name = match.group(1)
        args_str = match.group(2)

        try:
            args = [float(x.strip()) for x in args_str.split(',')]
        except ValueError:
            raise ValueError(f"Failed to parse numeric arguments in expression: '{expression}'")

        if len(args) == 1:
            # Name[Value] -> Constant
            # We explicitly set it as constant since a single value implies no range
            instance = cls(name=name, value=args[0], range=None)
            instance.set_constant(True)
            return instance

        elif len(args) == 2:
            # Name[Min, Max] -> Floating (default value is typically midpoint, handled by init)
            return cls(name=name, range=(args[0], args[1]))

        elif len(args) == 3:
            # Name[Value, Min, Max] -> Floating with init value
            return cls(name=name, value=args[0], range=(args[1], args[2]))

        else:
            raise ValueError(
                f"Invalid number of arguments in expression: '{expression}'. "
                "Expected 1 (Value), 2 (Min,Max), or 3 (Value,Min,Max)."
            )

    def validate_value(self, value: Any) -> bool:
        """
        Validate the value against the domain and constraints. If the value is None,
        assign a default value based on the range.

        Parameters
        ----------
        value : Any
            The value to validate.

        Returns
        -------
        bool
            True if the value is valid.

        Raises
        ------
        TypeError
            If the value is not a real number.
        ValueError
            If the value does not satisfy the constraints.
        """
        if value is None:
            value = self.default_value()

        if not isinstance(value, Real):
            raise TypeError('`value` of a RealVariable must be a real number')

        if not self.satisfy_domain(value):
            fallback = self.fallback_value(self.domain, value)
            self.stdout.warning(
                f"The value {value} is outside the domain {self.domain}. Adjusting to fallback value: {fallback}."
            )
            value = fallback

        if not self.satisfy_constraints(value):
            raise ValueError('`value` does not satisfy one or more of the constraints of the variable')

        return value

    def fallback_value(self, range: Range, value: Real) -> Real:
        """
        Adjust the given value to the nearest valid value within the specified range.

        Parameters
        ----------
        range : Range
            The range object that defines the valid bounds (min and max).
        value : Real
            The value to adjust if it falls outside the range.

        Returns
        -------
        Real
            The adjusted value within the valid bounds of the range.

        Notes
        -----
        If the provided value is greater than the upper bound (`range.max`),
        it is clamped to the maximum value of the range. Similarly, if the
        value is less than the lower bound (`range.min`), it is clamped to
        the minimum value of the range. If the value is already within the
        range, it is returned unchanged.

        Override this method to customize the behavior of fallback value adjustment.
        """
        if value > range.max:
            return range.max
        elif value < range.min:
            return range.min
        return value

    def default_value(self) -> Real:
        """
        Compute the default value for the variable based on the range.

        Returns
        -------
        Real
            The default value.

        Notes
        -----
        The default value is determined as:
        - The midpoint of the range if the range is finite.
        - The minimum of the range if only the lower bound is finite.
        - The maximum of the range if only the upper bound is finite.
        - 0 if the range is completely unbounded.
        """
        if self.range.is_finite():
            return (self.range.min + self.range.max) / 2.0
        elif self.range.is_finite_min():
            return self.range.min
        elif self.range.is_finite_max():
            return self.range.max
        return 0.0

    def _repr_dict_(self) -> dict[str, Optional[str]]:
        """
        Returns a dictionary of attributes to be shown in the `repr`.

        This implementation includes the range, errors, and value.

        Returns
        -------
        Dict[str, Optional[str]]
            A dictionary of attribute names and their values to be shown in the `repr`.
        """
        repr_items = super()._repr_dict_()
        repr_items.update({
            "constant": self.is_constant,
            "range": self._format_range(),
            "errors": self.errors,
            "nbins": self.nbins
        })
        return repr_items

    def _format_range(self) -> Optional[str]:
        """
        Format the range for representation.

        Returns
        -------
        Optional[str]
            A string representing the range in the format (min, max) or [min, max].
        """
        if self.range is None:
            return None

        min_value = self.range.min
        max_value = self.range.max
        left_bracket = "[" if self.range.lbound else "("
        right_bracket = "]" if self.range.rbound else ")"
        return PlainStr(f"{left_bracket}{min_value}, {max_value}{right_bracket}")

    @property
    def is_constant(self) -> bool:
        return self._is_constant

    @property
    def errors(self) -> Optional[tuple[float, float]]:
        """The lower and upper errors of the variable."""
        if self._errors is None:
            return None
        return tuple(self._errors.tolist())

    @errors.setter
    def errors(self, value: Optional[ArrayLike]) -> None:
        if value is None:
            self._errors = None
        else:
            value = np.asarray(value)
            if value.ndim == 0:
                self._errors = np.array([value, value])
            elif value.ndim == 1 and len(value) in (1, 2):
                self._errors = (
                    np.array([value[0], value[0]]) if len(value) == 1 else value
                )
            else:
                raise ValueError("`errors` must be a scalar, a 1-element array, or a 2-element array.")

    @property
    def error(self) -> Optional[float]:
        """The maximum error of the variable."""
        return None if self._errors is None else float(np.max(self._errors))

    @property
    def errorlo(self) -> Optional[float]:
        """The lower error of the variable."""
        return None if self._errors is None else float(self._errors[0])

    @property
    def errorhi(self) -> Optional[float]:
        """The upper error of the variable."""
        return None if self._errors is None else float(self._errors[1])

    @property
    def range(self) -> Range:
        """The range of allowable values for the variable."""
        return self._domain

    @range.setter
    def range(self, value: Optional[Union[Range, ArrayLike]]) -> None:
        self.domain = value

    @property
    def domain(self) -> Range:
        return self._domain

    @domain.setter
    def domain(self, value: Optional[Union[Range, ArrayLike]]) -> None:
        """
        Set the domain of the variable. If the current value falls outside the new domain,
        adjust the value using the `fallback_value` method.

        Parameters
        ----------
        value : Optional[Union[Range, ArrayLike]]
            The new domain to set. Can be a Range object or an array-like representation.

        """
        domain = Range.create(value)
        if self.value is not NOTSET and self.value not in domain:
            fallback = self.fallback_value(domain, self.value)
            self.stdout.warning(
                f"The value {self.value} is outside the new domain {domain}. Adjusting to fallback value: {fallback}."
            )
            self._value = fallback
        self._domain = domain

    @property
    def data(self) -> dict[str, Any]:
        return {
            'value': self.value,
            'range': (self.range.min, self.range.max),
            'errors': None if self.errors is None else (self.errorlo, self.errorhi)
        }

    @property
    def nbins(self) -> Optional[int]:
        return self._nbins

    @nbins.setter
    def nbins(self, value: Optional[int]):
        if value is None:
            self._nbins = None
        else:
            self._nbins = int(value)

    @property
    def binning(self) -> Optional[Binning]:
        if self.nbins is None:
            return None
        return Binning(self.nbins, self.range)

    @property
    def named_ranges(self) -> NamedRanges:
        """A set of named ranges for the variable."""
        return self._named_ranges

    @named_ranges.setter
    def named_ranges(self, value: Any) -> None:
        value = value or {}
        self._named_ranges = NamedRanges.create(value)

    def set_constant(self, value: bool = True):
        self._is_constant = bool(value)

    def reset_range(self) -> None:
        """
        Reset the range of the variable to the default range [-inf, inf].

        This method sets the range of the variable to its default, which allows
        the variable to take any real value without restrictions.

        Examples
        --------
        >>> var = RealVariable(name="x", value=10, range=(0, 20))
        >>> print(var.range)
        Range(min=0, max=20, lbound=True, rbound=True)
        >>> var.reset_range()
        >>> print(var.range)
        Range(min=-inf, max=inf, lbound=True, rbound=True)
        """
        self.range = None

    def set_data(
        self,
        value: Optional[Real] = NOTSET,
        range: Optional[Union[Range, ArrayLike]] = NOTSET,
        errors: Optional[ArrayLike] = NOTSET
    ):
        """
        Update the data properties of the RealVariable.

        Parameters
        ----------
        value : Optional[Real], default=NOTSET
            The new value for the variable. Must be a real number.
        range : Optional[Union[Range, ArrayLike]], default=NOTSET
            The new range for the variable. Can be a Range object or an array-like
            object specifying [min, max] or (min, max).
        errors : Optional[ArrayLike], default=NOTSET
            The new errors for the variable. Can be a scalar, 1-element array,
            or 2-element array specifying lower and upper errors.
        """
        # bypass range check
        if value is not NOTSET:
            self._value = NOTSET
        if range is not NOTSET:
            self.range = range
        if value is not NOTSET:
            self.value = value
        if errors is not NOTSET:
            self.errors = errors

    def create_snapshot(self, name: str = "default") -> None:
        """
        Save the current state of the variable as a named snapshot.
        """
        self._snapshots[name] = {
            'value': self.value,
            'range': self.range,
            'errors': self.errors,
            'is_constant': self.is_constant
        }

    def restore_snapshot(self, name: str = "default") -> None:
        """
        Restore the variable state from a named snapshot.

        Raises
        ------
        ValueError
            If the snapshot does not exist.
        """
        if name not in self._snapshots:
            raise ValueError(f"Snapshot '{name}' not found for variable '{self.name}'.")

        state = self._snapshots[name]
        self.value = state['value']
        self.range = state['range']
        self.errors = state['errors']
        self.set_constant(state['is_constant'])

    def delete_snapshot(self, name: str) -> None:
        """Delete a specific snapshot."""
        self._snapshots.pop(name, None)

    def clear_snapshots(self) -> None:
        """Clear all stored snapshots."""
        self._snapshots.clear()

    def randomize(self, size: int = 1, seed: Optional[int] = None, code: int = 4):
        if self.errors is None:
            raise RuntimeError(
                f'Cannot randomize variable "{self.name}": '
                f'variable does not have error values defined')
        if seed is not None:
            np.random.seed(seed)
        x = np.random.normal(size=size)
        from quickstats.maths.interpolation import piecewise_interpolate
        result = self.value + piecewise_interpolate(
            x,
            nominal=self.value,
            low=self.value - self.errorlo,
            high=self.value + self.errorhi,
            boundary=1.,
            code=code
        )
        return result

    def to_root(self) -> "ROOT.RooRealVar":
        """
        Convert the variable to a ROOT.RooRealVar.
        """
        ROOT = cached_import('ROOT')

        if self.range and self.range.is_finite():
            var = ROOT.RooRealVar(self.name, self.name, self.value, self.range.min, self.range.max)
        else:
            var = ROOT.RooRealVar(self.name, self.name, self.value)

        var.setConstant(self.is_constant)

        if self.error is not None:
            var.setError(self.error)
        if self.errorlo is not None and self.errorhi is not None:
            var.setAsymError(self.errorlo, self.errorhi)

        if self.named_ranges:
            for name, _range in self.named_ranges.items():
                var.setRange(name, _range.min, _range.max)

        if self.nbins is not None:
            var.setBins(self.nbins)

        if self.unit is not None:
            var.setUnit(self.unit)

        ROOT.SetOwnership(var, False)

        return var

class RealVariableSet(ArgumentSet):
    """
    A specialized ArgumentSet for managing a collection of RealVariable objects.
    """

    _VARS_PATTERN = re.compile(r"([a-zA-Z0-9_]+\s*\[[^\]]*\])")

    def __init__(
        self,
        components: Optional[Union[
            str.
            RealVariable,
            list[Union[RealVariable, str]],
            tuple[Union[RealVariable, str], ...],
            ArgumentSet,
            dict[str, Union[float, ArrayLike]]
        ]] = None,
        name: Optional[str] = None,
        description: Optional[str] = None,
        tags: Optional[list[str]] = None,
        verbosity: Optional[str] = None,
        **kwargs
    ):
        super().__init__(
            components=components,
            name=name,
            type=RealVariable,
            description=description,
            tags=tags,
            verbosity=verbosity,
            **kwargs
        )

    def _parse_input(self, value: Any) -> Iterable[RealVariable]:
        """
        Helper generator that normalizes input into RealVariable objects.
        Handles strings, lists, dicts, and existing objects.
        """
        # 1. Handle String Expressions (Single or Comma-Separated)
        if isinstance(value, str):
            # Try to split "x[10], y[20]" into ["x[10]", "y[20]"]
            matches = self._VARS_PATTERN.findall(value)

            if matches:
                for expr in matches:
                    yield RealVariable.from_expression(expr)
            else:
                # Fallback for single expressions that might not match the list pattern perfectly
                # or if the user passed a simple identifier (though from_expression might fail strictly)
                yield RealVariable.from_expression(value)

        # 2. Handle Lists/Tuples (Recurse)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from self._parse_input(item)

        # 3. Handle Dictionary (Name -> Data mapping)
        elif isinstance(value, dict):
            for name, data in value.items():
                yield self._parse_component(name, data)

        # 4. Handle Single Object
        elif isinstance(value, RealVariable):
            yield value

        # 5. Handle ArgumentSet
        elif isinstance(value, ArgumentSet):
             # ArgumentSet.components is a dict {name: Argument}
             for component in value.components.values():
                 if isinstance(component, RealVariable):
                     yield component
                 else:
                     raise TypeError(f"Cannot append component of type {type(component)} to RealVariableSet")

        else:
            raise TypeError(f"Unsupported input type for RealVariableSet: {type(value)}")

    @classmethod
    def from_dict(cls, source: dict[str, dict[str, Any]], **kwargs: Any) -> RealVariableSet:
        """
        Create a set from a mapping of variable names to variable data.

        Parameters
        ----------
        source : dict[str, dict[str, Any]]
            Mapping from each variable name to the keyword arguments of
            RealVariable, in the form the data property returns.
        **kwargs
            Keyword arguments of the RealVariableSet constructor, such as
            name.

        Returns
        -------
        RealVariableSet
            The set of the variables in source.

        Examples
        --------
        Build a set from a plain dictionary:

        >>> variables = RealVariableSet.from_dict(
        ...     {'mu': {'value': 1.0, 'range': (0, 2)},
        ...      'sigma': {'value': 0.5, 'range': (0.1, 5), 'errors': (-0.1, 0.2)}},
        ...     name='poi',
        ... )
        >>> variables.names
        ['mu', 'sigma']
        >>> variables['sigma'].errors
        (-0.1, 0.2)

        Rebuild a set from its data:

        >>> RealVariableSet.from_dict(variables.data).data == variables.data
        True
        """
        components = [RealVariable(name=name, **data) for name, data in source.items()]
        return cls(components, **kwargs)

    def _clone(
        self,
        components: Optional[Union[list[Argument], tuple[Argument, ...], ArgumentSet]] = None,
        name: Optional[str] = None
    ):
        return type(self)(
            components=components,
            name=name or self.name,
            description=self.description,
            tags=list(self.tags),
            verbosity=self.init_verbosity,
        )

    def _parse_component(
        self,
        name: str,
        data: Union[float, ArrayLike]
    ) -> RealVariable:
        """
        Parse input data into a RealVariable.

        Parameters
        ----------
        name : str
            The name of the RealVariable to create.
        data : Union[float, ArrayLike]
            The value of the variable, which can be:
            - A single float value.
            - A 1D numpy array or list/tuple of size 3 in the format [value, min, max].

        Returns
        -------
        RealVariable
            A new RealVariable object initialized with the provided data.
        """
        if isinstance(data, np.ndarray):
            if data.ndim == 0:
                data = float(data)
            elif data.ndim == 1:
                data = data.tolist()
            else:
                raise ValueError('`data` of a RealVariable must be a real number or a 1D-array of real numbers')
        if isinstance(data, Real):
            return RealVariable(name, data)
        if isinstance(data, (list, tuple)):
            if not len(data) == 3:
                raise ValueError(
                    f"`data` must have size 3 (value, min, max) for a RealVariable. "
                    f"Received: {data} with size {len(data)}."
                )
            return RealVariable(name, data[0], range=(data[1], data[2]))
        raise TypeError('Invalid `data` format for a RealVariable')

    @property
    def errors(self) -> dict[str, Optional[tuple[float, float]]]:
        return {name: component.errors for name, component in self._components.items()}

    @property
    def data(self) -> dict[str, Optional[tuple[float, float]]]:
        return {name: component.data for name, component in self._components.items()}

    def set_constant(self, value: bool = True) -> None:
        for component in self._components.values():
            component.set_constant(value)

    def append(
        self,
        value: Union[
            RealVariable,
            list[Union[RealVariable, str]],
            tuple[Union[RealVariable, str], ...],
            ArgumentSet,
            dict[str, Union[float, ArrayLike]],
            str
        ]
    ) -> None:
        """
        Add components to the ArgumentSet.

        Supports:
        - RealVariable objects
        - Factory strings (e.g. "x[10]", "y[0,10]")
        - Lists/Tuples of the above
        - Comma-separated factory string (e.g. "x[10], y[5,0,10]")
        - Dictionaries
        """
        for component in self._parse_input(value):
            self._add_component(component)

    def update(self, value: Any) -> None:
        """
        Update existing variables or append new ones.

        If a variable with the same name exists, its data (value, range, etc.)
        is updated. If not, the new variable is appended.
        """
        for component in self._parse_input(value):
            if component.name in self.components:
                existing = self.components[component.name]
                if isinstance(existing, RealVariable):
                    existing.set_data(
                        value=component.value,
                        range=component.range,
                        errors=component.errors
                    )
                    existing.set_constant(component.is_constant)
            else:
                self._add_component(component)

    def select(
        self,
        names: Optional[list[str]] = None,
        tags: Optional[list[str]] = None,
        new_name: Optional[str] = None,
        to_list: bool = False
    ) -> RealVariableSet:
        """
        Select a subset of RealVariable objects based on names or tags.

        Parameters
        ----------
        names : Optional[List[str]], optional
            A list of names to select. Defaults to None.
        tags : Optional[List[str]], optional
            A list of tags to filter by. Defaults to None.
        new_name : Optional[str], optional
            The name of the resulting RealVariableSet. Defaults to None.

        Returns
        -------
        RealVariableSet
            A new RealVariableSet containing the selected RealVariable components.
        """
        return super().select(names=names, tags=tags, new_name=new_name, to_list=to_list)

    def create_snapshot(self, name: str = "default") -> None:
        """
        Create a snapshot for all variables in the set.
        """
        for var in self.components.values():
            if hasattr(var, 'create_snapshot'):
                var.create_snapshot(name)

    def restore_snapshot(self, name: str = "default") -> None:
        """
        Restore a snapshot for all variables in the set.
        """
        missing_snapshots = []
        for var in self.components.values():
            if hasattr(var, 'restore_snapshot'):
                try:
                    var.restore_snapshot(name)
                except ValueError:
                    missing_snapshots.append(var.name)

        if missing_snapshots:
            self.stdout.warning(
                f"Snapshot '{name}' missing for variables: {missing_snapshots}. "
                "These variables were not restored."
            )

    def clear_snapshots(self) -> None:
        """Clear snapshots for all variables."""
        for var in self.components.values():
            if hasattr(var, 'clear_snapshots'):
                var.clear_snapshots()

    def copy_data(self, other: RealVariableSet) -> None:
        if not isinstance(other, RealVariableSet):
            raise TypeError('`other` must be an instance of RealVariableSet')
        for parameter in self:
            if parameter.name in other:
                other_parameter = other[parameter.name]
                parameter.set_data(**other_parameter.data)

    def to_root(self) -> "ROOT.RooArgSet":
        ROOT = cached_import('ROOT')

        if not self.is_autogenerated_name:
            arg_set = ROOT.RooArgSet(self.name)
        else:
            arg_set = ROOT.RooArgSet()

        for component in self:
            var = component.to_root()
            arg_set.add(var)

        return arg_set
