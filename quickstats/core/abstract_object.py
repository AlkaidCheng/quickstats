"""
Base class providing output and verbosity control functionality.

This module defines the AbstractObject class which serves as a base for objects
requiring configurable verbosity and output handling.
"""

from __future__ import annotations

from typing import ClassVar, Optional, Union, Type

from .enums import Verbosity
from .io import VerbosePrint


class AbstractObject:
    """
    Base class with verbosity control and standard output management.
    
    This class provides a foundation for objects that need configurable
    output verbosity and standardized output handling. It maintains both
    class-level and instance-level output controls.

    Parameters
    ----------
    verbosity : Optional[Union[int, str, Verbosity]]
        Verbosity level for output control. If None, uses class default.
    **kwargs : Any
        Additional keyword arguments for subclasses.

    Attributes
    ----------
    stdout : VerbosePrint
        Output handler with verbosity control.

    Examples
    --------
    >>> class MyObject(AbstractObject):
    ...     def process(self):
    ...         self.stdout.info("Processing...")
    ...
    >>> obj = MyObject(verbosity="DEBUG")
    >>> obj.stdout.debug("Debug message")
    [DEBUG] Debug message
    """

    # Class-level default output handler
    _default_stdout: ClassVar[VerbosePrint] = VerbosePrint(Verbosity.INFO)

    def __init__(
        self,
        verbosity: Optional[Union[int, str, Verbosity]] = None,
        **kwargs: Any
    ) -> None:
        """
        Initialize AbstractObject with specified verbosity.

        Parameters
        ----------
        verbosity : Optional[Union[int, str, Verbosity]]
            Verbosity level for output control
        **kwargs : Any
            Additional keyword arguments for subclasses
        """

        if verbosity is None:
            self._stdout = self._default_stdout
        else:
            self._stdout = VerbosePrint(verbosity)

        # Store whether we're using default stdout
        self._using_default_stdout = verbosity is None

        super().__init__()

    @property
    def stdout(self) -> VerbosePrint:
        """Get current output handler."""
        return self._stdout

    @property
    def debug_mode(self) -> bool:
        """
        Check if debug mode is enabled.

        Returns
        -------
        bool
            True if current verbosity is set to DEBUG
        """
        return self.stdout.verbosity == Verbosity.DEBUG

    def set_verbosity(
        self,
        verbosity: Optional[Union[int, str, Verbosity]]
    ) -> None:
        """
        Change output verbosity level.

        This method detaches the instance from the class-level output handler
        and creates a new instance-specific handler with the specified verbosity.

        Parameters
        ----------
        verbosity : Optional[Union[int, str, Verbosity]]
            New verbosity level. If None, uses class default.

        Examples
        --------
        >>> obj = AbstractObject()
        >>> obj.set_verbosity("DEBUG")
        >>> obj.debug_mode
        True
        """
        if verbosity is None:
            self._stdout = self._default_stdout
            self._using_default_stdout = True
        else:
            self._stdout = VerbosePrint(verbosity)
            self._using_default_stdout = False

    @classmethod
    def set_default_verbosity(
        cls,
        verbosity: Union[int, str, Verbosity]
    ) -> None:
        """
        Set default verbosity for all new instances.

        This method changes the class-level default verbosity which affects
        all new instances and existing instances using the default handler.

        Parameters
        ----------
        verbosity : Union[int, str, Verbosity]
            New default verbosity level

        Examples
        --------
        >>> AbstractObject.set_default_verbosity("DEBUG")
        >>> obj = AbstractObject()  # Will use DEBUG level
        """
        cls._default_stdout = VerbosePrint(verbosity)

    def copy_verbosity_from(self, other: AbstractObject) -> None:
        """
        Copy verbosity settings from another instance.

        Parameters
        ----------
        other : AbstractObject
            Instance to copy verbosity from

        Examples
        --------
        >>> obj1 = AbstractObject(verbosity="DEBUG")
        >>> obj2 = AbstractObject()
        >>> obj2.copy_verbosity_from(obj1)
        >>> obj2.debug_mode
        True
        """
        if other._using_default_stdout:
            self._stdout = self._default_stdout
            self._using_default_stdout = True
        else:
            self._stdout = other.stdout.copy()
            self._using_default_stdout = False

    def __getstate__(self) -> dict:
        """Support for pickling."""
        state = self.__dict__.copy()
        # Store verbosity level instead of VerbosePrint instance
        state['_verbosity_level'] = self.stdout.verbosity
        state.pop('_stdout', None)
        return state

    def __setstate__(self, state: dict) -> None:
        """Support for unpickling."""
        verbosity_level = state.pop('_verbosity_level', None)
        self.__dict__.update(state)
        # Recreate VerbosePrint instance
        if verbosity_level is not None:
            self._stdout = VerbosePrint(verbosity_level)
            self._using_default_stdout = False
        else:
            self._stdout = self._default_stdout
            self._using_default_stdout = True