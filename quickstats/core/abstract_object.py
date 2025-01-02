"""
Base class providing output and verbosity control functionality.

This module defines the AbstractObject class which serves as a base for objects
requiring configurable verbosity and output handling.
"""

from __future__ import annotations

from typing import Any, ClassVar, Optional, Union, Type

from .decorators import hybridproperty
from .logger import Verbosity, Logger, _LOGGER_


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
    stdout : Logger
        Logging handler with verbosity control.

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

    _class_stdout = _LOGGER_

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
        self._stdout: Optional[Logger] = None
        self.set_verbosity(verbosity)
        super().__init__()

    @hybridproperty
    def stdout(cls) -> Logger:
        """Get class-level logging handler."""
        return cls._class_stdout

    @stdout.instance
    def stdout(self) -> Logger:
        """Get instance-level logging handler."""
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
        return self._stdout.verbosity == Verbosity.DEBUG

    def set_verbosity(
        self,
        verbosity: Optional[Union[int, str, Verbosity]] = None
    ) -> None:
        """
        Change output verbosity level.

        This method detaches the instance from the global output handler
        and creates a new instance-specific handler with the specified verbosity.

        Parameters
        ----------
        verbosity : Optional[Union[int, str, Verbosity]]
            New verbosity level. If None, uses global default.

        Examples
        --------
        >>> obj = AbstractObject()
        >>> obj.set_verbosity("DEBUG")
        >>> obj.debug_mode
        True

        Raises
        ------
        ValueError
            If verbosity level is invalid
        """
        if verbosity is not None:
            # Create new Logger instance
            self._stdout = Logger(verbosity)
        else:
            # Use class-level stdout
            self._stdout = self.__class__._class_stdout

    @classmethod
    def set_default_verbosity(
        cls,
        verbosity: Union[int, str, Verbosity]
    ) -> None:
        """
        Set default verbosity for all new instances.

        This method changes the class-level default verbosity which affects
        all instances using the class-level handler.

        Parameters
        ----------
        verbosity : Union[int, str, Verbosity]
            New default verbosity level

        Examples
        --------
        >>> AbstractObject.set_default_verbosity("DEBUG")
        >>> obj = AbstractObject()  # Will use DEBUG level
        """
        cls._class_stdout = Logger(verbosity)