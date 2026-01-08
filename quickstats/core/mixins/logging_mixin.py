from __future__ import annotations
from typing import Optional

from quickstats.core.logger import Logger, _LOGGER_, ContextLoggerWrapper

__all__ = ['LoggingMixin']


class LoggingMixin:
    """
    Mixin providing logging with optional dynamic context.
    
    Provides a `logger` property that supports three initialization modes:
    
    - Default: Uses global logger (memory efficient, consistent formatting)
    - verbosity=X: Creates instance logger with custom verbosity
    - logger=X: Uses provided logger instance
    
    Override `log_context` property to add context that updates automatically
    with instance state changes.
    
    Examples
    --------
    Basic usage:
        >>> class Sample(LoggingMixin):
        ...     def process(self):
        ...         self.logger.info("Processing")
    
    With dynamic context:
        >>> class Sample(LoggingMixin):
        ...     def __init__(self, name):
        ...         self.name = name
        ...         super().__init__()
        ...     
        ...     @property
        ...     def log_context(self):
        ...         return f"Sample[{self.name}]"
        ...
        >>> sample = Sample("signal")
        >>> sample.logger.info("Processing")
        [INFO] (Sample[signal]) Processing
        
        >>> sample.name = "background"  # Context updates automatically
        >>> sample.logger.info("Processing")
        [INFO] (Sample[background]) Processing
    
    With parent relationship:
        >>> class Sample(ParentableMixin['Category'], LoggingMixin):
        ...     def __init__(self, name):
        ...         self.name = name
        ...         super().__init__()
        ...     
        ...     @property
        ...     def log_context(self):
        ...         if self.linked:
        ...             return f"{self.name}@{self.parent.name}"
        ...         return self.name
        ...
        >>> sample = Sample("ttbar")
        >>> category = Category("SR")
        >>> sample.set_parent(category)
        >>> sample.logger.info("Processing")
        [INFO] (ttbar@SR) Processing
    """
    
    def __init__(self, verbosity=None, logger=None, *args, **kwargs):
        """
        Initialize logging.
        
        Parameters
        ----------
        verbosity : optional
            Verbosity level for instance-specific logger.
            Creates copy of global logger with this verbosity.
        logger : Logger, optional
            Custom logger instance to use.
        
        Raises
        ------
        ValueError
            If both verbosity and logger are provided.
        """
        super().__init__(*args, **kwargs)
        
        if logger is not None and verbosity is not None:
            raise ValueError(
                "Cannot specify both 'verbosity' and 'logger'. "
                "Provide either one or neither."
            )
        
        if logger is not None:
            base_logger = logger
            self._owns_logger = False
        elif verbosity is not None:
            base_logger = _LOGGER_.copy()
            base_logger.verbosity = verbosity
            self._owns_logger = True
        else:
            base_logger = _LOGGER_
            self._owns_logger = False
        
        self._logger_wrapper = ContextLoggerWrapper(base_logger, self)
    
    @property
    def logger(self):
        """
        Logger instance with dynamic context.
        
        Returns
        -------
        Logger
            Wrapped logger that injects this instance's context.
        """
        return self._logger_wrapper
    
    def set_logger_verbosity(self, verbosity) -> None:
        """
        Set logger verbosity level.
        
        If currently using global logger, creates instance-specific copy.
        
        Parameters
        ----------
        verbosity
            New verbosity level (int, str, or Verbosity enum).
        
        Examples
        --------
        >>> sample.set_logger_verbosity("DEBUG")
        >>> sample.logger.debug("Now visible")
        """
        if self._owns_logger:
            self._logger_wrapper._logger.verbosity = verbosity
        else:
            new_logger = self._logger_wrapper._logger.copy()
            new_logger.verbosity = verbosity
            self._logger_wrapper._logger = new_logger
            self._owns_logger = True
    
    @property
    def log_context(self) -> Optional[str]:
        """
        Context string for log messages.
        
        Override to provide dynamic context. Called each time a message
        is logged, ensuring context always reflects current instance state.
        
        Returns
        -------
        str or None
            Context string, or None to disable context.
        
        Examples
        --------
        Simple identifier:
            >>> @property
            >>> def log_context(self):
            ...     return f"{self.__class__.__name__}[{self.name}]"
        
        With parent relationship:
            >>> @property
            >>> def log_context(self):
            ...     if self.linked:
            ...         return f"{self.name}@{self.parent.name}"
            ...     return self.name
        
        Conditional context:
            >>> @property
            >>> def log_context(self):
            ...     if self.verbose_logging:
            ...         return f"{self.name}:{self.status}"
            ...     return None
        """
        return None