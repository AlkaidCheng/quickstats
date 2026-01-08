"""
Terminal output formatting and verbosity control.

This module provides utilities for formatted console output with color support,
verbosity levels, and comparison formatting. Designed for minimal overhead
in performance-critical I/O operations.
"""

from __future__ import annotations

import os
import sys
import time
import difflib
import logging
import traceback
import threading
from typing import Dict, Union, Optional, ClassVar, Generator, TypeVar, TextIO, Callable
from functools import total_ordering
from contextlib import contextmanager

from .enums import DescriptiveEnum

__all__ = ['TextColors', 'Verbosity', 'VerbosityLevel', 'Logger', 'set_default_log_format', 'switch_verbosity', 'set_verbosity']

# Type aliases
T = TypeVar('T')

class TextColors:
    """ANSI color codes for terminal output."""
    
    CODES: ClassVar[Dict[str, str]] = {
        # Standard colors
        'black': '\033[30m',
        'red': '\033[31m',
        'green': '\033[32m',
        'yellow': '\033[33m',
        'blue': '\033[34m',
        'magenta': '\033[35m',
        'cyan': '\033[36m',
        'white': '\033[37m',
        # Bright colors
        'bright black': '\033[30;1m',
        'bright red': '\033[31;1m',
        'bright green': '\033[32;1m',
        'bright yellow': '\033[33;1m',
        'bright blue': '\033[34;1m',
        'bright magenta': '\033[35;1m',
        'bright cyan': '\033[36;1m',
        'bright white': '\033[37;1m',
        # Special colors
        'darkred': '\033[91m',
        'okgreen': '\033[92m',
        # Control
        'reset': '\033[0m',
    }

    @classmethod
    def colorize(cls, text: str, color: Optional[str]) -> str:
        """Apply color formatting to text."""
        if not color:
            return text
        
        color_code = cls.CODES.get(color)
        if not color_code:
            return text
            
        return f"{color_code}{text}{cls.CODES['reset']}"

    @classmethod
    def format_comparison(
        cls,
        text_left: str,
        text_right: str, 
        equal_color: Optional[str] = None,
        delete_color: str = "red",
        insert_color: str = "green"
    ) -> tuple[str, str]:
        """Format text comparison with color coding."""
        matcher = difflib.SequenceMatcher(a=text_left, b=text_right)
        left_result = []
        right_result = []
        
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                text = cls.colorize(text_left[i1:i2], equal_color)
                left_result.append(text)
                right_result.append(text)
            elif tag == "delete":
                left_result.append(cls.colorize(text_left[i1:i2], delete_color))
            elif tag == "insert":
                right_result.append(cls.colorize(text_right[j1:j2], insert_color))
            elif tag == "replace":
                left_result.append(cls.colorize(text_left[i1:i2], delete_color))
                right_result.append(cls.colorize(text_right[j1:j2], insert_color))
                
        return "".join(left_result), "".join(right_result)

@total_ordering
class Verbosity(DescriptiveEnum):
    """
    Verbosity levels for output control.
    
    Attributes
    ----------
    SILENT : Verbosity
        No output (level 100)
    CRITICAL : Verbosity
        Critical errors only (level 50)
    ERROR : Verbosity
        Errors and above (level 40)
    TIPS : Verbosity
        Tips and above (level 35)
    WARNING : Verbosity
        Warnings and above (level 30)
    INFO : Verbosity
        Information and above (level 20)
    DEBUG : Verbosity
        All output including debug (level 10)
    IGNORE : Verbosity
        Process all messages (level 0)
    """
    
    SILENT = (100, 'SILENT')
    CRITICAL = (50, 'CRITICAL')
    ERROR = (40, 'ERROR')
    TIPS = (35, 'TIPS')
    WARNING = (30, 'WARNING')
    INFO = (20, 'INFO')
    DEBUG = (10, 'DEBUG')
    IGNORE = (0, 'IGNORE')
    
    def __lt__(self, other: Union[Verbosity, int, str]) -> bool:
        if isinstance(other, type(self)):
            return self.value < other.value
        if isinstance(other, int):
            return self.value < other
        if isinstance(other, str):
            try:
                other_level = getattr(self.__class__, other.upper())
                return self.value < other_level.value
            except AttributeError:
                return NotImplemented
        return NotImplemented

VerbosityLevel = Union[int, str, Verbosity]

class Logger:
    """
    Configurable logger with formatting support.
    
    Attributes
    ----------
    FORMATS : ClassVar[Dict[str, str]]
        Predefined format templates
    DEFAULT_FORMAT : ClassVar[str]
        Default message format
    DEFAULT_DATEFORMAT : ClassVar[str]
        Default date format
    DEFAULT_MSECFORMAT : ClassVar[str]
        Default millisecond format
    """
    
    FORMATS: ClassVar[Dict[str, str]] = {
        'basic': '[%(levelname)s] %(message)s',
        'context': '[%(levelname)s] (%(context)s) %(message)s',
        'detailed': '%(asctime)s | PID:%(process)d, TID:%(threadName)s | %(levelname)s | %(message)s',
        'detailed_context': '%(asctime)s | PID:%(process)d, TID:%(threadName)s | %(levelname)s | [%(context)s] | %(message)s',
    }
    
    DEFAULT_FORMAT: ClassVar[str] = FORMATS['basic']
    DEFAULT_DATEFORMAT: ClassVar[str] = '%Y-%m-%d %H:%M:%S'
    DEFAULT_MSECFORMAT: ClassVar[str] = '%s.%03d'

    def __init__(
        self,
        verbosity: VerbosityLevel = Verbosity.INFO,
        fmt: Optional[str] = None,
        name: str = '',
        context: Optional[Union[str, Callable[[], str]]] = None,  # CHANGED: Can be callable
        msecfmt: Optional[str] = None,
        datefmt: Optional[str] = None
    ):
        """
        Initialize Logger with custom configuration.

        Parameters
        ----------
        verbosity : VerbosityLevel, optional
            Initial verbosity level, by default Verbosity.INFO
        fmt : str, optional
            Message format template or format name ('basic', 'context', 'detailed', 'detailed_context')
        name : str, optional
            Logger name for message formatting
        context : str or callable, optional
            Context for %(context)s in format. Can be:
            - A string: static context
            - A callable: called each time to get current context (dynamic)
        msecfmt : str, optional
            Millisecond format string, default is '%s.%03d'
        datefmt : str, optional
            Date format string (strftime format), default is '%Y-%m-%d %H:%M:%S'
        """
        self._name = name
        self._default_context = context
        self._context_local = None
        self._lock = None
        self.verbosity = verbosity
        self.set_timefmt(datefmt, msecfmt)
        self.set_format(fmt)

    def _ensure_context_local(self):
        if self._context_local is None:
            self._context_local = threading.local()
        return self._context_local
    
    def _ensure_lock(self):
        if self._lock is None:
            self._lock = threading.Lock()
        return self._lock

    @property
    def context(self) -> Optional[Union[str, Callable[[], str]]]:
        context_local = self._ensure_context_local()
        return getattr(context_local, 'value', self._default_context)
    
    @context.setter
    def context(self, value: Optional[Union[str, Callable[[], str]]]) -> None:
        context_local = self._ensure_context_local()
        context_local.value = value
    
    def _get_context(self) -> Optional[str]:
        context = self.context
        if context is None:
            return None
        if callable(context):
            return context()
        return context

    @property
    def context(self) -> Optional[Union[str, Callable[[], str]]]:
        """Get current thread's context."""
        return getattr(self._context_local, 'value', self._default_context)
    
    @context.setter
    def context(self, value: Optional[Union[str, Callable[[], str]]]) -> None:
        """Set current thread's context."""
        self._context_local.value = value
    
    def _get_context(self) -> Optional[str]:
        context = self.context
        if context is None:
            return None
        if callable(context):
            return context()
        return context

    @property
    def verbosity(self) -> Verbosity:
        return self._verbosity

    @verbosity.setter
    def verbosity(self, value: VerbosityLevel) -> None:
        self._verbosity = Verbosity.parse(value)

    @property
    def stream(self) -> TextIO:
        """The output stream."""
        return sys.stdout

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_context_local'] = None
        state['_lock'] = None
        return state
        
    def __setstate__(self, state):
        self.__dict__.update(state)
    
    def __call__(
        self,
        text: str,
        verbosity: VerbosityLevel = Verbosity.INFO,
        color: Optional[str] = None,
        bare: bool = False
    ) -> None:
        """Print text with specified verbosity and formatting."""
        level = Verbosity.parse(verbosity)
        if level < self.verbosity:
            return

        if not bare:
            text = self._format_message(text, level)
        
        if color:
            text = TextColors.colorize(text, color)
            
        lock = self._ensure_lock()
        with lock:
            self.stream.write(f"{text}\n")

    def _format_message(self, text: str, level: Verbosity) -> str:
        """Format message with current configuration."""
        args = {
            'name': self._name,
            'message': text,
            'levelname': level.description,
        }
        
        if self._needs_context:
            context = self._get_context()
            args['context'] = context if context is not None else ''
        
        if self._needs_time:
            args['asctime'] = self.format_time()
        
        if self._needs_process:
            args['process'] = os.getpid() if hasattr(os, 'getpid') else None
            
        if self._needs_thread and threading:
            args['thread'] = threading.get_ident()
            args['threadName'] = threading.current_thread().name
                
        return self._formatter._fmt % args

    def format_time(self) -> str:
        """Format current time according to configuration."""
        current_time = time.time()
        time_struct = self._formatter.converter(current_time)
        base_time = time.strftime(self._datefmt, time_struct)
        
        if self._msecfmt:
            msecs = int((current_time - int(current_time)) * 1000)
            return self._msecfmt % (base_time, msecs)
        
        return base_time

    def set_format(self, fmt: Optional[str] = None) -> None:
        """
        Set message format template.

        Parameters
        ----------
        fmt : str, optional
            Format template or name ('basic', 'context', 'detailed', 'detailed_context').
            If None, uses DEFAULT_FORMAT.
            
        Examples
        --------
        >>> logger = Logger(context="Sample[signal]")
        >>> logger.set_format('context')  # Uses: [%(levelname)s] (%(context)s) %(message)s
        >>> logger.info("Processing")
        [INFO] (Sample[signal]) Processing
        
        >>> logger.set_format('[%(levelname)s] [%(context)s] %(message)s')
        >>> logger.info("Processing")
        [INFO] [Sample[signal]] Processing
        """
        fmt = fmt or self.DEFAULT_FORMAT
        if fmt in self.FORMATS:
            fmt = self.FORMATS[fmt]
        self._formatter = logging.Formatter(fmt)
        
        self._needs_time = '%(asctime)' in fmt
        self._needs_process = '%(process)' in fmt
        self._needs_thread = any(key in fmt for key in ('%(thread)', '%(threadName)'))
        self._needs_context = '%(context)s' in fmt

    def set_timefmt(
        self,
        datefmt: Optional[str] = None,
        msecfmt: Optional[str] = None
    ) -> None:
        """
        Set time format for timestamps.

        Parameters
        ----------
        datefmt : str, optional
            Date format string (strftime format). If None, uses DEFAULT_DATEFORMAT
        msecfmt : str, optional
            Millisecond format string. If None, uses DEFAULT_MSECFORMAT.
            Set to empty string to disable milliseconds.

        Examples
        --------
        >>> printer = Logger(fmt='detailed')
        >>> printer.set_timefmt(datefmt='%H:%M:%S')  # Time only
        >>> printer.info('Test')
        12:34:56.123 | PID:1234, TID:MainThread | INFO | Test
        
        >>> printer.set_timefmt(msecfmt='')  # Disable milliseconds
        >>> printer.info('Test')
        12:34:56 | PID:1234, TID:MainThread | INFO | Test
        """
        self._datefmt = datefmt or self.DEFAULT_DATEFORMAT
        self._msecfmt = msecfmt or self.DEFAULT_MSECFORMAT

    # Convenience methods for different verbosity levels
    def silent(self, text: str = '', color: Optional[str] = None, bare: bool = False) -> None:
        """No output."""
        pass

    def debug(self, text: str = '', color: Optional[str] = None, bare: bool = False) -> None:
        """Print debug message."""
        self(text, Verbosity.DEBUG, color, bare)

    def info(self, text: str = '', color: Optional[str] = None, bare: bool = False) -> None:
        """Print info message."""
        self(text, Verbosity.INFO, color, bare)

    def warning(self, text: str = '', color: Optional[str] = None, bare: bool = False) -> None:
        """Print warning message."""
        self(text, Verbosity.WARNING, color, bare)

    def error(self, text: str = '', color: Optional[str] = None, bare: bool = False) -> None:
        """Print error message."""
        self(text, Verbosity.ERROR, color, bare)

    def critical(self, text: str = '', color: Optional[str] = None, bare: bool = False) -> None:
        """Print critical message."""
        self(text, Verbosity.CRITICAL, color, bare)

    def tips(self, text: str = '', color: Optional[str] = None, bare: bool = False) -> None:
        """Print tip message."""
        self(text, Verbosity.TIPS, color, bare)

    def write(self, text: str = '', color: Optional[str] = None) -> None:
        """Write raw text."""
        self(text, Verbosity.SILENT, color, True)

    def copy(self, context: Optional[str] = None) -> Logger:
        """
        Create a copy of this logger.
        
        Parameters
        ----------
        context : str, optional
            Context for the new logger. If None, uses same context as original.
        
        Returns
        -------
        Logger
            New logger instance with same configuration
        """
        return self.__class__(
            verbosity=self.verbosity,
            fmt=self._formatter._fmt,
            name=self._name,
            context=context if context is not None else self._default_context,
            msecfmt=self._msecfmt,
            datefmt=self._datefmt
        )

# global logger
_LOGGER_: Logger = Logger(Verbosity.INFO)


class ContextLoggerWrapper:
    """
    Wrapper that injects instance-specific context into logger calls.
    
    Allows multiple objects to share a logger while each shows its own context.
    Thread-safe due to Logger's thread-local context storage - each thread
    maintains its own context independently.
    """
    
    def __init__(self, logger, source):
        """
        Parameters
        ----------
        logger : Logger
            Logger instance to wrap
        source
            Object providing log_context property
        """
        self._logger = logger
        self._source = source
    
    def __call__(self, *args, **kwargs):
        """Log with instance context injected (thread-safe)."""
        original_context = self._logger.context
        
        context = self._source.log_context
        if context is not None:
            self._logger.context = context
        
        try:
            return self._logger(*args, **kwargs)
        finally:
            self._logger.context = original_context
    
    def __getattr__(self, name):
        """Forward all other attributes to underlying logger."""
        # Prevent recursion during unpickling
        if name in ('_logger', '_source'):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        return getattr(self._logger, name)
    
    def __getstate__(self):
        """Prepare for pickling (multiprocessing support)."""
        return {
            '_logger': self._logger,
            '_source': self._source,
        }
    
    def __setstate__(self, state):
        """Restore from pickling (multiprocessing support)."""
        # Use object.__setattr__ to avoid triggering __getattr__
        object.__setattr__(self, '_logger', state['_logger'])
        object.__setattr__(self, '_source', state['_source'])

@contextmanager
def switch_verbosity(target: Logger, verbosity: VerbosityLevel) -> Generator[None, None, None]:
    """
    Temporarily change verbosity level.
    
    Parameters
    ----------
    target : Logger
        Logger to modify
    verbosity : Union[int, str, Verbosity]
        New verbosity level
    """
    original = target.verbosity
    try:
        target.verbosity = verbosity
        yield
    except Exception:
        traceback.print_exc(file=sys.stdout)
    finally:
        target.verbosity = original

def set_verbosity(verbosity: Union[str, VerbosityLevel] = 'INFO') -> None:
    """
    Set global logger verbosity.
    
    Parameters
    ----------
    verbosity : VerbosityLevel
        New verbosity level
    """
    _LOGGER_.verbosity = verbosity
    
def set_default_log_format(fmt: str = 'basic') -> None:
    """
    Set format for global logger and default for new loggers.
    
    Parameters
    ----------
    fmt : str
        Format name ('basic', 'context', 'detailed', 'detailed_context') or template
    """
    format_str = Logger.FORMATS.get(fmt, fmt)
    Logger.DEFAULT_FORMAT = format_str
    _LOGGER_.set_format(format_str)