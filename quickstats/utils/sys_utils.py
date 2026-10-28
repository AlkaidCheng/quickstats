import functools
import os
import re
import sys
import shlex

from quickstats.core.enums import DescriptiveEnum

_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")
_SI_UNITS = ["B", "kB", "MB", "GB", "TB", "PB", "EB", "ZB", "YB"]
_IEC_UNITS = ["B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB", "ZiB", "YiB"]
_UNIT_FACTORS = {
    "B": 1,
    "KB": 1_000, "MB": 1_000**2, "GB": 1_000**3, "TB": 1_000**4, "PB": 1_000**5,
    "EB": 1_000**6, "ZB": 1_000**7, "YB": 1_000**8,
    "KIB": 1024, "MIB": 1024**2, "GIB": 1024**3, "TIB": 1024**4, "PIB": 1024**5,
    "EIB": 1024**6, "ZIB": 1024**7, "YIB": 1024**8,
}

# Personality flag that disables address-space randomization for a process,
# as gdb and `setarch -R` set it;
# https://github.com/torvalds/linux/blob/v6.8/include/uapi/linux/personality.h
_ADDR_NO_RANDOMIZE = 0x0040000


def format_bytes(size_in_bytes: int, digits: int = 2, binary: bool = False) -> str:
    """Format a number of bytes as a human-readable string.

    Inverse of :func:`parse_bytes`.

    Parameters
    ----------
    size_in_bytes : int
        The size in bytes to convert.
    digits : int, optional
        The number of decimal places in the output. Default is 2.
    binary : bool, optional
        If True, use binary IEC prefixes (powers of 1024: KiB, MiB, ...).
        If False, use decimal SI prefixes (powers of 1000: kB, MB, ...).
        Default is False.

    Returns
    -------
    str
        The size formatted with an appropriate unit.

    Examples
    --------
    >>> format_bytes(123456789)
    '123.46 MB'

    >>> format_bytes(123456789, binary=True)
    '117.74 MiB'

    >>> format_bytes(999, digits=1)
    '999.0 B'
    """
    base = 1024.0 if binary else 1000.0
    units = _IEC_UNITS if binary else _SI_UNITS
    value = float(size_in_bytes)
    for unit in units[:-1]:
        if abs(value) < base:
            return f"{value:.{digits}f} {unit}"
        value /= base
    return f"{value:.{digits}f} {units[-1]}"


def parse_bytes(text: str) -> int:
    """Parse a human-readable data-size string into a number of bytes.

    Inverse of :func:`format_bytes`. Accepts decimal SI prefixes (``kB``,
    ``MB``, ``GB``, ``TB``, ``PB``; powers of 1000) and binary IEC prefixes
    (``KiB``, ``MiB``, ``GiB``, ``TiB``, ``PiB``; powers of 1024). The unit
    is optional and case-insensitive; a bare number is interpreted as bytes.

    Parameters
    ----------
    text : str
        Examples: ``"100 MB"``, ``"10KiB"``, ``"2.5 GiB"``, ``"4096"``.

    Returns
    -------
    int
        Number of bytes.

    Raises
    ------
    ValueError
        If the input cannot be parsed or the unit is unrecognised.
    """
    match = _SIZE_RE.match(text)
    if not match:
        raise ValueError(f"Cannot parse data size {text!r}")
    number, unit = match.groups()
    key = unit.upper() or "B"
    if key not in _UNIT_FACTORS:
        raise ValueError(f"Unknown data-size unit {unit!r} in {text!r}")
    return int(float(number) * _UNIT_FACTORS[key])

def add_python_path(path: str):
    """
    Add a path to the Python search path and the PYTHONPATH environment variable if not already present.

    Parameters
    ----------
    path : str
        Path to add.
    """
    if path not in sys.path:
        sys.path.insert(0, path)
    PYTHONPATH = os.environ.get("PYTHONPATH", "")
    if path not in PYTHONPATH.split(":"):
        os.environ['PYTHONPATH'] = f"{path}:{PYTHONPATH}"

def remove_python_path(path: str):
    """
    Remove a path from the Python search path and the PYTHONPATH environment variable if present.

    Parameters
    ----------
    path : str
        Path to remove.
    """
    if path in sys.path:
        sys.path.remove(path)
    PYTHONPATHS = os.environ.get("PYTHONPATH", "").split(":")
    if path in PYTHONPATHS:
        PYTHONPATHS.remove(path)
        os.environ["PYTHONPATH"] = ":".join(PYTHONPATHS)

def set_argv(cmd: str, expandvars: bool = True):
    """
    Modifies sys.argv based on a given command line string.

    Parameters
    ----------
    cmd : str
        The command line string to parse into sys.argv.
    expandvars : bool, optional
        Whether to expand environment variables in cmd. Default is True.
    """
    if expandvars:
        cmd = os.path.expandvars(cmd)
    # Use shlex.split to correctly parse the command line string into arguments,
    # handling cases with quotes and escaped characters appropriately.
    parsed_args = shlex.split(cmd)
    sys.argv = parsed_args


class StackLimitStatus(DescriptiveEnum):
    """Outcome of :func:`set_unlimited_stacksize`, described for the user."""

    UNLIMITED = (0, "The stack size is set to unlimited.")
    HARD_LIMIT = (1, "The stack size is set to the hard limit of this system.")
    UNCHANGED = (
        2,
        "The stack size is left unchanged: the main thread keeps the stack "
        "size Python started with.",
    )
    UNSUPPORTED = (
        3,
        "The stack size is left unchanged: this platform does not allow "
        "changing it.",
    )
    # the kernel leaves at least 128 MiB below the stack, MIN_GAP in
    # https://github.com/torvalds/linux/blob/v6.8/mm/util.c
    RANDOMIZATION_OFF = (
        4,
        "The stack size is set to unlimited, but address-space randomization "
        "is off (gdb, 'setarch -R' or kernel.randomize_va_space = 0), so the "
        "main thread's stack can grow only into the room left when Python "
        "started, 128 MiB unless the stack limit was higher then; run "
        "'ulimit -s unlimited' before starting Python for an unlimited stack.",
    )


@functools.cache
def set_unlimited_stacksize() -> StackLimitStatus:
    """
    Raise the stack size limit of the main thread as far as the system allows.

    Building a large workspace makes ROOT recurse deeply, which can overflow
    the default stack. The soft limit is raised to the hard limit, which is
    unlimited on most Linux systems. The work is done once per process.

    Returns
    -------
    StackLimitStatus
        ``UNLIMITED`` when the main thread's stack can grow without a size
        limit; otherwise the reason it cannot, with a description for the
        user.
    """
    if sys.platform == "darwin":
        # the Python executable fixes the main thread's stack size when it
        # starts, and the stack size limit, ulimit included, does not change it
        return StackLimitStatus.UNCHANGED
    try:
        import resource
    except ImportError:
        return StackLimitStatus.UNSUPPORTED
    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    if soft == resource.RLIM_INFINITY:
        # unlimited before Python started, so the stack has room to grow
        return StackLimitStatus.UNLIMITED
    # RLIM_INFINITY is -1 on Linux, so the limits are compared for equality
    if soft != hard:
        try:
            resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
        except (ValueError, OSError):
            return StackLimitStatus.UNCHANGED
    if hard != resource.RLIM_INFINITY:
        return StackLimitStatus.HARD_LIMIT
    try:
        with open("/proc/self/personality") as stream:
            personality = int(stream.read(), 16)
        with open("/proc/sys/kernel/randomize_va_space") as stream:
            randomize_va_space = int(stream.read())
    except (OSError, ValueError):
        return StackLimitStatus.UNLIMITED
    if randomize_va_space != 0 and not (personality & _ADDR_NO_RANDOMIZE):
        return StackLimitStatus.UNLIMITED
    return StackLimitStatus.RANDOMIZATION_OFF
