import os
import re
import sys
import shlex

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


def set_unlimited_stacksize():
    import resource
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
