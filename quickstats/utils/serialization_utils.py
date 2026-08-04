"""Helpers for reading serialized data files (JSON, YAML and TOML)."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any, Optional, Union

import yaml


def _load_json(filename: str) -> Any:
    with open(filename) as file:
        return json.load(file)


def _load_yaml(filename: str) -> Any:
    with open(filename) as file:
        return yaml.safe_load(file)


def _load_toml(filename: str) -> Any:
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib
        except ImportError as error:
            raise ImportError(
                'parsing a TOML file requires Python >= 3.11 or the tomli '
                'package'
            ) from error
    with open(filename, 'rb') as file:
        return tomllib.load(file)


# data file loaders keyed by format name (the file extension, without the dot)
DATA_FILE_LOADERS: dict[str, Callable[[str], Any]] = {
    'json': _load_json,
    'yaml': _load_yaml,
    'yml': _load_yaml,
    'toml': _load_toml,
}


def load_data_file(
    filename: Union[str, os.PathLike],
    fmt: Optional[str] = None,
) -> Any:
    """Parse a serialized data file, detecting the format from its extension.

    Parameters
    ----------
    filename : str or os.PathLike
        Path to the data file. Supported formats are JSON (``.json``),
        YAML (``.yaml`` / ``.yml``) and TOML (``.toml``).
    fmt : str, optional
        Explicit format overriding the extension detection, given as a
        format name (``'yaml'``) or an extension (``'.yaml'``), case
        insensitive. Use it for a file whose extension does not reflect
        its format.

    Returns
    -------
    Any
        The parsed content (typically a dict).

    Raises
    ------
    ValueError
        If the format is unsupported, the file has no extension and no
        `fmt` is given, or the content fails to parse.
    FileNotFoundError
        If the file does not exist.

    Examples
    --------
    >>> data = load_data_file('analysis.yaml')
    >>> data = load_data_file('analysis.txt', fmt='json')
    """
    filename = os.fspath(filename)
    if fmt is None:
        fmt = os.path.splitext(filename)[1]
        if not fmt:
            raise ValueError(
                f'cannot detect the data format of {filename!r} (no file '
                'extension); pass `fmt` explicitly '
                f'(supported: {", ".join(sorted(DATA_FILE_LOADERS))})'
            )
    fmt = fmt.lower().lstrip('.')
    loader = DATA_FILE_LOADERS.get(fmt)
    if loader is None:
        raise ValueError(
            f'unsupported data file format {fmt!r} for {filename!r} '
            f'(supported: {", ".join(sorted(DATA_FILE_LOADERS))})'
        )
    try:
        return loader(filename)
    except (OSError, ImportError):
        raise
    except Exception as error:
        raise ValueError(
            f'failed to parse the {fmt} data file {filename!r}: {error}'
        ) from error
