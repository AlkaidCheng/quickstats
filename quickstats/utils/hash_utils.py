"""Compute SHA-256 digests for files and JSON values."""

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def file_digest(path: str | os.PathLike[str]) -> str:
    """Return the SHA-256 hex digest of a file using bounded memory."""
    digest = hashlib.sha256()
    buffer = memoryview(bytearray(256 * 1024))
    with open(path, "rb", buffering=0) as stream:
        while size := stream.readinto(buffer):
            digest.update(buffer[:size])
    return digest.hexdigest()


def file_fingerprints(
    filenames: Iterable[str | os.PathLike[str] | None],
) -> list[tuple[Path, str] | None]:
    """Return (resolved path, SHA-256) pairs in input order.

    A missing or unsupported input gives None. Keep files stable during
    the call. Each resolved file is hashed once and read again next time.
    """
    paths: dict[Path, Path] = {}
    found: dict[Path, tuple[Path, str] | None] = {}
    results: list[tuple[Path, str] | None] = []
    for filename in filenames:
        if not isinstance(filename, (str, os.PathLike)):
            results.append(None)
            continue
        source = Path(filename)
        if source not in paths:
            paths[source] = source.resolve()
        path = paths[source]
        if path not in found:
            found[path] = (path, file_digest(path)) if path.is_file() else None
        results.append(found[path])
    return results


def json_checksum(value: Any, *, allow_nan: bool = False) -> str:
    """Hash sorted JSON, rejecting non-finite numbers unless explicitly allowed."""
    encoded = json.dumps(value, sort_keys=True, allow_nan=allow_nan).encode()
    return hashlib.sha256(encoded).hexdigest()
