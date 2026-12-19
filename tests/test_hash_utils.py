"""Check file and JSON digests independently of ROOT."""

import hashlib
import math
from pathlib import Path

import pytest

from quickstats.utils import hash_utils


@pytest.mark.parametrize("data", [b"", bytes(range(256)) * 1024 + b"tail"])
def test_file_digest(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "input file"
    path.write_bytes(data)
    assert hash_utils.file_digest(path) == hashlib.sha256(data).hexdigest()


def test_batch_hashes_each_resolved_file_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "data.csv"
    source.write_bytes(b"first")
    reads = []
    digest = hash_utils.file_digest

    def record_read(path: Path) -> str:
        reads.append(path)
        return digest(path)

    monkeypatch.setattr(hash_utils, "file_digest", record_read)
    alias = tmp_path / ".." / tmp_path.name / source.name
    first, missing, second, unsupported = hash_utils.file_fingerprints(
        [source, tmp_path / "missing", str(alias), None]
    )
    assert first == second == (source.resolve(), hashlib.sha256(b"first").hexdigest())
    assert missing is None and unsupported is None
    assert reads == [source.resolve()]

    source.write_bytes(b"changed")
    assert hash_utils.file_fingerprints([source]) != [first]
    assert reads == [source.resolve(), source.resolve()]


def test_identical_files_keep_distinct_paths(tmp_path: Path) -> None:
    source = tmp_path / "data.txt"
    copy = tmp_path / "copy.txt"
    source.write_bytes(b"same contents")
    copy.write_bytes(source.read_bytes())
    left, right = hash_utils.file_fingerprints([source, copy])
    assert left is not None and right is not None
    assert left[0] != right[0]
    assert left[1] == right[1]


def test_json_checksum_preserves_sequence_order_and_rejects_unstable_values() -> None:
    original = hash_utils.json_checksum({"a": [1, 2], "b": None})
    assert hash_utils.json_checksum({"b": None, "a": [1, 2]}) == original
    assert hash_utils.json_checksum({"a": [2, 1], "b": None}) != original
    with pytest.raises(TypeError):
        hash_utils.json_checksum(object())
    with pytest.raises(ValueError):
        hash_utils.json_checksum(math.nan)
    assert hash_utils.json_checksum(math.nan, allow_nan=True) == hashlib.sha256(b"NaN").hexdigest()
