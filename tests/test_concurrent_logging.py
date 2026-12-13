"""Check log output and interpreter lifetimes across repeated fits."""

import os
import sys
from pathlib import Path

import pytest

from quickstats.concurrent.logging import redirect_log
from quickstats.utils.common_utils import redirect_stdout_test

ROOT = pytest.importorskip("ROOT")


def test_log_restore_reuses_compiled_code(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    """Repeated restores must not register a new interpreter function per fit."""
    previous = sys.stdout
    path = str(tmp_path / "fit.log")

    def write_log() -> int:
        with redirect_log(path):
            print("python fit", flush=True)
            os.write(1, b"native fit\n")
        return ROOT.gROOT.GetListOfGlobalFunctions(True).GetSize()

    write_log()
    before = write_log()
    for _ in range(3):
        assert write_log() == before
    assert sys.stdout is previous
    os.write(1, b"after fit\n")
    assert "after fit" in capfd.readouterr().out
    assert Path(path).read_text().splitlines() == ["python fit", "native fit"]


def test_failed_fit_restores_output(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    previous = sys.stdout
    path = tmp_path / "failed.log"
    with redirect_log(str(path)):
        raise RuntimeError("fit failed")

    assert sys.stdout is previous
    os.write(1, b"after failure\n")
    assert "after failure" in capfd.readouterr().out
    assert "RuntimeError: fit failed" in path.read_text()


def test_decorated_call_restores_output_and_propagates_errors(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    @redirect_stdout_test
    def run_fit(logfile_path: str) -> None:
        print("starting fit", flush=True)
        os.write(1, b"native fit\n")
        raise RuntimeError("fit failed")

    previous = sys.stdout
    path = tmp_path / "decorated.log"
    with pytest.raises(RuntimeError, match="fit failed"):
        run_fit(logfile_path=str(path))
    assert sys.stdout is previous
    os.write(1, b"after failure\n")
    assert "after failure" in capfd.readouterr().out
    assert path.read_text().splitlines() == ["starting fit", "native fit"]
