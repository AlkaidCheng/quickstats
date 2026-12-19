"""Exercise the native ROOT command and a scan with no compiled extensions."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import quickstats
from quickstats.core import root_specs


@pytest.mark.parametrize("use_rootsys", [True, False])
def test_windows_version_uses_batch_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, use_rootsys: bool
) -> None:
    rootsys = tmp_path / "ROOT installation" if use_rootsys else None
    command = rootsys / "bin" / "root-config.bat" if rootsys else Path("root-config.bat")

    def run(args: list[str], error_msg: str) -> str:
        assert args == [str(command), "--version"]
        return "6.40.06"

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(root_specs, "get_rootsys", lambda: rootsys)
    monkeypatch.setattr(root_specs, "run_command", run)
    root_specs.get_config_cmd.cache_clear()
    try:
        assert root_specs.get_installed_version() == (6, 40, 6)
    finally:
        root_specs.get_config_cmd.cache_clear()


@pytest.mark.skipif(sys.platform != "win32", reason="Requires native Windows and MSVC")
def test_scan_builds_and_reuses_windows_libraries(tmp_path: Path) -> None:
    pytest.importorskip("ROOT")
    ci = Path(__file__).resolve().parents[1] / ".ci"
    reference = ci / "bbyy"
    # A previous test may have built the libraries in the installed package.
    directory = tmp_path / "scan with spaces"
    package = directory / "quickstats"
    shutil.copytree(
        Path(quickstats.__file__).parent,
        package,
        ignore=shutil.ignore_patterns("__pycache__", "*_cxx*", "*.pcm"),
    )

    def scan(workers: int) -> None:
        output = directory / f"scan-{workers}"
        subprocess.run(
            [
                sys.executable, "-c", "from quickstats.clis import cli; cli()",
                "likelihood_scan", "-i", str(reference / "bbyy.root"),
                "--param_expr", "kl=0_1_1", "--parallel", str(workers),
                "--no-cache", "--outdir", str(output),
            ],
            cwd=directory, check=True, timeout=300,
        )
        subprocess.run(
            [sys.executable, ci / "compare_fit_outputs.py", reference / "kl.json", output / "kl.json"],
            check=True,
        )

    def library_times() -> dict[str, int]:
        return {
            path.name: path.stat().st_mtime_ns
            for path in (package / "macros").glob("*/*_cxx.dll")
        }

    scan(2)
    compiled = library_times()
    assert "QuickStatsCore_cxx.dll" in compiled
    scan(0)
    assert library_times() == compiled
