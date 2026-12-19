"""Exercise workspace export and result reuse in a serial likelihood scan."""

import json
from pathlib import Path

import pytest

ROOT = pytest.importorskip("ROOT")

from quickstats.components import Likelihood  # noqa: E402
from quickstats.concurrent import ParameterisedLikelihood  # noqa: E402
from quickstats.interface.root import RooWorkspace  # noqa: E402
from tests.test_extended_model_workspace import build_extended_workspace  # noqa: E402


@pytest.fixture
def scan(tmp_path: Path) -> ParameterisedLikelihood:
    path = str(tmp_path / "input.root")
    build_extended_workspace("w").writeToFile(path)
    return ParameterisedLikelihood(
        path, "mu=4_5_1", outdir=str(tmp_path), parallel=0,
        cache_ws=True, save_log=False, verbosity="ERROR",
    )


def test_workspace_export_preserves_cached_results(
    scan: ParameterisedLikelihood, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan.run()
    cache = tmp_path / "cache"
    reference = json.loads((cache / "mu_uncond.json").read_text())
    assert not (cache / "mu_uncond").exists()
    summary = (tmp_path / "mu.json").read_text()
    assert reference["uncond_fit"]["nll"] == json.loads(summary)["nll"][0]
    with ROOT.TFile.Open(str(cache / "mu_uncond.root")) as source:
        workspace = RooWorkspace.read_from_file(source, "w")
    assert workspace.getSnapshot("uncondFit")

    def unexpected_fit(*args, **kwargs):
        pytest.fail("A complete cache should not repeat any fit")

    monkeypatch.setattr(Likelihood, "nll_fit", unexpected_fit)
    scan.run()
    assert (tmp_path / "mu.json").read_text() == summary


def test_workspace_export_retries_only_missing_outputs(
    scan: ParameterisedLikelihood, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scan.cache_ws = False
    scan.run()
    cache = tmp_path / "cache"
    assert (cache / "mu_uncond.json").is_file()
    assert not list(cache.glob("*.root"))
    scan.cache_ws = True
    scan.run()
    assert len(list(cache.glob("*.root"))) == 3

    missing = cache / "mu_4p0.root"
    missing.unlink()
    calls = []
    fit = Likelihood.nll_fit

    def record_fit(self, poi_val, **kwargs):
        calls.append(poi_val)
        return fit(self, poi_val, **kwargs)

    monkeypatch.setattr(Likelihood, "nll_fit", record_fit)
    scan.run()
    assert calls == [{"mu": 4.0}]
    assert missing.is_file()


def test_each_input_has_its_own_reference_json(tmp_path: Path) -> None:
    for sample in ("a", "b"):
        (tmp_path / f"{sample}.root").touch()
    scan = ParameterisedLikelihood(
        str(tmp_path), "mu=4_5_1", file_expr="<sample[S]>", uncond_snapshot="bestFit",
        outdir=str(tmp_path), verbosity="ERROR",
    )
    tasks, _ = scan.prepare_task_inputs()
    references = {Path(task["outname"]).name for task in tasks if task["poi_val"] is None}
    assert references == {"sample_a_mu_uncond.json", "sample_b_mu_uncond.json"}
