"""Check the numerical summary and the optional native fit state."""

from pathlib import Path

import pytest

ROOT = pytest.importorskip("ROOT")

from quickstats.components import ExtendedMinimizer, Likelihood  # noqa: E402
from quickstats.concurrent import ParameterisedLikelihood  # noqa: E402
from quickstats.interface.root import RooWorkspace  # noqa: E402
from tests.test_extended_model_workspace import build_extended_workspace  # noqa: E402


@pytest.fixture
def workspace_path(tmp_path: Path) -> str:
    path = str(tmp_path / "fit.root")
    build_extended_workspace("w").writeToFile(path)
    return path


@pytest.mark.parametrize(
    "mode, coordinate, snapshots",
    [
        ("uncond", None, ["uncondFit"]),
        ("cond", {"mu": 4.0}, ["condFit"]),
        ("hybrid", {"mu": 4.0}, ["uncondFit", "condFit"]),
        ("nominal", None, ["nllFit"]),
        ("nofit", None, ["uncondFit"]),
    ],
)
def test_snapshot_and_result_are_independent(
    workspace_path: str, mode: str, coordinate: dict | None, snapshots: list[str]
) -> None:
    def fit(save_snapshot: bool = True, save_result: bool = True) -> dict:
        likelihood = Likelihood(workspace_path, poi_name="mu", verbosity="ERROR")
        if save_snapshot and save_result:
            summary = likelihood.nll_fit(coordinate, mode=mode)
        else:
            summary = likelihood.nll_fit(
                coordinate, mode=mode, save_snapshot=save_snapshot, save_result=save_result,
            )
        assert likelihood.model is not None
        for name in snapshots:
            assert bool(likelihood.model.workspace.getSnapshot(name)) is save_snapshot
        if mode == "nominal":
            assert bool(likelihood.roofit_result) is save_result
        else:
            assert isinstance(likelihood.roofit_result, dict)
            for name in snapshots:
                key = name.removesuffix("Fit")
                assert bool(likelihood.roofit_result[key]) is (save_result and mode != "nofit")
                summary[f"{key}_fit"].pop("time")
        summary.pop("total_time")
        return summary

    default = fit()
    assert fit(save_snapshot=False) == default
    assert fit(save_result=False) == default
    assert fit(save_snapshot=False, save_result=False) == default


def test_repeated_fit_clears_result_and_preserves_saved_snapshot(workspace_path: str) -> None:
    likelihood = Likelihood(workspace_path, poi_name="mu", verbosity="ERROR")
    likelihood.nll_fit({"mu": 4.0}, mode="cond")
    assert likelihood.minimizer is not None
    assert likelihood.minimizer.fit_result
    likelihood.nll_fit({"mu": 6.0}, mode="cond", save_snapshot=False, save_result=False)
    assert likelihood.minimizer.fit_result is None
    assert isinstance(likelihood.roofit_result, dict)
    assert likelihood.roofit_result["cond"] is None
    assert likelihood.model is not None
    snapshot = likelihood.model.workspace.getSnapshot("condFit")
    assert snapshot.find("mu").getVal() == 4.0


@pytest.mark.parametrize("cache_ws", [False, True])
def test_scan_skips_results_and_exports_requested_snapshots(
    workspace_path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache_ws: bool
) -> None:
    def unexpected_save(self: ExtendedMinimizer) -> None:
        pytest.fail("A scan should not copy the RooFitResult")

    monkeypatch.setattr(ExtendedMinimizer, "save_fit_result", unexpected_save)
    scan = ParameterisedLikelihood(
        workspace_path, "mu=4_5_1", outdir=str(tmp_path), parallel=0,
        cache_ws=cache_ws, save_log=False, verbosity="ERROR",
    )
    scan.run()
    files = list((tmp_path / "cache").glob("*.root"))
    assert len(files) == (3 if cache_ws else 0)
    coordinates = []
    for path in files:
        with ROOT.TFile.Open(str(path)) as source:
            workspace = RooWorkspace.read_from_file(source, "w")
        if path.stem.endswith("_uncond"):
            assert workspace.getSnapshot("uncondFit")
        else:
            snapshot = workspace.getSnapshot("condFit")
            coordinates.append(snapshot.find("mu").getVal())
    if cache_ws:
        assert sorted(coordinates) == [4.0, 5.0]
