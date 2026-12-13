"""Check native RooFit lifetimes across repeated operations in fresh processes."""

import gc
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = pytest.importorskip("ROOT")

from quickstats.components import ExtendedMinimizer, ExtendedModel  # noqa: E402
from tests.test_extended_model_workspace import build_extended_workspace, native_ref  # noqa: E402
from tests.test_ws_combination import make_combiner  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def test_optional_scope_becomes_available_after_declaration() -> None:
    from quickstats.components.caching_nll_wrapper import get_cms_scope

    name = "QuickstatsLateScope"
    assert get_cms_scope(name) is None
    assert ROOT.gInterpreter.Declare(f"namespace {name} {{ int value = 42; }}")
    assert get_cms_scope(name).value == 42


def _cached_scan(directory: Path) -> None:
    from quickstats.clis import cli

    reference = REPO / ".ci" / "bbyy"
    cli.main(
        args=[
            "likelihood_scan", "-i", str(reference / "bbyy.root"), "--param_expr", "kl=0_1_1",
            "--cache-ws", "--parallel", "0", "--no-cache", "--outdir", str(directory), "-v", "ERROR",
        ],
        standalone_mode=False,
    )
    expected = json.loads((reference / "kl.json").read_text())
    result = json.loads((directory / "kl.json").read_text())
    assert result["status"] == expected["status"]
    for key in ("kl", "nll"):
        assert result[key] == pytest.approx(expected[key], rel=1e-6, abs=1e-8)


def _write_model(directory: Path) -> str:
    path = str(directory / "model.root")
    build_extended_workspace("w").writeToFile(path)
    return path


def _failed_load(directory: Path) -> None:
    path = _write_model(directory)
    with pytest.raises(RuntimeError, match='failed to load model config "missing"'):
        ExtendedModel.load_ws(path, mc_name="missing")


def _retained_config(directory: Path) -> None:
    file, workspace, config = ExtendedModel.load_ws(_write_model(directory))
    file_ref = native_ref(file)
    workspace_ref = native_ref(workspace)
    del file, workspace
    gc.collect()
    assert file_ref.GetObject()
    assert workspace_ref.GetObject()
    assert config.GetParametersOfInterest().find("mu").getVal() == 5.0


def _retained_nll(_directory: Path) -> None:
    workspace = build_extended_workspace("w")
    workspace_ref = native_ref(workspace)
    minimizer = ExtendedMinimizer(workspace.pdf("pdf"), workspace.data("combData"), verbosity="ERROR")
    nll = minimizer.create_nll()
    nll_ref = native_ref(nll)
    initial = nll.getVal()
    del minimizer, workspace
    gc.collect()
    assert workspace_ref.GetObject()
    workspace_ref.GetObject().var("mu").setVal(6.0)
    assert nll.getVal() > initial
    del nll
    gc.collect()
    assert not nll_ref.GetObject()


def _combination(directory: Path) -> None:
    combiner = make_combiner(directory)
    combiner.create_combined_workspace(save_rename_ws=True, save_combine_ws=True, import_class_code=False)
    assert combiner.comb_ws.data("combData").numEntries() == 3
    assert combiner.comb_ws.obj("ModelConfig").GetPdf().GetName() == "combPdf"


def _toys(_directory: Path) -> None:
    model = ExtendedModel(build_extended_workspace("w"), verbosity="ERROR")
    for binned in (False, True):
        toys = model.generate_toys(
            n_toys=2, seed=[1, 2], binned=binned, randomize_globs=False, do_import=False
        )
        assert len(toys) == 2
        assert all(toy.sumEntries() > 0 for toy in toys)


WORKFLOWS = {
    "cached_scan": _cached_scan,
    "failed_load": _failed_load,
    "retained_config": _retained_config,
    "retained_nll": _retained_nll,
    "combination": _combination,
    "toys": _toys,
}


def _native_counts() -> dict[str, int]:
    """Count live C++ objects after releasing unreachable Python proxies."""
    gc.collect()
    ROOT.gObjectTable.UpdateInstCount()
    classes = (ROOT.TFile, ROOT.RooWorkspace, ROOT.RooStats.ModelConfig, ROOT.RooDataSet, ROOT.RooRealVar)
    return {cls.Class().GetName(): cls.Class().GetInstanceCount() for cls in classes}


@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_native_lifetimes(workflow: str, tmp_path: Path) -> None:
    """Keep ROOT's process-wide object tracking separate from other tests."""
    subprocess.run(
        [sys.executable, "-m", "tests.test_roofit_lifetimes", workflow, str(tmp_path)],
        cwd=REPO, check=True, timeout=180,
    )


if __name__ == "__main__":
    run = WORKFLOWS[sys.argv[1]]
    root = Path(sys.argv[2])
    ROOT.TObject.SetObjectStat(True)
    assert ROOT.TObject.GetObjectStat()
    # Warm up lazy ROOT caches, then repeat with fresh outputs.
    run(root)
    before = _native_counts()
    repeat = root / "repeat"
    repeat.mkdir()
    run(repeat)
    after = _native_counts()
    assert after == before, (before, after)
