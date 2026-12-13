import gc

import pytest

from quickstats.interface.cppyy import is_null_ptr
from quickstats.interface.root import RooArgSet
from quickstats.interface.root.helper import take_ownership

ROOT = pytest.importorskip("ROOT")


@pytest.mark.parametrize("size", [0, 1, 3])
def test_iter_args_releases_set_and_keeps_borrowed_arguments(size: int) -> None:
    from tests.test_extended_model_workspace import native_ref

    variables = [ROOT.RooRealVar(f"x{i}", "", float(i)) for i in range(size)]
    args = ROOT.RooArgSet(*variables)
    ref = native_ref(args)
    expected = [args[i].GetName() for i in range(size)]
    members = RooArgSet.iter_args(args)
    del args

    assert not is_null_ptr(ref.GetObject())
    result = list(members)
    gc.collect()

    assert is_null_ptr(ref.GetObject())
    assert [arg.GetName() for arg in result] == expected
    assert all(arg.__python_owns__ for arg in variables)
    for arg in result:
        arg.setVal(10.0)
    assert all(var.getVal() == 10.0 for var in variables)


def test_iter_args_preserves_workspace_ownership() -> None:
    ws = ROOT.RooWorkspace("w")
    ws.factory("x[1,0,2]")
    args = ROOT.RooArgSet(ws.var("x"))

    (arg,) = RooArgSet.iter_args(args)
    del args

    assert not arg.__python_owns__
    arg.setVal(1.5)
    assert ws.var("x").getVal() == 1.5


def test_get_single_returns_original_variable() -> None:
    x = ROOT.RooRealVar("x", "x", 1.0)
    args = ROOT.RooArgSet(x)

    arg = RooArgSet.get_single(args)

    assert arg is x
    assert arg.__python_owns__
    assert args.__python_owns__
    assert args.getSize() == 1


def test_get_single_preserves_workspace_ownership() -> None:
    ws = ROOT.RooWorkspace("w")
    ws.factory("x[1,0,2]")
    x = ws.var("x")
    args = ROOT.RooArgSet(x)

    arg = RooArgSet.get_single(args)
    del args

    assert arg is x
    assert not arg.__python_owns__
    arg.setVal(1.5)
    assert ws.var("x").getVal() == 1.5


@pytest.mark.parametrize("size", [0, 2])
def test_get_single_rejects_wrong_size(size: int) -> None:
    variables = [ROOT.RooRealVar(f"x{i}", "", 1.0) for i in range(size)]
    args = ROOT.RooArgSet(*variables)

    with pytest.raises(ValueError, match=f"found {size}"):
        RooArgSet.get_single(args)


def test_add_snapshot_keeps_copies_until_target_is_released() -> None:
    from tests.test_extended_model_workspace import native_ref

    x = ROOT.RooRealVar("x", "x", 1.0)
    y = ROOT.RooRealVar("y", "y", 2.0)
    target = ROOT.RooArgSet()
    RooArgSet.add_snapshot(target, ROOT.RooArgSet(x))
    first = native_ref(target.find("x"))
    x.setVal(3.0)
    RooArgSet.add_snapshot(target, ROOT.RooArgSet(x, y))
    second = native_ref(target.find("y"))
    y.setVal(4.0)
    gc.collect()

    assert not target.isOwning()
    assert target.getSize() == 2
    assert target.find("x").getVal() == 1.0
    assert target.find("y").getVal() == 2.0
    del target
    gc.collect()
    assert is_null_ptr(first.GetObject())
    assert is_null_ptr(second.GetObject())


def test_add_snapshot_keeps_formula_dependencies_independent() -> None:
    x = ROOT.RooRealVar("x", "x", 2.0)
    formula = ROOT.RooFormulaVar("square", "@0*@0", ROOT.RooArgList(x))
    target = ROOT.RooArgSet(x)
    RooArgSet.add_snapshot(target, ROOT.RooArgSet(formula))
    x.setVal(3.0)

    assert target.find("x").getVal() == 3.0
    assert target.find("square").getVal() == 4.0


def test_add_snapshot_releases_unused_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_extended_model_workspace import native_ref

    x = ROOT.RooRealVar("x", "x", 1.0)
    target = ROOT.RooArgSet(x)
    source = ROOT.RooArgSet(x)
    snapshot = source.snapshot
    refs = []

    def track_snapshot() -> "ROOT.RooArgSet":
        copy = snapshot()
        refs.append(native_ref(copy))
        return copy

    monkeypatch.setattr(source, "snapshot", track_snapshot)
    RooArgSet.add_snapshot(target, ROOT.RooArgSet())
    RooArgSet.add_snapshot(target, source)
    gc.collect()

    assert RooArgSet.get_single(target) is x
    assert all(is_null_ptr(ref.GetObject()) for ref in refs)


def test_add_snapshot_rejects_owning_and_workspace_sets() -> None:
    ws = ROOT.RooWorkspace("w")
    ws.factory("x[1,0,2]")
    ws.defineSet("vars", "x")
    source = ROOT.RooArgSet(ws.var("x"))
    owning = take_ownership(source.snapshot())

    for target in (owning, ws.set("vars")):
        with pytest.raises(ValueError, match="target"):
            RooArgSet.add_snapshot(target, source)


def test_add_snapshot_preserves_members_added_before_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = ROOT.RooRealVar("x", "x", 1.0)
    target = ROOT.RooArgSet()
    add = target.add

    def add_then_raise(snapshot: "ROOT.RooArgSet", silent: bool) -> None:
        add(snapshot, silent)
        raise RuntimeError("interrupted after insertion")

    monkeypatch.setattr(target, "add", add_then_raise)
    with pytest.raises(RuntimeError, match="interrupted"):
        RooArgSet.add_snapshot(target, ROOT.RooArgSet(x))
    gc.collect()
    assert target.find("x").getVal() == 1.0
