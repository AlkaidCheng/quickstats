import pytest

from quickstats.interface.root import RooArgSet

ROOT = pytest.importorskip("ROOT")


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
