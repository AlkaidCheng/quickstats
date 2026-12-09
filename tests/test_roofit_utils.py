import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.utils.roofit_utils import get_gaus_response_variations  # noqa: E402


def test_gaus_response_variations():
    ws = ROOT.RooWorkspace("ws")
    ws.factory("prod::beta_alpha(beta[0.5], alpha[0,-5,5])")
    ws.factory("prod::response_term(magnitude[0.2], beta_alpha)")
    ws.factory("sum::response(nominal[1], response_term)")
    variations = get_gaus_response_variations(ws.var("alpha"), ws.function("response"))
    assert variations == {"nominal": 1.0, "low": 0.1, "high": 0.1, "type": "gaus"}
