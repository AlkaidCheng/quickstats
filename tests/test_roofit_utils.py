import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.utils.roofit_utils import (  # noqa: E402
    dataset_to_histogram, get_gaus_response_variations, get_systematics_variations,
)


def test_gaus_response_variations():
    ws = ROOT.RooWorkspace("ws")
    ws.factory("prod::beta_alpha(beta[0.5], alpha[0,-5,5])")
    ws.factory("prod::response_term(magnitude[0.2], beta_alpha)")
    ws.factory("sum::response(nominal[1], response_term)")
    variations = get_gaus_response_variations(ws.var("alpha"), ws.function("response"))
    assert variations == {"nominal": 1.0, "low": 0.1, "high": 0.1, "type": "gaus"}


@pytest.mark.parametrize("evaluate_error", [True, False])
def test_dataset_to_histogram_errors(evaluate_error):
    x = ROOT.RooRealVar("x", "x", 0, 4)
    x.setBins(4)
    dataset = ROOT.RooDataSet("data", "data", ROOT.RooArgSet(x))
    for value in (0.5, 1.5, 1.6):
        x.setVal(value)
        dataset.add(ROOT.RooArgSet(x))
    histogram = dataset_to_histogram(dataset, evaluate_error=evaluate_error)
    assert list(histogram.bin_content) == [1.0, 2.0, 0.0, 0.0]
    assert histogram.has_errors() is evaluate_error


def test_systematics_variations_of_gaus_response():
    ws = ROOT.RooWorkspace("ws")
    ws.factory("prod::yield_times_beta(alpha_yield[0,-5,5], beta_yield[0.5])")
    ws.factory("prod::uncert_gaus_yield(yield_times_beta, uncert_sym_yield[0.2])")
    ws.factory("sum::response_yield(nominal_yield[1], uncert_gaus_yield)")
    ws.factory("Gaussian::alpha_yield_constr(glob_alpha_yield[0,-5,5], alpha_yield, 1)")
    variations = get_systematics_variations(
        [ws.var("alpha_yield")], [ws.pdf("alpha_yield_constr")], fmt="dict"
    )
    assert variations == {
        "alpha_yield": {
            "uncert_gaus_yield": {"nominal": 1.0, "low": 0.1, "high": 0.1, "type": "gaus"}
        }
    }
