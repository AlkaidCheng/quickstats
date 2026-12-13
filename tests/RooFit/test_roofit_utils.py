"""
Tests for quickstats/utils/roofit_utils.py
"""

from __future__ import annotations

import gc

import numpy as np
import pytest

from quickstats.utils.roofit_utils import (
    construct_categorized_pdf_dataset,
    dataset_to_histogram,
    get_correlation_matrix,
    get_gaus_response_variations,
    get_gaussian_pdf_attributes,
    get_poisson_pdf_attributes,
    get_relevant_components,
    get_systematics_variations,
    variable_collection_to_dataframe,
)

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")


@pytest.fixture
def gaussian_and_data():
    """A Gaussian pdf with a weighted dataset of three entries of weight 2."""
    x = ROOT.RooRealVar("x", "x", 0.0, 10.0)
    x.setBins(5)
    mean = ROOT.RooRealVar("mean", "mean", 5.0)
    sigma = ROOT.RooRealVar("sigma", "sigma", 1.0)
    pdf = ROOT.RooGaussian("gauss", "gauss", x, mean, sigma)
    weight = ROOT.RooRealVar("w", "w", 1.0, 0.0, 10.0)
    dataset = ROOT.RooDataSet("data", "data", ROOT.RooArgSet(x, weight), ROOT.RooFit.WeightVar(weight))
    for value in (1.0, 3.0, 5.0):
        x.setVal(value)
        dataset.add(ROOT.RooArgSet(x), 2.0)
    return pdf, dataset, (x, mean, sigma, weight)


@pytest.mark.parametrize("collection_type", [ROOT.RooArgSet, ROOT.RooArgList])
@pytest.mark.parametrize("asym_error", [False, True])
def test_fit_table_releases_temporary_collection(
    collection_type: type[ROOT.RooAbsCollection], asym_error: bool
) -> None:
    from tests.test_extended_model_workspace import native_ref

    mu = ROOT.RooRealVar("mu", "mu", 1.0, 0.0, 5.0)
    mu.setError(0.3)
    mu.setAsymError(-0.2, 0.4)
    alpha = ROOT.RooRealVar("alpha", "alpha", 0.0, -5.0, 5.0)
    variables = [mu, alpha, mu] if collection_type is ROOT.RooArgList else [mu, alpha]
    args = collection_type(*variables)
    ref = native_ref(args)
    table = variable_collection_to_dataframe(args, asym_error=asym_error)
    del args
    gc.collect()

    assert not ref.GetObject()
    assert table.equals(variable_collection_to_dataframe(variables, asym_error=asym_error))
    assert table["name"].tolist() == [var.GetName() for var in variables]
    if asym_error:
        assert table.loc[0, ["errorlo", "errorhi"]].tolist() == [-0.2, 0.4]
    else:
        assert table.loc[0, "error"] == 0.3


def test_relevant_components_keep_the_original_factors(
    gaussian_and_data: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_extended_model_workspace import native_ref

    pdf, _, (x, mean, _, _) = gaussian_and_data
    product = ROOT.RooProdPdf("product", "", ROOT.RooArgList(pdf))
    get_components = product.getComponents
    refs = []

    def track_components() -> ROOT.RooArgSet:
        components = get_components()
        refs.append(native_ref(components))
        return components

    monkeypatch.setattr(product, "getComponents", track_components)
    matches = get_relevant_components(product, {pdf})
    gc.collect()
    assert refs and all(not ref.GetObject() for ref in refs)
    assert ROOT.addressof(matches.find(pdf.GetName())) == ROOT.addressof(pdf)

    factors = ROOT.RooProduct("factors", "", ROOT.RooArgList(x, mean))
    selected = get_relevant_components(factors, {x})
    assert selected.getSize() == 1
    assert ROOT.addressof(selected.find(x.GetName())) == ROOT.addressof(x)


def test_gaussian_pdf_attributes_as_dict(gaussian_and_data):
    pdf, _, _ = gaussian_and_data
    attributes = get_gaussian_pdf_attributes(ROOT.RooArgSet(pdf), fmt="dict")
    assert [entry["name"] for entry in attributes] == ["gauss"]
    assert attributes[0]["mean (name)"] == "mean"
    assert attributes[0]["sigma (value)"] == pytest.approx(1.0)


def test_poisson_pdf_attributes_as_dataframe():
    n = ROOT.RooRealVar("n", "n", 3.0, 0.0, 20.0)
    expected = ROOT.RooRealVar("expected", "expected", 4.0)
    pdf = ROOT.RooPoisson("pois", "pois", n, expected)
    attributes = get_poisson_pdf_attributes(ROOT.RooArgSet(pdf))
    assert list(attributes["name"]) == ["pois"]
    assert list(attributes["mean (name)"]) == ["expected"]


class TestConstructCategorizedPdfDataset:

    def test_the_inputs_name_the_outputs_by_default(self, gaussian_and_data):
        pdf, dataset, _ = gaussian_and_data
        sim_pdf, indexed = construct_categorized_pdf_dataset(pdf, dataset, "chan")
        assert (sim_pdf.GetName(), indexed.GetName()) == ("gauss", "data")
        assert indexed.sumEntries() == pytest.approx(6.0)

    def test_explicit_names_apply_to_both_outputs(self, gaussian_and_data):
        pdf, dataset, _ = gaussian_and_data
        sim_pdf, indexed = construct_categorized_pdf_dataset(
            pdf, dataset, "chan", pdf_name="simPdf", data_name="obsData"
        )
        assert (sim_pdf.GetName(), indexed.GetName()) == ("simPdf", "obsData")
        assert sim_pdf.ClassName() == "RooSimultaneous"

    def test_a_binned_dataset_takes_the_names_too(self, gaussian_and_data):
        pdf, dataset, variables = gaussian_and_data
        hist = ROOT.RooDataHist("hist", "hist", ROOT.RooArgSet(variables[0]), dataset)
        sim_pdf, indexed = construct_categorized_pdf_dataset(
            pdf, hist, "chan", pdf_name="simPdf", data_name="obsHist"
        )
        assert (sim_pdf.GetName(), indexed.GetName()) == ("simPdf", "obsHist")
        assert indexed.sumEntries() == pytest.approx(6.0)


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


def test_correlation_matrix_as_dataframe():
    ws = ROOT.RooWorkspace("ws")
    ws.factory("SUM::pdf(fraction[0.5,0,1]*Gaussian::gaussian(x[0,10], mean[5,0,10], sigma[2,0.1,10]),"
               " Exponential::exponential(x, slope[-0.1,-1,0]))")
    rng = np.random.default_rng(1234)
    values = np.concatenate([rng.normal(5, 1, 500), rng.exponential(5, 500)])
    values = values[(values > 0) & (values < 10)]
    data = ROOT.RooDataSet.from_numpy({"x": values}, ROOT.RooArgSet(ws.var("x")))
    result = ws.pdf("pdf").fitTo(data, ROOT.RooFit.Save(), ROOT.RooFit.PrintLevel(-1))
    df = get_correlation_matrix(result)
    names = [parameter.GetName() for parameter in result.floatParsFinal()]
    assert list(df.index) == names
    assert list(df.columns) == names
    for row in names:
        for column in names:
            assert df.loc[row, column] == pytest.approx(result.correlation(row, column))
