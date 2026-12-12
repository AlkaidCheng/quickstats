"""
Tests for quickstats/interface/root/RooFitResult.py
"""

from __future__ import annotations

import pytest

from quickstats.interface.root.RooFitResult import RooFitResult

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")


@pytest.fixture
def fit_result() -> RooFitResult:
    """The fit of a Gaussian with a floating mean and width to seven entries."""
    x = ROOT.RooRealVar("x", "x", -5.0, 5.0)
    mean = ROOT.RooRealVar("mean", "mean", 0.2, -2.0, 2.0)
    sigma = ROOT.RooRealVar("sigma", "sigma", 1.1, 0.1, 5.0)
    pdf = ROOT.RooGaussian("gauss", "gauss", x, mean, sigma)
    dataset = ROOT.RooDataSet("data", "data", ROOT.RooArgSet(x))
    for value in (-1.5, -0.5, 0.0, 0.3, 0.8, 1.6, 2.1):
        x.setVal(value)
        dataset.add(ROOT.RooArgSet(x))
    result = pdf.fitTo(dataset, ROOT.RooFit.Save(), ROOT.RooFit.PrintLevel(-1))
    return RooFitResult(result)


class TestDictionarySource:

    def test_a_dictionary_from_to_dict_rebuilds_the_result(self, fit_result):
        source = fit_result.to_dict()
        assert RooFitResult(source).to_dict() == source


class TestMatrixDataFrames:

    @pytest.mark.parametrize(
        "method, matrix",
        [
            ("get_correlation_matrix_dataframe", "correlation_matrix"),
            ("get_covariance_matrix_dataframe", "covariance_matrix"),
        ],
        ids=["correlation", "covariance"],
    )
    def test_rows_and_columns_are_the_floating_parameters(self, fit_result, method, matrix):
        dataframe = getattr(fit_result, method)()
        assert list(dataframe.index) == list(dataframe.columns) == ["mean", "sigma"]
        assert (dataframe.to_numpy() == getattr(fit_result, matrix)).all()


class TestSummaryText:

    def test_a_result_without_statistics_lists_none(self, fit_result):
        parameters_text = fit_result.get_summary_text(show_stats=False)
        assert fit_result.get_summary_text() == parameters_text + "Statistics:\n\n"


class TestMatrixElements:

    @pytest.mark.parametrize(
        "method, matrix",
        [("correlation", "correlation_matrix"), ("covariance", "covariance_matrix")],
        ids=["correlation", "covariance"],
    )
    def test_an_element_is_a_python_float(self, fit_result, method, matrix):
        value = getattr(fit_result, method)("mean", "sigma")
        assert type(value) is float
        assert value == getattr(fit_result, matrix)[0, 1]
