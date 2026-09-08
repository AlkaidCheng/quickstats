"""
Tests for quickstats/utils/roofit_utils.py
"""

from __future__ import annotations

import pytest

from quickstats.utils.roofit_utils import construct_categorized_pdf_dataset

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
