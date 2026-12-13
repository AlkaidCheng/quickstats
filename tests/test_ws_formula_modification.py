import unittest

import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.components.workspaces import XMLWSModifier  # noqa: E402


def build_original_workspace():
    """Helper to construct the original RooWorkspace and ModelConfig."""
    ws = ROOT.RooWorkspace("original")

    x = ROOT.RooRealVar("x", "x", -10, 10)
    y = ROOT.RooRealVar("y", "y", -10, 10)
    formula_var = ROOT.RooFormulaVar("formula_var", "x+y", ROOT.RooArgList(x, y))

    mean = ROOT.RooRealVar("mean", "Mean of Gaussian", 0, -10, 10)
    sigma = ROOT.RooRealVar("sigma", "Width of Gaussian", 1, 0.1, 10)
    gauss_pdf = ROOT.RooGaussian("gauss_pdf", "Gaussian PDF", formula_var, mean, sigma)

    cate = ROOT.RooCategory("cate_orig", "cate_orig")
    cate.defineType("cat")

    pdf = ROOT.RooSimultaneous("pdf_orig", "Simultaneous PDF", cate)
    pdf.addPdf(gauss_pdf, "cat")

    mc = ROOT.RooStats.ModelConfig("ModelConfig", ws)
    mc.SetPdf(pdf)
    mc.SetNuisanceParameters(ROOT.RooArgSet(mean, sigma, y))
    ws.Import(mc)

    return ws, mc


class TestXMLWSModifierRenameVariables(unittest.TestCase):

    # (label, correct_formula)
    RENAME_CASES = [
        ("rename_only", False),
        ("with_correct_formula", True),
    ]

    # (label, correct_formula, expected expression)
    EXPRESSION_CASES = [
        ("rename_only_keeps_the_named_expression", False, "x+y"),
        ("correct_formula_switches_to_index_notation", True, "@0+@1"),
    ]

    def setUp(self):
        self.ws_orig, self.mc_orig = build_original_workspace()
        self.modifier = XMLWSModifier(source={}, unlimited_stack=False)
        self.rename_map = {"y": "y_new"}

    def _modify(self, name, correct_formula):
        """Apply the rename map to a fresh workspace, correcting the formula
        expressions beforehand when asked."""
        ws_final = ROOT.RooWorkspace(name)
        if correct_formula:
            self.modifier.correct_formula(self.ws_orig, ws_final, self.rename_map)
        self.modifier.rename_variables(self.mc_orig, ws_final, self.rename_map)
        return ws_final

    def test_rename_variables(self):
        """y becomes y_new, the other variables, the category and both pdfs
        survive, and the formula picks up the new name -- whether or not the
        expressions were corrected first."""
        for label, correct_formula in self.RENAME_CASES:
            with self.subTest(label):
                ws_final = self._modify(f"final_{label}", correct_formula)

                self.assertNotEqual(ws_final.var("y_new"), ROOT.nullptr)
                self.assertEqual(ws_final.var("y"), ROOT.nullptr)

                self.assertNotEqual(ws_final.var("x"), ROOT.nullptr)
                self.assertNotEqual(ws_final.var("mean"), ROOT.nullptr)
                self.assertNotEqual(ws_final.var("sigma"), ROOT.nullptr)
                self.assertNotEqual(ws_final.cat("cate_orig"), ROOT.nullptr)

                self.assertNotEqual(ws_final.pdf("gauss_pdf"), ROOT.nullptr)
                self.assertNotEqual(ws_final.pdf("pdf_orig"), ROOT.nullptr)

                formula_var = ws_final.function("formula_var")
                self.assertNotEqual(formula_var, ROOT.nullptr)
                variable_names = {v.GetName() for v in formula_var.getVariables()}
                self.assertIn("y_new", variable_names)
                self.assertNotIn("y", variable_names)

    def test_formula_expression(self):
        """rename_variables alone leaves the expression naming its variables;
        correct_formula rewrites it to index notation first."""
        self.assertEqual(self.ws_orig.function("formula_var").expression(), "x+y")

        for label, correct_formula, expected in self.EXPRESSION_CASES:
            with self.subTest(label):
                ws_final = self._modify(f"expr_{label}", correct_formula)
                self.assertEqual(ws_final.function("formula_var").expression(), expected)

    def test_formula_inside_a_sum_is_corrected(self):
        """A formula summed by a RooAddition that another formula reads is
        rewritten to index notation as well."""
        ws = ROOT.RooWorkspace("with_sum")
        x = ROOT.RooRealVar("x", "x", 1, -10, 10)
        y = ROOT.RooRealVar("y", "y", 2, -10, 10)
        product = ROOT.RooFormulaVar("product", "x*y", ROOT.RooArgList(x, y))
        total = ROOT.RooAddition("total", "total", ROOT.RooArgList(product, x))
        ws.Import(ROOT.RooFormulaVar("shifted", "total+1", ROOT.RooArgList(total)))

        ws_final = ROOT.RooWorkspace("final_with_sum")
        self.modifier.correct_formula(ws, ws_final, self.rename_map)
        product_final = ws_final.function("product")
        self.assertEqual(product_final.expression(), "@0*@1")
        self.assertEqual({v.GetName() for v in product_final.getVariables()}, {"x", "y_new"})

    def test_renamed_snapshot_keeps_the_saved_nuisance_values(self) -> None:
        source = self.ws_orig
        source.var("y").setVal(3.0)
        source.var("mean").setVal(1.5)
        source.saveSnapshot("fit", source.allVars())
        source.var("y").setVal(0.0)
        target = ROOT.RooWorkspace("target")
        target.factory("y_new[0,-10,10]")
        target.factory("mean_new[0,-10,10]")
        target.factory("sigma[1,0.1,10]")
        target.factory("x[0,-10,10]")
        config = ROOT.RooStats.ModelConfig("ModelConfig")
        config.SetWS(target)

        self.modifier.copy_snapshot_variables(
            source, self.mc_orig, target, config, "fit", "nuisance_parameter",
            {"y": "y_new", "mean": "mean_new"},
        )

        saved = target.getSnapshot("fit")
        self.assertEqual(saved.find("y_new").getVal(), 3.0)
        self.assertEqual(saved.find("mean_new").getVal(), 1.5)
        self.assertEqual(saved.find("sigma").getVal(), 1.0)
        self.assertFalse(saved.find("x"))
        self.assertEqual(target.var("y_new").getVal(), 0.0)
        self.assertEqual(source.getSnapshot("fit").find("y").getVal(), 3.0)


if __name__ == "__main__":
    unittest.main()
