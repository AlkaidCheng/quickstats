import unittest
import ROOT
from quickstats.components.workspaces import XMLWSModifier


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

    def setUp(self):
        self.ws_orig, self.mc_orig = build_original_workspace()
        self.modifier = XMLWSModifier(source={})
        self.rename_map = {"y": "y_new"}

    # ------------------------------------------------------------------
    # Original workspace sanity checks
    # ------------------------------------------------------------------

    def test_original_workspace_variables(self):
        """Original workspace should contain x, y, mean, sigma, cate_orig."""
        ws = self.ws_orig
        self.assertNotEqual(ws.var("x"),       ROOT.nullptr)
        self.assertNotEqual(ws.var("y"),       ROOT.nullptr)
        self.assertNotEqual(ws.var("mean"),    ROOT.nullptr)
        self.assertNotEqual(ws.var("sigma"),   ROOT.nullptr)
        self.assertNotEqual(ws.cat("cate_orig"), ROOT.nullptr)

    def test_original_workspace_has_no_y_new(self):
        """Original workspace should not contain y_new before any renaming."""
        self.assertEqual(self.ws_orig.var("y_new"), ROOT.nullptr)

    def test_original_formula_var_expression(self):
        """Original formula_var should use the formula 'x+y'."""
        formula_var = self.ws_orig.function("formula_var")
        self.assertNotEqual(formula_var, ROOT.nullptr)
        self.assertEqual(formula_var.formula().Data(), "x+y")

    def test_original_nuisance_parameters(self):
        """ModelConfig nuisance parameters should include mean, sigma, and y."""
        mc = self.ws_orig.obj("ModelConfig")
        nuis_params = mc.GetNuisanceParameters()
        param_names = {p.GetName() for p in nuis_params}
        self.assertIn("mean", param_names)
        self.assertIn("sigma", param_names)
        self.assertIn("y", param_names)

    # ------------------------------------------------------------------
    # Cell 2: rename_variables only
    # ------------------------------------------------------------------

    def test_rename_variables_renames_y_to_y_new(self):
        """After rename_variables, workspace should contain y_new not y."""
        ws_final1 = ROOT.RooWorkspace("final1")
        self.modifier.rename_variables(self.mc_orig, ws_final1, self.rename_map)

        self.assertNotEqual(ws_final1.var("y_new"), ROOT.nullptr)
        self.assertEqual(ws_final1.var("y"),        ROOT.nullptr)

    def test_rename_variables_preserves_other_vars(self):
        """rename_variables should preserve x, mean, sigma, and cate_orig."""
        ws_final1 = ROOT.RooWorkspace("final1")
        self.modifier.rename_variables(self.mc_orig, ws_final1, self.rename_map)

        self.assertNotEqual(ws_final1.var("x"),        ROOT.nullptr)
        self.assertNotEqual(ws_final1.var("mean"),     ROOT.nullptr)
        self.assertNotEqual(ws_final1.var("sigma"),    ROOT.nullptr)
        self.assertNotEqual(ws_final1.cat("cate_orig"), ROOT.nullptr)

    def test_rename_variables_formula_still_uses_original_expression(self):
        """After rename_variables only, formula expression remains 'x+y' (not corrected)."""
        ws_final1 = ROOT.RooWorkspace("final1")
        self.modifier.rename_variables(self.mc_orig, ws_final1, self.rename_map)

        formula_var = ws_final1.function("formula_var")
        self.assertNotEqual(formula_var, ROOT.nullptr)
        self.assertEqual(formula_var.formula().Data(), "x+y")

    def test_rename_variables_formula_uses_y_new_in_actual_vars(self):
        """After rename_variables, formula_var's actual vars should include y_new."""
        ws_final1 = ROOT.RooWorkspace("final1")
        self.modifier.rename_variables(self.mc_orig, ws_final1, self.rename_map)

        formula_var = ws_final1.function("formula_var")
        actual_var_names = {v.GetName() for v in formula_var.actualVariables()}
        self.assertIn("y_new", actual_var_names)
        self.assertNotIn("y", actual_var_names)

    def test_rename_variables_pdfs_present(self):
        """After rename_variables, gauss_pdf and pdf_orig should still be present."""
        ws_final1 = ROOT.RooWorkspace("final1")
        self.modifier.rename_variables(self.mc_orig, ws_final1, self.rename_map)

        self.assertNotEqual(ws_final1.pdf("gauss_pdf"), ROOT.nullptr)
        self.assertNotEqual(ws_final1.pdf("pdf_orig"),  ROOT.nullptr)

    # ------------------------------------------------------------------
    # Cell 3: correct_formula + rename_variables
    # ------------------------------------------------------------------

    def test_correct_formula_and_rename_renames_y_to_y_new(self):
        """After correct_formula + rename_variables, workspace should contain y_new not y."""
        ws_final2 = ROOT.RooWorkspace("final")
        self.modifier.correct_formula(self.ws_orig, ws_final2, self.rename_map)
        self.modifier.rename_variables(self.mc_orig, ws_final2, self.rename_map)

        self.assertNotEqual(ws_final2.var("y_new"), ROOT.nullptr)
        self.assertEqual(ws_final2.var("y"),        ROOT.nullptr)

    def test_correct_formula_updates_expression_to_index_notation(self):
        """After correct_formula, formula_var expression should use index notation '@0+@1'."""
        ws_final2 = ROOT.RooWorkspace("final")
        self.modifier.correct_formula(self.ws_orig, ws_final2, self.rename_map)
        self.modifier.rename_variables(self.mc_orig, ws_final2, self.rename_map)

        formula_var = ws_final2.function("formula_var")
        self.assertNotEqual(formula_var, ROOT.nullptr)
        self.assertEqual(formula_var.formula().Data(), "@0+@1")

    def test_correct_formula_preserves_other_vars(self):
        """correct_formula + rename_variables should preserve x, mean, sigma, cate_orig."""
        ws_final2 = ROOT.RooWorkspace("final")
        self.modifier.correct_formula(self.ws_orig, ws_final2, self.rename_map)
        self.modifier.rename_variables(self.mc_orig, ws_final2, self.rename_map)

        self.assertNotEqual(ws_final2.var("x"),         ROOT.nullptr)
        self.assertNotEqual(ws_final2.var("mean"),      ROOT.nullptr)
        self.assertNotEqual(ws_final2.var("sigma"),     ROOT.nullptr)
        self.assertNotEqual(ws_final2.cat("cate_orig"), ROOT.nullptr)

    def test_correct_formula_pdfs_present(self):
        """After correct_formula + rename_variables, gauss_pdf and pdf_orig should be present."""
        ws_final2 = ROOT.RooWorkspace("final")
        self.modifier.correct_formula(self.ws_orig, ws_final2, self.rename_map)
        self.modifier.rename_variables(self.mc_orig, ws_final2, self.rename_map)

        self.assertNotEqual(ws_final2.pdf("gauss_pdf"), ROOT.nullptr)
        self.assertNotEqual(ws_final2.pdf("pdf_orig"),  ROOT.nullptr)

    def test_correct_formula_formula_actual_vars_include_y_new(self):
        """After correct_formula + rename_variables, formula_var's actual vars include y_new."""
        ws_final2 = ROOT.RooWorkspace("final")
        self.modifier.correct_formula(self.ws_orig, ws_final2, self.rename_map)
        self.modifier.rename_variables(self.mc_orig, ws_final2, self.rename_map)

        formula_var = ws_final2.function("formula_var")
        actual_var_names = {v.GetName() for v in formula_var.actualVariables()}
        self.assertIn("y_new", actual_var_names)
        self.assertNotIn("y", actual_var_names)


if __name__ == "__main__":
    unittest.main()
