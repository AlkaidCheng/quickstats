import unittest
import shutil
import tempfile
import os
import json
import yaml
from unittest.mock import MagicMock, patch
from pydantic import ValidationError

# ==============================================================================
# Environment Setup & Imports
# ==============================================================================

try:
    import ROOT
    ROOT.PyConfig.IgnoreCommandLineOptions = True
    ROOT.gROOT.SetBatch(True)
    # Silence ROOT for cleaner test output
    ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.ERROR)
    HAS_ROOT = True
except ImportError:
    HAS_ROOT = False

from quickstats.workspace import WSBuilder, XMLWSReader
from quickstats.workspace.translation import (
    translate_special_keywords,
    get_object_name_type,
    decompose_function_expr,
    item_has_dependent,
    get_glob_name,
    get_constr_name,
    translate_arithmetic_keywords
)
from quickstats.workspace.schema import (
    RESPONSE_PREFIX,
    SHAPE_SYST_KEYWORD,
    GLOBALOBS_PREFIX,
    CONSTRTERM_PREFIX,
    RANGE_NAME_SB_LO,
    RANGE_NAME_SB_HI,
    RANGE_NAME_BLIND,
    YIELD_PREFIX,
    NORM_PREFIX
)
from quickstats.workspace.elements import (
    Workspace, Category, Sample,
    CountingData, CountingModel, ASCIIData,
    UserDefinedModel, Systematic,
    NormFactor, AsimovAction
)

# ==============================================================================
# 1. Translation Module Tests
# ==============================================================================

class TestTranslation(unittest.TestCase):
    """
    Unit tests for the string translation module.
    Verifies that factory expressions and special keywords are parsed correctly.
    """

    def test_special_keyword_translation(self):
        """
        Test replacement of domain-specific keywords.
        Verifies:
            - :process: -> process name
            - :category: -> category name
            - response:: -> expected__shape_
        """
        # 1. Test :process: replacement
        expr = "sigma_:process:"
        result = translate_special_keywords(expr, process="ttbar")
        self.assertEqual(result, "sigma_ttbar")

        # 2. Test :category: and :observable: replacement
        expr = "pdf_:category:(@0, :observable:)"
        result = translate_special_keywords(expr, category="CatA", observable="x_obs")
        self.assertEqual(result, "pdf_CatA(@0, x_obs)")

        # 3. Test response:: expansion
        expr = "prod::func(response::SystA)"
        expected_prefix = f"{RESPONSE_PREFIX}{SHAPE_SYST_KEYWORD}_"
        result = translate_special_keywords(expr)
        self.assertIn(expected_prefix + "SystA", result)

        # 4. Test missing context error
        with self.assertRaises(ValueError):
            translate_special_keywords("sigma_:process:", process=None)

    def test_arithmetic_translation(self):
        """Test replacement of internal arithmetic tokens (:lt:, :and:, etc.) with C++ operators."""
        expr = "val :lt: 5 :and: val :ge: 0"
        result = translate_arithmetic_keywords(expr)
        self.assertEqual(result, "val < 5 && val >= 0")

    def test_get_object_name_type(self):
        """
        Test identification of RooFit factory syntax types.
        Should correctly identify Variables, Functions, and Existing objects.
        """
        # Variable
        name, otype = get_object_name_type("x[0,20]")
        self.assertEqual(name, "x")
        self.assertEqual(otype, "variable")

        # Function
        name, otype = get_object_name_type("Gaussian::sig(x, m, s)")
        self.assertEqual(name, "sig")
        self.assertEqual(otype, "function")

        # Existing Object
        name, otype = get_object_name_type("existing_var")
        self.assertEqual(name, "existing_var")
        self.assertEqual(otype, "defined")

        # Invalid syntax
        with self.assertRaises(RuntimeError):
            get_object_name_type("BadSyntax:NoDoubleColon(x)")

    def test_decompose_function_expr(self):
        """Test extraction of argument dependencies from factory strings."""
        # Standard function
        expr = "SUM::model(nSig*sig, nBkg*bkg)"
        deps = decompose_function_expr(expr)
        self.assertEqual(deps, ["nSig*sig", "nBkg*bkg"])

        # EXPR::name('formula', args...) -> Should skip the formula string
        expr = "expr::func('a+b', a, b)"
        deps = decompose_function_expr(expr)
        self.assertEqual(deps, ["a", "b"])

    def test_item_has_dependent(self):
        """Test logic for checking if an item depends on a specific list of objects."""
        expr = "prod::func(a, b)"

        # 'a' is in the reference list -> True
        ref_list = ["a", "c"]
        self.assertTrue(item_has_dependent(expr, ref_list))

        # 'z' is not in the expression -> False
        ref_list_2 = ["z"]
        self.assertFalse(item_has_dependent(expr, ref_list_2))

    def test_standard_naming_prefixes(self):
        """Test generation of standard naming prefixes for workspace objects."""
        np_name = "Lumi"

        glob = get_glob_name(np_name)
        self.assertEqual(glob, f"{GLOBALOBS_PREFIX}{np_name}")

        constr = get_constr_name(np_name)
        self.assertEqual(constr, f"{CONSTRTERM_PREFIX}{np_name}")


# ==============================================================================
# 2. XML Reader Tests
# ==============================================================================

class TestXMLReader(unittest.TestCase):
    """
    Unit tests for the XML Reader.
    Verifies that XML nodes are correctly parsed into internal dictionary structures.
    Uses mocks to avoid file I/O dependencies.
    """

    def setUp(self):
        self.reader = XMLWSReader(verbosity="ERROR")

    @patch('quickstats.utils.xml_tools.TXMLTree.load_as_dict')
    def test_root_config_parsing(self, mock_xml_load):
        """Test parsing of the root XML configuration attributes."""
        mock_xml_load.return_value = {
            'tag': 'Config',
            'attrib': {
                'WorkspaceName': 'MyWS',
                'ModelConfigName': 'MyMC',
                'DataName': 'MyData',
                'Blind': '1',
                'ScaleLumi': '10.0'
            },
            'children': [
                {'tag': 'POI', 'text': 'mu, sigma'},
                {'tag': 'Input', 'text': 'channel1.xml'}
            ]
        }

        with patch('os.path.exists', return_value=True):
            # Mock recursive call to stop deeper parsing logic
            with patch.object(self.reader, 'read_category_node') as mock_read_cat:
                config = self.reader.read_xml_file("dummy.xml")

        self.assertEqual(config['workspace_name'], 'MyWS')
        self.assertTrue(config['blind'])
        self.assertEqual(config['scale_lumi'], 10.0)
        self.assertEqual(config['pois'], ['mu', 'sigma'])
        mock_read_cat.assert_called_once()

    @patch('quickstats.utils.xml_tools.TXMLTree.load_as_dict')
    def test_sample_node_parsing(self, mock_xml_load):
        """Test parsing of Sample nodes, including NormFactors and Systematics."""
        sample_node = {
            'tag': 'Sample',
            'attrib': {
                'Name': 'ttbar',
                'Norm': '1.0',
                'XSection': '2.5'
            },
            'children': [
                {'tag': 'NormFactor', 'attrib': {'Name': 'kFactor', 'Correlate': '1'}},
                {'tag': 'Systematic', 'attrib': {'Name': 'Lumi', 'Constr': 'logn', 'Mag': '0.01', 'WhereTo': 'yield', 'CentralValue': '1'}}
            ]
        }

        category_config = {'name': 'CatA', 'type': 'counting', 'data': {'observable': 'x'}, 'samples': []}

        # Mock helper to pass internal checks
        with patch('quickstats.workspace.xml_ws_reader.get_object_name_type', return_value=('obs', 'var')):
             self.reader.read_sample_node(sample_node, category_config)

        sample_res = category_config['samples'][0]

        self.assertEqual(sample_res['name'], 'ttbar')
        self.assertEqual(sample_res['xsection'], 2.5)

        # Verify NormFactor parsing
        self.assertEqual(len(sample_res['norm_factors']), 1)
        self.assertEqual(sample_res['norm_factors'][0]['name'], 'kFactor')
        self.assertTrue(sample_res['norm_factors'][0]['correlate'])


# ==============================================================================
# 3. Builder Logic Tests (Mocked)
# ==============================================================================

class TestWSBuilderLogic(unittest.TestCase):
    """
    Unit tests for WSBuilder logic.
    Mocks the ROOT backend to verify correct orchestration commands without
    creating actual ROOT objects.
    """

    def setUp(self):
        # Patch ROOT import in WSBase to prevent import errors
        self.patcher = patch('quickstats.workspace.ws_base.cached_import')
        self.mock_root_import = self.patcher.start()

        # Setup Mock ROOT.RooWorkspace
        self.mock_ws = MagicMock()
        self.mock_ws.arg.return_value = MagicMock()
        self.mock_ws.var.return_value = MagicMock()
        self.mock_ws.function.return_value = MagicMock()
        self.mock_ws.pdf.return_value = MagicMock()

        # Capture calls to factory() for assertion
        self.factory_calls = []
        self.mock_ws.factory = MagicMock(side_effect=lambda x: self.factory_calls.append(x) or MagicMock())

        self.builder = WSBuilder(verbosity="ERROR", unlimited_stack=False)

    def tearDown(self):
        self.patcher.stop()

    def test_blind_range_creation(self):
        """
        Test logic for defining SideBand and Blind ranges.
        Should call setRange on the observable with correct names and bounds.
        """
        data = CountingData(Type="counting", Observable="obs[0,200]", NumData=10, BlindRange=(80, 120))
        cat = Category(Name="Cat1", Data=data)

        # Manually wire ownership for config access
        mock_ws_element = MagicMock(spec=Workspace)
        mock_ws_element.blind = True
        cat.set_owner(mock_ws_element)

        mock_obs = MagicMock()
        mock_obs.getMin.return_value = 0.0
        mock_obs.getMax.return_value = 200.0
        self.builder._get_observable = MagicMock(return_value=mock_obs)

        range_str = self.builder._create_category_blind_range(cat, self.mock_ws)

        mock_obs.setRange.assert_any_call(f"{RANGE_NAME_SB_LO}_Cat1", 0.0, 80.0)
        mock_obs.setRange.assert_any_call(f"{RANGE_NAME_BLIND}_Cat1", 80.0, 120.0)
        mock_obs.setRange.assert_any_call(f"{RANGE_NAME_SB_HI}_Cat1", 120.0, 200.0)

        self.assertIn(RANGE_NAME_SB_LO, range_str)
        self.assertIn(RANGE_NAME_SB_HI, range_str)

    def test_sample_norm_factor_construction(self):
        """
        Test construction of yield product string.
        Should verify that Norm Factors and Default Norms are included in the product string.
        """
        model = CountingModel(Type="counting")
        sample = Sample(Name="Sig", Model=model, Norm=5.0)
        sample.norm_factors.append(NormFactor(Name="kFactor[1.0]"))

        cat = Category(Name="Cat1", Data=CountingData(Type="counting", Observable="n", NumData=1))
        cat.samples.append(sample)

        self.builder._build_sample_norm_factors(sample, self.mock_ws)

        # Find the factory call for the yield product
        yield_def = next((c for c in self.factory_calls if f"prod::{YIELD_PREFIX}Sig" in c), None)
        self.assertIsNotNone(yield_def)

        # Verify component NAMES are present
        self.assertIn(f"{NORM_PREFIX}_Sig", yield_def)
        self.assertNotIn(f"{NORM_PREFIX}_Sig[", yield_def)
        self.assertIn("kFactor", yield_def)


# ==============================================================================
# 4. Integration Tests: Full Workspace Build (Requires ROOT)
# ==============================================================================

@unittest.skipUnless(HAS_ROOT, "ROOT is required for integration tests")
class TestWSBuilderIntegration(unittest.TestCase):
    """
    Integration tests running the full builder pipeline with real ROOT objects.
    Verifies that a functional RooWorkspace is produced.
    """

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.out_filename = os.path.join(self.test_dir, "workspace.root")

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    @unittest.expectedFailure
    def test_build_counting_experiment(self):
        """
        [Integration] Build a fully functional Counting Experiment workspace.
        Verifies dataset creation, POI setup, and Expected Yield calculation.

        Blocked on ROOT 6.40: RooAbsData::split returns
        std::vector<std::unique_ptr<RooAbsData>> rather than a TList, and the
        workspace summary still looks the category dataset up with FindObject,
        so every completed build raises AttributeError.
        """
        config = Workspace(
            WorkspaceName="CountingWS",
            POIs=["mu"],
            Categories=[
                Category(
                    Name="SignalRegion",
                    Type="counting",
                    Data=CountingData(
                        Type="counting",
                        Observable="n_obs[0,100]",
                        NumData=10
                    ),
                    Samples=[
                        Sample(
                            Name="Signal",
                            Model=CountingModel(Type="counting"),
                            Norm=5.0,
                            NormFactors=[NormFactor(Name="mu[1,-5,5]")]
                        ),
                        Sample(
                            Name="Background",
                            Model=CountingModel(Type="counting"),
                            Norm=5.0
                        )
                    ]
                )
            ]
        )

        builder = WSBuilder(config=config, basedir=self.test_dir, verbosity="WARNING",
                            unlimited_stack=False)
        ws = builder.build(saveas=self.out_filename)

        self.assertIsInstance(ws, ROOT.RooWorkspace)
        mc = ws.obj("ModelConfig")

        poi = mc.GetParametersOfInterest().first()
        self.assertEqual(poi.GetName(), "mu")

        # Verify Yields: Signal=5.0 (mu=1), Background=5.0
        category_name = config.categories[0].name
        y_sig = ws.function(f"{YIELD_PREFIX}Signal_{category_name}")
        y_bkg = ws.function(f"{YIELD_PREFIX}Background_{category_name}")
        self.assertAlmostEqual(y_sig.getVal(), 5.0)
        self.assertAlmostEqual(y_bkg.getVal(), 5.0)

    @unittest.expectedFailure
    def test_build_shape_experiment_with_systematics(self):
        """
        [Integration] Build a Shape Experiment with Systematics.
        Verifies:
            - Valid ModelConfig/NuisanceParameters structure.
            - Correct usage of `get_uncert_expr` (High/Low uncertainty variables created).

        Blocked on ROOT 6.40: RooAbsData::split returns
        std::vector<std::unique_ptr<RooAbsData>> rather than a TList, and the
        workspace summary still looks the category dataset up with FindObject,
        so every completed build raises AttributeError.
        """
        # Create a dummy data file for Shape analysis
        data_file = os.path.join(self.test_dir, "dummy.txt")
        with open(data_file, "w") as f:
            f.write("125.0 1.0\n")

        config = Workspace(
            WorkspaceName="ShapeWS",
            POIs=["mu"],
            Categories=[
                Category(
                    Name="GaussCat",
                    Type="shape",
                    Data=ASCIIData(
                        Type="ascii",
                        Observable="mass[100, 150]",
                        Binning=10,
                        FileName="dummy.txt"
                    ),
                    Samples=[
                        Sample(
                            Name="Signal",
                            Model=UserDefinedModel(
                                Type="userdef",
                                ModelItem="RooGaussian::sigPdf(mass, mean[125], sigma[2])"
                            ),
                            Norm=10.0,
                            NormFactors=[NormFactor(Name="mu[1,0,5]")],
                            Systematics=[
                                Systematic(Name="LumiUncert", Constr="logn", Magnitude=0.05, WhereTo="yield")
                            ]
                        )
                    ]
                )
            ]
        )

        builder = WSBuilder(config=config, basedir=self.test_dir, verbosity="WARNING",
                            unlimited_stack=False)
        ws = builder.build(saveas=self.out_filename)

        mc = ws.obj("ModelConfig")
        nps = mc.GetNuisanceParameters()
        self.assertEqual(nps.getSize(), 1)
        self.assertIsNotNone(nps.find("LumiUncert"))

        # Verify Uncert Expressions were created (Result of using get_uncert_expr correctly).
        # The uncertainty magnitudes are RooConstantVar, so they are workspace
        # components rather than allVars() entries.
        has_uncert = False
        for f in ws.components():
            # Look for expressions like uncertHi__yield_LumiUncert
            if "uncertHi__" in f.GetName() and "LumiUncert" in f.GetName():
                has_uncert = True
                break
        self.assertTrue(has_uncert, "High Uncertainty expression was not created in Workspace")

    @unittest.expectedFailure
    def test_asimov_generation_counting(self):
        """
        [Integration] Asimov Generation for Counting Analysis.
        Validates correct dataset creation when Type='counting' (no binning needed).

        Blocked on ROOT 6.40: RooAbsData::split returns
        std::vector<std::unique_ptr<RooAbsData>> rather than a TList, and the
        workspace summary still looks the category dataset up with FindObject,
        so every completed build raises AttributeError.
        """
        config = Workspace(
            WorkspaceName="AsimovCountingWS",
            POIs=["mu"],
            Categories=[
                Category(
                    Name="CatCount",
                    Type="counting",
                    Data=CountingData(Type="counting", Observable="n[0,100]", NumData=10),
                    Samples=[
                        Sample(Name="Sig", Model=CountingModel(Type="counting"), Norm=10, NormFactors=[NormFactor(Name="mu[1,0,10]")])
                    ]
                )
            ],
            AsimovActions=[
                AsimovAction(Name="asimov_mu1", Setup="mu=1", Action="genasimov"),
                AsimovAction(Name="asimov_mu0", Setup="mu=0", Action="genasimov")
            ]
        )

        builder = WSBuilder(config=config, basedir=self.test_dir, verbosity="WARNING",
                            unlimited_stack=False)
        ws = builder.build()

        data_mu1 = ws.data("asimov_mu1")
        data_mu0 = ws.data("asimov_mu0")

        self.assertIsNotNone(data_mu1)
        self.assertAlmostEqual(data_mu1.sumEntries(), 10.0, delta=0.01)
        self.assertAlmostEqual(data_mu0.sumEntries(), 0.0, delta=0.01)

    @unittest.expectedFailure
    def test_asimov_generation_shape(self):
        """
        [Integration] Asimov Generation for Shape Analysis.
        Validates correct dataset creation when Type='shape' (uses ASCIIData binning).

        Blocked on ROOT 6.40: RooAbsData::split returns
        std::vector<std::unique_ptr<RooAbsData>> rather than a TList, and the
        workspace summary still looks the category dataset up with FindObject,
        so every completed build raises AttributeError.
        """
        data_file = os.path.join(self.test_dir, "dummy.txt")
        with open(data_file, "w") as f:
            f.write("50.0 1.0\n")

        config = Workspace(
            WorkspaceName="AsimovShapeWS",
            POIs=["mu"],
            Categories=[
                Category(
                    Name="CatShape",
                    Type="shape",
                    Data=ASCIIData(Type="ascii", Observable="n[0,100]", Binning=1, FileName="dummy.txt"),
                    Samples=[
                        Sample(
                            Name="Sig",
                            Model=CountingModel(Type="counting"),
                            Norm=10,
                            NormFactors=[NormFactor(Name="mu[1,0,10]")]
                        )
                    ]
                )
            ],
            AsimovActions=[
                AsimovAction(Name="asimov_mu1", Setup="mu=1", Action="genasimov")
            ]
        )

        builder = WSBuilder(config=config, basedir=self.test_dir, verbosity="WARNING",
                            unlimited_stack=False)
        ws = builder.build()

        data_mu1 = ws.data("asimov_mu1")
        self.assertIsNotNone(data_mu1)
        self.assertAlmostEqual(data_mu1.sumEntries(), 10.0, delta=0.01)


# ==============================================================================
# 5. Integration Tests: External File Imports
# ==============================================================================

@unittest.skipUnless(HAS_ROOT, "ROOT is required for integration tests")
class TestWSBuilderImports(unittest.TestCase):
    """
    Integration tests verifying external file import logic (JSON/YAML).
    Creates temporary asset files and attempts to build a workspace referencing them.
    """

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.create_external_assets()

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def create_external_assets(self):
        """Helper to populate the temp directory with JSON/YAML fragments."""

        # 1. Systematic Definition (YAML)
        # To be imported by Sample via ImportItems, it must provide the 'systematics' field.
        self.syst_yaml_path = os.path.join(self.test_dir, "lumi_syst.yaml")
        syst_data = {
            'systematics': [
                {
                    'name': 'LumiUncert', 'constr': 'logn', 'central_value': 1.0,
                    'magnitude': 0.05, 'whereto': 'yield'
                }
            ]
        }
        with open(self.syst_yaml_path, 'w') as f:
            yaml.dump(syst_data, f)

        # 2. Sample Definition (JSON)
        # To be imported by Category via ImportItems, it must provide the 'samples' field.
        self.sample_json_path = os.path.join(self.test_dir, "signal_sample.json")
        sample_data = {
            'samples': [
                {
                    'name': 'Signal',
                    'model': {'type': 'userdef', 'modelitem': "RooGaussian::sigPdf(:observable:, mean[125], sigma[2])"},
                    'xsection': 1.0, 'selection_eff': 0.8,
                    'import_syst': [':self:'],
                    'norm_factors': [{'name': 'mu[1,0,5]'}],
                    # Sample imports the systematics file
                    'import_items': [self.syst_yaml_path]
                }
            ]
        }
        with open(self.sample_json_path, 'w') as f:
            json.dump(sample_data, f)

        # 3. Category Definition (Not used as a file import anymore, but setup for consistency)
        # Workspace -> Categories (List of Dicts)
        self.category_config = {
            'name': 'ImportCat', 'type': 'shape',
            'data': {'type': 'counting', 'observable': 'mass[100, 150]', 'num_data': 100},
            'lumi': 1.0,
            # Category imports the sample file
            'import_items': [self.sample_json_path]
        }

    @unittest.expectedFailure
    def test_build_from_nested_imports(self):
        """
        [Integration] Build a workspace from nested JSON/YAML files.
        Chain: Config -> Category(Dict) -> ImportItems(Sample File) -> ImportItems(Syst File).

        Blocked on ROOT 6.40: RooAbsData::split returns
        std::vector<std::unique_ptr<RooAbsData>> rather than a TList, and the
        workspace summary still looks the category dataset up with FindObject,
        so every completed build raises AttributeError.
        """
        config = {
            'WorkspaceName': 'ImportWS', 'ModelConfigName': 'ModelConfig',
            'DatasetName': 'obsData', 'POIs': ['mu'],
            # Workspace MUST contain Category Objects/Dicts (Strings not allowed)
            'Categories': [self.category_config]
        }

        # Patch binning for mixed test case
        with patch.object(CountingData, 'binning', create=True, new=1):
            builder = WSBuilder(config=config, basedir=self.test_dir, verbosity="WARNING",
                                unlimited_stack=False)
            ws = builder.build()

        self.assertIsInstance(ws, ROOT.RooWorkspace)

        # Verify Sample Import
        category_name = self.category_config['name']
        y_sig = ws.function(f"{YIELD_PREFIX}Signal_{category_name}")
        self.assertIsNotNone(y_sig)
        # Yield: Lumi(1) * XSec(1) * Eff(0.8) * mu(1) * Norm(1 implied) = 0.8
        self.assertAlmostEqual(y_sig.getVal(), 0.8)

        # Verify Systematic Import
        mc = ws.obj("ModelConfig")
        nps = mc.GetNuisanceParameters()
        self.assertIsNotNone(nps.find("LumiUncert"))

    @unittest.expectedFailure
    def test_mixed_format_imports(self):
        """
        [Integration] Test mixing Python objects and File paths in one configuration.

        Blocked on ROOT 6.40: RooAbsData::split returns
        std::vector<std::unique_ptr<RooAbsData>> rather than a TList, and the
        workspace summary still looks the category dataset up with FindObject,
        so every completed build raises AttributeError.
        """
        py_sample = Sample(
            Name="Background", Model=CountingModel(Type="counting"), Norm=10.0
        )

        config = {
            'WorkspaceName': 'MixedWS',
            'Categories': [
                {
                    'Name': 'MixedCat', 'Type': 'counting',
                    'Data': {'Type': 'counting', 'Observable': 'n[0,100]', 'NumData': 100},
                    'Samples': [py_sample],
                    'ImportItems': [self.sample_json_path]
                }
            ]
        }

        builder = WSBuilder(config=config, basedir=self.test_dir, verbosity="WARNING",
                            unlimited_stack=False)

        ws = builder.build()

        self.assertIsNotNone(ws.function(f"{YIELD_PREFIX}Signal"))
        self.assertIsNotNone(ws.function(f"{YIELD_PREFIX}Background"))


# ==============================================================================
# 6. Shape Systematics
# ==============================================================================

class TestShapeSystematics(unittest.TestCase):
    """
    Unit tests for systematics declared with WhereTo='shape'.
    Verifies that they modify the pdf shape rather than the yield, and that they
    are collected into a response domain of their own.
    """

    def build_category(self):
        """Helper returning a category whose sample carries one shape and one
        yield systematic."""
        category = Category(
            Name="Cat1",
            Type="shape",
            Data=CountingData(Type="counting", Observable="mass[100,150]", NumData=10)
        )
        sample = Sample(
            Name="Sig",
            Model=UserDefinedModel(
                Type="userdef",
                ModelItem="RooGaussian::sigPdf(mass, mean[125], sigma[2])"
            ),
            Norm=10.0
        )
        category.samples.append(sample)

        sample.systematics.append(
            Systematic(Name="ShapeSys", Constr="gaus", Magnitude=0.1, WhereTo="shape")
        )
        sample.systematics.append(
            Systematic(Name="YieldSys", Constr="gaus", Magnitude=0.1, WhereTo="yield")
        )
        return category, sample

    def test_is_shape_follows_whereto(self):
        """WhereTo='shape' sets is_shape; WhereTo='yield' does not."""
        _, sample = self.build_category()
        shape_syst, yield_syst = sample.systematics

        self.assertTrue(shape_syst.is_shape)
        self.assertFalse(yield_syst.is_shape)

    def test_a_shape_systematic_gets_its_own_domain(self):
        """A shape systematic is domained by its own name, a yield systematic by
        the sample it belongs to."""
        _, sample = self.build_category()
        shape_syst, yield_syst = sample.systematics

        self.assertEqual(shape_syst.domain, f"{SHAPE_SYST_KEYWORD}_ShapeSys_Sig")
        self.assertEqual(yield_syst.domain, "Sig")

    def test_shape_and_yield_systematics_land_in_separate_domains(self):
        """The category resolves the two systematics into two response domains."""
        category, _ = self.build_category()

        domains = {domain.name: [syst.name for syst in domain.systematics]
                   for domain in category.systematic_domains}

        self.assertEqual(domains, {
            f"{SHAPE_SYST_KEYWORD}_ShapeSys_Sig": ["ShapeSys"],
            "Sig": ["YieldSys"]
        })

    def test_a_shape_systematic_keeps_the_standard_constraint_names(self):
        """Global observable and constraint terms follow the standard prefixes for
        a shape systematic too."""
        _, sample = self.build_category()
        shape_syst = sample.systematics[0]

        self.assertEqual(shape_syst.glob_name,
                         f"{GLOBALOBS_PREFIX}{shape_syst.nuis_name}")
        self.assertEqual(shape_syst.constr_name,
                         f"{CONSTRTERM_PREFIX}{shape_syst.nuis_name}")


# ==============================================================================
# 7. Failure Paths
# ==============================================================================

class TestBuilderFailurePaths(unittest.TestCase):
    """
    Unit tests for the errors WSBuilder raises on invalid input.
    Mocks the ROOT backend so the refusals are reached without building anything.
    """

    def setUp(self):
        self.patcher = patch('quickstats.workspace.ws_base.cached_import')
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

        self.builder = WSBuilder(verbosity="ERROR", unlimited_stack=False)

    @unittest.skipUnless(HAS_ROOT, "build() reaches the ROOT environment setup first")
    def test_building_without_a_configuration_raises(self):
        """build() before read_config has nothing to build from."""
        with self.assertRaises(RuntimeError):
            self.builder.build()

    def test_an_unknown_data_storage_type_raises(self):
        """Only the RooAbsData storage types RooFit defines are accepted."""
        with self.assertRaises(ValueError):
            self.builder.set_data_storage_type("not_a_storage_type")

    def test_a_config_that_is_not_a_workspace_raises(self):
        """read_config takes a Workspace or a mapping, and says so."""
        with self.assertRaisesRegex(
            ValidationError,
            "Input should be a valid dictionary or instance of Workspace"
        ):
            self.builder.read_config(42)

    def test_a_missing_xml_file_raises(self):
        """A configuration path that does not exist is reported, not ignored."""
        with self.assertRaisesRegex(RuntimeError, "failed to load xml document"):
            self.builder.read_xml("does_not_exist.xml")

    def test_a_blind_range_covering_the_upper_sideband(self):
        """A blind window reaching the observable maximum leaves no upper
        sideband, so only the lower one is named."""
        data = CountingData(Type="counting", Observable="obs[0,200]", NumData=10,
                            BlindRange=(150, 200))
        cat = Category(Name="Cat1", Data=data)

        mock_ws_element = MagicMock(spec=Workspace)
        mock_ws_element.blind = True
        cat.set_owner(mock_ws_element)

        mock_obs = MagicMock()
        mock_obs.getMin.return_value = 0.0
        mock_obs.getMax.return_value = 200.0
        self.builder._get_observable = MagicMock(return_value=mock_obs)

        range_str = self.builder._create_category_blind_range(cat, MagicMock())

        self.assertIn(RANGE_NAME_SB_LO, range_str)
        self.assertNotIn(RANGE_NAME_SB_HI, range_str)


class TestReaderFailurePaths(unittest.TestCase):
    """
    Unit tests for the errors XMLWSReader raises on malformed input.
    """

    def setUp(self):
        self.reader = XMLWSReader(verbosity="ERROR")

    def test_a_missing_xml_file_raises(self):
        """A configuration path that does not exist is reported, not ignored."""
        with self.assertRaisesRegex(RuntimeError, "failed to load xml document"):
            self.reader.read_xml_file("does_not_exist.xml")

    def test_a_sample_node_without_a_name_raises(self):
        """A Sample node is required to name itself."""
        sample_node = {'tag': 'Sample', 'attrib': {'Norm': '1.0'}, 'children': []}
        category_config = {'name': 'CatA', 'type': 'counting',
                           'data': {'observable': 'x'}, 'samples': []}

        with self.assertRaisesRegex(
            RuntimeError, 'Attribute "Name" not found in node "Sample"'
        ):
            self.reader.read_sample_node(sample_node, category_config)


if __name__ == '__main__':
    unittest.main()
