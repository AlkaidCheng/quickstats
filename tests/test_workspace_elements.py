import unittest
import os
import shutil
import tempfile
from unittest.mock import patch
from pydantic import ValidationError

# Adjust imports based on your actual package structure
from quickstats.workspace.elements import (
    Workspace, Category, Sample, Systematic,
    CountingData, CountingModel, SystematicDomain,
    ASCIIData, HistogramModel, NormFactor
)
from quickstats.workspace.schema import (
    AnalysisType, SystematicConvention
)

class TestWorkspaceElements(unittest.TestCase):

    def setUp(self):
        # Create a temporary directory for file-based tests
        self.test_dir = tempfile.mkdtemp()

        # Standard Reusable Objects (used as templates)
        self.valid_data = CountingData(Type="counting", Observable="n_obs", NumData=10)
        self.valid_model = CountingModel(Type="counting")

        # NOTE: We generally create FRESH instances in tests to avoid shared-state issues,
        # but these attributes serve as convenient references for defaults.
        self.sample_def = Sample(Name="Signal", Model=self.valid_model)
        self.category_def = Category(Name="ChannelA", Type=AnalysisType.Counting, Data=self.valid_data)
        self.workspace_def = Workspace(WorkspaceName="TestWS")
        self.syst_asym_neg = Systematic(Name="SysAsymNeg", Constr="asym", Magnitude=(-2.0, 1.0), WhereTo="yield")

    def tearDown(self):
        # Clean up temp files
        shutil.rmtree(self.test_dir)

    # ==========================================================================
    # 1. Initialization, Validation & Constraints
    # ==========================================================================

    def test_basic_initialization(self):
        """Test proper initialization of Pydantic models with aliases."""
        ws = Workspace(WorkspaceName="MyAnalysis", POIs=["mu"])
        self.assertEqual(ws.workspace_name, "MyAnalysis")
        self.assertEqual(ws.pois, ["mu"])
        # Check default values
        self.assertEqual(ws.syst_convention, SystematicConvention.ADAPTIVE)
        self.assertTrue(ws.use_piecewise_interp)

    def test_initialization_defaults(self):
        """Test default values and optional fields."""
        ws = Workspace(WorkspaceName="Defaults")
        self.assertEqual(ws.scale_lumi, -1.0)
        self.assertFalse(ws.blind)
        self.assertEqual(len(ws.categories), 0)

    def test_strict_validation(self):
        """Test strict type checking by Pydantic."""
        # Wrong type for Enum
        with self.assertRaises(ValidationError):
            Category(Name="C1", Type="NotAType", Data=self.valid_data)

        # Missing Discriminator Field ('Type') in Data
        with self.assertRaises(ValidationError):
            Category(Name="C1", Type="shape", Data={"Observable": "x"})

        # Negative constraints
        with self.assertRaises(ValidationError):
            CountingData(Type="counting", Observable="n", NumData=-5)

        # Invalid field types (e.g., missing Name)
        with self.assertRaises(ValidationError):
            Sample(Model=self.valid_model)

    def test_frozen_containers(self):
        """
        [Architecture Check] Verify managed lists are immutable (cannot be reassigned).
        This ensures ownership wiring logic in model_post_init is never bypassed.
        """
        ws = Workspace()

        # Workspace Categories
        with self.assertRaises(ValidationError) as cm:
            ws.categories = []
        self.assertIn("frozen", str(cm.exception).lower())

        # Sample NormFactors
        sample = Sample(Name="S1", Model=self.valid_model)
        with self.assertRaises(ValidationError) as cm:
            sample.norm_factors = []
        self.assertIn("frozen", str(cm.exception).lower())

    # ==========================================================================
    # 2. Ownership & Linking Tests
    # ==========================================================================

    def test_ownership_chain(self):
        """Test that adding items to containers automatically sets 'owner'."""
        ws = Workspace()
        # FIX: Instantiate fresh objects instead of model_copy to ensure clean state
        cat = Category(Name="C1", Data=self.valid_data)
        sample = Sample(Name="S1", Model=self.valid_model)

        # 1. Link Sample -> Category
        cat.samples.append(sample)
        self.assertIs(sample.owner, cat, "Sample owner should be the Category instance")
        self.assertTrue(sample.is_owned)

        # 2. Link Category -> Workspace
        ws.categories.append(cat)
        self.assertIs(cat.owner, ws, "Category owner should be the Workspace instance")

        # 3. Check detailed hierarchy traversal
        self.assertIs(sample.get_category(), cat)
        self.assertIs(sample.get_workspace(), ws)

    def test_ownership_enforcement(self):
        """Test that an item cannot be owned by two containers simultaneously."""
        cat1 = Category(Name="C1", Data=self.valid_data)
        cat2 = Category(Name="C2", Data=self.valid_data)
        sample = Sample(Name="S1", Model=self.valid_model)

        cat1.samples.append(sample)

        # Try adding the same *instance* to another category
        with self.assertRaises(ValueError) as cm:
            cat2.samples.append(sample)
        self.assertIn("already owned", str(cm.exception))

    def test_removal_clears_owner(self):
        """Test that removing an item clears its owner ref."""
        cat = Category(Name="C1", Data=self.valid_data)
        sample = Sample(Name="S1", Model=self.valid_model)

        cat.samples.append(sample)
        self.assertIs(sample.owner, cat)

        cat.samples.remove(sample)
        self.assertIsNone(sample.owner)
        self.assertFalse(sample.is_owned)

    # ==========================================================================
    # 3. ManagedList Logic & Transactional Safety
    # ==========================================================================

    def test_managed_list_operations(self):
        """Test append, insert, setitem, remove, clear, extend."""
        cat = Category(Name="C1", Data=self.valid_data)
        s1 = Sample(Name="S1", Model=self.valid_model)
        s2 = Sample(Name="S2", Model=self.valid_model)
        s3 = Sample(Name="S3", Model=self.valid_model)

        # Append
        cat.samples.append(s1)
        self.assertEqual(len(cat.samples), 1)
        self.assertIs(s1.owner, cat)

        # Extend
        cat.samples.extend([s2])
        self.assertEqual(len(cat.samples), 2)
        self.assertIs(s2.owner, cat)

        # Insert
        cat.samples.insert(0, s3)
        self.assertEqual(cat.samples[0], s3)
        self.assertIs(s3.owner, cat)

        # __setitem__ (Replace s3 with new s3_prime)
        s3_prime = Sample(Name="S3_Prime", Model=self.valid_model)
        cat.samples[0] = s3_prime
        self.assertIs(s3.owner, None)      # Old item detached
        self.assertIs(s3_prime.owner, cat) # New item attached

        # Remove
        cat.samples.remove(s1)
        self.assertIs(s1.owner, None)

        # Clear
        cat.samples.clear()
        self.assertEqual(len(cat.samples), 0)
        self.assertIs(s2.owner, None)

    def test_transactional_rollback_on_duplicate(self):
        """
        [Safety] Ensure that if adding a duplicate item fails, the list
        is rolled back to its previous state (Atomic operation).
        """
        cat = Category(Name="C1", Data=self.valid_data)
        s1 = Sample(Name="Signal", Model=self.valid_model)
        s2 = Sample(Name="Signal", Model=self.valid_model) # Duplicate Name

        cat.samples.append(s1)

        # Try appending duplicate
        with self.assertRaises(RuntimeError):
            cat.samples.append(s2)

        # Verify rollback
        self.assertEqual(len(cat.samples), 1)
        self.assertEqual(cat.samples[0], s1)
        self.assertIs(s2.owner, None) # Failed item should not be owned

        # Try inserting duplicate
        with self.assertRaises(RuntimeError):
            cat.samples.insert(0, s2)
        self.assertEqual(len(cat.samples), 1)

    # ==========================================================================
    # 4. Synchronization Tests (Push/Pull)
    # ==========================================================================

    def test_pull_piecewise_interp_hierarchy(self):
        """Test 'UsePiecewiseInterp' setting flowing from Workspace -> Category -> Domain."""
        # 1. Workspace Level
        ws = Workspace(UsePiecewiseInterp=False)
        cat = Category(Name="C1", Data=self.valid_data)
        ws.categories.append(cat)

        # Add syst to generate domain
        cat.systematics.append(Systematic(Name="Sys1", Constr="gaus", Magnitude=0.1, WhereTo="yield"))

        dom = cat.systematic_domains[0]
        self.assertFalse(dom.use_piecewise_interp)

        # 2. Detached Category (Default True)
        cat_detached = Category(Name="C2", Data=self.valid_data)
        cat_detached.systematics.append(Systematic(Name="Sys2", Constr="gaus", Magnitude=0.1, WhereTo="yield"))
        self.assertTrue(cat_detached.systematic_domains[0].use_piecewise_interp)

    def test_push_convention_updates(self):
        """
        [Complex Sync] Test SystematicConvention propagation in various scenarios.
        """
        # Scenario A: WS(Direct) -> Add Cat -> Add Syst
        ws = Workspace(SystConvention=SystematicConvention.DIRECT)
        cat = Category(Name="C1", Data=self.valid_data)

        # Input: Hi=-2 (Down), Lo=1 (Up). This is Anti-Correlated.
        syst = Systematic(Name="S1", Constr="asym", Magnitude=(-2, 1), WhereTo="yield")

        ws.categories.append(cat)
        cat.systematics.append(syst) # Should trigger update

        self.assertEqual(syst._convention, SystematicConvention.DIRECT)

        # Direct Convention Normalization Logic:
        # 1. Detect Anti-Correlation (Lo>0, Hi<0) -> Swap required.
        # 2. Swap: New Lo = abs(Old Hi) = 2.0
        #          New Hi = -(Old Lo)   = -1.0
        self.assertEqual(syst.errorhi, -1.0)  # Fixed Expectation
        self.assertEqual(syst.errorlo, 2.0)   # Fixed Expectation

        # Scenario B: Syst(Adaptive) -> Add to Cat -> Add Cat to WS(Direct)
        cat2 = Category(Name="C2", Data=self.valid_data)

        # Input: Hi=2 (Up), Lo=-1 (Down). Correlated.
        syst_anti = Systematic(Name="Anti", Constr="asym", Magnitude=(2, -1), WhereTo="yield")
        cat2.systematics.append(syst_anti)

        # Default Adaptive on (2, -1):
        # Lo(-1) < 0 -> No swap.
        # Fix signs -> Hi(2), Lo(-1). Correct.
        self.assertEqual(syst_anti.errorhi, 2.0)

        # Now add Category to Direct Workspace
        ws.categories.append(cat2) # Should trigger recursive update

        # Direct Logic on (2, -1):
        # Lo(-1) < 0 -> No swap.
        self.assertEqual(syst_anti._convention, SystematicConvention.DIRECT)
        self.assertEqual(syst_anti.errorhi, 2.0)
        self.assertEqual(syst_anti.errorlo, -1.0)

    def test_lumi_propagation(self):
        """Test that luminosity flags propagate to samples."""
        # Case A: Explicit Lumi + Workspace Scale
        ws = Workspace(ScaleLumi=1.0)
        cat = Category(Name="C1", Data=self.valid_data, Lumi=100.0)
        sample = Sample(Name="S1", Model=self.valid_model)

        ws.categories.append(cat)
        cat.samples.append(sample)
        self.assertTrue(sample.has_category_lumi)

        # Check expression generation logic
        self.assertIn("100.0", ws.get_lumi_expr("C1"))

        # Case B: Implicit No-Lumi (using default workspace settings)
        ws_def = Workspace()
        cat_no_lumi = Category(Name="C2", Data=self.valid_data, Lumi=None)
        sample2 = Sample(Name="S2", Model=self.valid_model)

        ws_def.categories.append(cat_no_lumi)
        cat_no_lumi.samples.append(sample2)
        self.assertFalse(sample2.has_category_lumi)

    # ==========================================================================
    # 5. Systematics Logic & Math
    # ==========================================================================

    def test_systematic_caching_and_duplication(self):
        """Test duplicate validation and cache invalidation."""
        cat = Category(Name="C1", Data=self.valid_data)
        syst1 = Systematic(Name="Sys1", Constr="gaus", Magnitude=0.1, WhereTo="yield")

        # 1. Add first systematic
        cat.systematics.append(syst1)

        # 2. Build cache
        domains_v1 = cat.systematic_domains
        self.assertEqual(len(domains_v1), 1)
        id_v1 = id(domains_v1)

        # 3. Add duplicate -> Should raise Error AND NOT ADD to list
        syst1_dup = Systematic(Name="Sys1", Constr="gaus", Magnitude=0.1, WhereTo="yield")
        with self.assertRaises(RuntimeError):
            cat.systematics.append(syst1_dup)

        # Verify list integrity (requires ManagedList rollback fix)
        self.assertEqual(len(cat.systematics), 1, "Duplicate item should not persist in list")

        # 4. Add new systematic -> Should invalidate cache
        syst2 = Systematic(Name="Sys2", Constr="gaus", Magnitude=0.1, WhereTo="yield")
        cat.systematics.append(syst2)

        domains_v2 = cat.systematic_domains
        self.assertNotEqual(id_v1, id(domains_v2), "Cache should have been invalidated")
        self.assertEqual(len(domains_v2[0].systematics), 2)

    def test_systematic_math_normalization(self):
        """Test sign fixing logic (normalize_systematic_variations)."""
        # Case 1: Both Positive -> (Pos, Neg)
        s = Systematic(Name="S", Constr="asym", Magnitude=(2.0, 1.0), WhereTo="yield")
        self.assertEqual(s.errorhi, 2.0)
        self.assertEqual(s.errorlo, -1.0)

        # Case 2: Upper Zero -> (Small Neg, Pos)
        s = Systematic(Name="S", Constr="asym", Magnitude=(0.0, 1.0), WhereTo="yield")
        self.assertLess(s.errorhi, 0.0) # -epsilon
        self.assertEqual(s.errorlo, 1.0)

        # Case 3: Both Negative -> (Neg, Pos)
        s = Systematic(Name="S", Constr="asym", Magnitude=(-2.0, -1.0), WhereTo="yield")
        self.assertEqual(s.errorhi, -2.0)
        self.assertEqual(s.errorlo, 1.0)

    def test_domain_resolution_common_vs_specific(self):
        """Verify logic separating Common (Category) vs Specific (Sample) domains."""
        cat = Category(Name="Cat1", Data=self.valid_data)
        sample = Sample(Name="Samp1", Model=self.valid_model)
        cat.samples.append(sample)

        # Common Systematic (attached to Category)
        syst_common = Systematic(Name="CommonSys", Constr="gaus", Magnitude=0.1, WhereTo="yield")
        cat.systematics.append(syst_common)

        # Specific Systematic (attached to Sample)
        syst_specific = Systematic(Name="SpecSys", Constr="gaus", Magnitude=0.1, WhereTo="yield")
        sample.systematics.append(syst_specific)

        # Check Domains
        self.assertTrue(syst_common.is_common_domain)
        self.assertFalse(syst_specific.is_common_domain)

        # Verify internal raw domain setting
        self.assertEqual(syst_common._raw_domain, "_allproc_")
        self.assertEqual(syst_specific._raw_domain, "Samp1")

    # ==========================================================================
    # 6. Cloning, Copying & Translation
    # ==========================================================================

    def test_copy_method(self):
        """Test the new serialization-based copy() method."""
        s1 = Sample(Name="Original", Model=self.valid_model)
        s1.norm_factors.append(NormFactor(Name="NF1"))

        # Copy with update
        s2 = s1.copy(update={'Name': 'Copy'})

        # Verify Independence
        self.assertEqual(s2.name, "Copy")
        self.assertEqual(len(s2.norm_factors), 1)
        self.assertEqual(s2.norm_factors[0].name, "NF1")
        self.assertIsNone(s2.owner)

        # Verify Deep Copy (modifying s2 list shouldn't affect s1)
        s2.norm_factors.clear()
        self.assertEqual(len(s1.norm_factors), 1)
        self.assertEqual(len(s2.norm_factors), 0)

    def test_translate_deep_resolution(self):
        """Test :process: and file paths in deep hierarchy."""
        # Create a realistic file structure
        sub_dir = os.path.join(self.test_dir, "inputs")
        os.makedirs(sub_dir, exist_ok=True)

        # Model with :process: keywords
        rel_path = "inputs/data.root"
        model = HistogramModel(
            Type="histogram",
            FileName=rel_path,
            HistName="h_:process:"
        )
        sample = Sample(Name="Top", Model=model)

        # Data with relative path
        data = ASCIIData(Type="ascii", Observable="obs", Binning=10, FileName="inputs/data.txt")

        cat = Category(Name="Cat1", Data=data)
        cat.samples.append(sample)
        cat.items.append("Func::Scale(:category:)") # Test global keyword in items

        # Run Translate
        translated = cat.translate(basedir=self.test_dir)

        # 1. Path Resolution
        expected_data = os.path.join(self.test_dir, "inputs/data.txt")
        expected_model = os.path.join(self.test_dir, "inputs/data.root")
        self.assertEqual(translated.data.filename, expected_data)
        self.assertEqual(translated.samples[0].model.filename, expected_model)

        # 2. :process: Resolution
        self.assertEqual(translated.samples[0].model.histname, "h_Top")

        # 3. :category: Resolution
        self.assertIn("Func::Scale(Cat1)", translated.items)

    def test_keyword_translation_simple(self):
        """Simple test for :process: replacement in samples."""
        model = HistogramModel(
            Type="histogram",
            FileName="input_:process:.root",
            HistName="h_:process:"
        )
        sample = Sample(Name="Top", Model=model)

        cat = Category(Name="C1", Data=self.valid_data)
        cat.samples.append(sample)

        translated_cat = cat.translate(basedir="/tmp")
        trans_sample = translated_cat.samples[0]

        self.assertIn("input_Top.root", trans_sample.model.filename)
        self.assertIn("h_Top", trans_sample.model.histname)

    # ==========================================================================
    # 7. Edge Cases & Robustness
    # ==========================================================================
    def test_mixed_model_types_in_counting_category(self):
        """
        If Category is Counting, Samples must have CountingModel (or None/compatible).
        """
        cat = Category(Name="C1", Type=AnalysisType.Counting, Data=self.valid_data)

        # Try adding HistogramModel sample to Counting category
        bad_sample = Sample(
            Name="S1",
            Model=HistogramModel(Type="histogram", FileName="f", HistName="h")
        )

        with self.assertRaises(RuntimeError) as cm:
            cat.samples.append(bad_sample)
        self.assertIn("counting analysis", str(cm.exception))

    def test_domain_consistency_validation(self):
        """
        [Validation] Ensure SystematicDomain raises error if systematics
        have mixed configurations (Shape/Yield, CentralValue, UseBeta).
        """
        # 1. Mixed Shape/Yield
        s1 = Systematic(Name="S1", Constr="gaus", Magnitude=0.1, WhereTo="yield")
        s2 = Systematic(Name="S2", Constr="gaus", Magnitude=0.1, WhereTo="shape")

        with self.assertRaises(ValueError) as cm:
            SystematicDomain(Name="Dom1", Systematics=(s1, s2))
        self.assertIn("Inconsistent systematic types", str(cm.exception))

        # 2. Mixed Central Value
        s3 = Systematic(Name="S3", Constr="gaus", Magnitude=0.1, WhereTo="yield", CentralValue=1.0)
        s4 = Systematic(Name="S4", Constr="gaus", Magnitude=0.1, WhereTo="yield", CentralValue=0.0)

        with self.assertRaises(ValueError) as cm:
            SystematicDomain(Name="Dom2", Systematics=(s3, s4))
        self.assertIn("Inconsistent central values", str(cm.exception))

        # 3. Mixed Beta Usage
        s5 = Systematic(Name="S5", Constr="gaus", Magnitude=0.1, WhereTo="yield")
        s6 = Systematic(Name="S6", Constr="gaus", Magnitude=0.1, WhereTo="yield")
        s5._use_beta = True
        s6._use_beta = False

        with self.assertRaises(ValueError) as cm:
            SystematicDomain(Name="Dom3", Systematics=(s5, s6))
        self.assertIn("Inconsistent beta factor usage", str(cm.exception))

    def test_beta_nuisance_expression(self):
        """A systematic with a beta factor scales its nuisance parameter by the beta term."""
        syst = Systematic(Name="lumi", Constr="gaus", Magnitude=0.02, WhereTo="yield")
        syst._use_beta = True
        self.assertEqual(syst.nuis_expr,
                         "prod::_allproc__lumi__prod(lumi[0, -5, 5], _allproc__lumi__beta[1])")

    def test_beta_propagation_and_reset(self):
        """
        [Sync] Test that UseBeta flows from Workspace -> Systematic and resets on removal.
        """
        ws = Workspace(WorkspaceName="WS", UseBeta=True)

        cat = Category(Name="C1", Data=CountingData(Type="counting", Observable="n", NumData=10))
        sample = Sample(Name="S1", Model=CountingModel(Type="counting"))

        syst = Systematic(Name="Sys1", Constr="gaus", Magnitude=0.1, WhereTo="yield")

        ws.categories.append(cat)
        cat.samples.append(sample)
        sample.systematics.append(syst)

        # 1. Check Propagation
        self.assertTrue(syst.use_beta, "Systematic should inherit UseBeta=True from Workspace")

        # 2. Check Reset
        ws.categories.remove(cat)
        self.assertFalse(syst.use_beta, "Systematic should revert to UseBeta=False when detached")

    def test_swap_logic_no_beta(self):
        """
        [Math/Config] If UseBeta=False (default) and Anti-Correlated,
        Low/High names should swap in config.
        """
        dom = SystematicDomain(Name="TestDom", Systematics=(self.syst_asym_neg,))

        self.assertFalse(dom.use_beta)

        config = dom.get_response_config(use_piecewise_interp=True)
        term = config['terms'][0]

        # Expect Swap because Sign < 0 and No Beta
        self.assertEqual(term['low'][0], self.syst_asym_neg.uncert_hi_name)
        self.assertEqual(term['high'][0], self.syst_asym_neg.uncert_lo_name)

    def test_no_swap_logic_with_beta(self):
        """
        [Math/Config] If UseBeta=True, Anti-Correlated systematics should NOT swap.
        """
        self.syst_asym_neg._use_beta = True

        dom = SystematicDomain(Name="TestDom", Systematics=(self.syst_asym_neg,))
        config = dom.get_response_config(use_piecewise_interp=True)
        term = config['terms'][0]

        # Expect Standard Order (No Swap)
        self.assertEqual(term['low'][0], self.syst_asym_neg.uncert_lo_name)
        self.assertEqual(term['high'][0], self.syst_asym_neg.uncert_hi_name)

# ==============================================================================
# 8. Response Configuration
# ==============================================================================

class TestResponseConfigInterpCode(unittest.TestCase):
    """
    Interpolation codes reported by SystematicDomain.get_response_config.
    """

    def setUp(self):
        self.syst_gaus = Systematic(Name="SysGaus", Constr="gaus", Magnitude=0.1, WhereTo="yield")

    @patch('quickstats.workspace.elements.systematic_domain.root_version', (6, 32, 0))
    def test_legacy_root_keeps_the_linear_code(self):
        """
        [Compatibility] ROOT < 6.34.02: Code 0 should NOT convert to Code 6.
        """
        # Use symmetric gaussian -> Code 0
        dom = SystematicDomain(Name="Dom", Systematics=(self.syst_gaus,))
        config = dom.get_response_config(use_piecewise_interp=True)

        # Expectation: 1 term with code 0, carried by a term of its own
        self.assertEqual(len(config['terms']), 1)
        self.assertEqual(config['terms'][0]['codes'][0], 0)
        self.assertEqual(config['terms'][0]['name'],
                         dom.get_syst_pi_name(self.syst_gaus.nuis_name))

    @patch('quickstats.workspace.elements.systematic_domain.root_version', (6, 35, 0))
    def test_modern_root_promotes_the_linear_code(self):
        """
        [Optimization] ROOT > 6.34.02: Code 0 SHOULD convert to Code 6.
        """
        # Use symmetric gaussian -> Code 0
        dom = SystematicDomain(Name="Dom", Systematics=(self.syst_gaus,))
        config = dom.get_response_config(use_piecewise_interp=True)

        # Expectation: 1 term (main grouped term) with code 6
        self.assertEqual(len(config['terms']), 1)
        self.assertEqual(config['terms'][0]['codes'][0], 6)
        self.assertEqual(config['terms'][0]['name'], dom.main_pi_name)

    def test_legacy_response_config_without_piecewise_interp(self):
        """
        Without piecewise interpolation the config describes the ResponseFunction
        macro: the nuisance parameters, the nominal value and the two variations.
        """
        dom = SystematicDomain(Name="Dom", Systematics=(self.syst_gaus,))
        config = dom.get_response_config(use_piecewise_interp=False)

        self.assertEqual(config['type'], 'ResponseFunction')
        self.assertEqual(config['params'], ['SysGaus'])
        self.assertEqual(config['nominal'], [1.0])
        self.assertEqual(config['low'], [self.syst_gaus.uncert_lo_name])
        self.assertEqual(config['high'], [self.syst_gaus.uncert_hi_name])
        self.assertEqual(config['codes'], [0])


# ==============================================================================
# 9. Serialization Round Trip
# ==============================================================================

class TestWorkspaceRoundTrip(unittest.TestCase):
    """
    A Workspace serializes to a plain dict and rebuilds from it, hierarchy included.
    """

    def build_workspace(self):
        """Helper returning a Workspace with a fully populated category."""
        return Workspace(
            WorkspaceName="RoundTripWS",
            POIs=["mu"],
            ScaleLumi=2.0,
            SystConvention=SystematicConvention.DIRECT,
            Categories=[
                Category(
                    Name="SR",
                    Type=AnalysisType.Counting,
                    Data=CountingData(Type="counting", Observable="n_obs", NumData=10),
                    Samples=[
                        Sample(
                            Name="Signal",
                            Model=CountingModel(Type="counting"),
                            Norm=5.0,
                            NormFactors=[NormFactor(Name="mu[1,-5,5]")],
                            Systematics=[
                                Systematic(Name="Lumi", Constr="logn",
                                           Magnitude=0.05, WhereTo="yield")
                            ]
                        )
                    ]
                )
            ]
        )

    def test_round_trip_preserves_the_configuration(self):
        """Rebuilding from the aliased dump reproduces every workspace setting."""
        original = self.build_workspace()
        rebuilt = Workspace(**original.model_dump(by_alias=True))

        self.assertEqual(rebuilt.workspace_name, "RoundTripWS")
        self.assertEqual(rebuilt.pois, ["mu"])
        self.assertEqual(rebuilt.scale_lumi, 2.0)
        self.assertEqual(rebuilt.syst_convention, SystematicConvention.DIRECT)
        self.assertEqual(rebuilt.model_dump(), original.model_dump())

    def test_round_trip_rebuilds_the_ownership_chain(self):
        """The rebuilt category and sample are wired back to their owners."""
        rebuilt = Workspace(**self.build_workspace().model_dump(by_alias=True))

        category = rebuilt.categories[0]
        sample = category.samples[0]

        self.assertIs(category.owner, rebuilt)
        self.assertIs(sample.owner, category)
        self.assertIs(sample.get_workspace(), rebuilt)

    def test_round_trip_keeps_the_nested_elements(self):
        """The rebuilt sample keeps its norm factors and its systematics."""
        rebuilt = Workspace(**self.build_workspace().model_dump(by_alias=True))
        sample = rebuilt.categories[0].samples[0]

        self.assertEqual(sample.name, "Signal")
        self.assertEqual([nf.name for nf in sample.norm_factors], ["mu[1,-5,5]"])
        self.assertEqual([s.name for s in sample.systematics], ["Lumi"])


if __name__ == '__main__':
    unittest.main()
