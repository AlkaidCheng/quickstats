from typing import Dict, Any, Optional, List, Union, TYPE_CHECKING, Tuple
import os

import numpy as np

from quickstats import timer, cached_import, semistaticmethod
from quickstats.maths.numerics import pretty_value
from quickstats.utils.common_utils import (
    remove_list_duplicates,
    format_delimiter_enclosed_text
)
from quickstats.utils.string_utils import split_str

from quickstats.workspace.schema import (
    DATA_SOURCE_COUNTING,
    DATA_SOURCE_ASCII,
    DATA_SOURCE_HISTOGRAM,
    DATA_SOURCE_NTUPLE,
    DATA_SOURCE_ARRAY,
    COUNTING_MODEL,
    USERDEF_MODEL,
    EXTERNAL_MODEL,
    HISTOGRAM_MODEL,
    COUNTING_ANALYSIS,
    EXT_MODEL_ACTION_ITEM,
    EXT_MODEL_ACTION_FIX,
    EXT_MODEL_ACTION_RENAME,
    EXT_MODEL_ACTION_EXTSYST,
    RANGE_NAME_SB_LO,
    RANGE_NAME_SB_HI,
    RANGE_NAME_BLIND,
    COMMON_SYST_DOMAIN_NAME,
    UNCERT_HI_PREFIX,
    UNCERT_LO_PREFIX,
    DataStorageType,
    ErrorType
)
from quickstats.workspace.translation import (
    get_glob_name,
    get_constr_name,
    get_nuis_name_from_constr_name
)
from quickstats.workspace.elements import (
    Workspace,
    Category,
    Sample,
    SystematicDomain,
    CountingModel,
    UserDefinedModel,
    HistogramModel,
    ExternalModel,
    CountingData,
    ASCIIData,
    HistogramData,
    NTupleData,
    ArrayData,
    BaseData
)

from .ws_base import WSBase
from .xml_ws_reader import XMLWSReader
from .argument_sets import CoreArgSets, SystArgSets

if TYPE_CHECKING:
    import ROOT

class WSBuilder(WSBase):
    """
    Builder class for constructing RooFit Workspaces from quickstats configuration models.
    """

    def __init__(
        self,
        config: Optional[Union[Dict[str, Any], Workspace]] = None,
        basedir: Optional[str] = None,
        unlimited_stack: bool = True,
        minimizer_config: Optional[Dict[str, Any]] = None,
        verbosity: Optional[Union[int, str]] = "INFO"
    ):
        super().__init__(
            unlimited_stack=unlimited_stack,
            verbosity=verbosity
        )
        self.basedir = basedir
        self.minimizer_config = minimizer_config
        self.config: Optional[Workspace] = None
        self.read_config(config)

    def read_xml(self, filename: str) -> None:
        """
        Parses an XML configuration file and populates the builder configuration.
        """
        reader = XMLWSReader(verbosity=self.stdout.verbosity)
        config = reader.read_xml_file(filename, basedir=self.basedir)
        self.read_config(config)

    def read_config(self, config: Optional[Union[Dict[str, Any], Workspace]] = None) -> None:
        """
        Validates and loads a configuration into the Workspace Pydantic model.
        Accepts either a dictionary or an existing Workspace object.
        """
        if config is None:
            self.config = Workspace()
        elif isinstance(config, Workspace):
            self.config = config
        else:
            self.config = Workspace.model_validate(config)

    def set_basedir(self, basedir: Optional[str] = None) -> None:
        if basedir is None:
            basedir = os.getcwd()
        self.basedir = basedir

    @semistaticmethod
    def set_data_storage_type(self, data_storage_type: Union[str, DataStorageType] = "vector") -> None:
        """
        Sets the global default storage type for RooAbsData (Tree, Vector, or Composite).
        """
        data_storage_type = DataStorageType(data_storage_type)
        ROOT = cached_import('ROOT')
        
        if data_storage_type == DataStorageType.Tree:
            ROOT.RooAbsData.setDefaultStorageType(ROOT.RooAbsData.StorageType.Tree)
        elif data_storage_type == DataStorageType.Vector:
            ROOT.RooAbsData.setDefaultStorageType(ROOT.RooAbsData.StorageType.Vector)
        elif data_storage_type == DataStorageType.Composite:
            ROOT.RooAbsData.setDefaultStorageType(ROOT.RooAbsData.StorageType.Composite)
        else:
            raise RuntimeError(f'Unknown data storage type: {data_storage_type}')
        
        self.stdout.info(f'Set data storage type to "{data_storage_type.name}"')

    @semistaticmethod
    def set_integrator(self, integrator: Optional[str] = None) -> None:
        """
        Sets the global default integrator for RooAbsReal.
        """
        if integrator:
            ROOT = cached_import('ROOT')
            self.stdout.warn(f'Set default integrator to "{integrator}".')
            ROOT.RooAbsReal.defaultIntegratorConfig().method1D().setLabel(integrator)

    def _get_observable(self, category: Category, ws: "ROOT.RooWorkspace") -> "ROOT.RooRealVar":
        """
        Retrieves the observable variable for a category from the workspace.
        """
        observable_name = category.observable_name
        observable = ws.var(observable_name)
        if not observable:
            raise RuntimeError(f'Observable "{observable_name}" not initialized in workspace "{ws.GetName()}".')
        return observable

    # ==============================================================================
    # Systematics & Response Functions
    # ==============================================================================

    def _build_category_systematics(self, category: Category, ws: "ROOT.RooWorkspace") -> SystArgSets:
        """
        Iterates over systematic domains in a category and builds their constraint terms and response functions.
        """
        self.stdout.debug(f'({category.name}) Implementing systematics.')
        syst_argsets = SystArgSets()
        for systematic_domain in category.systematic_domains:
            domain_syst_argsets = self._build_domain_systematics(systematic_domain, ws)
            syst_argsets.merge(domain_syst_argsets)
            
        return syst_argsets

    def _build_domain_systematics(
        self,
        systematic_domain: SystematicDomain,
        ws: "ROOT.RooWorkspace"
    ) -> SystArgSets:
        """
        Builds the nominal variable, constraint terms, and response function for a specific systematic domain.
        """
        ROOT = cached_import('ROOT')

        # 1. Build nominal parameter
        nominal_name = systematic_domain.nominal_var_name
        nominal_val = systematic_domain.nominal_value
        self.import_const_variable(ws, nominal_name, nominal_val, reuse=True)
        nominal_var = ws.arg(nominal_name)

        syst_argsets = SystArgSets()

        # 2. Build nuisance parameters and constraint pdfs
        use_pi = systematic_domain.use_piecewise_interp
        use_constvar = self.config.use_constvar
        for systematic in systematic_domain.systematics:
            self.import_expression(ws, systematic.nuis_expr)

            for error_type in [ErrorType.Upper, ErrorType.Lower]:
                uncert_expr = systematic.get_uncert_expr(error_type, use_piecewise_interp=use_pi, use_constvar=use_constvar)
                if isinstance(uncert_expr, str):
                    self.import_expression(ws, uncert_expr)
                else:
                    uncert_name, uncert_val = uncert_expr
                    self.import_const_variable(ws, uncert_name, uncert_val)
            
            self.stdout.debug(f'Creating {systematic.constr_class} constraint term for NP "{systematic.name}".')
            self.import_expression(ws, systematic.constr_expr, True)
            self.stdout.debug(f'Finished implementing the systematic "{systematic.name}".')
            
            nuis_var = ws.var(systematic.name)
            glob_var = ws.var(systematic.glob_name)
            constr_var = ws.function(systematic.constr_name)
            
            syst_argsets.add(constr=constr_var, nuis=nuis_var, glob=glob_var)

        # 3. Build response function
        response_name = systematic_domain.response_name
        response_config = systematic_domain.get_response_config()
        self.stdout.debug(f'Creating response function "{response_name}".')

        if response_config['type'] == 'PiecewiseInterpolation':
            components = ROOT.RooArgList()
            
            for response_term in response_config['terms']:
                low_list = [ws.obj(name) for name in response_term['low']]
                high_list = [ws.obj(name) for name in response_term['high']]
                param_list = [ws.var(name) for name in response_term['params']]
                code_list = response_term['codes']
                
                component = ROOT.PiecewiseInterpolation(
                    response_term['name'],
                    response_term['name'],
                    nominal_var,
                    ROOT.RooArgList(*low_list),
                    ROOT.RooArgList(*high_list),
                    ROOT.RooArgList(*param_list),
                )
                component.setPositiveDefinite(False)
                
                for param, code in zip(param_list, code_list):
                    component.setInterpCode(param, code)
                
                components.addClone(component)

            if components.getSize() == 1:
                components[0].SetName(response_name)
                response_function = components[0]
            else:
                response_function = ROOT.RooProduct(response_name, response_name, components)

        elif response_config['type'] == 'ResponseFunction':
            from quickstats.interface.cppyy.vectorize import list_to_vec
            
            if not hasattr(ROOT, "ResponseFunction"):
                raise RuntimeError('ResponseFunction class undefined. Please load the corresponding macro.')
            
            nominal_list = response_config['nominal']
            low_list = [ws.obj(name) for name in response_config['low']]
            high_list = [ws.obj(name) for name in response_config['high']]
            param_list = [ws.var(name) for name in response_config['params']]
            code_list = response_config['codes']
            
            response_function = ROOT.ResponseFunction(
                response_name,
                response_name,
                ROOT.RooArgList(*param_list),
                list_to_vec(nominal_list),
                ROOT.RooArgList(*low_list),
                ROOT.RooArgList(*high_list),
                list_to_vec(code_list)
            )
        else:
            raise RuntimeError(f"Unknown response function type: {response_config['type']}")
        
        self.import_object(ws, response_function, ROOT.RooFit.RecycleConflictNodes())
        
        return syst_argsets

    # ==============================================================================
    # Sample Construction
    # ==============================================================================

    def _build_category_samples(self, category: Category, ws: "ROOT.RooWorkspace") -> SystArgSets:
        """
        Builds scale factors and models for all samples in a category.
        """
        syst_argsets = SystArgSets()
        for sample in category.samples:
            self.stdout.debug(f'({category.name}) Implementing sample "{sample.name}".')
            self._build_sample_shape_factors(sample, ws)
            self._build_sample_norm_factors(sample, ws)
            sample_syst_argsets = self._build_sample_model(sample, ws)
            if sample_syst_argsets:
                syst_argsets.merge(sample_syst_argsets)
        return syst_argsets

    def _build_sample_shape_factors(self, sample: Sample, ws: "ROOT.RooWorkspace") -> None:
        self.stdout.debug(f'Implementing shape factors for the sample "{sample.name}".')
        self.import_expressions(ws, sample.resolved_shape_factors)

    def _build_sample_norm_factors(self, sample: Sample, ws: "ROOT.RooWorkspace") -> None:
        self.stdout.debug(f'Implementing norm factors for the sample "{sample.name}".')
        
        norm_factor_names = self.import_expressions(ws, sample.resolved_norm_factors)
        category = sample.get_category()
        resp_func_map = category.response_function_map
        
        for syst_domain in sample.syst_domains:
            if syst_domain in resp_func_map:
                norm_factor_names.append(resp_func_map[syst_domain])
            # sample without systematics
            elif syst_domain == sample.name:
                continue
            # no common systematics but included :common: in ImportSyst
            elif syst_domain == COMMON_SYST_DOMAIN_NAME:
                continue
            else:
                raise RuntimeError(f"Unknown systematic domain {syst_domain} in sample {sample.name}.")
                
        norm_factor_expr = sample.get_norm_factor_expr(norm_factor_names)
        self.import_expression(ws, norm_factor_expr)
        
        sample_yield = ws.function(sample.norm_name).getVal()
        self.stdout.info(f'Yield for category "{category.name}" sample "{sample.name}": {sample_yield}')

    def _build_sample_model(self, sample: Sample, ws: "ROOT.RooWorkspace") -> Optional[SystArgSets]:
        """
        Dispatches model creation to specific handlers based on model type.
        """
        model_name = sample.model_name
        self.stdout.debug(f'Implementing model "{model_name}" for the sample "{sample.name}".')
        
        if ws.pdf(model_name):
            if sample.shared_pdf:
                self.stdout.debug(f"PDF {model_name} has been created in the workspace (Shared PDF).")
                return None
            else:
                raise RuntimeError(f"PDF {model_name} already exists but the user asks to create it again.")
        
        builder_method_name = self._MODEL_BUILDERS.get(sample.model.type)
        if not builder_method_name:
            raise RuntimeError(f'Failed to build sample model. Unknown model type: {sample.model.type}')

        builder_method = getattr(self, builder_method_name)
        return builder_method(sample.model, ws)

    def _build_counting_model(self, model: CountingModel, ws: "ROOT.RooWorkspace") -> Optional[SystArgSets]:
        if not isinstance(model, CountingModel):
            raise ValueError(f'Not a counting model specification: \n{model}')
        self.import_expression(ws, model.pdf_expr)
        return None

    def _build_userdef_model(self, model: UserDefinedModel, ws: "ROOT.RooWorkspace") -> Optional[SystArgSets]:
        if not isinstance(model, UserDefinedModel):
            raise ValueError(f'Not a user-defined model specification: \n{model}')
        
        observable_name = model.observable_name
        observable = ws.var(observable_name)
        
        if model.cache_binning > 0:
            if not observable:
                raise RuntimeError(f'Failed to set cache binning. Observable "{observable_name}" not initialized.')
            observable.setBins(model.cache_binning, "cache")
            
        for expr in model.items:
            self.import_expression(ws, expr)

        self.import_expression(ws, model.pdf_expr)
        return None

    def _build_histogram_model(self, model: HistogramModel, ws: "ROOT.RooWorkspace") -> Optional[SystArgSets]:
        if not isinstance(model, HistogramModel):
            raise ValueError(f'Not a histogram model specification: \n{model}')
        
        if not os.path.exists(model.filename):
            raise FileNotFoundError(f'Input file "{model.filename}" for the model "{model.model_name}" not found.')
            
        ROOT = cached_import('ROOT')
        tfile = ROOT.TFile(model.filename)
        histogram = tfile.Get(model.histname)
        
        if not isinstance(histogram, (ROOT.TH1, ROOT.TH2, ROOT.TH3)):
            raise RuntimeError(f'No histogram named "{model.histname}" found in the input file "{model.filename}".')
            
        if model.rebin > 0:
            histogram.Rebin(model.rebin)
            
        observable = ws.var(model.observable_name)
        if not observable:
            raise RuntimeError(f'Observable "{model.observable_name}" not initialized.')
            
        hist_data = ROOT.RooDataHist("hdata", "hdata", observable, histogram)
        hist_pdf = ROOT.RooHistPdf(model.model_name, model.model_name, observable, hist_data)
        
        self.import_object(ws, hist_pdf)
        return None

    # ==============================================================================
    # External Model Logic
    # ==============================================================================

    def _build_external_model(self, model: ExternalModel, ws: "ROOT.RooWorkspace") -> SystArgSets:
        """
        Orchestrates the import of an external model, applying renames, fixes, and systematics.
        """
        if not isinstance(model, ExternalModel):
            raise ValueError(f'Not an external model specification: \n{model}')
            
        self.stdout.debug(f'Use existing PDF "{model.ext_model_name}" from the workspace "{model.filename}".')

        ROOT = cached_import('ROOT')
        from quickstats.components import ExtendedModel
        
        # Load external workspace
        helper = ExtendedModel(model.filename, ws_name=model.workspace_name, data_name=None, verbosity='warning')
        ws_ext = helper.workspace
        pdf_ext = ws_ext.function(model.ext_model_name)

        # Context containers
        ctx = {
            'nuis_list': [], 'glob_list': [], 'constr_list': [],
            'name_maps': {}, 
            'do_not_touch': [model.observable_name],
            'paired_constraints': None,
            'helper': helper
        }

        # Apply Actions (Fix, Rename, ExtSyst)
        for action in model.actions:
            self._apply_external_action(action, model, ws, ws_ext, ctx)

        # Remove duplicates from rename-exclusion list
        do_not_touch_str = ",".join(remove_list_duplicates(ctx['do_not_touch']))
        sample = model.get_sample()

        # Rename operation via temporary workspace
        ws_temp = ROOT.RooWorkspace("ws_temp")
        self.import_object(
            ws, 
            pdf_ext, 
            ROOT.RooFit.RenameAllNodes(sample.tag_name),
            ROOT.RooFit.RenameAllVariablesExcept(sample.tag_name, do_not_touch_str)
        )
        
        if self.debug_mode:
            ws_temp.Print()
        
        # Retrieve renamed PDF and Observable
        renamed_model_name = f"{model.ext_model_name}_{sample.tag_name}"
        pdf = ws_temp.function(renamed_model_name)
        obs_ext = ws_temp.var(model.ext_observable_name)
        
        if not obs_ext:
            raise RuntimeError(f'Observable "{model.ext_observable_name}" not found in the workspace "{model.filename}".')

        # Construct final PDF (handling RooRealSumPdf special case)
        if not isinstance(pdf, ROOT.RooAbsPdf):
            self.stdout.warning(f'The object {model.ext_model_name} is not a p.d.f as seen from RooFit')
            self.stdout.warning('Constructing RooRealSumPdf for the pdf from HistFactory')
            dummy_pdf = ROOT.RooUniform(f'{model.model_name}_dummy_pdf', 'for RooRealSumPdf construction', obs_ext)
            frac = ROOT.RooRealVar(f'{model.model_name}_real_pdf_frac', 'for RooRealSumPdf construction', 1)
            pdf = ROOT.RooRealSumPdf(model.model_name, "from histFactory", ROOT.RooArgList(pdf, dummy_pdf),
                                     ROOT.RooArgList(frac))
        else:
            ctx['name_maps'][pdf.GetName()] = sample.model_name
        
        # Rename observable if necessary
        if model.ext_observable_name != model.observable_name:
            ctx['name_maps'][model.ext_observable_name] = model.observable_name
            
        # Log renames
        self.stdout.info('The following variables will be renamed:')
        old_str = ",".join(ctx['name_maps'].keys())
        new_str = ",".join(ctx['name_maps'].values())
        self.stdout.info(f'Old: {old_str}')
        self.stdout.info(f'New: {new_str}')
        
        # Final import of PDF
        self.import_object(
            ws, 
            pdf, 
            ROOT.RooFit.RenameVariable(old_str, new_str),
            ROOT.RooFit.RecycleConflictNodes()
        )

        # Import external systematics/constraints
        return self._import_external_constraints(ws, ws_ext, ctx)

    def _apply_external_action(
        self, 
        action: Any, 
        model: ExternalModel, 
        ws: "ROOT.RooWorkspace", 
        ws_ext: "ROOT.RooWorkspace", 
        ctx: Dict[str, Any]
    ) -> None:
        """Helper to process individual external model actions."""
        
        if action.type == EXT_MODEL_ACTION_ITEM:
            self.import_object(ws, action.name)
        
        elif action.type == EXT_MODEL_ACTION_FIX:
            var = ws_ext.var(action.name)
            if not var:
                raise RuntimeError(f'No variable named "{action.name}" found in the workspace "{model.filename}".')
            var.setConstant(1)
            if action.value is not None:
                var.setVal(action.value)
            self.stdout.debug(f'Fixed variable "{var.GetName()}" at "{var.getVal()}".')
            
        elif action.type == EXT_MODEL_ACTION_RENAME:
            ctx['do_not_touch'].append(action.old_name)
            ctx['name_maps'][action.old_name] = action.new_name
            
        elif action.type == EXT_MODEL_ACTION_EXTSYST:
            nuis_name = action.nuis_name
            glob_name = action.glob_name
            constr_name = action.constr_name
            
            # Auto-resolve constraints if not provided explicitly
            if not glob_name or not constr_name:
                if ctx['paired_constraints'] is None:
                    ctx['paired_constraints'] = ctx['helper'].pair_constraints(fmt='dict', to_str=True)
                
                if nuis_name not in ctx['paired_constraints']['nuis']:
                    raise RuntimeError(f'No NP named "{nuis_name}" found in the workspace "{model.filename}".')
                
                index = ctx['paired_constraints']['nuis'].index(nuis_name)
                glob_name = ctx['paired_constraints']['globs'][index]
                constr_name = ctx['paired_constraints']['pdf'][index]
                
            ctx['nuis_list'].append(nuis_name)
            ctx['glob_list'].append(glob_name)
            ctx['constr_list'].append(constr_name)
            ctx['do_not_touch'].append(nuis_name)
        else:
            raise RuntimeError(f'Unknown external model action "{action.type}".')

    def _import_external_constraints(
        self, 
        ws: "ROOT.RooWorkspace", 
        ws_ext: "ROOT.RooWorkspace", 
        ctx: Dict[str, Any]
    ) -> SystArgSets:
        """Helper to import and rename constraints from external workspace."""
        ROOT = cached_import('ROOT')
        syst_argsets = SystArgSets()
        
        for nuis_name, glob_name, constr_name in zip(ctx['nuis_list'], ctx['glob_list'], ctx['constr_list']):
            new_nuis_name = nuis_name
            # Check if NP was mapped to a new name
            for old_name, mapped_name in ctx['name_maps'].items():
                if nuis_name == old_name:
                    new_nuis_name = mapped_name
                    break
            
            if not ws_ext.var(nuis_name) or not ws_ext.var(glob_name) or not ws_ext.pdf(constr_name):
                raise RuntimeError(
                    f"Constraint pdf {constr_name} with NP={nuis_name} and "
                    f"GlobObs={glob_name} does not exist."
                )
                
            new_constr_name = get_constr_name(new_nuis_name)
            new_glob_name = get_glob_name(new_nuis_name)
            
            constr_pdf = ws_ext.pdf(constr_name)
            
            rename_src = ",".join([constr_name, glob_name, nuis_name])
            rename_dst = ",".join([new_constr_name, new_glob_name, new_nuis_name])
            
            self.import_object(ws, constr_pdf, ROOT.RooFit.RenameVariable(rename_src, rename_dst))
            self.stdout.debug(f"Import systematics {new_nuis_name} with constraint term {new_constr_name}")
            
            nuis_var = ws.var(new_nuis_name)
            glob_var = ws.var(new_glob_name)
            constr_var = ws.pdf(new_constr_name)
            
            nuis_var.setConstant(False)
            syst_argsets.add(constr=constr_var, nuis=nuis_var, glob=glob_var)
            
        return syst_argsets

    # ==============================================================================
    # Category Components & Workspace Assembly
    # ==============================================================================

    def _build_category_luminosity(self, category: Category, ws: "ROOT.RooWorkspace") -> Optional["ROOT.RooRealVar"]:
        self.stdout.debug(f'({category.name}) Implementing luminosity.')
        lumi_expr = category.lumi_expr
        if lumi_expr is not None:
            lumi_name = self.import_expression(ws, lumi_expr)
            return ws.var(lumi_name)
        return None

    def _build_category_observable(self, category: Category, ws: "ROOT.RooWorkspace") -> "ROOT.RooRealVar":
        self.stdout.debug(f'({category.name}) Implementing observable.')
        obs_name = self.import_expression(ws, category.data.observable)
        observable = ws.var(obs_name)
        
        obs_min, obs_max = observable.getMin(), observable.getMax()
        if obs_min >= obs_max:
            raise RuntimeError(f'Invalid range for the observable "{obs_name}": min = {obs_min}, max = {obs_max}"')

        if category.type == COUNTING_ANALYSIS:
            observable.setBins(1)
        else:
            observable.setBins(category.data.binning)
        return observable

    def _build_category_high_priority_items(self, category: Category, ws: "ROOT.RooWorkspace") -> None:
        item_priority_map = category.item_priority_map
        self.stdout.debug(f'({category.name}) High priority items:')
        for item in item_priority_map['high_priority']:
            self.stdout.debug(f"  {item}", bare=True)
        self.stdout.debug(f'({category.name}) Implementing high priority items.')
        self.import_expressions(ws, item_priority_map['high_priority'])

    def _build_category_low_priority_items(self, category: Category, ws: "ROOT.RooWorkspace") -> None:
        item_priority_map = category.item_priority_map
        self.stdout.debug(f'({category.name}) Low priority items:')
        for item in item_priority_map['low_priority']:
            self.stdout.debug(f"  {item}", bare=True)
        self.stdout.debug(f'({category.name}) Implementing low priority items.')
        self.import_expressions(ws, item_priority_map['low_priority'])

    def _build_category_sum_pdf(self, category: Category, ws: "ROOT.RooWorkspace") -> "ROOT.RooAbsPdf":
        self.stdout.debug(f'({category.name}) Implementing category sum pdf.')
        sum_pdf_name = self.import_expression(ws, category.sum_pdf_expr)
        sum_pdf = ws.pdf(sum_pdf_name)
        return sum_pdf
        
    def _build_category(self, category: Category) -> "ROOT.RooWorkspace":
        """
        Generate workspace for a single category, implementing all variables, pdfs, and systematics.
        """
        workspace = category.parent
        title_str = format_delimiter_enclosed_text(f"Category {category.name}", "-")
        self.stdout.info(title_str, bare=True)
        
        ROOT = cached_import("ROOT")
        ws_factory = ROOT.RooWorkspace(f"factory_{category.name}")
        core_argsets = CoreArgSets()

        # 1. Luminosity
        self._build_category_luminosity(category, ws_factory)
        
        # 2. Observable
        observable = self._build_category_observable(category, ws_factory)
        core_argsets.obs_set = ROOT.RooArgSet(observable)

        # 3. High priority items (Variables not involving systematics)
        self._build_category_high_priority_items(category, ws_factory)
        
        # 4. Systematics
        syst_argsets = self._build_category_systematics(category, ws_factory)
        core_argsets.add_syst_argsets(syst_argsets)

        # 5. Low priority items
        self._build_category_low_priority_items(category, ws_factory)
        
        if self.debug_mode:
            ws_factory.Print()
        
        # 6. Sample Scale Factors & Models
        syst_argsets = self._build_category_samples(category, ws_factory)
        core_argsets.add_syst_argsets(syst_argsets)
        
        if self.debug_mode:
            ws_factory.Print()
        
        # 7. Combined Signal + Background PDF
        sum_pdf = self._build_category_sum_pdf(category, ws_factory)

        # 8. Blind Ranges
        self._create_category_blind_range(category, ws_factory)
        
        # 9. Nuisance Parameter Validity Check
        self._check_category_nuisance_parameters(category, sum_pdf, core_argsets.nuis_set)
        
        # 10. Correlated Variables
        correlated_terms = self._get_category_correlated_terms(category, ws_factory, core_argsets.nuis_set)
        correlated_str = ",".join(correlated_terms)
        
        self.stdout.debug(f"The following correlated variables will not be renamed: {correlated_str}")

        # 11. Import into Final Category Workspace (with renaming)
        from quickstats.interface.root import RooArgSet
        # constant variables are excluded from RenameAllNodes, need to rename manually
        const_vars = RooArgSet.select_by_class(ws_factory.components(), 'RooConstVar')
        uncert_vars = RooArgSet.select_by_prefixes(const_vars, [UNCERT_HI_PREFIX, UNCERT_LO_PREFIX])
        RooArgSet.rename_with_suffix(uncert_vars, category.name)
        ws = ROOT.RooWorkspace(f"__Cat_{category.name}")
        self.import_object(
            ws, 
            sum_pdf,
            ROOT.RooFit.RenameAllNodes(category.name),
            ROOT.RooFit.RenameAllVariablesExcept(category.name, correlated_str)
        )
        
        # 12. Attach Constraints & Define Final PDF
        self._attach_category_constraints(category, ws, core_argsets.constr_set)
        
        # 13. Define Argument Sets (POI, Nuis, Glob, Obs)
        from quickstats.interface.root import RooWorkspace
        core_argsets.poi_set = RooWorkspace.create_argset_from_var_names(ws, workspace.pois)
        self._build_category_argsets(category, ws, core_argsets)
        
        if self.debug_mode:
            ws.Print()

        # 14. Build Datasets
        dataset = self._build_category_dataset(category, ws)
        self.import_object(ws, dataset)

        if workspace.generate_binned_data:
            binned_dataset = self._build_category_binned_dataset(category, ws, dataset)
            self.import_object(ws, binned_dataset)
        
        if workspace.generate_hist_data:
            datahist = self._build_category_datahist(category, ws, dataset)
            self.import_object(ws, datahist)

        return ws

    def _create_category_blind_range(self, category: Category, ws: "ROOT.RooWorkapce") -> Optional[str]:
        """
        Creates ranges for blinding (sidebands and blind region) on the observable.
        """
        self.stdout.debug(f'({category.name}) Creating observable ranges.')
        
        observable = self._get_observable(category, ws)
        observable_range = [observable.getMin(), observable.getMax()]
        
        workspace = category.get_workspace()
        if not workspace:
            raise ValueError(f'Category {category.name} is not linked to a workspace')
        
        if not workspace.blind:
            return None

        blind_range = category.data.blind_range
        if not blind_range:
             return "" # Fully blinded

        self.stdout.info(f"Implementing blind range [{blind_range[0]}, {blind_range[1]}]")
        
        sideband_lo_name = f"{RANGE_NAME_SB_LO}_{category.name}"
        sideband_hi_name = f"{RANGE_NAME_SB_HI}_{category.name}"
        blind_name = f"{RANGE_NAME_BLIND}_{category.name}"
        
        observable.setRange(sideband_lo_name, observable_range[0], blind_range[0])
        observable.setRange(blind_name, blind_range[0], blind_range[1])
        observable.setRange(sideband_hi_name, blind_range[1], observable_range[1])
        
        if (blind_range[0] == observable_range[0]) and (blind_range[1] == observable_range[1]):
            self.stdout.info(f'Category "{category.name}" is fully blinded. No side-band exists.')
            return ""
        elif blind_range[1] == observable_range[1]:
            return sideband_lo_name
        elif blind_range[0] == observable_range[0]:
            return sideband_hi_name
        else:
            return f"{sideband_lo_name},{sideband_hi_name}"

    def _check_category_nuisance_parameters(
        self, 
        category: Category, 
        pdf: "ROOT.RooAbsPdf",
        nuis_set: "ROOT.RooArgSet"
    ) -> None:
        """
        Verifies that all floating parameters are accounted for in the nuisance parameter set or POIs.
        """
        self.stdout.debug(f'({category.name}) Checking validity of nuisance parameters.')
        ROOT = cached_import('ROOT')
        workspace = category.get_workspace()
        observable_name = category.observable_name   
        
        var_set = pdf.getVariables()
        float_set = ROOT.RooArgSet()
        
        for var in var_set:
            if not var.isConstant():
                if var.getMin() == var.getMax():
                    self.stdout.info(f"Fixing {var.GetName()} to constant as it has the same upper and lower boundary.")
                    var.setConstant(True)
                else:
                    float_set.add(var)
                    
        poi_obs_names = workspace.pois + [observable_name]
        
        # Remove POI and observable from float set
        for name in poi_obs_names:
            float_var = float_set.find(name)
            if float_var:
                float_set.remove(float_var)
        
        # Ensure all remaining floating vars are in nuis_set
        for var in float_set:
            if not nuis_set.find(var):
                nuis_set.add(var)
                self.stdout.info(f"Adding {var.GetName()} to the nuisance parameter set")
        
        num_nuis = len(nuis_set)
        num_float = len(float_set)
        num_poi = len(workspace.pois)
        
        if num_float < num_nuis:
            self.stdout.warning(
                f"Expected {num_poi + num_nuis} free parameters, but found {num_float} in category {category.name}. "
                "Verify this is intended."
            )
            if self.debug_mode:
                self.stdout.debug("All free parameters: ")
                float_set.Print()
                self.stdout.debug("All nuisance parameters: ")
                nuis_set.Print()
        else:
            self.stdout.info("Number of nuisance parameters looks good!")

    def _get_category_correlated_terms(
        self, 
        category: Category,
        ws: "ROOT.RooWorkspace",
        nuis_set: "ROOT.RooArgSet"
    ) -> List[str]:
        """
        Collects names of all variables that should not be renamed (correlated across categories).
        """
        self.stdout.debug(f'({category.name}) Accumulating correlated terms.')
        workspace = category.get_workspace()
        
        correlated_terms = []
        correlated_terms.extend(category.resolved_correlate_terms)
        correlated_terms.extend(workspace.pois)
        correlated_terms.extend([nuis.GetName() for nuis in nuis_set])
        correlated_terms.append(category.observable_name)
        
        correlated_terms = remove_list_duplicates(correlated_terms)
        
        valid_correlated_terms = []
        for name in correlated_terms:
            if not ws.obj(name):
                continue
            if not ws.var(name):
                raise RuntimeError(
                    f'Correlated variable "{name}" is not properly implemented '
                    f'as a RooRealVar object in the workspace.'
                )
            valid_correlated_terms.append(name)
            
        return valid_correlated_terms

    def _attach_category_constraints(
        self, 
        category: Category,
        ws: "ROOT.RooWorkspace",
        constr_set: "ROOT.RooArgSet"
    ) -> None:
        """
        Attaches constraint PDFs to the workspace and builds the final product PDF.
        """
        self.stdout.debug(f'({category.name}) Attaching constraint pdfs to workspace and implement category pdf.')
        ROOT = cached_import('ROOT')
        
        remove_set = ROOT.RooArgSet()
        sum_pdf = ws.pdf(category.sum_pdf_name)
        
        if not sum_pdf:
            raise RuntimeError(f'Sum pdf "{category.sum_pdf_name}" for the category "{category.name}" is not defined.')
            
        for constr in constr_set:
            constr_name = constr.GetName()
            nuis_name = get_nuis_name_from_constr_name(constr_name)
            
            if not sum_pdf.getVariables().find(nuis_name):
                self.stdout.warning(
                    f'Constraint term "{constr_name}" with NP {nuis_name} '
                    f'is redundant in category {category.name}. It will be removed...', "red"
                )
                remove_set.add(constr)
            else:
                self.import_object(ws, constr)
                
        for constr in remove_set:
            constr_set.remove(constr)
            
        constr_names = [constr.GetName() for constr in constr_set]
        final_pdf_expr = category.get_final_pdf_expr(constr_names)
        self.import_expression(ws, final_pdf_expr)

    def _build_category_argsets(
        self, 
        category: Category,
        ws: "ROOT.RooWorkspace",
        argsets: CoreArgSets
    ) -> None:
        self.stdout.debug(f'({category.name}) Implementing argument sets.')
        argsets.sanity_check()
        for name, argset in argsets.named_map.items():
            ws.defineSet(name, argset)
            self.stdout.debug(f'Defined argument set "{name}" for the workspace "{ws.GetName()}".')

    def _prepare_dataset_build(
        self, 
        data: BaseData, 
        ws: "ROOT.RooWorkspace", 
        expected_type: type
    ) -> Tuple["ROOT.RooRealVar", Optional[List[float]]]:
        """
        Common preamble for dataset builders: type check, retrieving observable, and blind logic.
        """
        if not isinstance(data, expected_type):
            raise ValueError(f'Not a {expected_type.__name__} specification: \n{data}')
            
        category = data.get_category()
        observable = self._get_observable(category, ws)
        workspace = category.get_workspace()
        
        blind_condition = None
        if workspace.blind and data.blind_range:
            blind_condition = data.blind_range
            
        return observable, blind_condition

    def _build_category_dataset(self, category: Category, ws: "ROOT.RooWorkspace") -> "ROOT.RooDataSet":
        """
        Dispatches dataset creation to specific handlers based on data source type.
        """
        self.stdout.debug(f'({category.name}) Generating dataset.')
        data = category.data
        
        builder_method_name = self._DATA_BUILDERS.get(data.type)
        if not builder_method_name:
             raise RuntimeError(f'Failed to build dataset. Unknown data type: {data.type}')
        
        builder_method = getattr(self, builder_method_name)
        dataset = builder_method(data, ws)
        
        data_scale = data.combined_scale_factor
        if data_scale != 1.:
            from quickstats.interface.root import RooDataSet
            dataset = RooDataSet.scale_dataset(dataset, data_scale, ignore_ghost=True)
            
        if self.debug_mode:
            dataset.Print("v")
            
        num_events = pretty_value(dataset.sumEntries(), 5)
        self.stdout.info(f"Number of data events: {num_events}")
        return dataset

    def _build_counting_dataset(self, data: CountingData, ws: "ROOT.RooWorkspace") -> "ROOT.RooDataSet":
        observable, blind_condition = self._prepare_dataset_build(data, ws, CountingData)
        from quickstats.interface.root import RooDataSet
        
        return RooDataSet.from_counting(
            data.num_data,
            observable=observable,
            apply_ghost=data.inject_ghost,
            blind_condition=blind_condition,
            name=data.default_dataset_name
        )
                                            
    def _build_ascii_dataset(self, data: ASCIIData, ws: "ROOT.RooWorkspace") -> "ROOT.RooDataSet":
        observable, blind_condition = self._prepare_dataset_build(data, ws, ASCIIData)
        from quickstats.interface.root import RooDataSet

        return RooDataSet.from_txt(
            data.filename,
            observable=observable,
            apply_ghost=data.inject_ghost,
            blind_condition=blind_condition,
            name=data.default_dataset_name
        )
        
    def _build_histogram_dataset(self, data: HistogramData, ws: "ROOT.RooWorkspace") -> "ROOT.RooDataSet":
        observable, blind_condition = self._prepare_dataset_build(data, ws, HistogramData)
        from quickstats.interface.root import RooDataSet
        
        ROOT = cached_import('ROOT')
        tfile = ROOT.TFile.Open(data.filename)
        histogram = tfile.Get(data.histname)
        if not isinstance(histogram, ROOT.TH1):
            raise RuntimeError(f'Histogram data must be an instance of TH1, but got {type(histogram).__name__}')

        return RooDataSet.from_histogram(
            histogram,
            observable=observable,
            apply_ghost=data.inject_ghost,
            blind_condition=blind_condition,
            name=data.default_dataset_name
        )

    def _build_ntuple_dataset(self, data: NTupleData, ws: "ROOT.RooWorkspace") -> "ROOT.RooDataSet":
        observable, blind_condition = self._prepare_dataset_build(data, ws, NTupleData)
        from quickstats.interface.root import RooDataSet
        
        weight_name = None
        weight_branchname = None
        if data.weightname:
            weight_name = RooDataSet.DEFAULT_WEIGHT_NAME
            weight_branchname = data.weightname

        return RooDataSet.from_ntuples(
            data.filename,
            observable=observable,
            treename=data.treename,
            observable_branchname=data.varname,
            weight_branchname=weight_branchname,
            selection=data.selection,
            weight_name=weight_name,
            apply_ghost=data.inject_ghost,
            blind_condition=blind_condition,
            name=data.default_dataset_name
        )

    def _build_array_dataset(self, data: ArrayData, ws: "ROOT.RooWorkspace") -> "ROOT.RooDataSet":
        observable, blind_condition = self._prepare_dataset_build(data, ws, ArrayData)
        from quickstats.interface.root import RooDataSet
        
        obs_name = observable.GetName()
        array_data = {
            obs_name: data.x,
            'weight': data.y if data.y is not None else np.ones_like(data.x)
        }
        
        ROOT = cached_import('ROOT')
        variables = ROOT.RooArgSet(observable)
        
        return RooDataSet.from_numpy(
            data=array_data,
            variables=variables,
            weight_name='weight',
            apply_ghost=data.inject_ghost,
            blind_condition=blind_condition,
            name=data.default_dataset_name
        )

    def _build_category_binned_dataset(
        self, 
        category: Category,
        ws: "ROOT.RooWorkspace",
        dataset: "ROOT.RooDataSet"
    ) -> "ROOT.RooDataSet":    
        from quickstats.interface.root import RooDataSet
        self.stdout.debug(f'({category.name}) Generating binned dataset.')
        workspace = category.get_workspace()
        observable = self._get_observable(category, ws)
        
        # Adjust binning factor if blinded
        blind_sf = 1
        if workspace.blind and category.data.blind_range:
            blind_range = category.data.blind_range
            full_range = observable.getMax() - observable.getMin()
            if full_range > 0:
                blind_sf = 1 - (blind_range[1] - blind_range[0]) / full_range

        binned_dataset_name = category.data.default_binned_dataset_name
        
        # Only bin if it reduces size significantly
        if dataset.numEntries() > (observable.numBins() * blind_sf):
            binned_dataset = RooDataSet.bin_dataset(
                dataset,
                name=binned_dataset_name,
                title=binned_dataset_name
            )
        else:
            binned_dataset = dataset.Clone(binned_dataset_name)
            
        return binned_dataset

    def _build_category_datahist(
        self, 
        category: Category,
        ws: "ROOT.RooWorkspace",
        dataset: "ROOT.RooDataSet"
    ) -> "ROOT.RooDataHist":
        self.stdout.debug(f'({category.name}) Generating datahist.')
        hist_dataset_name = category.data.default_datahist_name
        datahist = dataset.binnedClone(hist_dataset_name)
        return datahist

    def _build_workspace_argsets(
        self, 
        workspace: Workspace,
        ws: "ROOT.RooWorkspace",
        argsets: CoreArgSets
    ) -> None:
        self.stdout.debug(f'Implementing workspace argument sets.')
        argsets.sanity_check()
        for name, argset in argsets.named_map.items():
            ws.defineSet(name, argset)
            self.stdout.debug(f'Defined argument set "{name}" for the workspace "{ws.GetName()}".')

    def _build_model_config(self, workspace: Workspace, ws: "ROOT.RooWorkspace") -> "ROOT.RooStats.ModelConfig":
        self.stdout.debug(f'Implementing workspace model config.')
        ROOT = cached_import('ROOT')
        
        model_config = ROOT.RooStats.ModelConfig(workspace.modelconfig_name, ws)
        pdf = ws.pdf(workspace.combined_pdf_name)
        
        if not pdf:
            raise RuntimeError(f'Workspace model pdf "{workspace.combined_pdf_name}" not initialized.')
            
        model_config.SetPdf(pdf)
        argsets = CoreArgSets.from_workspace(ws)
        argsets.set_modelconfig(model_config)
        
        self.import_object(ws, model_config, silent=False)
        return model_config
        
    def _build_workspace_data(
        self, 
        workspace: Workspace,
        ws_map: Dict[str, "ROOT.RooWorkspace"],
        cat_store: "ROOT.RooCategory",
        data_type: str = 'dataset'
    ) -> "ROOT.RooAbsData":
        """
        Combines datasets from all categories into a single RooAbsData in the main workspace.
        """
        from quickstats.interface.root import RooDataSet
        self.stdout.debug(f'Building workspace {data_type}.')
        ROOT = cached_import('ROOT')
        
        data_map = {}
        variables = ROOT.RooArgSet()
        
        for category in workspace.categories:
            if category.name not in ws_map:
                raise KeyError(f'Missing category key "{category.name}".')
                
            category_ws = ws_map[category.name]
            
            if data_type == 'dataset':
                data_name = category.data.default_dataset_name
            elif data_type == 'binned dataset':
                data_name = category.data.default_binned_dataset_name
            elif data_type == 'datahist':
                data_name = category.data.default_datahist_name             
            else:
                raise RuntimeError(f'Unknown data type: {data_type}')
                
            category_data = category_ws.data(data_name)
            if not category_data:
                raise RuntimeError(f'Data "{data_name}" for the category "{category.name}" not initialized.')
                
            data_map[category.name] = category_data
            observable = self._get_observable(category, category_ws)
            variables.add(observable)
            
        weight_var = RooDataSet.get_default_weight_var()
        variables.add(weight_var)

        if data_type == 'datahist':
            cdata_map = RooDataSet.get_datahist_map(data_map)
            cls = ROOT.RooDataHist
            main_data_name = f'{workspace.dataset_name}hist'
        else:
            cdata_map = RooDataSet.get_dataset_map(data_map)
            cls = ROOT.RooDataSet
            if data_type == 'dataset':
                main_data_name = workspace.dataset_name
            elif data_type == 'binned dataset':
                main_data_name = f'{workspace.dataset_name}binned'
            else:
                raise RuntimeError(f'Unknown data type: {data_type}')

        data = cls(
            main_data_name, 
            main_data_name, 
            variables,
            ROOT.RooFit.Index(cat_store),
            ROOT.RooFit.Import(cdata_map),
            ROOT.RooFit.WeightVar(weight_var)
        )
        return data

    def _generate_asimov(self, workspace: Workspace, ws: "ROOT.RooWorkspace") -> None:
        """
        Executes configured Asimov dataset generation actions.
        """
        self.stdout.debug(f'Executing asimov actions.')
        asimov_actions = workspace.asimov_actions
        if not asimov_actions:
            return
            
        if workspace.binned_fit:
            data_name = workspace.binned_dataset_name
            if not ws.data(data_name):
                data_name = workspace.dataset_name
            else:
                self.stdout.warning("Fitting binned dataset.", "red")
        else:
            data_name = workspace.dataset_name

        from quickstats.components.workspaces import AsimovHandler
        asimov_handler = AsimovHandler(
            ws,
            data_name=data_name,
            range_name=workspace.fit_range_name,
            minimizer_config=self.minimizer_config,
            verbosity=self.stdout.verbosity
        )
        asimov_handler.title_indent_str = "\t"
        
        for asimov_action in asimov_actions:
            action_config = asimov_action.model_dump()
            action_config['algorithm'] = workspace.asimov_algorithm
            asimov_handler.generate_single_asimov(action_config, translate=False)

    def _import_class_code(self, workspace: Workspace, ws: "ROOT.RooWorkspace") -> None:
        self.stdout.debug(f'Importing class code.')
        decl_dir = workspace.class_decl_import_dir
        impl_dir = workspace.class_impl_import_dir
        
        if decl_dir and impl_dir:
            self.stdout.info('Importing class code in the following paths: ')
            self.stdout.info(f'\tDeclaration: {decl_dir}', bare=True)
            self.stdout.info(f'\tImplementation: {impl_dir}', bare=True)
            ws.addClassDeclImportDir(decl_dir)
            ws.addClassImplImportDir(impl_dir)
            ws.importClassCode()

    def _get_workspace_summary(self, workspace: Workspace, ws: "ROOT.RooWorkspace") -> str:
        """
        Generates a summary string of the built workspace.
        """
        from quickstats.components import ExtendedModel
        from quickstats.interface.root.helper import get_default_print_content
        
        model = ExtendedModel(ws, data_name=workspace.dataset_name, verbosity='warning')
        main_pdf = model.pdf
        index_cat = main_pdf.indexCat()
        n_cat = len(index_cat)
        dataset = model.data
        category_datasets = dataset.split(index_cat, True)
        
        summary = ""
        summary += "=" * 74 + "\n"
        summary += format_delimiter_enclosed_text("Begin summary", "~") + '\n'
        summary += f'  There are {n_cat} sub channels:\n'
        
        for i in range(n_cat):
            index_cat.setBin(i)
            category_name = index_cat.getLabel()
            category_pdf = main_pdf.getPdf(category_name)
            category_dataset = category_datasets.FindObject(category_name)
            sum_entries = pretty_value(category_dataset.sumEntries(), 5)
            summary += (f'    Index: {i}, Pdf: {category_pdf.GetName()}, '
                        f'Data: {category_dataset.GetName()}, '
                        f'SumEntries: {sum_entries}\n')
                        
        summary += format_delimiter_enclosed_text("POI", "-") + '\n'
        summary += model._format_variable_summary(model.pois, indent='  ')
        summary += format_delimiter_enclosed_text("Dataset", "-") + '\n'
        
        for dataset in model.workspace.allData():
            summary += get_default_print_content(dataset)
            
        summary += format_delimiter_enclosed_text("End Summary", "~") + '\n'
        summary += "=" * 74 + "\n"
        return summary

    def _save_workspace(self, ws: "ROOT.RooWorkspace", filename: str) -> None:
        self.stdout.debug(f'Saving workspace.')
        filename = os.path.abspath(filename)
        extension = os.path.splitext(filename)[-1]
        
        if extension != '.root':
            self.stdout.warning(f'Output filename does not contain ".root" postfix. Adding it to avoid confusion.')
            filename = os.path.splitext(filename)[0] + '.root'
            
        dirname = os.path.dirname(filename)
        os.makedirs(dirname, exist_ok=True)
        ws.writeToFile(filename, True)
        self.stdout.info(f'Saved workspace as "{filename}".')

    def _setup_env(self, workspace: Workspace) -> None:
        """
        Configures the ROOT environment based on workspace settings.
        """
        self.suppress_roofit_message()
        self.set_data_storage_type(workspace.data_storage_type)
        self.set_integrator(workspace.integrator)
        self.load_extension()

    def build(self, saveas: Optional[str] = None) -> "ROOT.RooWorkspace":
        """
        Main execution point. Orchestrates the construction of the entire workspace.
        
        1. Translates configuration (resolves file paths, etc).
        2. Sets up the ROOT environment.
        3. Builds individual category workspaces.
        4. Combines them into a single SimPdf and RooWorkspace.
        5. Generates datasets, ModelConfig, and Asimov datasets.
        """
        with timer() as t:
            
            workspace = self.config.translate(basedir=self.basedir)
            self._setup_env(workspace)
            
            ROOT = cached_import('ROOT')
            combined_ws = ROOT.RooWorkspace(workspace.workspace_name)
            
            category_store = ROOT.RooCategory(
                workspace.category_store_name,
                workspace.category_store_name
            )
            combined_pdf = ROOT.RooSimultaneous(
                workspace.combined_pdf_name,
                workspace.combined_pdf_name,
                category_store
            )
            combined_argsets = CoreArgSets()
            
            category_ws_map = {}
            for category in workspace.categories:
                category_ws = self._build_category(category)
    
                category_store.defineType(category.name)
                
                category_pdf = category_ws.pdf(category.final_pdf_name)
                if not category_pdf:
                    raise RuntimeError(f'Model pdf "{category.final_pdf_name}" for the category '
                                       f'"{category.name}" is not defined')
                                       
                combined_pdf.addPdf(category_pdf, category.name)
                
                category_argsets = CoreArgSets.from_workspace(category_ws)
                combined_argsets.merge(category_argsets)
                
                if self.debug_mode:
                    category_ws.Print()
                    
                category_ws_map[category.name] = category_ws
                
            self.stdout.info("Building combined workspace.")
                    
            # 1. Implement main pdf
            self.import_object(combined_ws, combined_pdf)
            
            # 2. Implement argument sets and model config
            self._build_workspace_argsets(workspace, combined_ws, combined_argsets)
            self._build_model_config(workspace, combined_ws)

            # 3. Implement datasets
            dataset = self._build_workspace_data(
                workspace,
                category_ws_map,
                category_store,
                data_type='dataset'
            )
            self.import_object(combined_ws, dataset, silent=False)

            if workspace.generate_binned_data:
                binned_dataset = self._build_workspace_data(
                    workspace,
                    category_ws_map,
                    category_store,
                    data_type='binned dataset'
                )

                if binned_dataset.numEntries() < dataset.numEntries():
                    self.import_object(combined_ws, binned_dataset, silent=False)
                else:
                    self.stdout.warning(
                        "No need to keep binned dataset, as the number of data events "
                        "is smaller than or equal to the number of bins in all categories"
                    )

            if workspace.generate_hist_data:
                datahist = self._build_workspace_data(
                    workspace,
                    category_ws_map,
                    category_store,
                    data_type='datahist'
                )
                self.import_object(combined_ws, datahist, silent=False)
                
            self._generate_asimov(workspace, combined_ws)
            self._import_class_code(workspace, combined_ws)

            summary_text = self._get_workspace_summary(workspace, combined_ws)
            self.stdout.info(summary_text, bare=True)

            saveas = saveas or workspace.output_file
            if saveas:
                self._save_workspace(combined_ws, saveas)

        self.stdout.info(f'Workspace built successfully. Total time taken: {t.interval:.3f}s.')
        return combined_ws

    # ==============================================================================
    # Build Maps (Dispatcher)
    # ==============================================================================

    _DATA_BUILDERS = {
        DATA_SOURCE_COUNTING: '_build_counting_dataset',
        DATA_SOURCE_ASCII: '_build_ascii_dataset',
        DATA_SOURCE_HISTOGRAM: '_build_histogram_dataset',
        DATA_SOURCE_NTUPLE: '_build_ntuple_dataset',
        DATA_SOURCE_ARRAY: '_build_array_dataset'
    }

    _MODEL_BUILDERS = {
        COUNTING_MODEL: '_build_counting_model',
        USERDEF_MODEL: '_build_userdef_model',
        HISTOGRAM_MODEL: '_build_histogram_model',
        EXTERNAL_MODEL: '_build_external_model'
    }