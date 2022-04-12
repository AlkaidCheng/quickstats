###############################################################################
### This is a reimplementation of workspaceCombiner library in python
### original author: Hongtao Yang
###############################################################################
import os
import re
import time
from typing import Optional, Union, List, Dict

import numpy as np

import ROOT

from quickstats import semistaticmethod
from quickstats.components import AbstractObject, ExtendedModel
from quickstats.utils.io import Verbosity
from quickstats.utils.xml_tools import TXMLTree
from quickstats.utils.root_utils import load_macro
from quickstats.utils.common_utils import remove_list_duplicates, format_delimiter_enclosed_text
from quickstats.maths.numerics import is_float, pretty_value
from quickstats.components.basics import WSVariables
from quickstats.components.workspaces import XMLWSBase, WSObjectType, AsimovHandler

from quickstats.utils.general_enum import GeneralEnum

class ModifierAction(GeneralEnum):
    NORMAL     = 0
    CONSTRAINT = 1
    
class ModifierKeyword(GeneralEnum):
    DUMMY = 0
    
class XMLWSModifier(XMLWSBase):
    
    def __init__(self, filename:str, basedir:Optional[str]=None,
                 minimizer_config:Optional[Dict]=None,
                 verbosity:Optional[Union[int, str]]="INFO"):
        super().__init__(verbosity=verbosity)
        self.filename = filename
        if basedir is None:
            self.basedir = os.path.dirname(self.filename)
        else:
            self.basedir = basedir
        self.minimizer_config = minimizer_config
        self.load_extension()
        self.initialize(filename=filename)
        
    def initialize(self, filename:str):
        self.config = None
        self.action = {
            'define': [],
            'rename': [],
            'map': [],
            'asimov': [],
            'constraint': []
        }
        self.parse_config_xml(filename)
        
    def parse_config_xml(self, filename:str):
        root = self._xml_to_dict(filename)
        config = {
            'input_file'       : self._get_node_attrib(root, "InFile", required=True),
            'output_file'      : self._get_node_attrib(root, "OutFile", required=True),
            'model_name'       : self._get_node_attrib(root, "ModelName", required=False),
            'workspace_name'   : self._get_node_attrib(root, "WorkspaceName", required=False),
            'model_config_name': self._get_node_attrib(root, "ModelConfigName", required=False),
            'data_name'        : self._get_node_attrib(root, "DataName", required=False, default="combData"),
            'poi_names'        : self._get_node_attrib(root, "POINames", required=False, dtype="str_list"),
            'snapshot_nuis'    : self._get_node_attrib(root, "SnapshotNP", required=False, default=[], dtype="str_list"),
            'snapshot_globs'   : self._get_node_attrib(root, "SnapshotGO", required=False, default=[], dtype="str_list"),
            'snapshot_pois'    : self._get_node_attrib(root, "SnapshotPOI", required=False, default=[], dtype="str_list"),
            'snapshot_vars'    : self._get_node_attrib(root, "SnapshotAll", required=False, default=[], dtype="str_list"),
            'strict'           : self._get_node_attrib(root, "Strict", required=False, default="true", dtype="bool")
        }
        self.config = config
        
        # parse child nodes
        nodes = node['children']
        for node in nodes:
            self.parse_node(node)
            
    def parse_node(self, node:Dict):
        tag = node['tag']
        if tag == "Item":
            expr        = self._get_node_attrib(node, "Name", required=True)
            action_type = self._get_node_attrib(node, "Type", required=False,
                                                default=ModifierAction.NORMAL)
            action_type = ModifierAction.parse(action_type)
            item = {
                'expr': expr,
                'type': action_type
            }
            if action_type == ModifierAction.CONSTRAINT:
                constr_expr = self.parse_constr_expression(expr, node)
                # define pdf that is not imported externally
                if constr_expr['file'] is None:
                    self.actions['define'].appennd(item)
                self.actions['constraint'].append(constr_expr)
            else:
                self.actions['define'].appennd(item)
        elif tag == "Map":
            expr = self._get_node_attrib(node, "Name", required=True)
            self.action['map'].append(expr)
        elif tag == "Asimov":
            definitions = node['attrib']
            self.action['asimov'].append(definitions)
        else:
            raise RuntimeError(f"unknown item `{tag}`")
            
    def parse_constr_expression(self, expr:str, node:Dict):
        pdf_name, obj_type = self._get_object_name_and_type_from_expr(expr)
        if obj_type != WSObjectType.CONSTRAINT:
            raise RuntimeError(f"invalid constraint expression: {expr}")
        nuis_name = self._get_node_attrib(node, "NP", required=False, default=[], dtype="str_list")
        glob_name = self._get_node_attrib(node, "GO", required=False, default=[], dtype="str_list")
        filename  = self._get_node_attrib(node, "FileName", required=False)
        result = {
            'pdf': pdf_name,
            'nuis': nuis_name,
            'glob': glob_name,
            'file': filename
        }
        return result
        
    @staticmethod
    def _get_object_name_and_type_from_expr(expr:str):
        if ("::" in expr) and ("(" in expr):
            object_type = WSObjectType.FUNCTION
            object_name = expr.split("::")[1].split("(")[0]
        elif ("(" in expr):
            object_type = WSObjectType.CONSTRAINT
            object_name = expr.split("(")[0]
        elif ("[" in expr):
            object_type = WSObjectType.VARIABLE
            object_name = expr.split("[")[0]
        elif (":" in expr) and not ("::" in expr):
            raise RuntimeError(f"syntax error for the expression `{expr}`: missing colon pair")
        else:
            object_type = WSObjectType.DEFINED
            object_name = expr
        return object_name, object_type
    
    def create_modified_workspace(self):
        filename = self.config['input_file']
        ws_name  = self.config['workspace_name']
        mc_name  = self.config['model_config_name']
        model    = ExtendedModel(filename, ws_name=ws_name, mc_name=mc_name,
                                 data_name=None, verbosity="WARNING")
        ws_orig  = model.workspace
        mc_orig  = model.model_config
        
        # create temporary workspace
        ws_tmp = ROOT.RooWorkspace(ws_name)
    
        self.implement_objects(ws_temp)
        self.implement_external_pdfs(ws_temp)
        
        rename_map = self.get_rename_map(ws_orig, ws_temp)
        self.rename_variables(mc_orig, ws_temp, rename_map)
        
        # create final workspace
        if self.actions['constraint'] > 0:
            ws_final = ROOT.RooWorkspace(ws_name)
            sim_pdf = self.remake_simultaneous_pdf(mc_orig, ws_temp)
            self.import_object(ws_final, sim_pdf)
        else:
            ws_final = ws_temp            
        
        self.import_datasets(ws_orig, ws_final)
        
        mc_final = self.create_model_config(mc_orig, ws_final)
        self.import_object(ws_final, mc_final)
        ws_final.importClassCode()
        
    def copy_snapshot_variables(self, old_ws:ROOT.RooWorkspace, old_mc:ROOT.RooStats.ModelConfig,
                                new_ws:ROOT.RooWorkspace, new_mc:ROOT.RooStats.ModelConfig,
                                snapshot_name:str, variable_type:Union[WSVariables, str],
                                rename_map:Optional[Dict]=None):
        snapshot = old_ws.loadSnapshot(snapshot_name)
        if not snapshot:
            self.stdout.warning(f"WARNING: Snapshot {snapshot_name} not found in the original workspace")
        # get variables from orginal workspace
        _variable_type = WSVariables.parse(variable_type)
        if _variable_type == WSVariables.NUISANCE_PARAMETERS:
            variables = old_mc.GetNuisanceParameters()
        elif _variable_type == WSVariables.GLOBAL_OBSERVABLES:
            variables = old_mc.GetGlobalObservables()
        elif _variable_type == WSVariables.POIS:
            variables = old_mc.GetParametersOfInterest()
        elif _variable_type == WSVariables.CORE:
            variables = ROOT.RooArgSet()
            variables.add(old_mc.GetNuisanceParameters())
            variables.add(old_mc.GetGlobalObservables())
            variables.add(old_mc.GetParametersOfInterest())
        else:
            raise RuntimeError(f"unsupported variable type: {variable_type}")
        if rename_map is None:
            rename_map = {}
        self.stdout.info(f"INFO: Copying snapshot \"{snapshot_name}\" from the original workspace "
                         "to the new workspace")
        for variable in variables:
            name = variable.GetName()
            name = rename_map.get(name, name)
            new_variable = new_ws.var(name)
            if not new_variable:
                self.stdout.warning(f"WARNING: The snapshot variable \"{name}\" not found in the new workspace. Skipped.")
            new_variable.setVal(variable.getVal())
            new_variable.setRange(variable.getMin(), variable.getMax())
            new_variable.setConstant(variable.isConstant())
        variable_names = [v.GetName() for v in variables]
        variable_names = [rename_map.get(vname, vname) for vname in variable_names]
        
        
    def create_snapshots(self, new_ws:ROOT.RooWorkspace):
        // Copy snapshots
          RooArgSet everything_new, everything_old;
          auxUtil::collectEverything(m_nMc.get(), &everything_new);
          RooArgSet *everything_new_snapshot = dynamic_cast<RooArgSet *>(everything_new.snapshot());
          auxUtil::collectEverything(m_oMc, &everything_old);

          // Nuisance parameter snapshot
          for (auto snapshot : m_snapshotNP)
          {
            if (not m_oW->loadSnapshot(snapshot))
              spdlog::warn("nuisance parameter snapshot {} does not exist in the old workspace", snapshot.Data());
            nuis = *m_oMc->GetNuisanceParameters();
            m_nW->saveSnapshot(snapshot, nuis);
          }

          // Global observable snapshot
          for (auto snapshot : m_snapshotGO)
          {
            if (not m_oW->loadSnapshot(snapshot))
              spdlog::warn("global observable snapshot {} does not exist in the old workspace", snapshot.Data());
            gobs = *m_oMc->GetGlobalObservables();
            m_nW->saveSnapshot(snapshot, gobs);
          }

          // POI snapshot
          for (auto snapshot : m_snapshotPOI)
          {
            if (not m_oW->loadSnapshot(snapshot))
              spdlog::warn("POI snapshot {} does not exist in the old workspace", snapshot.Data());
            newPOI = *m_oMc->GetParametersOfInterest();
            m_nW->saveSnapshot(snapshot, newPOI);
          }

          // Everything snapshot
          for (auto snapshot : m_snapshotAll)
          {
            if (not m_oW->loadSnapshot(snapshot))
              spdlog::warn("Everything snapshot {} does not exist in the old workspace", snapshot.Data());

            everything_new = everything_old;
            m_nW->saveSnapshot(snapshot, everything_new);
          }

          everything_new = *everything_new_snapshot; // Recover values
        
        
    def create_model_config(self, old_mc:ROOT.RooStats.ModelConfig, new_ws:ROOT.RooWorkspace):
        strict = self.config['strict']
        
        # start preparing model config
        mc_name = self.config['model_config_name']
        mc = ROOT.RooStats.ModelConfig(model_config_name, new_ws)

        # set pdf
        pdf_name = old_mc.GetPdf().GetName()
        pdf = new_ws.pdf(pdf_name)        
        mc.SetPdf(pdf)
        
        # set POIs
        self.stdout.debug("List of POIs in the new parameterization:")
        pois = ROOT.RooArgSet()
        poi_names = self.config['poi_names']
        for poi_name in poi_names:
            poi = self._get_relevant_variable(poi_name, new_ws, pdf)
            if not poi:
                if strict:
                    raise RuntimeError(f"POI {poi_name} does not exist")
                else:
                    self.stdout.warning(f"WARNING: POI {poi_name} does not exist. Skipping.")
                    continue
            self.stdout.debug(f"DEBUG: Adding POI {poi_name} to the new workspace")
            pois.add(poi)
        mc.SetParametersOfInterest(pois)
        
        # nuisance parameters and global observables from original workspace
        old_nuis = old_mc.GetNuisanceParameters()
        if old_nuis:
            nuis_names = [nuis.GetName() for nuis in old_nuis]
        else:
            nuis_names = []
        old_globs = old_mc.GetGlobalObservables()
        if old_globs:
            glob_names = [glob.GetName() for glob in old_globs]
        else:
            glob_names = []
            
        # additional nuisance_parameters and global observables
        additional_constraints = self.actions['constraint']
        for item in additional_constraints:
            nuis_names += item['nuis']
            glob_names += item['glob']
        
        # set nuisance parameters
        nuisance_parameters = ROOT.RooArgSet()
        for nuis_name in nuis_names:
            nuis = self._get_relevant_variable(nuis_name, new_ws, pdf)
            if not nuis:
                self.stdout.warning(f"WARNING: The nuisance parameter {nuis_name} no longer exists in "
                                    "the new workspace. It will be removed from the new ModelConfig.")
                continue
            if nuis.isConstant():
                self.stdout.warning(f"WARNING: The nuisace parameter {nuis_name} is initialized as a constant. "
                                    "It will be floated in the new workspace.")
                nuis.setConstant(False)
            nuisance_parameters.add(nuis)
                
        # set global observables
        global_observables = ROOT.RooArgSet()
        for glob_name in glob_names:
            glob = self._get_relevant_variable(glob_name, new_ws, pdf)
                if not glob:
                    self.stdout.warning(f"WARNING: The global observable {glob_name} no longer exists in "
                                        "the new workspace. It will be removed from the new ModelConfig.")
                    continue
                if not glob.isConstant():
                    self.stdout.warning(f"WARNING: The global observable {glob_name} is initialized as a floating "
                                        "parameter. It will be set to constant in the new workspace.")
                    
                    new_nuis.setConstant(True)
                global_observables.add(glob)

        # set observables
        observables = ROOT.RooArgSet()
        old_obs = old_mc.GetObservables()
        if old_obs:
            for obs in old_obs:
                obs_name = obs.GetName()
                new_obs = new_ws.obj(obs_name)
                if not new_obs:
                    raise RuntimeError(f"observable {obs_name} no longer exists in the new workspace")
                observables.add(new_obs)
        mc.SetNuisanceParameters(nuisance_parameters)
        mc.SetGlobalObservables(global_observables)
        mc.SetObservables(observables)
        
        return mc
    
    @staticmethod
    def extract_ws_variables(ws:ROOT.RooWorkspace, variables:ROOT.RooArgSet, strict:bool=True):
        extracted_variables = ROOT.RooArgSet()
        
        for variable in variables:
            variable_name = variable.GetName()
            extracted_variable = ws.arg(variable_name)
            if not extracted_variable:
                if strict:
                    raise RuntimeError(f"missing variable {variable_name} in the workspace {ws.GetName()}")
                else:
                    self.stdout.warning(f"WARNING: No variable {variable_name} found in the workspace {ws.GetName()}")
            extracted_variables.add(extracted_variable, True)
        return extracted_variables

    def rename_variables(self, old_mc:ROOT.RooStats.ModelConfig, new_ws:ROOT.RooWorkspace, rename_map:Dict):
        title_str = format_delimiter_enclosed_text("Step 2: renaming objects")
        self.stdout.info(title_str)
        old_var_expr = ",".join(list(rename_map.keys()))
        new_var_expr = ",".join(list(rename_map.values()))
        getattr(new_ws, "import")(old_mc.GetPdf(),
                                  ROOT.RooFit.RenameVariable(old_var_expr, new_var_expr),
                                  ROOT.RooFit.RecycleConflictNodes())
    
    def import_datasets(self, old_ws:ROOT.RooWorkspace, new_ws:ROOT.RooWorkspace):
        datasets = old_ws.allData()
        for dataset in datasets:
            getattr(new_ws, "import")(dataset)
        
    def implement_objects(self, ws:ROOT.RooWorkspace):
        title_str = format_delimiter_enclosed_text("Step 1: create new objects")
        self.stdout.info(title_str)
        for i, item in enumerate(self.actions['define']):
            expr = item['expr']
            action_type = item['type'].name.title()
            self.stdout.info(f"INFO: Item {i} ({action_type}), {expr}")
            if "FlexibleInterpVar" in expr:
                self.implement_flexible_interp_var(ws, expr)
            elif "RooMultiVarGaussian" in expr:
                self.implement_multi_var_gaussian(ws, expr)
            else:
                self.import_expression(ws, expr)
                
    def implement_external_pdfs(self, ws:ROOT.RooWorkspace):
        for i, item in enumerate(self.actions['constraint']):
            pdf_name = item['pdf']
            file = item['file']
            if file is not None:
                self.load_external_pdf(file, pdf_name, ws)
                
    def load_external_pdf(self, ext_rfile:str, pdf_name:str, ws:ROOT.RooWorkspace):
        model = ExtendedModel(ext_rfile, data_name=None, verbosity="WARNING")
        pdf = model.workspace.pdf(pdf_name)
        if not pdf:
            raise RuntimeError(f"pdf {pdf_names} not found in the workspace loaded from {ext_rfile}")
        self.import_object(ws, pdf)
    
    def get_rename_map(self, old_ws:ROOT.RooWorkspace, new_ws:ROOT.RooWorkspace):
        rename_map = {}
        regex = re.compile(r"\(([\w=,]+)\)")
        strict = self.config['strict']
        for i, expr in enumerate(self.actions['map']):
            match = regex.search(expr)
            if not match:
                raise RuntimeError(f"invalid expression for a map: {expr}")
            rename_str = [i for i in match.group(1).split(",") if i]
            if len(rename_str) < 2:
                raise RuntimeError(f"no members found for a map: {expr}")
            rename_str = rename_str[1:]
            for item in rename_str:
                tokens = item.split("=")
                if len(tokens) != 2:
                    raise RuntimeError(f"invalid rename syntax: {item}")
                old_name = tokens[0]
                new_name = tokens[1]
                if not old_ws.arg(old_name):
                    if strict:
                        raise RuntimeError(f"object {old_name} (-> {new_name}) does not exist int the old workspace")
                    else:
                        self.stdout.warning(f"object {old_name} does not exist in the old workspace, skipping...")
                        continue
                if not new_ws.arg(new_name):
                    raise RuntimeError(f"object {new_name} (<- {old_name}) does not exist in the temporary workspace")
                if old_name in rename_map:
                    raise RuntimeError(f"object {old_name} is renamed more than once")
                rename_map[old_name] = new_name
        return rename_map
    
    def remake_simultaneous_pdf(self, old_mc:ROOT.RooStats.ModelConfig, new_ws:ROOT.RooWorkspace):
        pdf_name = old_mc.GetPdf().GetName()
        pdf = new_ws.pdf(pdf_name)
        if not pdf:
            raise RuntimeError(f"pdf {pdf_name} does not exist in workspace {new_ws.GetName()}")
        category = pdf.indexCat()
        n_cat = len(category)
        observables = self.extract_ws_variables(new_ws, old_mc.GetObservables(), True)
        nuisance_parameters = self.extract_ws_variables(new_ws, old_mc.GetNuisanceParameters(), False)
        
        pdf_map = {}
        
        for i in range(n_cat):
            category.setBin(i)
            category_name = category.getLabel()
            self.stdout.info(f"INFO: Creating new pdf for the category {category_name}")
            pdf_i = pdf.getPdf(category_name)
            
            base_components = ROOT.RooArgSet()
            obs_terms = ROOT.RooArgList()
            dis_constraints = ROOT.RooArgList()
            ROOT.RooStats.FactorizePdf(observables, pdf_i, obs_terms, dis_constraints)
            base_components.add(obs_terms)
            
            # remove constraint pdfs that are no longer needed
            if len(dis_constraints.getSize() > 0):
                constraints = pdf_i.getAllConstraints(observables, nuisance_parameters, True)
                base_components.add(constraints)
            
            # adding additional constraint pdf
            for i, item in enumerate(self.actions['constraint']):
                pdf_name = item['pdf']
                nuis_names = item['nuis']
                glob_names = item['glob']
                new_pdf = new_ws.pdf(pdf_name)
                if not new_pdf:
                    raise RuntimeError(f"pdf {pdf_name} does not exist in the new workspace")
                # check whether the current category depends on the constraint pdf
                for nuis_name in nuis_names:
                    nuis_var = self._get_relevant_variable(nuis_name, new_ws, pdf_i)
                    if nuis_var is None:
                        continue
                    base_components.add(new_pdf)
            new_pdf_name = f"{pdf_i.GetName()}__addConstr"
            pdf_map[category_name] = ROOT.RooProdPdf(new_pdf_name, new_pdf_name, base_components)
        c_pdf_map = ExtendedModel.get_pdf_map(pdf_map)    
        sim_pdf = ROOT.RooSimultaneous(pdf_name, f"{pdf_name}__addConstr", c_pdf_map, category)
        return sim_pdf
    
    @staticmethod
    def _get_relevant_variable(var_name:str, ws:ROOT.RooWorkspace, pdf:ROOT.RooAbsPdf, warn:bool=False):
        var = ws.var(var_name)
        if not var:
            if warn:
                self.stdout.warning(f"WARNING: Variable {var_name} does not exist in the new workspace")
            return None
        if not pdf.dependsOn(var):
            if warn:
                self.stdout.warning(f"WARNING: Variable {var_name} exists in the new workspace but is "
                                    f"not part of the provided pdf {pdf.GetName()}")
            return None
        return var
        
    def implement_flexible_interp_var(self, ws:ROOT.RooWorkspace, expr:str):
        pass
    
    def implement_multi_var_gaussian(self, ws:ROOT.RooWorkspace, expr:str):
        pass