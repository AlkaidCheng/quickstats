from typing import Dict, Union, List, Optional, Tuple
import itertools
import uuid

import numpy as np

from quickstats import (
    cached_import,
    semistaticmethod,
    AbstractObject,
    DescriptiveEnum
)

from quickstats.core.typing import ArrayLike
from quickstats.concepts import Range
from quickstats.maths.statistics import bin_edge_to_bin_center
from quickstats.interface.cppyy.type_map import DTYPE_TO_CPP
from quickstats.interface.cppyy.vectorize import array_to_vec, vec_to_array
from quickstats.utils.string_utils import unique_string

from .TH1 import TH1
from .TH2 import TH2
from .TH3 import TH3
from .TArrayData import TArrayData
from .RooRealVar import RooRealVar

class AsimovGenMethod(DescriptiveEnum):

    LEGACY = (0, "Legacy method for Asimov generation")
    BASELINE = (1, "New baseline method for Asimov generation")

class BinEvalMode(DescriptiveEnum):

    CENTER = (0, "Evaluate bin value at bin center")
    SIMPSON = (1, "Evaluate bin value with Simpson's 1/3 rule")
    EXACT = (2, "Evaluate bin value with exact integral")

class RooAbsPdf(AbstractObject):
    
    @staticmethod
    def extract_sum_pdfs_by_category(pdf:"ROOT.RooAbsPdf", poi:Optional["ROOT.RooRealVar"]=None):
        pdf_class = pdf.ClassName()
        if pdf_class != "RooSimultaneous":
            raise RuntimeError(f"input pdf must be a RooSimultaneous instance (`{pdf_class}` received)")
        cat = pdf.indexCat()
        n_cat = cat.size()
        result = {}
        for i in range(n_cat):
            cat.setBin(i)
            cat_name = cat.getLabel()
            cat_pdf = pdf.getPdf(cat_name)
            cat_pdf_class = cat_pdf.ClassName()
            if cat_pdf_class != "RooProdPdf":
                raise RuntimeError(f"category pdf must be a RooProdPdf instance (`{cat_pdf_class}` received)")
            target_pdf = [i for i in cat_pdf.pdfList() if i.ClassName() == "RooRealSumPdf" and i != cat_pdf]
            if not target_pdf:
                raise RuntimeError("category pdf does not contain a RooRealSumPdf component")
            if len(target_pdf) > 1:
                raise RuntimeError("expect only one RooRealSumPdf component from category pdf but {len(target_pdf)} found")
            target_pdf = target_pdf[0]
            if poi is None:
                result[cat_name] = [i for i in pdf.getComponents()]
            else:
                result[cat_name] = [i for i in pdf.getComponents() if i.dependsOn(poi)]
        return result
    
    @semistaticmethod
    def get_values(
        self,
        pdf:"ROOT.RooAbsPdf",
        observables:"ROOT.RooArgSet",
        bin_centers:np.ndarray
    ) -> np.ndarray:
        ROOT = cached_import("ROOT")
        type_str = DTYPE_TO_CPP.get(bin_centers.dtype)
        if type_str is None:
            bin_centers = bin_centers.astype(float)
            type_str = 'double'
        vec_bin_centers = array_to_vec(bin_centers)
        vec_values = ROOT.RFUtils.GetPdfValues[type_str](pdf, observables, vec_bin_centers)
        values = vec_to_array(vec_values)
        return values

    @semistaticmethod
    def get_bin_values(
        self,
        pdf: "ROOT.RooAbsPdf",
        obs: "ROOT.RooRealVar",
        bin_edges: Optional[ArrayLike[float]] = None,
        n_events: float = 1.0,
        mode: Union[int, str, BinEvalMode] = BinEvalMode.CENTER
    ) -> np.ndarray:
        """
        Computes the expected number of events in each bin of a PDF (1D only).
    
        Parameters
        ----------
        pdf : ROOT.RooAbsPdf
            The RooAbsPdf to evaluate.
        obs : ROOT.RooRealVar
            The RooRealVar observable corresponding to the PDF.
        bin_edges : ArrayLike[float], optional
            Bin edges of size nBins + 1. Can be non-uniform. If None, the binning
            is derived from the observable's own binning definition. In that case,
            the observable's range must be finite on both sides.
        n_events : float, optional
            Expected total number of events. Bin values will sum to n_events.
            Defaults to 1.0, in which case bin values are fractional (sum to 1).
        mode : int, str or BinEvalMode, optional
            Bin evaluation mode. One of:
    
            - ``BinEvalMode.CENTER`` : rectangle rule at bin center (fastest, least accurate)
            - ``BinEvalMode.SIMPSON``  : Simpson's 1/3 rule (fast, good accuracy)
            - ``BinEvalMode.EXACT``    : exact integration via RooAbsPdf::createIntegral
              (slowest, most accurate)
    
            Defaults to ``BinEvalMode.CENTER``.
    
        Returns
        -------
        np.ndarray
            Array of bin values of size nBins, where each value represents the
            expected number of events (or fraction if n_events = 1) in that bin.
    
        Raises
        ------
        ValueError
            If bin_edges is None and the observable's range is not finite on both sides.
        ValueError
            If an unknown bin evaluation mode is provided.
        """
        mode = BinEvalMode.parse(mode)
    
        if bin_edges is None:
            bin_edges = RooRealVar.get_bin_edges(obs)

        ROOT = cached_import("ROOT")
        if mode == BinEvalMode.CENTER:
            bin_values = ROOT.RFUtils.computePdfBinsCenter(pdf, obs, bin_edges, n_events)
        elif mode == BinEvalMode.SIMPSON:
            bin_values = ROOT.RFUtils.computePdfBinsSimpson(pdf, obs, bin_edges, n_events)
        elif mode == BinEvalMode.EXACT:
            bin_values = ROOT.RFUtils.computePdfBinsExact(pdf, obs, bin_edges, n_events)
        else:
            raise ValueError(f"Unknown bin evaluation mode: {mode}")
        return bin_values
        return np.array(bin_values)
    
    @semistaticmethod
    def get_distribution(
        self,
        pdf: "ROOT.RooAbsPdf",
        observables: "ROOT.RooArgSet",
        nbins: Optional[int] = None,
        bin_range: Optional[Tuple[float]] = None,
        weight_scale: Optional[float] = None,
        mode: Union[int, str, BinEvalMode] = BinEvalMode.CENTER
    ):
        mode = BinEvalMode.parse(mode)
    
        # the observables are needed for normalization
        pdf_obs = pdf.getObservables(observables)
        target_obs = pdf_obs.first()
    
        if nbins is None:
            nbins = target_obs.numBins()
    
        if bin_range is None:
            bin_edges = RooRealVar.get_bin_edges(target_obs)
        else:
            bin_range = Range.create(bin_range)
            bin_width = (bin_range.max - bin_range.min) / nbins
            bin_edges = [bin_range.min + i * bin_width for i in range(nbins + 1)]
    
        n_events = pdf.expectedEvents(pdf_obs) or 1.0
        x = bin_edge_to_bin_center(bin_edges)
        y = self.get_bin_values(pdf, target_obs, bin_edges, n_events=n_events, mode=mode)
    
        if weight_scale is not None:
            y *= weight_scale
    
        return {'x': x, 'y': y}

    @semistaticmethod
    def get_histogram(
        self,
        pdf: "ROOT.RooAbsPdf",
        observables: "ROOT.RooArgSet",
        histname: str = 'hist',
        histtitle: Optional[str] = None,
        nbins: Optional[int] = None,
        bin_range: Optional[Tuple[float]] = None,
        weight_scale: Optional[float] = None,
        mode: Union[int, str, BinEvalMode] = BinEvalMode.CENTER
    ):
        distribution = self.get_distribution(
            pdf, observables,
            nbins=nbins,
            bin_range=bin_range,
            weight_scale=weight_scale,
            mode=mode
        )
        from quickstats.interface.root import TH1
        from quickstats.maths.statistics import bin_center_to_bin_edge
        bin_edges = bin_center_to_bin_edge(distribution['x'])
        hist = TH1.from_numpy_histogram(distribution['y'], bin_edges=bin_edges)
        roohist = hist.to_ROOT(histname, histtitle)
        return roohist
    
    @semistaticmethod
    def get_expected_events_over_range(self, pdf:"ROOT.RooAbsPdf",
                                       observables:"ROOT.RooArgSet",
                                       range_lo:float,
                                       range_li:float,
                                       normalize:bool=False):
        ROOT = cached_import("ROOT")
        expected_events = ROOT.RFUtils.GetPdfExpectedEventsOverRange(pdf, observables,
                                                                     range_lo, range_li,
                                                                     normalize)
        return expected_events
    
    @semistaticmethod
    def get_expected_events_and_error_band_over_range(self, pdf:"ROOT.RooAbsPdf",
                                                      observables:"ROOT.RooArgSet",
                                                      range_lo:float,
                                                      range_hi:float,
                                                      parameters:"ROOT.RooArgSet",
                                                      fit_result,
                                                      dataset:Optional[Dict]=None,
                                                      Z:int=1,
                                                      n_samples:Optional[int]=None,
                                                      seed:int=0):
        ROOT = cached_import("ROOT")
        central_curve = ROOT.RooCurve()
        nominal_yield = self.get_expected_events_over_range(pdf, observables, range_lo, range_hi)
        central_curve.addPoint(0, nominal_yield)
        clone_func = pdf.cloneTree()
        clone_params = clone_func.getObservables(fit_result.floatParsFinal())
        error_params = clone_params.selectCommon(parameters)
        param_pdf = fit_result.createHessePdf(error_params)
        if dataset is None:
            ROOT.gRandom.SetSeed(seed)
            if n_samples is None:
                n_samples = int(100 / ROOT.TMath.Erfc(Z / ROOT.TMath.Sqrt2())) * 100
            if (n_samples < 100):
                n_samples = 100
            dataset = param_pdf.generate(error_params, n_samples)
        else:
            from quickstats.interface.root import RooDataSet
            dataset = RooDataSet.from_numpy(dataset, error_params)
        toy_values = ROOT.RFUtils.GetPdfExpectedEventsOverRangeAcrossDataset(clone_func, dataset,
                                                                             observables,
                                                                             range_lo, range_hi)
        values = vec_to_array(toy_values)
        median_yield = np.median(values)
        median_curve = ROOT.RooCurve()
        median_curve.addPoint(0, median_yield)
        errorband_curve = ROOT.RFUtils.createErrorBandFromArrayData(central_curve, toy_values, Z)
        median_errorband_curve = ROOT.RFUtils.createErrorBandFromArrayData(median_curve, toy_values, Z)
        # only one point, no need to loop over points
        result = {
            'central': central_curve.GetPointY(0),
            'median' : median_curve.GetPointY(0),
            'errorlo': central_curve.GetPointY(0) - errorband_curve.GetPointY(0),
            'errorhi': errorband_curve.GetPointY(1) - central_curve.GetPointY(0),
            'median_errorlo': median_curve.GetPointY(0) - median_errorband_curve.GetPointY(0),
            'median_errorhi': median_errorband_curve.GetPointY(1) - median_curve.GetPointY(0),
            'values': values
        }
        return result

    # has precision issue since the histograms are always of type "float"
    @semistaticmethod
    def _get_histo_values_old(self, pdf:"ROOT.RooAbsPdf",
                              obs_x:"ROOT.RooRealVar",
                              obs_y:Optional["ROOT.RooRealVar"]=None,
                              obs_z:Optional["ROOT.RooRealVar"]=None):
        ROOT = cached_import("ROOT")
        var_y = ROOT.RooFit.YVar(obs_y) if obs_y is not None else ROOT.RooCmdArg.none()
        var_z = ROOT.RooFit.ZVar(obs_z) if obs_z is not None else ROOT.RooCmdArg.none()
        rhist = pdf.createHistogram(f'{uuid.uuid4().hex}', obs_x, var_y, var_z)
        ndim = rhist.GetDimension()
        if ndim == 1:
            result = TH1.GetBinContentArray(rhist).flatten()
        elif ndim == 2:
            # Convert to column-major with transpose
            result = TH2.GetBinContentArray(rhist).T.flatten()
        elif ndim == 3:
            # Convert to column-major with transpose
            result = TH3.GetBinContentArray(rhist).T.flatten()
        else:
            raise RuntimeError('histogram dimension must be 1, 2 or 3')
        rhist.Delete()
        return result

    @semistaticmethod
    def _get_histo_values(self, pdf:"ROOT.RooAbsPdf", observables:"ROOT.RooRealVar"):
        rhist = self.create_histogram(f'{uuid.uuid4().hex}', observables, 'double')
        if pdf.canBeExtended():
            scale_factor = pdf.expectedEvents(observables)
        else:
            scale_factor = 1.0

        pdf.fillHistogram(rhist, observables, scale_factor, 0, False)

        ndim = rhist.GetDimension()
        if ndim == 1:
            result = TH1.GetBinContentArray(rhist).flatten()
        elif ndim == 2:
            # Convert to column-major with transpose
            result = TH2.GetBinContentArray(rhist).T.flatten()
        elif ndim == 3:
            # Convert to column-major with transpose
            result = TH3.GetBinContentArray(rhist).T.flatten()
        else:
            raise RuntimeError('histogram dimension must be 1, 2 or 3')

        return result

    @semistaticmethod
    def _get_legacy_asimov_dataset(
        self,
        pdf: "ROOT.RooAbsPdf",
        observables: "ROOT.RooArgSet",
        dataset_name: str = "asimovData",
        weight_name: str = "weight",
        remove_non_positive_bins: bool = False,
    ):

        ROOT = cached_import("ROOT")
        if isinstance(pdf, ROOT.RooSimultaneous):
            raise ValueError("This method should not be called from a simultaneous pdf")

        # generate observables defined by the pdf associated with this state
        observables = pdf.getObservables(observables)

        weight_var = ROOT.RooRealVar(weight_name, weight_name, 1)

        variables = ROOT.RooArgSet()
        variables.add(observables)
        variables.add(weight_var)

        dataset = ROOT.RooDataSet(dataset_name, dataset_name, variables, ROOT.RooFit.WeightVar(weight_var))
        
        if len(observables) == 2:
            target_obs_1 = observables[0]
            target_obs_2 = observables[1]
            expected_events = pdf.expectedEvents(observables)
            for i in range(target_obs_1.numBins()):
                target_obs_1.setBin(i)
                binWidth_1 = target_obs_1.getBinWidth(i)
                for j in range(target_obs_2.numBins()):
                    target_obs_2.setBin(j)
                    binWidth_2 = target_obs_2.getBinWidth(j)
                    norm  = pdf.getVal(observables) * binWidth_1 * binWidth_2
                    n_events = norm * expected_events
                    if n_events <= 0:
                        self.stdout.warning(
                            f"Detected bin with zero expected events ({n_events})! Please check your inputs. "
                            f"Obs = [{target_obs_1.GetName()},{target_obs_2.GetName()}], bin=[{i}, {j}]"
                        )
                        if remove_non_positive_bins:
                            continue
                    elif (n_events > 0) and (n_events < 1e18):
                        self.stdout.debug("pdf={}, obs_1={}, bin_1={}, obs_2={}, bin_2={}, val={}".format(
                            pdf.GetName(), target_obs_1.GetName(), i, target_obs_2.GetName(), j, n_events))
                    else:
                        raise RuntimeError(
                            f"Detected pdf bin with nan (pdf={pdf.GetName()}, obs=[{target_obs_1.GetName()},"
                            f"{target_obs_2.GetName()}], bin=[{i}, {j}])"
                        )
                    dataset.add(observables, n_events)
                        
        elif len(observables) == 1:
            target_obs = observables.first()
            expected_events = pdf.expectedEvents(observables)
            for i in range(target_obs.numBins()):
                target_obs.setBin(i)
                norm  = pdf.getVal(observables) * target_obs.getBinWidth(i)
                n_events = norm * expected_events
                if n_events <= 0:
                    self.stdout.warning("Detected bin with zero expected events ({})! Please check "
                                        "your inputs. Obs = {}, bin = {}".format(n_events, target_obs.GetName(), i))
                    if remove_non_positive_bins:
                        continue
                elif (n_events > 0) and (n_events < 1e18):
                    self.stdout.debug("pdf={}, obs={}, bin={}, val={}".format(
                        pdf.GetName(), target_obs.GetName(), i, n_events))
                else:
                    raise RuntimeError(f"detected pdf bin with nan (pdf={pdf.GetName()},obs={target_obs.GetName()},bin={i})")
                dataset.add(observables, n_events)
        else:
            raise RuntimeError('This method does not support more than two observables')
                
        if (dataset.sumEntries() != dataset.sumEntries()):
            raise RuntimeError("Asimov data sum entries is nan")

        return dataset
            
    @semistaticmethod
    def _get_baseline_asimov_dataset(
        self,
        pdf: "ROOT.RooAbdPdf",
        observables: "ROOT.RooArgSet",
        weight_name: str = "weight",
        dataset_name: str = "asimovData",
        remove_non_positive_bins: bool = False,
    ) -> "ROOT.RooDataSet":

        ROOT = cached_import("ROOT")
        if isinstance(pdf, ROOT.RooSimultaneous):
            raise ValueError("This method should not be called from a simultaneous pdf")
        
        from quickstats.interface.root import RooRealVar
        from quickstats.interface.root import RooDataSet
        
        bin_centers = {}
        bin_indices = {}
        bin_widths  = {}
        observables = pdf.getObservables(observables)
        for obs in observables:
            obs_name = obs.GetName()
            obs_binning = RooRealVar.get_binning(obs)
            bin_centers[obs_name] = obs_binning.bin_centers
            bin_widths[obs_name] = obs_binning.bin_widths
            bin_indices[obs_name] = np.arange(obs.numBins())
            
        self.stdout.debug(
            f'Generating asimov dataset for the pdf {pdf.GetName()} (observables = {list(bin_centers)})'
        )
        
        bin_center_combination = np.array(list(itertools.product(*bin_centers.values())), dtype=float)
        bin_width_combination = np.array(list(itertools.product(*bin_widths.values())))
        bin_index_combination = np.array(list(itertools.product(*bin_indices.values())))
        
        data_map = {}
        for i, obs_name in enumerate(bin_centers):
            data_map[obs_name] = bin_center_combination[:, i]
            
        nobs = len(bin_centers)
        # use histogram method for low dimensions
        if nobs in [1, 2, 3]:
            pdf_values = self._get_histo_values(pdf, observables)
        else:
            ds = RooDataSet.from_numpy(data_map, observables)
            pdf_values = ROOT.RFUtils.GetPdfValuesAcrossObsDataset(pdf, ds, True)
            pdf_values = vec_to_array(pdf_values)

        # multiply by bin width(s)
        num_events = pdf_values * np.prod(bin_width_combination, axis=1)
        data_map[weight_name] = num_events
        
        if self.stdout.verbosity == "DEBUG":
            for bin_index, bin_center, exp_event in zip(bin_index_combination, bin_center_combination, data_map[weight_name]):
                self.stdout.debug(f'Expected events = {exp_event}, Bin index = {bin_index}, '
                                  f' Bin value = {bin_center}')
                
        if remove_non_positive_bins:
            mask = data_map[weight_name] <= 0
            if mask.sum() > 0:
                obs_names = list(bin_centers)
                masked_bin_index = bin_index_combination[mask]
                masked_bin_center = bin_center_combination[mask]
                masked_exp_event = data_map[weight_name][mask]
                self.stdout.warning(f'Detected bin(s) in pdf {pdf.GetName()} (observables = {list(bin_centers)}) '
                                    f'with zero or negative expected events! Please check your input.')
                for bin_index, bin_center, exp_event in zip(masked_bin_index, masked_bin_center, masked_exp_event):
                    self.stdout.warning(f'Expected events = {exp_event}, Bin index = {bin_index}, '
                                        f' Bin value = {bin_center}')
                for key in data_map:
                    data_map[key] = data_map[key][~mask]
        
        variables = ROOT.RooArgSet()
        variables.add(observables)
        if weight_name not in variables:
            weight_var = ROOT.RooRealVar(weight_name, weight_name, 1)
            variables.add(weight_var)
            
        dataset = RooDataSet.from_numpy(
            data_map, variables,
            name=dataset_name,
            weight_name=weight_name
        )
        
        if (dataset.sumEntries() != dataset.sumEntries()):
            raise RuntimeError("Asimov data sum entries is nan")
            
        return dataset

    @semistaticmethod
    def get_asimov_dataset(
        self,
        pdf: "ROOT.RooSimultaneous",
        observables: "ROOT.RooArgSet",
        weight_name: str = "weight",
        dataset_name: str = "asimovData",
        remove_non_positive_bins: bool = False,
        method: str = "baseline",
    ) -> "ROOT.RooDataSet":

        from quickstats.interface.root import RooDataSet
        ROOT = cached_import("ROOT")

        method = AsimovGenMethod.parse(method)
        if method == AsimovGenMethod.LEGACY:
            asimov_gen_func = self._get_legacy_asimov_dataset
        elif method == AsimovGenMethod.BASELINE:
            asimov_gen_func = self._get_baseline_asimov_dataset
        else:
            raise ValueError(f"Unknown asimov generation method: {method}")

        if not isinstance(pdf, ROOT.RooSimultaneous):
            dataset = asimov_gen_func(
                pdf,
                observables,
                weight_name=weight_name,
                dataset_name=category_dataset_name,
                remove_non_positive_bins=remove_non_positive_bins
            )
            return dataset
        
        observables = pdf.getObservables(observables)
        
        dataset_map = {}
        category = pdf.indexCat()
        for cat_data in category:
            label = cat_data.first
            category_pdf = pdf.getPdf(label)
            category_dataset_name = unique_string()
            category_dataset = asimov_gen_func(
                category_pdf,
                observables,
                weight_name=weight_name,
                dataset_name=category_dataset_name,
                remove_non_positive_bins=remove_non_positive_bins
            )
            dataset_map[label] = category_dataset

        variables = ROOT.RooArgSet()
        variables.add(observables)
        weight_var = ROOT.RooRealVar(weight_name, weight_name, 1)
        if weight_var not in variables:
            variables.add(weight_var)
        if category not in variables:
            variables.add(category)

        # reset initial values of observables 
        for observable in variables:
            if not isinstance(observable, ROOT.RooRealVar):
                continue
            observable.setBin(0)
            
        c_dataset_map = RooDataSet.get_dataset_map(dataset_map)
        dataset = ROOT.RooDataSet(
            dataset_name,
            dataset_name, 
            variables,
            ROOT.RooFit.Index(category),
            ROOT.RooFit.Import(c_dataset_map),
            ROOT.RooFit.WeightVar(weight_var)
        )
        return dataset
    
    @staticmethod
    def get_pdf_map(pdf_dict:Dict):
        from quickstats.interface.cppyy.basic_methods import get_std_object_map
        pdf_map = get_std_object_map(pdf_dict, 'RooAbsPdf')
        return pdf_map
    
    @semistaticmethod
    def build_simultaneous_pdf(
        self,
        pdfs:Union["ROOT.RooAbsPdf", List["ROOT.RooAbsPdf"]],
        pdf_name:str="simPdf",
        cat_name:str="indexCat"
    ) -> "ROOT.RooSimultaneous":
        ROOT = cached_import("ROOT")
        category = ROOT.RooCategory(cat_name, cat_name)
        sim_pdf = ROOT.RooSimultaneous(pdf_name, pdf_name, category)
        if not isinstance(pdfs, list):
            pdfs = [pdfs]
        for pdf in pdfs:
            category_name = pdf.GetName()
            category.defineType(category_name)
            sim_pdf.addPdf(pdf, category_name)
        ROOT.SetOwnership(category, False)
        return sim_pdf

    @semistaticmethod
    def remove_disconnected_components(
        self,
        pdf:"ROOT.RooProdPdf",
        data:"ROOT.RooDataSet",
        pdf_name:Optional[str]=None,
        pdf_title:Optional[str]=None
    ) -> "ROOT.RooProdPdf":
        
        ROOT = cached_import("ROOT")
        assert pdf.ClassName() == "RooProdPdf"
        pdf_parameters = pdf.getParameters(data)
        data_parameters = data.get()
        constraints = pdf.getAllConstraints(data_parameters, pdf_parameters, True)
        disconnected_constraints = pdf.getAllConstraints(data_parameters, pdf_parameters, False)
        disconnected_constraints.remove(constraints)
        
        base_components = ROOT.RooArgSet()
        ROOT.RFUtils.GetProdPdfBaseComponents(pdf, base_components)
        # remove disconnected pdfs
        base_components.remove(disconnected_constraints)
        if pdf_name is None:
            pdf_name = pdf.GetName()
        if pdf_title is None:
            pdf_title = pdf.GetTitle()
        new_pdf = ROOT.RooProdPdf(pdf_name, pdf_title, base_components)
        return new_pdf
    
    @staticmethod
    def create_histogram(
        name:str,
        observables:"ROOT.RooArgSet",
        dtype:str="double"
    ):
        ROOT = cached_import("ROOT")
        ndim = len(observables)
        if (ndim < 1) or (ndim > 3):
            raise ValueError('dimension not supported')
        binnings = [observable.getBinning() for observable in observables]
        if dtype not in ["float", "double"]:
            raise RuntimeError('dtype must be "float" or "double"')
        if ndim == 1:
            cls = ROOT.TH1D if dtype == "double" else ROOT.TH1F
            if binnings[0].isUniform():
                histogram = cls(name, name,
                                binnings[0].numBins(),
                                binnings[0].lowBound(),
                                binnings[0].highBound())
            else:
                histogram = cls(name, name,
                                binnings[0].numBins(),
                                binnings[0].array())
        elif ndim == 2:
            cls = ROOT.TH2D if dtype == "double" else ROOT.TH2F
            if (binnings[0].isUniform() and binnings[1].isUniform()):
                histogram = cls(name, name,
                                binnings[0].numBins(),
                                binnings[0].lowBound(),
                                binnings[0].highBound(),
                                binnings[1].numBins(),
                                binnings[1].lowBound(),
                                binnings[1].highBound())
            else:
                histogram = cls(name, name,
                                binnings[0].numBins(),
                                binnings[0].array(),
                                binnings[1].numBins(),
                                binnings[1].array())
        else:
            cls = ROOT.TH3D if dtype == "double" else ROOT.TH3F
            if (binnings[0].isUniform() and binnings[1].isUniform() and binnings[2].isUniform()):
                histogram = cls(name, name,
                                binnings[0].numBins(),
                                binnings[0].lowBound(),
                                binnings[0].highBound(),
                                binnings[1].numBins(),
                                binnings[1].lowBound(),
                                binnings[1].highBound(),
                                binnings[2].numBins(),
                                binnings[2].lowBound(),
                                binnings[2].highBound())
            else:
                histogram = cls(name, name,
                                binnings[0].numBins(),
                                binnings[0].array(),
                                binnings[1].numBins(),
                                binnings[1].array(),
                                binnings[2].numBins(),
                                binnings[2].array())
        return histogram        

    @staticmethod
    def get_observables(pdf: "ROOT.RooAbsPdf", dataset: "ROOT.RooAbsData") -> "ROOT.RooArgSet":
        ROOT = cached_import("ROOT")
        observables = ROOT.RooArgSet()
        pdf.getObservables(dataset.get(), observables)
        return observables