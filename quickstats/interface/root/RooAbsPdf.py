from typing import Dict, Union, List, Optional, Tuple, Sequence, Any, Callable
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
from quickstats.concepts import Range, Binning, Histogram1D
from quickstats.maths.statistics import (
    Chi2Method, BinEvalMode,
    PoissonVarianceType,
    chi2_to_pvalue
)
from quickstats.maths.histograms import bin_edge_to_bin_center
from quickstats.core.type_map import DTYPE_TO_CPP
from quickstats.interface.cppyy.vectorize import array_to_vec, array_to_view, vec_to_array
from quickstats.utils.string_utils import unique_string

from .TH1 import TH1
from .TH2 import TH2
from .TH3 import TH3
from .TArrayData import TArrayData
from .RooRealVar import RooRealVar
from .RooDataSet import RooDataSet
from .RooDataHist import RooDataHist

class AsimovGenMethod(DescriptiveEnum):

    LEGACY = (0, "Legacy method for Asimov generation")
    BASELINE = (1, "New baseline method for Asimov generation")


class ExtendedMode(DescriptiveEnum):
    """Normalization modes for probability density functions."""

    AUTO = (-1, "Automatic detection based on the PDF's internal extension capabilities.")
    TRUE = (1, "PDF includes an extended term where normalization is a model parameter.")
    FALSE = (0, "PDF is normalized to unity (shape-only).")

    __aliases__ = {"automatic": "AUTO", "on": "TRUE", "off": "FALSE"}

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

    @staticmethod
    def resolve_extended_mode(
        pdf: "ROOT.RooAbsPdf", 
        extended_mode: Union[ExtendedMode, str, int] = ExtendedMode.AUTO
    ) -> bool:
        """
        Resolves the normalization mode of a PDF.
    
        Parameters
        ----------
        pdf : ROOT.RooAbsPdf
            The PDF to inspect.
        extended_mode : Union[ExtendedMode, str, int]
            The requested mode (AUTO, TRUE, or FALSE).
    
        Returns
        -------
        bool
            True if the PDF operates in extended mode.
        """
        mode = ExtendedMode.parse(extended_mode)
    
        ROOT = cached_import("ROOT")
        if mode == ExtendedMode.AUTO:
            return (pdf.extendMode() == ROOT.RooAbsPdf.CanBeExtended or 
                    pdf.extendMode() == ROOT.RooAbsPdf.MustBeExtended)
    
        if mode == ExtendedMode.FALSE:
            if pdf.extendMode() == ROOT.RooAbsPdf.MustBeExtended:
                raise ValueError(f"Extended(False) is incompatible with MustBeExtended PDF '{pdf.GetName()}'.")
            return False
    
        return True

    @staticmethod
    def get_common_observables(
        pdf: "ROOT.RooAbsPdf",
        data: "ROOT.RooAbsData",
        *,
        require_single: bool = False,
    ) -> "ROOT.RooArgSet":
        """
        Return the observables shared between a PDF and a dataset.
    
        Finds the intersection of the PDF's observable set with the variables
        present in the dataset. By default, returns whatever is found without
        imposing any cardinality constraint.
    
        Parameters
        ----------
        pdf : ROOT.RooAbsPdf
            The PDF to inspect.
        data : ROOT.RooAbsData
            The dataset to inspect.
        require_single : bool, optional
            If ``True``, raise ``ValueError`` when the shared observable set does
            not contain exactly one variable. Useful for 1-D plotting and
            chi-squared calculations that require a single axis. Default is
            ``False``.
    
        Returns
        -------
        ROOT.RooArgSet
            The set of observables common to both ``pdf`` and ``data``.
            May be empty if ``require_single=False`` and no overlap exists.
    
        Raises
        ------
        ValueError
            If ``require_single=True`` and the shared set is empty or contains
            more than one observable.
    
        Examples
        --------
        Retrieve all shared observables without constraints:
    
        >>> obs = get_common_observables(pdf, data)
    
        Enforce a single shared observable (e.g., before calling ``observable.frame()``):
    
        >>> obs = get_common_observables(pdf, data, require_single=True)
        >>> x = obs.first()
        """
        shared_obs = pdf.getObservables(data.get())
    
        if require_single:
            n = len(shared_obs)
            if n == 0:
                raise ValueError(
                    f"PDF '{pdf.GetName()}' shares no observables with "
                    f"dataset '{data.GetName()}'."
                )
            if n > 1:
                raise ValueError(
                    f"PDF '{pdf.GetName()}' shares {n} observables with dataset "
                    f"'{data.GetName()}', but exactly one is required. "
                    f"Found: {[obs.GetName() for obs in shared_obs]}."
                )
    
        return shared_obs

    @staticmethod
    def get_bin_values(
        pdf: "ROOT.RooAbsPdf",
        obs: Union["ROOT.RooRealVar", "ROOT.RooArgSet"],
        bin_edges: Optional[Union[ArrayLike[float], Sequence[ArrayLike[float]]]] = None,
        scale_by_expected: bool = False,
        scale_factor: float = 1.0,
        mode: Union[int, str, BinEvalMode] = BinEvalMode.SIMPSON
    ) -> np.ndarray:
        """
        Compute expected bin contents of arbitrary dimensional histogram from a RooAbsPdf.
    
        Parameters
        ----------
        pdf : ROOT.RooAbsPdf
            The PDF to evaluate.
        obs : RooRealVar, RooArgSet
            The observable(s) defining the histogram axes.
        bin_edges : ArrayLike, Sequence[ArrayLike], or str, optional
            Bin edges for each observable. For > 1D, provide a sequence of arrays
            that defines the bin edges of the observables in the order defined in
            obs. If a string, it is interpreted as a named binning already set on
            the observables. If None, edges are extracted from the observables'
            default binning.
        scale_by_expected : bool, optional
            If True and the PDF is extended, scale all bin contents by the
            expected number of events within the binning range. For non-extended
            PDFs the fallback is 1.0, so the result remains a probability density
            integrated over each bin. Defaults to False.
        scale_factor : float, optional
            Additional multiplicative scale applied after the expected-events
            factor. Use 1.0 for no extra scaling. Can be combined with
            scale_by_expected for e.g. luminosity studies. Defaults to 1.0.
        mode : int, str, or BinEvalMode, optional
            The evaluation strategy: 'CENTER', 'SIMPSON', or 'EXACT'.
            Defaults to 'SIMPSON'.
    
        Returns
        -------
        np.ndarray
            Array of expected event counts per bin, shaped according to the
            per-observable bin counts.
    
        Raises
        ------
        TypeError
            If `obs` is not a supported RooFit or sequence type.
        ValueError
            If the dimensionality of `obs` and `bin_edges` do not match, or if
            any edge array is not 1D.
        """
        ROOT = cached_import("ROOT")
        mode = BinEvalMode.parse(mode)
        cpp_method = {
            BinEvalMode.CENTER:  ROOT.RooFitUtils.PdfBinner.Method.Center,
            BinEvalMode.SIMPSON: ROOT.RooFitUtils.PdfBinner.Method.Simpson,
            BinEvalMode.EXACT:   ROOT.RooFitUtils.PdfBinner.Method.Exact
        }[mode]
    
        if isinstance(obs, ROOT.RooRealVar):
            obs = ROOT.RooArgSet(obs)
    
        if bin_edges is None:
            binning_name = ""
        elif isinstance(bin_edges, str):
            binning_name = bin_edges
        else:
            binning_name = unique_string()
            if len(obs) == 1:
                bin_edges = np.asarray(bin_edges).reshape(1, -1)
            if len(bin_edges) != len(obs):
                raise ValueError(
                    f"Number of edge arrays ({len(bin_edges)}) does not match "
                    f"number of observables ({len(obs)})."
                )
            for edges, obs_i in zip(bin_edges, obs):
                edges = np.asarray(edges)
                if edges.ndim != 1:
                    raise ValueError(
                        f"Bin edges must be a 1D array. Found ndim={edges.ndim} "
                        f"for observable {obs_i.GetName()}."
                    )
                binning = ROOT.RooBinning(len(edges) - 1, array_to_view(edges))
                obs_i.setBinning(binning, binning_name)
    
        result = ROOT.RooFitUtils.PdfBinner.compute(
            pdf, obs, binning_name, cpp_method, scale_by_expected, scale_factor)
        bin_counts = ROOT.RooFitUtils.PdfBinner.binCounts(obs, binning_name)
        return vec_to_array(result).reshape(*vec_to_array(bin_counts))
        
    @staticmethod
    def get_distribution_1d(
        pdf: "ROOT.RooAbsPdf",
        observables: Union["ROOT.RooRealVar", "ROOT.RooArgSet"],
        nbins: Optional[int] = None,
        bin_range: Optional[Tuple[float]] = None,
        scale_by_expected: bool = True,
        scale_factor: Optional[float] = None,
        mode: Union[int, str, BinEvalMode] = BinEvalMode.CENTER
    ):
        mode = BinEvalMode.parse(mode)
    
        # the observables are needed for normalization
        pdf_obs = pdf.getObservables(observables)
        if len(pdf_obs) != 1:
            raise ValueError(
                f'pdf must depend on exactly one observable, found {len(pdf_obs)} instead.'
            )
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
        y = RooAbsPdf.get_bin_values(
            pdf, target_obs, bin_edges,
            scale_by_expected=scale_by_expected,
            scale_factor=scale_factor,
            mode=mode
        )
    
        if weight_scale is not None:
            y *= weight_scale
    
        return {'x': x, 'y': y}

    @staticmethod
    def get_histogram(
        pdf: "ROOT.RooAbsPdf",
        observables: "ROOT.RooArgSet",
        histname: str = 'hist',
        histtitle: Optional[str] = None,
        nbins: Optional[int] = None,
        bin_range: Optional[Tuple[float]] = None,
        scale_by_expected: bool = True,
        scale_factor: Optional[float] = None,
        mode: Union[int, str, BinEvalMode] = BinEvalMode.CENTER
    ):
        distribution = RooAbsPdf.get_distribution_1d(
            pdf, observables,
            nbins=nbins,
            bin_range=bin_range,
            scale_by_expected=scale_by_expected,
            scale_factor=scale_factor,
            mode=mode
        )
        from quickstats.interface.root import TH1
        from quickstats.maths.statistics import bin_center_to_bin_edge
        bin_edges = bin_center_to_bin_edge(distribution['x'])
        hist = TH1.from_numpy_histogram(distribution['y'], bin_edges=bin_edges)
        roohist = hist.to_ROOT(histname, histtitle)
        return roohist
    
    @staticmethod
    def get_expected_events_over_range(pdf:"ROOT.RooAbsPdf",
                                       observables:"ROOT.RooArgSet",
                                       range_lo:float,
                                       range_hi:float,
                                       normalize:bool=False):
        ROOT = cached_import("ROOT")
        return ROOT.RooFitUtils.GetExpectedEventsOverRange(pdf, observables,
                                                           range_lo, range_hi,
                                                           normalize)
    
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
        toy_values = ROOT.RooFitUtils.AbsPdf.GetExpectedEventsAcrossDataset(clone_func, dataset,
                                                                            observables,
                                                                            range_lo, range_hi)
        values = vec_to_array(toy_values)
        median_yield = np.median(values)
        median_curve = ROOT.RooCurve()
        median_curve.addPoint(0, median_yield)
        errorband_curve = ROOT.RooFitUtils.CreateErrorBandFromArrayData(central_curve, toy_values, Z)
        median_errorband_curve = ROOT.RooFitUtils.CreateErrorBandFromArrayData(median_curve, toy_values, Z)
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
            pdf_values = ROOT.RooFitUtils.AbsPdf.GetValuesAcrossObsDataset(pdf, ds, True)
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
        ROOT.RooFitUtils.AbsPdf.GetProdPdfBaseComponents(pdf, base_components)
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
    def get_observables(
        pdf: "ROOT.RooAbsPdf",
        dataset: "ROOT.RooAbsData"
    ) -> "ROOT.RooArgSet":
        ROOT = cached_import("ROOT")
        observables = ROOT.RooArgSet()
        pdf.getObservables(dataset.get(), observables)
        return observables

    @staticmethod
    def to_histogram1d(
        pdf: "ROOT.RooAbsPdf",
        observables: Union["ROOT.RooRealVar", "ROOT.RooArgSet"],
        bin_edges: Optional[Union[ArrayLike, str]] = None,
        bin_eval_mode: Union[BinEvalMode, str, int] = BinEvalMode.CENTER,
        scale_by_expected: bool = True,
        scale_factor: float = 1.0,
    ) -> Histogram1D:
        """
        Evaluate a ``RooAbsPdf`` over a binning and return a model ``Histogram1D``.

        The returned histogram has ``bin_errors=None``, marking it as a model
        with no statistical uncertainty of its own.

        Parameters
        ----------
        pdf : ROOT.RooAbsPdf
            The PDF to evaluate.
        observables : ROOT.RooRealVar or ROOT.RooArgSet
            The observable(s) defining the normalisation and binning axes.
            Exactly one observable shared between ``pdf`` and ``observables``
            is required.
        bin_edges : array-like, str, or None, optional
            Bin edges for the observable.  If ``None``, the default binning
            set on the observable is used.  If a string, it is interpreted
            as a named binning already set on the observable.  Default is
            ``None``.
        bin_eval_mode : Union[BinEvalMode, str, int], optional
            How the PDF is evaluated within each bin.  Default is
            ``CENTER``.
        scale_by_expected : bool, optional
            If ``True`` and the PDF is extended, scale bin contents by
            ``pdf.expectedEvents()``.  Default is ``True``.
        scale_factor : float, optional
            Additional multiplicative scale applied after the
            expected-events factor.  Default is ``1.0``.

        Returns
        -------
        Histogram1D
            A 1-D histogram whose bin content is the PDF value (or
            integrated average) in each bin and whose ``bin_errors`` is
            ``None``.

        Raises
        ------
        ValueError
            If the number of observables shared between ``pdf`` and
            ``observables`` is not exactly one.
        """
        from quickstats.interface.root.RooRealVar import RooRealVar

        ROOT = cached_import("ROOT")

        pdf_obs = pdf.getObservables(observables)
        if len(pdf_obs) != 1:
            raise ValueError(
                f"to_histogram1d requires exactly one shared observable between "
                f"the PDF and the provided observables, but found {len(pdf_obs)}."
            )
        obs = pdf_obs.first()

        if bin_edges is None or isinstance(bin_edges, str):
            bin_edges_arr = RooRealVar.get_binning(obs, bin_edges).bin_edges
        else:
            bin_edges_arr = bin_edges

        bin_content = RooAbsPdf.get_bin_values(
            pdf,
            obs,
            bin_edges=bin_edges_arr,
            scale_by_expected=scale_by_expected,
            scale_factor=scale_factor,
            mode=bin_eval_mode,
        )

        return Histogram1D(
            bin_content=bin_content,
            bin_edges=bin_edges_arr,
            bin_errors=None,
        )

    @staticmethod
    def compute_chi2(
        pdf: "ROOT.RooAbsPdf",
        data: "ROOT.RooDataHist",
        bin_eval_mode: Union[BinEvalMode, str, int] = BinEvalMode.EXACT,
        extended: Union[ExtendedMode, str, int] = ExtendedMode.AUTO,
        method: Union[Chi2Method, str, int] = Chi2Method.AUTO,
        variance_type: Union[str, int, PoissonVarianceType] = PoissonVarianceType.GARWOOD,
        mask: Optional[Union[Sequence[float], Callable]] = None,
    ) -> float:
        """
        Compute the chi-squared statistic between a ``RooAbsPdf`` and a
        ``RooDataHist``.

        When ``mask`` is provided, the masked bins are excluded from the
        chi-squared sum and the PDF normalisation is restricted to the
        unmasked regions only, ensuring the model is correctly scaled to
        the data visible in the fit.

        Parameters
        ----------
        pdf : ROOT.RooAbsPdf
            The model PDF.
        data : ROOT.RooDataHist
            The binned dataset.
        bin_eval_mode : Union[BinEvalMode, str, int], optional
            How the PDF is evaluated within each bin when constructing the
            model histogram.  Default is ``EXACT``.
        extended : Union[ExtendedMode, str, int], optional
            Controls how the PDF is normalised.  ``AUTO`` inspects
            ``pdf.extendMode()``.  When resolved to ``True``,
            the PDF's yield parameter sets the overall normalisation.
            When resolved to  ``False``, the PDF is scaled to ``data.sumEntries()``.
            Default is ``AUTO``.
        method : Union[Chi2Method, str, int], optional
            The chi-squared estimator to use. ``AUTO`` selects Baker-Cousins
            for Poisson data and Neyman (Weighted Least Squares) for weighted
            data with variance given by sum of square of weights squared.
            Default is ``AUTO``.
        variance_type : Union[str, int, PoissonVarianceType], default=PoissonVarianceType.GARWOOD
            The variance estimator used for the Neyman chi-squared denominator.
            Only applies when ``method=NEYMAN`` and no explicit variance array
            ``v`` is provided. Supported choices:
    
            * ``WALD``: Variance estimated as the observed count (``sigma^2 = y``),
              equivalent to the normal approximation ``y ± sqrt(y)``. Simple and
              fast but undefined at zero counts, where those bins are skipped.
            * ``GARWOOD``: Variance derived from the central Poisson confidence
              intervals via the Gamma distribution. Well-defined at the zero
              boundary and more conservative than ``WALD``, providing better
              coverage in the low-count regime at the cost of slightly wider
              intervals.
        mask : sequence of float or callable, optional
            Masking condition applied before chi-squared computation.  Accepts
            the same formats as ``Histogram1D.mask``: a ``(lo, hi)`` range, or
            a callable ``f(bin_centers, bin_content) -> bool_array``.
            Masked bins are excluded from both the chi-squared sum and the
            normalisation of the model histogram.  Default is ``None``.

        Returns
        -------
        float
            The chi-squared value over unmasked bins only.
        """

        ROOT = cached_import("ROOT")

        if not isinstance(pdf, ROOT.RooAbsPdf):
            raise TypeError(
                f"pdf must be a ROOT.RooAbsPdf, got {type(pdf).__name__}."
            )
        if not isinstance(data, ROOT.RooDataHist):
            raise TypeError(
                f"data must be a ROOT.RooDataHist, got {type(data).__name__}."
            )

        observable = RooAbsPdf.get_common_observables(pdf, data, require_single=True).first()
        is_extended = RooAbsPdf.resolve_extended_mode(pdf, extended)
        
        method = Chi2Method.parse(method)

        h_data = RooDataHist.to_histogram1d(data)

        if mask is not None:
            h_data.mask(mask)

        if mask is not None and np.any(h_data._mask) and not is_extended:
            # rescale to expected events in the full range
            unmasked_lows, unmasked_highs = h_data.get_nonmasked_regions()
            n_regions = len(unmasked_lows)
            unmasked_range_names = [f"_chi2_unmasked_{i}_" for i in range(n_regions)]
            range_str = ",".join(unmasked_range_names)
    
            hist_lo = float(h_data.bin_edges[0])
            hist_hi = float(h_data.bin_edges[-1])
    
            obs_argset = ROOT.RooArgSet(observable)
    
            guard = RooRealVar.create_temp_ranges(
                observable,
                lows=unmasked_lows,
                highs=unmasked_highs,
                names=unmasked_range_names,
                default_lo=hist_lo,
                default_hi=hist_hi,
            )
            
            n_obs = float(h_data.sum())
            frac_integral = pdf.createIntegral(
                obs_argset,
                ROOT.RooFit.NormSet(obs_argset),
                ROOT.RooFit.Range(range_str),
            )
            scale_factor = n_obs * (1 / frac_integral.getVal())
            
            h_model = RooAbsPdf.to_histogram1d(
                pdf,
                observable,
                bin_edges=h_data.bin_edges,
                bin_eval_mode=BinEvalMode.parse(bin_eval_mode),
                scale_by_expected=False,
                scale_factor=scale_factor,
            )
        else:
            scale_factor = 1.0 if is_extended else float(data.sumEntries())
            h_model = RooAbsPdf.to_histogram1d(
                pdf,
                observable,
                bin_edges=h_data.bin_edges,
                bin_eval_mode=BinEvalMode.parse(bin_eval_mode),
                scale_by_expected=is_extended,
                scale_factor=scale_factor,
            )
        
        return h_model.compute_chi2(h_data, method=method, variance_type=variance_type)

    @staticmethod
    def get_gof_stats(
        pdf: "ROOT.RooAbsPdf",
        data: "ROOT.RooAbsData",
        binning: Optional[Union[ArrayLike, Binning]] = None,
        n_float_params: int = 0,
        bin_eval_mode: Union[BinEvalMode, str, int] = BinEvalMode.EXACT,
        chi2_method: Union[Chi2Method, str, int] = Chi2Method.AUTO,
        extended: Union[ExtendedMode, str, bool, int] = ExtendedMode.AUTO,
        mask: Optional[Union[Sequence[float], Callable]] = None,
    ) -> Dict[str, Any]:
        """Compute chi-squared goodness-of-fit statistics for a PDF and dataset.
    
        When ``data`` is already a ``RooDataHist``, it is used directly and
        ``binning`` is ignored — the number of bins is taken from the dataset's
        own binning.  When ``data`` is a ``RooDataSet``, it is first converted
        to a ``RooDataHist`` using ``binning``. Masked bins are excluded from both the
        chi-squared sum and the bin count used for the degrees of freedom.
    
        Parameters
        ----------
        pdf : ROOT.RooAbsPdf
            The fitted PDF.
        data : ROOT.RooAbsData
            The dataset to evaluate against.
        binning : array-like, Binning, or None, optional
            Binning for chi-squared evaluation when ``data`` is a
            ``RooDataSet``.  Ignored for ``RooDataHist`` inputs.  Falls back
            to the observable's default binning when ``None``.
        n_float_params : int, optional
            Number of floating parameters; reduces the degrees of freedom by
            this amount plus one (for the internal normalisation constraint).
            Default is ``0``.
        bin_eval_mode : BinEvalMode, str, or int, optional
            How the PDF is evaluated within each bin.  Default is
            ``BinEvalMode.EXACT``.
        chi2_method : Chi2Method, str, or int, optional
            The chi-squared estimator.  Default is ``Chi2Method.AUTO``.
        extended : ExtendedMode, str, bool, or int, optional
            Normalisation mode.  ``ExtendedMode.AUTO`` inspects
            ``pdf.extendMode()`` at runtime.  Default is ``ExtendedMode.AUTO``.
        mask : sequence of float or callable, optional
            Masking condition applied to the data histogram before chi-squared
            computation. Useful for data with blinded regions.
            Accepts the same formats as ``Histogram1D.mask``:
            a ``(lo, hi)`` range to blank out, or a callable
            ``f(bin_centers, bin_content) -> bool_array``.  Bins matching
            the condition are excluded from the chi-squared sum.
            Default is ``None`` (no masking).
    
        Returns
        -------
        dict[str, Any]
            Dictionary with keys:
    
            * ``"nbins"`` – number of bins used.
            * ``"n_float_params"`` – number of floating parameters.
            * ``"ndf"`` – degrees of freedom (``nbins - n_float_params - 1``).
            * ``"chi2/ndf"`` – reduced chi-squared.
            * ``"chi2"`` – raw chi-squared value.
            * ``"pvalue"`` – p-value.
        """
        ROOT = cached_import("ROOT")
        observable = RooAbsPdf.get_common_observables(pdf, data, require_single=True).first()
    
        if isinstance(data, ROOT.RooDataHist):
            datahist = data
            nbins = RooDataHist.get_binnings(data)[0].nbins
        else:
            if binning is None:
                resolved_binning = RooRealVar.get_binning(observable)
            elif isinstance(binning, Binning):
                resolved_binning = binning
            else:
                resolved_binning = Binning(bins=np.asarray(binning))
    
            datahist = RooDataSet.to_RooDataHist(data, binning=resolved_binning)
            nbins = resolved_binning.nbins

        chi2 = RooAbsPdf.compute_chi2(
            pdf,
            datahist,
            bin_eval_mode=BinEvalMode.parse(bin_eval_mode),
            extended=ExtendedMode.parse(extended),
            method=Chi2Method.parse(chi2_method),
            mask=mask,
        )

        nbins_eff = nbins
        # Degrees of freedom: subtract masked bins from the total bin count.
        if mask is not None:
            h_data_tmp = RooDataHist.to_histogram1d(datahist)
            h_data_tmp.mask(mask)
            nbins_eff = int(np.sum(~h_data_tmp._mask)) if h_data_tmp._mask is not None else nbins

        ndf = nbins_eff - n_float_params
    
        chi2_reduced = chi2 / ndf if ndf > 0 else float("nan")
        pvalue = chi2_to_pvalue(chi2, ndf) if ndf > 0 else float("nan")
    
        return {
            "nbins": nbins,
            "nbins_eff": nbins_eff,
            "n_float_params": n_float_params,
            "ndf": ndf,
            "chi2/ndf": chi2_reduced,
            "chi2": chi2,
            "pvalue": pvalue,
        }