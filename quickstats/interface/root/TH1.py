from typing import Optional, Tuple, List, Dict, Union
from quickstats.core.typing import ArrayLike
import uuid
import array
import numpy as np

from quickstats import cached_import
from quickstats.core.typing import NOTSET
from quickstats.core.type_map import DTYPE_TO_CPP
from quickstats.concepts import Histogram1D
from quickstats.maths.statistics import (
    poisson_interval, Chi2Method,
    PoissonVarianceType,
    BinEvalMode, BinErrorMode
)
from quickstats.maths.histograms import (
    histogram,
    is_poisson_data,
    get_hist_mean, get_hist_mean_error,
    get_hist_std, get_cumul_hist,
    bin_edge_to_bin_center,
    bin_center_to_bin_edge
)
from quickstats.interface.root import TObject, TArrayData

class TH1(TObject):
    
    def __init__(self, h:Optional["ROOT.TH1"]=None, dtype:str='double', 
                 underflow_bin:int=0,
                 overflow_bin:int=0):
        self.dtype = dtype
        self.underflow_bin = underflow_bin
        self.overflow_bin  = overflow_bin
        self.init(h)
        
    def get_fundamental_type(self):
        ROOT = cached_import("ROOT")
        return ROOT.TH1
    
    def sanity_check(self):
        if any(attribute is None for attribute in [self.bin_content, self.bin_error, self.bin_center,
                                                   self.bin_width, self.bin_low_edge]):
            raise RuntimeError("histogram not initialized")
        
    def init(self, h:Optional["ROOT.TH1"]=None):
        if h is not None:
            self.bin_content  = self.GetBinContentArray(h, self.dtype, self.underflow_bin, self.overflow_bin)
            self.bin_error    = self.GetBinErrorArray(h, self.dtype, self.underflow_bin, self.overflow_bin)
            self.bin_center   = self.GetBinCenterArray(h, self.dtype, self.underflow_bin, self.overflow_bin)
            self.bin_width    = self.GetBinWidthArray(h, self.dtype, self.underflow_bin, self.overflow_bin)
            self.bin_low_edge = self.GetBinLowEdgeArray(h, self.dtype, self.underflow_bin, self.overflow_bin)
        else:
            self.bin_content = None
            self.bin_error = None
            self.bin_center = None
            self.bin_width = None
            self.bin_low_edge = None
    
    @classmethod
    def from_numpy_data(cls, x:np.ndarray, weights:Optional[np.ndarray]=None,
                        bins:ArrayLike=10,
                        bin_range:ArrayLike=None,
                        normalize:bool=False,
                        **kwargs):
        bin_content, bin_edges, bin_error = histogram(x, weights=weights,
                                                      bins=bins, bin_range=bin_range,
                                                      normalize=normalize, clip_weight=True,
                                                      evaluate_error=True,
                                                      error_mode='sumw2')
        instance = cls.from_numpy_histogram(bin_content, bin_edges,
                                            bin_error=bin_error,
                                            **kwargs)
        return instance
    
    @classmethod
    def from_numpy_histogram(cls, bin_content:np.ndarray,
                             bin_edges:np.ndarray,
                             bin_error:Optional[np.ndarray]=None,
                             **kwargs):
        assert (bin_content.ndim == 1) and (bin_edges.ndim == 1)
        instance = TH1(**kwargs)
        instance.bin_content = np.array(bin_content)
        if bin_error is None:
            instance.bin_error = np.zeros(instance.bin_content.shape)
        else:
            bin_error = np.array(bin_error)
            assert bin_error.shape == instance.bin_content.shape
            instance.bin_error = bin_error
        instance.bin_low_edge = np.array(bin_edges)
        instance.bin_center = bin_edge_to_bin_center(instance.bin_low_edge)
        instance.bin_width = np.diff(instance.bin_low_edge)
        return instance
        
    @staticmethod
    def _to_ROOT(name:str, bin_content, bin_width=None, bin_center=None, bin_low_edge=None,
                 bin_error=None, title:str=None):
        ROOT = cached_import("ROOT")
        if ((bin_low_edge is None) and (bin_center is None)) or \
           ((bin_low_edge is not None) and (bin_center is not None)):
            raise ValueError("must provide either bin low edge or bin center values")
        if bin_center is not None:
            bin_low_edge = bin_center_to_bin_edge(bin_center)
        bin_low_edge = np.array(bin_low_edge)
        nbins = len(bin_low_edge) - 1
        title = title or name
        dtype = bin_content.dtype
        cpp_type = DTYPE_TO_CPP.get(dtype)
        if cpp_type == "float":
            h_func = ROOT.TH1F
        elif cpp_type == "double":
            h_func = ROOT.TH1D
        else:
            bin_low_edge = bin_low_edge.astype('double')
            h_func = ROOT.TH1D
            
        h = h_func(name, title, nbins, bin_low_edge)
        if bin_error is None:
            bin_error = np.zeros((nbins,))
        for i in range(nbins):
            h.SetBinContent(i + 1, bin_content[i])
            h.SetBinError(i + 1, bin_error[i])
        return h
    
    def to_ROOT(self, name:str, title:str=None):
        self.sanity_check()
        return self._to_ROOT(name, self.bin_content, bin_low_edge=self.bin_low_edge,
                             bin_error=self.bin_error, title=title)

    @staticmethod
    def is_non_poisson_weighted(h: "ROOT.TH1") -> bool:
        bin_content = TH1.GetBinContentArray(h)
        return not is_poisson_data(bin_content)
    
    @staticmethod
    def find_bin_by_edge(h:"ROOT.TH1", low_edge:float, tol:float=1e-6):
        ROOT = cached_import("ROOT")
        return ROOT.TH1Utils.FindBinIndexByBinEdge(h, low_edge, tol)
    
    @staticmethod
    def find_binnings_relative_to_variable(h:"ROOT.TH1", variable:"ROOT.RooRealVar", tol:float=1e-6):
        vmin, vmax = variable.getMin(), variable.getMax()
        bin_low  = TH1.find_bin_by_edge(h, vmin, tol=tol)
        bin_high = TH1.find_bin_by_edge(h, vmax, tol=tol)
        nbins   = bin_high - bin_low
        return bin_low, bin_high, nbins
    
    
    @staticmethod
    def rebin_to_variable(h:"ROOT.TH1", variable:"ROOT.RooRealVar", tol:float=1e-6):
        bin_low, bin_high, nbins = TH1.find_binnings_relative_to_variable(h, variable, tol=tol)
        var_nbins = variable.getBins()
        if nbins != var_nbins:
            histname = h.GetName()
            varname = variable.GetName()
            if nbins == 0:
                raise RuntimeError(f"Input histogram `{histname}` has 0 bins in the "
                                   f"range defined by the variable `{varname}`."
                                   f"Please check compatibility between your "
                                   f"variable and the histogram range")
            if (nbins < var_nbins):
                raise RuntimeError(f"input histogram `{histname}` has fewer bins "
                                   f"({nbins}) than the variable `{varname}` "
                                   f"({var_nbins})")
            if (nbins > var_nbins) and (nbins % var_nbins != 0):
                raise RuntimeError(f"input histogram `{histname}` has inconsistent "
                                   f"number of bins ({nbins}) with the "
                                   f"variable `{varname}` ({var_nbins})")
            else:
                ratio = nbins // var_nbins
                h.Rebin(ratio)
                return ratio
        return 1
    
    @staticmethod
    def copy_histogram_in_effective_range(source:"ROOT.TH1", target:"ROOT.TH1",
                                          tol:float=1e-6, weight_scale:float=1):
        source_bin_edges = TH1.GetBinLowEdgeArray(source)
        target_bin_edges = TH1.GetBinLowEdgeArray(target)
        idx_first = np.where(np.abs(source_bin_edges - target_bin_edges[0]) < tol)[0]
        idx_last = np.where(np.abs(source_bin_edges - target_bin_edges[-1]) < tol)[0]
        if (((not len(idx_first)) or (not len(idx_last))) or 
            (not np.allclose(source_bin_edges[idx_first[0]:idx_last[0]+1], target_bin_edges, atol=tol))):
            raise RuntimeError("binnings of the target histogram is not a subset of the "
                               "binnings of the source histogram")
        idx_first, idx_last = int(idx_first[0]), int(idx_last[0])
        nbins = target.GetNbinsX()
        for i in range(1, nbins + 1):
            bin_index = idx_first + i
            bin_content = source.GetBinContent(bin_index) * weight_scale
            bin_error = source.GetBinError(bin_index) * weight_scale
            target.SetBinContent(i, bin_content)
            target.SetBinError(i, bin_error)
    
    @staticmethod
    def apply_blind_range(h:"ROOT.TH1", blind_range:List[float]):
        assert len(blind_range) == 2
        nbins = h.GetNbinsX()
        for i in range(1, nbins + 1):
            bin_center = h.GetBinCenter(i)
            if (bin_center > blind_range[0]) and (bin_center < blind_range[1]):
                h.SetBinContent(i, 0)
    
    @staticmethod
    def remove_negative_bins(h:"ROOT.TH1"):
        py_h = TH1(h)
        neg_bin_indices = np.where(py_h.bin_content < 0.)
        neg_bin_values  = py_h.bin_content[neg_bin_indices]
        neg_bins = neg_bin_indices[0] + 1
        for i in neg_bins:
            # cast from np.int64 to int
            i = int(i)
            h.SetBinContent(i, 0)
            h.SetBinError(i, 0)
        return neg_bin_indices[0], neg_bin_values
    
    @staticmethod
    def GetBinContentArray(h, dtype:str='double', underflow_bin:int=0, overflow_bin:int=0):
        ROOT = cached_import("ROOT")
        c_vector = ROOT.TH1Utils.GetBinContentArray[dtype](h, underflow_bin, overflow_bin)
        return TArrayData.vec_to_array(c_vector)        
        
    @staticmethod
    def GetBinErrorArray(h, dtype:str='double', underflow_bin:int=0, overflow_bin:int=0):
        ROOT = cached_import("ROOT")
        c_vector = ROOT.TH1Utils.GetBinErrorArray[dtype](h, underflow_bin, overflow_bin)
        return TArrayData.vec_to_array(c_vector)
                     
    @staticmethod
    def GetBinErrorUpArray(h, dtype:str='double', underflow_bin:int=0, overflow_bin:int=0):
        ROOT = cached_import("ROOT")
        c_vector = ROOT.TH1Utils.GetBinErrorUpArray[dtype](h, underflow_bin, overflow_bin)
        return TArrayData.vec_to_array(c_vector)

    @staticmethod
    def GetBinErrorLowArray(h, dtype:str='double', underflow_bin:int=0, overflow_bin:int=0):
        ROOT = cached_import("ROOT")
        c_vector = ROOT.TH1Utils.GetBinErrorLowArray[dtype](h, underflow_bin, overflow_bin)
        return TArrayData.vec_to_array(c_vector)                     

    @staticmethod
    def GetBinCenterArray(h, dtype:str='double', underflow_bin:int=0, overflow_bin:int=0):
        ROOT = cached_import("ROOT")
        c_vector = ROOT.TH1Utils.GetBinCenterArray[dtype](h, underflow_bin, overflow_bin)
        return TArrayData.vec_to_array(c_vector)
    
    @staticmethod
    def GetBinWidthArray(h, dtype:str='double', underflow_bin:int=0, overflow_bin:int=0):
        ROOT = cached_import("ROOT")
        c_vector = ROOT.TH1Utils.GetBinWidthArray[dtype](h, underflow_bin, overflow_bin)
        return TArrayData.vec_to_array(c_vector)

    @staticmethod
    def GetBinLowEdgeArray(h, dtype:str='double', underflow_bin:int=0, overflow_bin:int=0):
        ROOT = cached_import("ROOT")
        c_vector = ROOT.TH1Utils.GetBinLowEdgeArray[dtype](h, underflow_bin, overflow_bin)
        return TArrayData.vec_to_array(c_vector)
    
    @staticmethod
    def GetPoissonError(h, nsigma: int = 1, offset: bool = True):
        bin_content = TH1.GetBinContentArray(h)
        return poisson_interval(bin_content, nsigma=nsigma, offset=offset)
        
    @staticmethod
    def add_ghost_weights(h:"ROOT.TH1",
                          blind_range:Optional[List[float]]=None,
                          ghost_weight:float=1e-9):
        nbins = h.GetNbinsX()
        for i in range(1, nbins + 1):
            if h.GetBinContent(i) != 0:
                continue
            bin_center = h.GetBinCenter(i)
            if blind_range and (bin_center > blind_range[0]) and (bin_center < blind_range[1]):
                continue
            h.SetBinContent(i, ghost_weight)
            
    def rebin(self, bins:Union[int, np.ndarray]=None):
        if isinstance(bins, int):
            bins = np.linspace(self.bin_low_edge[0], self.bin_low_edge[-1], bins + 1)
        h = self.to_ROOT('temp', 'temp')
        h_new = h.Rebin(bins.shape[0] - 1, 'temp_2', bins)
        self.init(h_new)
        # free memory
        h.Delete()
        h_new.Delete()
        
    def GetMean(self):
        return get_hist_mean(x=self.bin_center, y=self.bin_content)
    
    def GetMeanError(self):
        return get_hist_mean_error(x=self.bin_center,
                                   y=self.bin_content,
                                   yerr=self.bin_error)
    
    def GetStdDev(self):
        return get_hist_std(x=self.bin_center, y=self.bin_content)
    
    def GetCumulativeHist(self):
        bin_content, bin_error = get_cumul_hist(self.bin_content, self.bin_error)
        return self.from_numpy_histogram(bin_content=bin_content,
                                         bin_edges=self.bin_low_edge,
                                         bin_error=bin_error)

    @staticmethod
    def create_model(bins: ArrayLike=10,
                     bin_range: ArrayLike=None,
                     name: str='histo1d',
                     title: Optional[str]=None):
        ROOT = cached_import("ROOT")
        title = title or name
        # specify bin edges directly
        if np.ndim(bins) == 1:
            bins = np.array(bins)
            if DTYPE_TO_CPP.get(bins.dtype) not in ['float', 'double']:
                bins = bins.astype('double')
            model = ROOT.RDF.TH1DModel(name, title, len(bins) - 1,  bins)
        elif bin_range is None:
            model = ROOT.RDF.TH1DModel(name, title, bins, 0., 0.)
        else:
            xlow, xhigh = bin_range
            model = ROOT.RDF.TH1DModel(name, title, bins, xlow, xhigh)
        return model

    def to_histogram(
        self,
        error_mode: Union[BinErrorMode, str] = BinErrorMode.AUTO,
    ) -> Histogram1D:
        """
        Convert this TH1 wrapper to a ``Histogram1D``.

        Parameters
        ----------
        error_mode : Union[BinErrorMode, str], optional
            The error mode to assign to the resulting histogram.  Controls
            how bin uncertainties are interpreted:

            * ``AUTO``: inferred from the bin content — integer content maps
              to ``POISSON``, float content maps to ``SUMW2``.
            * ``POISSON``: treat errors as Garwood Poisson intervals.  The
              histogram is expected to contain unweighted integer counts.
            * ``SUMW2``: treat errors as sum-of-weights-squared (Wald
              approximation).  Appropriate for weighted histograms or any
              histogram produced with ``Sumw2()``.

            Default is ``BinErrorMode.AUTO``.

        Returns
        -------
        Histogram1D
            A ``Histogram1D`` instance with the bin content, edges, and
            errors from this TH1.  The ``bin_errors`` attribute will be a
            ``(lo, hi)`` tuple if errors are present, or ``None`` if all
            bin errors are zero (i.e. the histogram carries no uncertainty
            information).
        """
        
        bin_errors = self.bin_error
        if is_poisson_data(self.bin_content):
            bin_errors = NOTSET
        # errors zero or not set, assuming model data
        elif np.all(bin_errors == 0.0):
            bin_errors = None
            
        return Histogram1D(
            bin_content=self.bin_content,
            bin_edges=self.bin_low_edge,
            bin_errors=bin_errors,
            error_mode=error_mode,
        )

    def compute_chi2(
        self,
        model: Union["ROOT.TF1", Histogram1D],
        method: Union[Chi2Method, str, int] = Chi2Method.AUTO,
        error_mode: Union[BinErrorMode, str] = BinErrorMode.AUTO,
        bin_eval_mode: Union[BinEvalMode, str, int] = BinEvalMode.CENTER,
        variance_type: Union[str, int, PoissonVarianceType] = PoissonVarianceType.GARWOOD
    ) -> float:
        """
        Compute the chi-squared statistic between this histogram (dataset)
        and a model.

        This histogram is always treated as the dataset.  The model is
        either a ``ROOT.TF1`` (evaluated over this histogram's binning) or
        a ``Histogram1D`` with no bin errors.

        Parameters
        ----------
        model : ROOT.TF1 or Histogram1D
            The model to compare against.  A ``ROOT.TF1`` is evaluated over
            this histogram's binning via ``TF1.to_histogram()``.  A
            ``Histogram1D`` is used directly and must have
            ``bin_errors=None`` (i.e. must already be a model).
        method : Union[Chi2Method, str, int], optional
            The chi-squared estimator.  ``AUTO`` selects Baker-Cousins for
            Poisson data and Pearson (WLS) for weighted data.  Default is
            ``"auto"``.
        error_mode : Union[BinErrorMode, str], optional
            The error mode applied when converting this TH1 to a
            ``Histogram1D``.  Use ``"poisson"`` for unweighted count
            histograms and ``"sumw2"`` for weighted ones.  ``"auto"``
            deduces the mode from the bin content type.  Only relevant when
            ``model`` is a ``Histogram1D``; when ``model`` is a ``ROOT.TF1``
            the conversion is handled by ``TF1.to_histogram``.
            Default is ``"auto"``.
        bin_eval_mode : Union[BinEvalMode, str, int], optional
            How the ``ROOT.TF1`` is evaluated within each bin when
            constructing the model histogram.  Ignored when ``model`` is
            already a ``Histogram1D``.  Default is ``"center"``.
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

        Returns
        -------
        float
            The chi-squared statistic.

        Raises
        ------
        TypeError
            If ``model`` is not a ``ROOT.TF1`` or ``Histogram1D``.
        ValueError
            If a ``Histogram1D`` model has ``bin_errors`` defined (i.e. it
            looks like a dataset rather than a model).
        ValueError
            If ``BAKERCOUSINS`` is requested but this histogram is weighted
            (``error_mode == BinErrorMode.SUMW2``).
        """

        ROOT = cached_import("ROOT")

        h_data = self.to_histogram(error_mode=error_mode)

        if isinstance(model, ROOT.TF1):
            from quickstats.interface.root.TF1 import TF1 as TF1Wrapper
            h_model = TF1Wrapper(model).to_histogram(
                binning=self.bin_low_edge,
                bin_eval_mode=bin_eval_mode
            )
        elif isinstance(model, Histogram1D):
            if model.bin_errors is not None:
                raise ValueError(
                    "The Histogram1D model has bin_errors defined, which "
                    "means it would be treated as a dataset rather than a "
                    "model.  Pass a Histogram1D with bin_errors=None."
                )
            h_model = model
        else:
            raise TypeError(
                f"model must be a ROOT.TF1 or Histogram1D, "
                f"got {type(model).__name__}."
            )

        return h_model.compute_chi2(h_data, method=Chi2Method.parse(method), variance_type=variance_type)