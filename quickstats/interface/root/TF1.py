from typing import Optional, Union
import numpy as np

from quickstats import cached_import
from quickstats.maths.statistics import Chi2Method, PoissonVarianceType, BinEvalMode
from quickstats.concepts.binning import Binning
from quickstats.concepts.histogram1d import Histogram1D
from quickstats.interface.root import TObject

class TF1(TObject):
    
    def __init__(self, f:"ROOT.TF1"):
        self.f = f
        
    def GenerateRandomArray(
        self,
        size:int,
        xmin:Optional[float]=None, xmax:Optional[float]=None,
        fmt:str="pointer"
    ):
        from quickstats.interface.cppyy.vectorize import vec_to_array, vec_to_view
        ROOT = cached_import("ROOT")
        if (xmin is None) and (xmax is None):
            rand_arr = ROOT.TF1Utils.GetRandomArray(self.f, size)
        else:
            rand_arr = ROOT.TF1Utils.GetRandomArray(self.f, size, xmin, xmax)
        if fmt == "numpy":
            return vec_to_array(rand_arr)
        elif fmt == "vector":
            return rand_arr
        elif fmt == "pointer":
            return vec_to_view(rand_arr)
        raise ValueError(f'invalid output format: {fmt}')


    def to_histogram(
        self,
        binning: Union["Binning", "ArrayLike"],
        bin_eval_mode: Union[BinEvalMode, str, int] = BinEvalMode.CENTER,
    ) -> Histogram1D:
        """
        Evaluate the ``TF1`` model over a binning and return a ``Histogram1D``.

        The returned histogram has ``bin_errors=None``, marking it as a
        model (no statistical uncertainty of its own).

        Parameters
        ----------
        binning : Binning or array-like
            The bin edges to evaluate over.  Accepts a ``Binning`` instance
            or any array-like that can be converted to one.
        bin_eval_mode : Union[BinEvalMode, str, int], optional
            How the function is evaluated within each bin:

            * ``CENTER``: evaluate at the bin centre, ``f(x_mid)``.
            * ``EXACT``:  exact integral averaged over the bin width,
              ``TF1::Integral(lo, hi) / width``.
            * ``SIMPSON``: composite Simpson's 1/3 rule,
              ``(f(lo) + 4*f(mid) + f(hi)) / 6``.

            Default is ``CENTER``.

        Returns
        -------
        Histogram1D
            A histogram whose bin content is the function value (or average)
            in each bin and whose ``bin_errors`` is ``None``.

        Raises
        ------
        ValueError
            If ``binning`` cannot be interpreted as a valid ``Binning``.
        ValueError
            If ``bin_eval_mode`` is not a recognised ``BinEvalMode`` value.
        """

        bin_eval_mode = BinEvalMode.parse(bin_eval_mode)

        if not isinstance(binning, Binning):
            binning = Binning(bins=np.asarray(binning))

        edges   = binning.bin_edges
        centers = binning.bin_centers
        widths  = binning.bin_widths
        n_bins  = binning.nbins

        if bin_eval_mode == BinEvalMode.CENTER:
            bin_content = np.array(
                [self.f.Eval(centers[i]) for i in range(n_bins)],
                dtype=float,
            )
        elif bin_eval_mode == BinEvalMode.EXACT:
            bin_content = np.array(
                [
                    self.f.Integral(float(edges[i]), float(edges[i + 1]))
                    / widths[i]
                    for i in range(n_bins)
                ],
                dtype=float,
            )
        elif bin_eval_mode == BinEvalMode.SIMPSON:
            bin_content = np.array(
                [
                    (
                        self.f.Eval(float(edges[i]))
                        + 4.0 * self.f.Eval(float(centers[i]))
                        + self.f.Eval(float(edges[i + 1]))
                    )
                    / 6.0
                    for i in range(n_bins)
                ],
                dtype=float,
            )
        else:
            raise ValueError(f'Unsupported bin eval mode: {bin_eval_mode}')

        return Histogram1D(
            bin_content=bin_content,
            bin_edges=edges,
            bin_errors=None,
        )

    def compute_chi2(
        self,
        data: Union["ROOT.TH1", "Histogram1D"],
        method: Union[Chi2Method, str, int] = Chi2Method.AUTO,
        bin_eval_mode: Union[BinEvalMode, str, int] = BinEvalMode.CENTER,
        variance_type: Union[str, int, PoissonVarianceType] = PoissonVarianceType.GARWOOD
    ) -> float:
        """
        Compute the chi-squared statistic between this TF1 and a dataset.

        The TF1 is evaluated over the dataset's binning to produce a model
        ``Histogram1D`` (no errors), and then ``Histogram1D.compute_chi2``
        is called with that model and the dataset.

        Parameters
        ----------
        data : ROOT.TH1 or Histogram1D
            The dataset to compare against.  A ROOT ``TH1`` is converted to
            a ``Histogram1D`` via ``TH1(h).to_histogram()`` before the
            comparison.  The resulting histogram must have ``bin_errors``
            defined (i.e. it must be a dataset, not a model).
        method : Union[Chi2Method, str, int], optional
            The chi-squared estimator.  ``AUTO`` selects Baker-Cousins for
            Poisson data and Pearson (WLS) for weighted data.  See
            ``Histogram1D.compute_chi2`` for the full description of each
            estimator.  Default is ``AUTO``.
        bin_eval_mode : Union[BinEvalMode, str, int], optional
            How this TF1 is evaluated within each bin when constructing the
            model histogram.  Passed directly to ``to_histogram``.
            Default is ``CENTER``.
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
            If ``data`` is neither a ROOT ``TH1`` nor a ``Histogram1D``.
        ValueError
            If the converted dataset has no bin errors (i.e. it was
            constructed without error information and would be treated as a
            model rather than a dataset).
        ValueError
            If ``BAKERCOUSINS`` is requested but the dataset is weighted.

        Notes
        -----
        The binning of the model histogram is derived entirely from the
        dataset: for a ``Histogram1D`` input its ``binning`` attribute is
        used directly; for a ROOT ``TH1`` input the binning is extracted
        during the ``to_histogram`` conversion.  The TF1 is not fitted to
        the data; it is evaluated at its current parameter values.
        """

        ROOT = cached_import("ROOT")

        if isinstance(data, ROOT.TH1):
            from quickstats.interface.root.TH1 import TH1 as TH1Wrapper
            h_data = TH1Wrapper(data).to_histogram()
        elif isinstance(data, Histogram1D):
            h_data = data
        else:
            raise TypeError(
                f"data must be a ROOT.TH1 or Histogram1D, "
                f"got {type(data).__name__}."
            )

        if h_data.bin_errors is None:
            raise ValueError(
                "The dataset histogram has no bin errors defined.  "
                "Ensure the TH1 was filled with errors or construct the "
                "Histogram1D with error information."
            )

        h_model = self.to_histogram(
            binning=h_data.binning,
            bin_eval_mode=bin_eval_mode,
        )
        return h_model.compute_chi2(h_data, method=method, variance_type=variance_type)