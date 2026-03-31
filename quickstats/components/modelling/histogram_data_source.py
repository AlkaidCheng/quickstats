from typing import Optional, Union

import numpy as np

from quickstats import cached_import
from quickstats.concepts import Binning, Histogram1D, RealVariable
from .data_source import DataSource


class HistogramDataSource(DataSource):
    """
    Histogram1D representation of a one-dimensional binned data input.
    """

    def __init__(
        self,
        histogram: Histogram1D,
        observable: Union[str, RealVariable] = "observable",
        weight_name: str = "weight",
        verbosity: Optional[Union[int, str]] = "INFO",
    ):
        """
        Parameters
        ----------
        histogram : Histogram1D
            Input histogram.  Must have bin errors defined (i.e. must be a
            dataset, not a model).
        observable : str or RealVariable, optional
            Name of the observable or a RealVariable instance.  Default is
            ``"observable"``.
        weight_name : str, optional
            Name used for the weight (bin content) column when returning
            arrays via ``as_arrays``.  Default is ``"weight"``.
        verbosity : Union[int, str], optional
            The verbosity level.  Default is ``"INFO"``.
        """
        super().__init__(observable=observable, weight_name=weight_name, verbosity=verbosity)
        self.set_data(histogram)

    def set_data(self, histogram: Histogram1D) -> None:
        if not isinstance(histogram, Histogram1D):
            raise TypeError("`histogram` must be an instance of Histogram1D")
        if histogram.bin_errors is None:
            raise ValueError(
                "The Histogram1D has no bin errors defined.  "
                "A dataset histogram must have errors; pass a Histogram1D "
                "constructed with error information."
            )
        if histogram.is_empty():
            raise RuntimeError("Histogram is empty")
        self.data = histogram

    def as_dataset(
        self,
        name: Optional[str] = None,
        title: Optional[str] = None,
    ) -> "ROOT.RooDataHist":
        """
        Convert the stored ``Histogram1D`` to a ``RooDataHist``.

        The observable is created from ``self.observable`` and its binning
        is taken directly from the histogram's bin edges.
        """
        from quickstats.interface.root.RooRealVar import RooRealVar
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
        from quickstats.concepts.binning import Binning

        ROOT = cached_import("ROOT")

        name  = name  or self.default_dataset_name
        title = title or name

        obs_root = self.observable.to_root()
        binning  = Binning(self.data.bin_edges)
        rbinning = RooAbsBinning.create(binning)
        obs_root.setBinning(rbinning)

        obs_argset = ROOT.RooArgSet(obs_root)
        dh = ROOT.RooDataHist(name, title, obs_argset)

        contents = self.data.bin_content
        errlo, errhi = self.data.bin_errors
        for i in range(self.data.nbins):
            obs_root.setBin(i)
            dh.add(obs_argset, float(contents[i]), float(errlo[i]))

        return dh
    
    def as_histogram(
        self,
        binning: Optional[Binning] = None,
    ) -> Histogram1D:
        """Return the stored ``Histogram1D``, optionally rebinned.

        Parameters
        ----------
        binning : Binning, optional
            Target binning.  When ``None``, the stored histogram's own
            binning is used unchanged.  When provided, the histogram is
            rebinned to match — the new bin edges must be a strict superset
            of the existing edges (i.e. compatible coarser binning).

        Returns
        -------
        Histogram1D
            The stored histogram, or a rebinned copy if ``binning`` is
            provided.

        Raises
        ------
        ValueError
            If ``binning`` is provided but is incompatible with the stored
            histogram's binning.
        """
        if binning is None:
            return self.data
        return self.data.rebin(bins=binning.bin_edges)

    def as_arrays(self):
        return {
            self.observable_name: self.data.bin_centers,
            self.weight_name: self.data.bin_content,
        }