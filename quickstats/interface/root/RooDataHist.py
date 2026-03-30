from typing import Dict, Union, List, Optional, Tuple

import numpy as np

from quickstats import AbstractObject
from quickstats.core.typing import NOTSET
from quickstats.maths.statistics import BinErrorMode
from quickstats.concepts import Histogram1D, Binning
from quickstats.interface.cppyy.vectorize import view_to_array


class RooDataHist(AbstractObject):

    @staticmethod
    def get_datahist_map(dataset_dict: Dict[str, "ROOT.RooDataHist"]):
        from quickstats.interface.cppyy.basic_methods import get_std_object_map
        datahist_map = get_std_object_map(dataset_dict, 'RooDataHist')
        return datahist_map

    @staticmethod
    def get_binnings(data: "ROOT.RooDataHist") -> List[Binning]:
        """Return the binnings of a ``RooDataHist`` as a list of ``Binning`` objects.
    
        Parameters
        ----------
        data : ROOT.RooDataHist
            The binned dataset to inspect.
    
        Returns
        -------
        list[Binning]
            One ``Binning`` per observable axis.
        """
        from quickstats.interface.root.RooAbsBinning import RooAbsBinning
    
        return [RooAbsBinning.to_binning(b) for b in data.getBinnings()]

    @staticmethod
    def to_histogram1d(data: "ROOT.RooDataHist") -> Histogram1D:
        """
        Convert a ``RooDataHist`` to a ``Histogram1D``.

        Parameters
        ----------
        data : ROOT.RooDataHist
            The 1-D binned dataset to convert.

        Returns
        -------
        Histogram1D
            A ``Histogram1D`` with ``error_mode`` set to
            ``BinErrorMode.POISSON`` for unweighted data and
            ``BinErrorMode.SUMW2`` for non-Poisson-weighted data.

        Raises
        ------
        ValueError
            If the dataset does not have exactly one observable.
        ValueError
            If the dataset does not have exactly one binning.
        """
        

        observables = data.get()
        if len(observables) != 1:
            raise ValueError(
                f"to_histogram1d requires a 1-D RooDataHist, but "
                f"'{data.GetName()}' has {len(observables)} observable(s)."
            )

        binnings = data.getBinnings()
        if len(binnings) != 1:
            raise ValueError(
                f"to_histogram1d requires exactly one binning, but "
                f"'{data.GetName()}' has {len(binnings)} binning(s)."
            )

        binning = binnings[0]
        bin_edges = view_to_array(binning.array(), binning.numBoundaries())
        n_bins = binning.numBoundaries() - 1
        bin_content = view_to_array(data.weightArray(), n_bins)

        if data.isNonPoissonWeighted():
            bin_errors = np.sqrt(view_to_array(data.sumW2Array(), n_bins))
            error_mode = BinErrorMode.SUMW2
        else:
            bin_errors = NOTSET
            error_mode = BinErrorMode.POISSON

        return Histogram1D(
            bin_content=bin_content,
            bin_edges=bin_edges,
            bin_errors=bin_errors,
            error_mode=error_mode,
        )