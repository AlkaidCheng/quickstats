from typing import Union, Optional
from collections.abc import Mapping, Sequence
import copy
import math

import numpy as np
import cppyy

from quickstats import semistaticmethod, cached_import
from quickstats.core.typing import ArrayLike
from quickstats.concepts import Range, Binning, RealVariable
from quickstats.maths.numerics import get_rmin_rmax
from quickstats.maths.statistics import bin_edge_to_bin_center
from quickstats.interface.cppyy.vectorize import view_to_array, array_to_vec

class RooRealVar:

    @property
    def range(self):
        return self._range

    @range.setter
    def range(self, value:Optional[Union[Sequence[float], np.ndarray]]=None):
        self._range = self._parse_value_range(value, self.value)

    @property
    def named_ranges(self):
        return self._named_ranges

    @named_ranges.setter
    def named_ranges(self, value:Optional[Mapping[str, Sequence[float]]]=None):
        self._named_ranges = self._parse_named_ranges(value)

    def __init__(self, obj:Optional[Union[dict, "ROOT.RooRealVar"]]=None):
        self.name: Optional[str] = None
        self.title: Optional[str] = None
        self.value: Optional[float] = None
        self.nbins: Optional[int] = None
        self.unit: Optional[str] = None
        self.range  = None
        self.named_ranges = None
        if obj is not None:
            self.parse(obj)

    def parse(self, obj:Union[str, dict, "ROOT.RooRealVar"]):
        if isinstance(obj, str):
            self.parse({"name": obj})
        elif isinstance(obj, dict):
            self.name = obj["name"]
            self.title = obj.get("title", None)
            self.value = obj.get("value", None)
            self.range = obj.get("range", None)
            self.named_ranges = obj.get("named_ranges", None)
            self.nbins = obj.get("nbins", None)
            self.unit = obj.get("unit", None)
        elif isinstance(obj, RooRealVar):
            self.__dict__ = copy.deepcopy(obj.__dict__)
        elif isinstance(obj, RealVariable):
            self.name = obj.name
            self.title = obj.description
            self.value = obj.value
            self.range = (float(obj.range.min), float(obj.range.max))
            self.nbins = obj.nbins
            named_ranges: dict[str, Sequence[float]] = {}
            for range_name, range_data in obj.named_ranges.items():
                named_ranges[range_name] = (float(range_data.min), float(range_data.max))
            self.named_ranges = named_ranges
            self.unit = obj.unit
        else:
            isvalid = hasattr(obj, 'ClassName') and (obj.ClassName() == 'RooRealVar')
            if not isvalid:
                raise ValueError("object must be an instance of ROOT.RooRealVar")
            self.name   = str(obj.GetName())
            self.title  = str(obj.getTitle())
            self.value  = obj.getVal()
            self.nbins = obj.getBins()
            self.unit   = obj.getUnit()
            _range = obj.getRange()
            self.range = [_range[0], _range[1]]
            named_ranges = {}
            for name in obj.getBinningNames():
                if str(name) in ["", "cache"]:
                    continue
                _range = obj.getRange(name)
                named_ranges[name] = [_range[0], _range[1]]
            self.named_ranges = named_ranges

    @staticmethod
    def _parse_named_ranges(named_ranges:Optional[Mapping[str, Sequence[float]]]=None):
        if named_ranges:
            return {name: get_rmin_rmax(value_range, require_finite=False)
                    for name, value_range in named_ranges.items()}
        return None

    @staticmethod
    def _parse_value_range(value_range:Optional[Union[Sequence[float], np.ndarray]]=None,
                           nominal_value:Optional[float]=None):
        if value_range is None:
            return None
        rmin, rmax = get_rmin_rmax(value_range, require_finite=False)
        if (nominal_value is not None) and not (rmin <= nominal_value <= rmax):
            raise ValueError(f"value {nominal_value} is outside the range [{rmin}, {rmax}]")
        return rmin, rmax

    @staticmethod
    def parse_binning(
        obj: "ROOT.RooRealVar",
        bin_range: Optional[Union[str, ArrayLike]] = None,
        nbins: Optional[int] = None,
    ) -> Binning:
        """
        Parse binning parameters for a ROOT RooRealVar object.

        Without `bin_range` and `nbins`, the variable's own default binning
        is returned, non-uniform edges included. Given `nbins` alone, the
        variable's range is divided into that many uniform bins. Given a
        range without `nbins`, the range is divided into bins of the
        variable's nominal width (its range over its default bin count).

        Parameters
        ----------
        obj : ROOT.RooRealVar
            ROOT RooRealVar object to extract binning information from.
        bin_range : str or array-like, optional
            Range specification. Can be a named range (str) or tuple/array of (min, max).
            If None, defaults to the variable's default range.
        nbins : int, optional
            Number of bins. If None, calculated from nominal width based on the
            variable's default binning.

        Returns
        -------
        Binning
            Binning object with appropriate bins and range.

        Raises
        ------
        RuntimeError
            If named range doesn't exist in the variable.
        """

        if bin_range is None:
            if nbins is None:
                return RooRealVar.get_binning(obj)
            return Binning(bins=nbins, bin_range=(obj.getMin(), obj.getMax()))

        # Calculate nominal bin width for consistent binning
        if nbins is None:
            nominal_width = (obj.getMax() - obj.getMin()) / obj.numBins()
        else:
            nominal_width = None

        # Handle named range case
        if isinstance(bin_range, str):
            if not obj.hasRange(bin_range):
                raise RuntimeError(
                    f'Variable "{obj.GetName()}" does not contain a range named "{bin_range}"'
                )
            range_pair = obj.getRange(bin_range)
            bin_range = (range_pair.first, range_pair.second)

            if nbins is None:
                # Convert to int to ensure we have integer number of bins
                nbins = int((bin_range[1] - bin_range[0]) / nominal_width)
                # Ensure at least 1 bin
                nbins = max(1, nbins)

            return Binning(bins=nbins, bin_range=bin_range)

        binning_range = Range.create(bin_range)

        # Calculate number of bins if not specified
        if nbins is None:
            nbins = int((binning_range.max - binning_range.min) / nominal_width)
            # Ensure at least 1 bin
            nbins = max(1, nbins)

        return Binning(bins=nbins, bin_range=binning_range)

    @classmethod
    def create(cls, name:str, title:Optional[str]=None,
               value:Optional[float]=None,
               range:Optional[list[float]]=None,
               named_ranges:Optional[dict[str, list[float]]]=None,
               nbins:Optional[int]=None, unit:Optional[str]=None):
        instance = cls()
        kwargs = {
                    "name" : name,
                   "title" : title,
                   "value" : value,
                   "range" : range,
            "named_ranges" : named_ranges,
                  "nbins"  : nbins,
                    "unit" : unit
        }
        instance.parse(kwargs)
        return instance

    def new(self) -> "ROOT.RooRealVar":

        if self.name is None:
            raise RuntimeError("object not initialized")

        ROOT = cached_import("ROOT")

        if self.title is not None:
            title = self.title
        else:
            title = self.name

        if (self.value is not None) and (self.range is not None):
            variable = ROOT.RooRealVar(self.name, title, self.value,
                                       self.range[0], self.range[1])
        elif (self.value is None) and (self.range is not None):
            variable = ROOT.RooRealVar(self.name, title,
                                       self.range[0], self.range[1])
        elif (self.value is not None) and (self.range is None):
            variable = ROOT.RooRealVar(self.name, title, self.value)
        else:
            variable = ROOT.RooRealVar(self.name, title, 0.)

        if self.named_ranges is not None:
            for name, _range in self.named_ranges.items():
                variable.setRange(name, _range[0], _range[1])

        if self.nbins is not None:
            variable.setBins(self.nbins)

        if self.unit is not None:
            variable.setUnit(self.unit)
        ROOT.SetOwnership(variable, False)
        return variable

    def to_root(self) -> "ROOT.RooRealVar":
        return self.new()

    @staticmethod
    def get_bin_edges(obj: "ROOT.RooRealVar") -> np.ndarray:
        """
        Get the bin edges of a RooRealVar observable.

        Parameters
        ----------
        obj : ROOT.RooRealVar
            The RooRealVar observable to extract bin edges from.

        Returns
        -------
        np.ndarray
            Array of bin edges of size nBins + 1.

        Raises
        ------
        ValueError
            If the observable's lower or upper bound is not finite, which would
            result in NaN bin edges.
        """
        obs_name = obj.GetName()
        obs_min  = obj.getMin()
        obs_max  = obj.getMax()

        if not math.isfinite(obs_min):
            raise ValueError(
                f"Observable '{obs_name}' has a non-finite lower bound: {obs_min}. "
                f"Please set a finite range on the observable."
            )
        if not math.isfinite(obs_max):
            raise ValueError(
                f"Observable '{obs_name}' has a non-finite upper bound: {obs_max}. "
                f"Please set a finite range on the observable."
            )

        binning = obj.getBinning()
        boundaries = binning.array()
        num_boundaries = binning.numBoundaries()
        bin_edges = view_to_array(boundaries, num_boundaries)
        return bin_edges

    @staticmethod
    def get_bin_widths(obj: "ROOT.RooRealVar") -> np.ndarray:
        """
        Get the bin widths of a RooRealVar observable.

        Parameters
        ----------
        obj : ROOT.RooRealVar
            The RooRealVar observable to extract bin widths from.

        Returns
        -------
        np.ndarray
            Array of bin widths of size nBins.

        Raises
        ------
        ValueError
            If the observable's lower or upper bound is not finite.
        """
        bin_edges = RooRealVar.get_bin_edges(obj)
        return np.diff(bin_edges)

    @staticmethod
    def get_bin_centers(obj: "ROOT.RooRealVar") -> np.ndarray:
        """
        Get the bin centers of a RooRealVar observable.

        Parameters
        ----------
        obj : ROOT.RooRealVar
            The RooRealVar observable to extract bin centers from.

        Returns
        -------
        np.ndarray
            Array of bin centers of size nBins, computed as the midpoint
            between each pair of adjacent bin edges.

        Raises
        ------
        ValueError
            If the observable's lower or upper bound is not finite.
        """
        bin_edges = RooRealVar.get_bin_edges(obj)
        return bin_edge_to_bin_center(bin_edges)


    @staticmethod
    def get_binning(
        obs: "ROOT.RooRealVar",
        binning_name: Optional[str] = None,
    ) -> Binning:
        """
        Get the binning of a RooRealVar observable.

        Parameters
        ----------
        obs : ROOT.RooRealVar
            The observable whose binning is to be extracted.
        binning_name : str, optional
            Name of the binning to retrieve.  If ``None`` or an empty
            string, the default binning of the observable is used.
            Default is ``None``.

        Returns
        -------
        Binning
            A ``Binning`` instance constructed from the bin edges of the
            requested binning.

        Raises
        ------
        ValueError
            If the requested binning name does not exist on ``obs``.
        """
        binning = obs.getBinning() if binning_name is None else obs.getBinning(binning_name)
        bin_edges = view_to_array(binning.array(), binning.numBoundaries())
        return Binning(bins=bin_edges)

    @staticmethod
    def get_range(
        obs: "ROOT.RooRealVar",
        range_name: Optional[str] = None,
    ) -> "Range":
        """Extract a named or default range from a ``RooRealVar`` as a ``Range``.

        Parameters
        ----------
        obs : ROOT.RooRealVar
            The observable whose range is to be extracted.
        range_name : str, optional
            Name of the range to retrieve.  If ``None`` or an empty string,
            the full observable range (``getMin`` / ``getMax``) is used.
            Default is ``None``.

        Returns
        -------
        Range
            A ``Range`` instance with ``min`` and ``max`` set to the
            corresponding bounds.

        Raises
        ------
        RuntimeError
            If ``range_name`` is provided but not defined on ``obs``.
        """

        if range_name:
            if not obs.hasRange(range_name):
                raise RuntimeError(
                    f'Observable "{obs.GetName()}" has no range named "{range_name}".'
                )
            obs_range = obs.getRange(range_name)
            return Range(obs_range.first, obs_range.second)

        return Range(obs.getMin(), obs.getMax())

    @semistaticmethod
    def get_default_value(self, obj:"ROOT.RooRealVar") -> float:
        temp = obj.getVal()
        obj.setBin(obj.getBins() - 1)
        result = obj.getVal()
        obj.setVal(temp)
        return result

    @staticmethod
    def at_boundary(obj:"ROOT.RooRealVar"):
        return cppyy.gbl.RooFitUtils.ParameterAtBoundary(obj)

    @staticmethod
    def close_to_min(obj:"ROOT.RooRealVar", threshold:float=0.1):
        return cppyy.gbl.RooFitUtils.ParameterCloseToMin(obj, threshold)

    @staticmethod
    def close_to_max(obj:"ROOT.RooRealVar", threshold:float=0.1):
        return cppyy.gbl.RooFitUtils.ParameterCloseToMax(obj, threshold)

    @staticmethod
    def close_to_boundary(obj:"ROOT.RooRealVar", threshold:float=0.1):
        return cppyy.gbl.RooFitUtils.ParameterCloseToBoundary(obj, threshold)


    @staticmethod
    def create_temp_range(
        obs: "ROOT.RooRealVar",
        lo: float,
        hi: float,
        name: str,
    ) -> "ROOT.RooFitUtils.RangeGuard":
        """Install a single temporary named range on ``obs``, restored on exit.

        Parameters
        ----------
        obs : ROOT.RooRealVar
            The observable to modify.
        lo : float
            Lower bound.
        hi : float
            Upper bound.
        name : str
            Name of the range.

        Returns
        -------
        ROOT.RooFitUtils.RangeGuard
            RAII guard; the range is removed when this object is destroyed.
        """
        ROOT = cached_import("ROOT")
        return ROOT.RooFitUtils.RangeGuard(obs, lo, hi, name)


    @staticmethod
    def create_temp_ranges(
        obs: "ROOT.RooRealVar",
        lows: ArrayLike,
        highs: ArrayLike,
        names: list[str],
        default_lo: Optional[float] = None,
        default_hi: Optional[float] = None,
    ) -> "ROOT.RooFitUtils.RangeGuards":
        """Install multiple temporary named ranges on ``obs``, restored on exit.

        Parameters
        ----------
        obs : ROOT.RooRealVar
            The observable to modify.
        lows : array-like
            Lower bounds, one per range.
        highs : array-like
            Upper bounds, one per range.
        names : list of str
            Range names, one per range.
        default_lo : float, optional
            If given together with ``default_hi``, also overrides the default
            (unnamed) observable range for the guard's lifetime.
        default_hi : float, optional
            Upper bound for the default range override.

        Returns
        -------
        ROOT.RooFitUtils.RangeGuards
            RAII guard; all ranges are restored when this object is destroyed.
        """

        ROOT = cached_import("ROOT")

        lows_vec  = array_to_vec(np.asarray(lows,  dtype=float))
        highs_vec = array_to_vec(np.asarray(highs, dtype=float))
        names_vec = ROOT.std.vector["std::string"](names)

        nan = float("nan")
        dlo = default_lo if default_lo is not None else nan
        dhi = default_hi if default_hi is not None else nan

        return ROOT.RooFitUtils.RangeGuards(obs, lows_vec, highs_vec, names_vec, dlo, dhi)
