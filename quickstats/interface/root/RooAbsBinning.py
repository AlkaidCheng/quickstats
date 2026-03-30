from typing import Optional, Union

from quickstats import cached_import
from quickstats.concepts import Binning, Range
from quickstats.core.typing import ArrayLike


class RooAbsBinning:

    @staticmethod
    def create(
        binning: Optional[Union[ArrayLike, Binning]] = None,
        *,
        name: Optional[str] = None,
        bin_range: Optional[Union[ArrayLike, Range]] = None,
        nbins: Optional[int] = None,
    ) -> "ROOT.RooAbsBinning":
        """
        Create a ROOT ``RooAbsBinning`` from a ``Binning`` object, raw bin
        edges, or a uniform range specification.

        Parameters
        ----------
        binning : array-like or Binning, optional
            Bin edges or a ``Binning`` instance.  Uniform binnings are
            converted to ``RooUniformBinning``; non-uniform binnings are
            converted to ``RooBinning``.  Mutually exclusive with
            ``bin_range`` and ``nbins``.
        name : str, optional
            Name assigned to the ROOT binning object.  If ``None``, an
            empty name will be assigned.
        bin_range : array-like or Range, optional
            The ``(min, max)`` range for a uniform binning.  Must be
            provided together with ``nbins``.
        nbins : int, optional
            Number of uniform bins.  Must be provided together with
            ``bin_range``.

        Returns
        -------
        ROOT.RooAbsBinning
            A ``RooUniformBinning`` when the binning is uniform or defined
            by ``bin_range`` + ``nbins``, or a ``RooBinning`` for
            non-uniform bin edges.

        Raises
        ------
        ValueError
            If neither ``binning`` nor both ``bin_range`` and ``nbins`` are
            provided.
        ValueError
            If ``bin_range`` is provided without ``nbins``, or vice versa.
        """
        from quickstats.interface.cppyy.vectorize import array_to_view

        ROOT = cached_import("ROOT")

        name = name or ''

        if binning is not None:
            if not isinstance(binning, Binning):
                binning = Binning(binning)
            if binning.is_uniform():
                return ROOT.RooUniformBinning(
                    float(binning.bin_edges[0]),
                    float(binning.bin_edges[-1]),
                    binning.nbins,
                    name,
                )
            return ROOT.RooBinning(
                binning.nbins,
                array_to_view(binning.bin_edges.astype(float)),
                name,
            )

        if (bin_range is None) != (nbins is None):
            missing = "nbins" if bin_range is not None else "bin_range"
            raise ValueError(
                f"'bin_range' and 'nbins' must be provided together, "
                f"but '{missing}' is missing."
            )

        if bin_range is None:
            raise ValueError(
                "Either 'binning' or both 'bin_range' and 'nbins' must be specified."
            )

        if not isinstance(bin_range, Range):
            bin_range = Range.create(bin_range)

        return ROOT.RooUniformBinning(
            float(bin_range.min),
            float(bin_range.max),
            nbins,
            name,
        )

    @staticmethod
    def to_binning(binning: "ROOT.RooAbsBinning") -> Binning:
        """Convert a ROOT ``RooAbsBinning`` to a ``Binning`` object.
    
        Parameters
        ----------
        binning : ROOT.RooAbsBinning
            The ROOT binning to convert.
    
        Returns
        -------
        Binning
            A ``Binning`` instance with edges extracted from the ROOT object.
        """
        from quickstats.interface.cppyy.vectorize import view_to_array
    
        bin_edges = view_to_array(binning.array(), binning.numBoundaries())
        return Binning(bins=bin_edges)