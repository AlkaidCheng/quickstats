from typing import Union


from quickstats import cached_import, DescriptiveEnum


class DataErrorType(DescriptiveEnum):
    """Methods for defining the statistical uncertainty (variance) of a dataset."""

    AUTO = (0, "Automatic selection based on dataset properties (weighted vs. unweighted).")
    POISSON = (1, "Uncertainty based on Garwood Poisson confidence intervals.")
    SUMW2 = (2, "Uncertainty based on the square root of the sum of weights squared.")
    EXPECTED = (3, "Uncertainty based on the model-predicted intensity (Pearson-style).")

    __aliases__ = {"automatic": "AUTO", "garwood": "POISSON", "model": "EXPECTED"}

class RooAbsData:

    @staticmethod
    def resolve_data_error_type(
        data: "ROOT.RooAbsData",
        error_type: Union[DataErrorType, str, int] = DataErrorType.AUTO,
        for_plot: bool = False,
    ) -> int:
        """
        Resolve the variance estimation method for a dataset.

        Parameters
        ----------
        data : ROOT.RooAbsData
            The dataset to inspect.
        error_type : Union[DataErrorType, str, int]
            The requested error type (AUTO, POISSON, SUMW2, or EXPECTED).
        for_plot : bool, optional
            When ``True``, the resolved type will be used with ``RooPlot`` /
            ``RooCurve::chiSquare`` rather than ``RooChi2Var``.  This changes
            two behaviours:

            * ``AUTO`` resolves to ``Poisson`` instead of ``Expected``.
              ``RooPlot`` defaults to ``SumW2`` for any non-Poisson error type,
              which yields zero errors for unweighted data and causes a silent
              ``NaN`` in ``RooCurve::chiSquare``.
            * ``EXPECTED`` is rejected with ``ValueError``.  ``RooCurve::chiSquare``
              divides by the plotted error bars without guarding against zeros; when
              ``Expected`` is requested ``RooHist`` falls back to ``SumW2``, producing
              zero errors and a ``NaN`` chi2 (ROOT bug, filed upstream).

            Default is ``False``.

        Returns
        -------
        ROOT.RooAbsData.ErrorType
            The resolved error-type enum value (SumW2, Poisson, or Expected).

        Raises
        ------
        ValueError
            If ``SUMW2`` is requested for an unweighted dataset.
        ValueError
            If ``EXPECTED`` is requested and ``for_plot=True``.
        """
        etype = DataErrorType.parse(error_type)

        ROOT = cached_import("ROOT")

        if etype == DataErrorType.SUMW2 and not data.isNonPoissonWeighted():
            raise ValueError(
                f"DataErrorType.SUMW2 requires a non-Poisson-weighted dataset, "
                f"but '{data.GetName()}' is unweighted.  Use POISSON or EXPECTED "
                f"for unweighted data, or AUTO to select automatically."
            )

        if for_plot and etype == DataErrorType.EXPECTED:
            raise ValueError(
                "DataErrorType.EXPECTED cannot be used with RooPlot / "
                "RooCurve::chiSquare.  RooHist falls back to SumW2 for any "
                "non-Poisson error type, producing zero errors for unweighted "
                "data and a NaN chi2 (known ROOT bug).  Use POISSON, SUMW2, or "
                "AUTO instead."
            )

        if etype == DataErrorType.AUTO:
            if for_plot:
                # RooPlot only handles Poisson errors correctly; Expected causes NaN.
                return ROOT.RooAbsData.Poisson
            if data.isNonPoissonWeighted():
                return ROOT.RooAbsData.SumW2
            return ROOT.RooAbsData.Expected

        mapping = {
            DataErrorType.POISSON:  ROOT.RooAbsData.Poisson,
            DataErrorType.SUMW2:    ROOT.RooAbsData.SumW2,
            DataErrorType.EXPECTED: ROOT.RooAbsData.Expected,
        }
        return mapping[etype]

    @staticmethod
    def split(data: "ROOT.RooAbsData",
              category: "ROOT.RooAbsCategory") -> dict[str, "ROOT.RooAbsData"]:
        """
        Split a dataset into one dataset per state of a category.

        Wraps ``RooAbsData.split`` with ``createEmptyDataSets`` on, so every
        state has a dataset.

        Parameters
        ----------
        data : ROOT.RooAbsData
            The dataset to split.
        category : ROOT.RooAbsCategory
            The category whose states define the split.

        Returns
        -------
        dict of str to ROOT.RooAbsData
            The datasets by category label. Python owns them.
        """
        ROOT = cached_import("ROOT")
        datasets = {}
        for dataset in data.split(category, True):
            # from ROOT 6.38 split returns a vector of unique_ptr, which
            # releases each dataset here; before, a TList that owns none
            smart_pointer = dataset.__smartptr__()
            if smart_pointer is not None:
                dataset = smart_pointer.release()
            ROOT.SetOwnership(dataset, True)
            datasets[dataset.GetName()] = dataset
        return datasets

    @staticmethod
    def create_histogram(data:"ROOT.RooAbsData", *args):
        """
        Fill a ROOT histogram from a dataset and wrap it.

        Parameters
        ----------
        data : ROOT.RooAbsData
            The dataset to histogram.
        *args
            Arguments passed to ``data.createHistogram``, such as a name,
            the x observable and ``RooFit.Binning``, ``RooFit.YVar`` or
            ``RooFit.ZVar`` commands.

        Returns
        -------
        TH1, TH2 or TH3
            The wrapper matching the dimension of the histogram.
        """
        ROOT = cached_import("ROOT")
        h = data.createHistogram(*args)
        # TH2 and TH3 derive from TH1, so the higher dimensions are tested first
        if isinstance(h, ROOT.TH3):
            from quickstats.interface.root.TH3 import TH3
            py_h = TH3(h)
        elif isinstance(h, ROOT.TH2):
            from quickstats.interface.root import TH2
            py_h = TH2(h)
        elif isinstance(h, ROOT.TH1):
            from quickstats.interface.root import TH1
            py_h = TH1(h)
        else:
            raise RuntimeError(f"unsupported histogram type: {type(h)}")
        # the wrapper copies the bin arrays out; the histogram is owned by
        # Python and freed when the local goes out of scope
        return py_h


