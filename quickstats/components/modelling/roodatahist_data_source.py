from typing import Optional, Union

from quickstats import cached_import
from quickstats.concepts import Binning, RealVariable, Histogram1D
from .data_source import DataSource


class RooDataHistDataSource(DataSource):
    """
    RooDataHist representation of a one-dimensional binned data input.
    """

    def __init__(
        self,
        dataset: "ROOT.RooDataHist",
        observable: Union[str, RealVariable],
        weight_name: str = "weight",
        verbosity: Optional[Union[int, str]] = "INFO",
    ):
        """
        Parameters
        ----------
        dataset : ROOT.RooDataHist
            Input binned dataset.
        observable : str or RealVariable
            Name of the observable or a RealVariable instance.
        weight_name : str, optional
            Name used for the weight (bin content) column when returning
            arrays via ``as_arrays``.  Default is ``"weight"``.
        verbosity : Union[int, str], optional
            The verbosity level.  Default is ``"INFO"``.
        """
        super().__init__(observable=observable, weight_name=weight_name, verbosity=verbosity)
        self.set_data(dataset)

    def set_data(self, dataset: "ROOT.RooDataHist") -> None:
        ROOT = cached_import("ROOT")
        if not isinstance(dataset, ROOT.RooDataHist):
            raise TypeError("`dataset` must be an instance of ROOT.RooDataHist")
        if dataset.sumEntries() == 0:
            raise RuntimeError(f'Dataset "{dataset.GetName()}" is empty')
        observables = dataset.get()
        if len(observables) > 1:
            raise RuntimeError(
                f'Dataset "{dataset.GetName()}" has more than one observable'
            )
        observable_name = observables.first().GetName()
        if observable_name != self.observable_name:
            self.stdout.warning(
                f"There is a mismatch in the observable name "
                f"between the data source ({observable_name}) "
                f"and the internal value ({self.observable_name}). "
                f"The internal value will be modified accordingly."
            )
            self.observable_name = observable_name
        self.data = dataset

    def as_dataset(
        self,
        name: Optional[str] = None,
        title: Optional[str] = None,
    ) -> "ROOT.RooDataHist":
        """Return the stored ``RooDataHist`` directly."""
        return self.data

    def as_histogram(
        self,
        binning: Optional[Binning] = None,
    ) -> Histogram1D:
        """Return the dataset directly as a ``Histogram1D``.
    
        The ``binning`` argument is ignored — the ``RooDataHist`` always carries
        its own fixed binning which is used via ``RooDataHist.to_histogram1d``.
    
        Parameters
        ----------
        binning : Binning, optional
            Unused; the dataset's own binning is always used.
    
        Returns
        -------
        Histogram1D
            The converted histogram.
        """
        from quickstats.interface.root.RooDataHist import RooDataHist
    
        return RooDataHist.to_histogram1d(self.data)

    def as_arrays(self):
        histogram = self.as_histogram()
        from quickstats.interface.root.RooDataHist import RooDataHist
        h = RooDataHist.to_histogram1d(self.data)
        return {
            self.observable_name: h.bin_centers,
            self.weight_name: h.bin_content,
        }