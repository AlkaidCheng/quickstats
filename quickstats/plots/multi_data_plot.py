from __future__ import annotations

from typing import Optional, Union, Any, TypeVar

from .abstract_plot import AbstractPlot
from .core import as_dataframe
from .colors import ColorType, ColormapType

T = TypeVar('T')

class MultiDataPlot(AbstractPlot):
    """
    Plot class supporting multiple datasets with customizable styles.

    This class extends AbstractPlot to handle multiple pandas DataFrames,
    allowing separate styling and labeling for each dataset.
    """

    parse_dataset = staticmethod(as_dataframe)

    def __init__(
        self,
        data: Union[T, dict[str, T]],
        color_map: Optional[dict[str, ColorType]] = None,
        color_cycle: Optional[ColormapType] = None,
        color_cycle_map: Optional[dict[str, ColormapType]] = None,
        label_map: Optional[dict[str, str]] = None,
        styles: Optional[dict[str, Any]] = None,
        styles_map: Optional[dict[str, Union[dict[str, Any], str]]] = None,
        analysis_label_options: Optional[Union[str, dict[str, Any]]] = None,
        config: Optional[dict[str, Any]] = None,
        config_map: Optional[dict[str, dict[str, Any]]] = None,
        template: Optional[Union[dict[str, Any], str]] = None,
        figure_index: Optional[int] = None,
        verbosity: Union[int, str] = 'INFO'
    ) -> None:
        """
        Initialize MultiDataPlot.

        Parameters
        ----------
        data : Union[pd.DataFrame, Dict[str, T]]
            Input data. Either a single data object or a dictionary mapping
            target names to data objects
        color_map : Optional[Dict[str, ColorType]], default None
            Mapping of targets to colors
        color_cycle : Optional[ColormapType], default None
            Color cycle for automatic color assignment
        color_cycle_map : Optional[Dict[str, ColormapType]], default None
            Mapping of targets to color cycles
        label_map : Optional[Dict[str, str]], default None
            Mapping of targets to display labels
        styles : Optional[Dict[str, Any]], default None
            Global plot styles
        styles_map : Optional[Dict[str, Union[Dict[str, Any], str]]], default None
            Target-specific style overrides
        analysis_label_options : Optional[Union[str, Dict[str, Any]]], default None
            Options for analysis labels
        config : Optional[Dict[str, Any]], default None
            Additional configuration parameters
        config_map : Optional[Dict[str, Dict[str, Any]]], default None
            Target-specific configuration updates
        template : dict or str, optional
            Template configuration merged beneath the explicit options: the
            name of a class template (see :attr:`TEMPLATES`), the path to a
            configuration file (JSON, YAML or TOML), or a dict of override
            fragments (``styles``, ``styles_map``, ``color_map``,
            ``label_map``, ``config``).
        figure_index : Optional[int], default None
            Index of the matplotlib figure to draw on
        verbosity : Union[int, str], default 'INFO'
            Logging verbosity

        Raises
        ------
        ValueError
            If data is not a DataFrame or valid dictionary, or if a
            target name is not a valid naming atom
        """
        super().__init__(
            data=data,
            color_map=color_map,
            color_cycle=color_cycle,
            color_cycle_map=color_cycle_map,
            label_map=label_map,
            styles=styles,
            styles_map=styles_map,
            analysis_label_options=analysis_label_options,
            config=config,
            config_map=config_map,
            template=template,
            figure_index=figure_index,
            verbosity=verbosity
        )

    def parse_data(
        self,
        data: Union[T, dict[str, T]]
    ) -> dict[Optional[str], T]:
        """
        Validate the input and return it as a mapping of target name to
        dataset.

        Parameters
        ----------
        data : Union[pd.DataFrame, Dict[str, pd.DataFrame]]
            Input data. A single dataset is stored under the key None

        Returns
        -------
        Dict[Optional[str], T]
            The datasets, keyed by target name

        Raises
        ------
        TypeError
            If the input, or a dataset within it, is of the wrong type
        """
        data = super().parse_data(data)
        # the lone dataset is un-scoped, so its key names nothing
        return data if isinstance(data, dict) else {None: data}

    def register_data_names(self, data: dict[Optional[str], T]) -> None:
        """
        Register the target names, each of which becomes a domain component.

        Parameters
        ----------
        data : Dict[Optional[str], T]
            The datasets, keyed by target name

        Raises
        ------
        ValueError
            If a target name is not a valid naming atom
        """
        # the targets of the data being replaced go with it: an atom outliving
        # its dataset would refuse that name to another role for good
        self._unregister_names('target')
        for key in data:
            if key is not None:
                self._register_name(key, 'target')

    def is_single_data(self) -> bool:
        """
        Check if plot contains only a single dataset.

        Returns
        -------
        bool
            True if only one dataset is present with key None
        """
        return len(self.data) == 1 and None in self.data

    def resolve_targets(
        self,
        targets: Optional[list[str]] = None
    ) -> list[Optional[str]]:
        """
        Resolve target names for plotting.

        Parameters
        ----------
        targets : Optional[List[str]], default None
            Requested target names. If None, uses all available targets

        Returns
        -------
        List[Optional[str]]
            Resolved list of target names

        Raises
        ------
        ValueError
            If targets specified for single dataset or invalid targets provided
        """
        if self.is_single_data():
            if targets and set(targets) != {None}:
                raise ValueError(
                    "Cannot specify targets when only one dataset is present"
                )
            return [None]

        if targets is None:
            return list(self.data.keys())

        # Validate all requested targets exist
        invalid_targets = set(targets) - set(self.data.keys())
        if invalid_targets:
            # the offenders may mix None with strings, which sorted() cannot
            # compare directly
            raise ValueError(
                f"Invalid targets specified: {sorted(invalid_targets, key=repr)}"
            )

        return targets
