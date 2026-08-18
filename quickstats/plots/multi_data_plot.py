from __future__ import annotations

from typing import Optional, Union, Any, TypeVar

from .abstract_plot import AbstractPlot
from .core import as_dataframe
from .colors import ColorType, ColormapType

T = TypeVar('T')

class MultiDataPlot(AbstractPlot):
    """
    Plot class supporting multiple datasets with customizable styles.

    Data is a single pandas DataFrame or a mapping of dataset names to
    DataFrames; each named dataset styles and labels through its name as
    the domain.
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
            dataset names to data objects
        color_map : Optional[Dict[str, ColorType]], default None
            Mapping of datasets to colors
        color_cycle : Optional[ColormapType], default None
            Color cycle for automatic color assignment
        color_cycle_map : Optional[Dict[str, ColormapType]], default None
            Mapping of datasets to color cycles
        label_map : Optional[Dict[str, str]], default None
            Mapping of datasets to display labels
        styles : Optional[Dict[str, Any]], default None
            Global plot styles
        styles_map : Optional[Dict[str, Union[Dict[str, Any], str]]], default None
            Dataset-specific style overrides
        config : Optional[Dict[str, Any]], default None
            Additional configuration parameters
        config_map : Optional[Dict[str, Dict[str, Any]]], default None
            Dataset-specific configuration updates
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
        TypeError
            If the input, or a dataset within it, cannot be read as a
            DataFrame
        ValueError
            If a dataset name is not a valid naming atom
        """
        super().__init__(
            data=data,
            color_map=color_map,
            color_cycle=color_cycle,
            color_cycle_map=color_cycle_map,
            label_map=label_map,
            styles=styles,
            styles_map=styles_map,
            config=config,
            config_map=config_map,
            template=template,
            figure_index=figure_index,
            verbosity=verbosity
        )
