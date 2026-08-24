from __future__ import annotations

from typing import Optional, Union, Any, TypeVar

from .abstract_plot import AbstractPlot
from .core import as_dataframe
from .colors import ColorType, ColormapType

T = TypeVar('T')

class MultiDataPlot(AbstractPlot):
    """
    Base class for plots drawing one or more named datasets.

    It provides the shared data intake — a single data object, or a
    dictionary mapping dataset names to data objects — and lets each
    dataset be colored, labeled and styled on its own through its name
    as the key of `color_map`, `label_map` and `styles_map`. Dataset
    names must be non-empty strings containing neither ``'.'`` nor
    ``'*'``.

    The drawing lives in the subclasses (:class:`General1DPlot` and
    :class:`General2DPlot` among them), whose docstrings carry the
    drawing options and worked examples.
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
        data : pandas.DataFrame or dict of (str, pandas.DataFrame)
            Input data. Either a single data object or a dictionary
            mapping dataset names to data objects.
        color_map : dict, optional
            Color overrides by dataset name.
        color_cycle : ColormapType, optional
            Color cycle for automatic color assignment.
        color_cycle_map : dict, optional
            Per-dataset color-cycle overrides.
        label_map : dict, optional
            Legend-label overrides by dataset name.
        styles : dict or str, optional
            Global style overrides.
        styles_map : dict, optional
            Style overrides for single datasets, keyed by dataset name
            and merged over `styles`.
        config : dict, optional
            Configuration overrides.
        config_map : dict, optional
            Configuration overrides for single datasets, keyed by
            dataset name.
        template : dict or str, optional
            Template configuration merged beneath the explicit options: the
            name of a class template (see :attr:`TEMPLATES`), the path to a
            configuration file (JSON, YAML or TOML), or a dict of override
            fragments (``styles``, ``styles_map``, ``color_map``,
            ``label_map``, ``config``).
        figure_index : int, optional
            Index of the matplotlib figure to draw on.
        verbosity : int or str, default 'INFO'
            Logging verbosity.

        Raises
        ------
        TypeError
            If the input, or a dataset within it, cannot be read as a
            DataFrame.
        ValueError
            If a dataset name is not a non-empty string, or contains
            ``'.'`` or ``'*'``.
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
