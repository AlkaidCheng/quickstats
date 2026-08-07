"""2D embedding visualization plot for dimensionality reduction outputs.

This module provides ``Embedding2DPlot``, a class for visualizing 2D embeddings
produced by algorithms such as t-SNE, UMAP, PCA, or any other dimensionality-
reduction technique. Each class of data is rendered as a scatter layer with
distinct color, marker, and optional density contours.
"""

from __future__ import annotations

from typing import (
    Any,
    Optional,
    Union,
)
from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes

from quickstats.plots import AbstractPlot
from quickstats.plots.colors import ColorType, ColormapType


# Marker cycle so that even in greyscale the classes remain distinguishable.
_MARKER_CYCLE: list[str] = ["o", "s", "^", "D", "v", "P", "X", "p", "*", "h"]


class Embedding2DPlot(AbstractPlot):
    """Scatter-based visualization of 2D embeddings.

    Designed for visualizing the output of dimensionality-reduction methods
    (t-SNE, UMAP, PCA, ...) where each class of events is represented as a
    separate scatter layer.

    The named targets are the classes: the keys of ``data_map``, one scatter
    layer (and optionally one density-contour set) per class. Class names are
    naming atoms of the dotted-domain grammar — a name may not contain ``'.'``
    or ``'*'`` (put display text in a ``label_map`` value instead) — and are
    validated at construction. Colors resolve through `color_map` (key
    ``'<class>'``; unmapped classes consume the color cycle in draw order),
    labels through `label_map` (key ``'<class>'``; the class name is the
    default display label, and a ``'_'``-prefixed label hides the class from
    the legend), and styles through `styles` / `styles_map` with the
    artist-qualified keys ``'scatter'`` / ``'<class>.scatter'`` and
    ``'contour'`` / ``'<class>.contour'`` (plus ``'grid'`` and ``'legend'``;
    the class pins ``legend.markerscale`` so the legend swatches stay legible
    at small scatter point sizes).

    The legend is registry-driven and keyed by class name: the drawn scatter
    artists are the legend handles, and a ``draw(legend_order=...)`` of class
    names reorders or prunes the entries. Labelled artists registered through
    ``add_point`` / ``add_hline`` / ... follow the class entries.

    Parameters
    ----------
    data_map : Dict[str, numpy.ndarray]
        Mapping of class names to coordinate arrays.  Each value must be a
        NumPy array with shape ``(n_events, 2)``; each key must be a valid
        naming atom (no ``'.'`` or ``'*'``).
    color_map : Optional[Dict[str, ColorType]], default None
        Explicit per-class color overrides, keyed by class name.
    color_cycle : Optional[ColormapType], default None
        Colour cycle to use when ``color_map`` does not provide a color for
        a given class.  Defaults to a colorblind-friendly palette.
    label_map : Optional[Dict[str, str]], default None
        Mapping from class names to display labels.
    styles : Optional[Dict[str, Any]], default None
        Global style overrides (merged with ``STYLES``), including the
        domain-qualified keys listed above.
    styles_map : Optional[Dict[str, Union[Dict[str, Any], str]]], default None
        Per-class style overrides keyed by class name.
    config : Optional[Dict[str, Any]], default None
        Configuration overrides (merged with ``CONFIG``).
    config_map : Optional[Dict[str, Dict[str, Any]]], default None
        Per-class configuration overrides keyed by class name; the per-class
        options (``draw_density_contours``, ``density_contour_*``,
        ``use_marker_cycle``, ``marker_cycle``, ``shuffle_points``,
        ``shuffle_seed``) cascade through it.
    analysis_label_options : Optional[Union[str, Dict[str, Any]]], default None
        Options for analysis labels.
    template : Optional[Union[str, Dict[str, Any]]], default None
        A template configuration applied under the other options.
    figure_index : Optional[int], default None
        Index for the figure.
    verbosity : Union[int, str], default "INFO"
        Logging verbosity level.

    Attributes
    ----------
    COLOR_CYCLE : ColormapType
        Default colorblind-friendly color cycle.
    STYLES : Dict[str, Any]
        Default per-artist styles.
    CONFIG : Dict[str, Any]
        Default configuration (density contours, marker cycling, point
        shuffling, ...).

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(42)
    >>> data_map = {
    ...     "Signal": rng.normal(loc=[2, 3], scale=0.8, size=(500, 2)),
    ...     "Background": rng.normal(loc=[-1, -1], scale=1.2, size=(800, 2)),
    ... }
    >>> plot = Embedding2DPlot(data_map)
    >>> ax = plot.draw(xlabel="t-SNE 1", ylabel="t-SNE 2")
    """

    # -- Class-level defaults ------------------------------------------------

    COLOR_CYCLE: ColormapType = 'default'

    STYLES: dict[str, Any] = {
        "scatter": {
            "s": 12,
            "alpha": 0.5,
            "linewidths": 0.0,
            "edgecolors": "none",
            "rasterized": False,
        },
        "contour": {
            "linewidths": 0.8,
            "linestyles": "-",
            "alpha": 0.5,
        },
        "grid": {
            "alpha": 0.3,
            "linestyle": "--",
            "zorder": 0,
        },
        "legend": {
            # the legend swatches are the drawn scatter artists; scaled up so
            # they stay legible at the (usually tiny) scatter point size
            "markerscale": 3.2,
        },
        "axis": {
            "major_length": 8,
            "major_width": 2,
            "minor_length": 0,
            "minor_width": 0,
            "direction": "out",
            "tick_bothsides": False,
            "labelsize": 15
        },
        "xlabel": {
            "loc": "center",
            "fontsize": 15,
        },
        "ylabel": {
            "loc": "center",
            "fontsize": 15,
        },
    }

    CONFIG: dict[str, Any] = {
        "draw_legend": True,
        "draw_density_contours": False,
        "density_contour_levels": 5,
        "density_contour_bandwidth": None,
        "density_contour_grid_points": 100,
        "draw_grid": False,
        "draw_spines": True,
        "marker_cycle": _MARKER_CYCLE,
        "use_marker_cycle": False,
        "shuffle_points": True,
        "shuffle_seed": 42,
    }

    # -- Initialisation ------------------------------------------------------

    def __init__(
        self,
        data_map: dict[str, np.ndarray],
        color_map: Optional[dict[str, ColorType]] = None,
        color_cycle: Optional[ColormapType] = None,
        label_map: Optional[dict[str, str]] = None,
        styles: Optional[dict[str, Any]] = None,
        styles_map: Optional[dict[str, Union[dict[str, Any], str]]] = None,
        config: Optional[dict[str, Any]] = None,
        config_map: Optional[dict[str, dict[str, Any]]] = None,
        analysis_label_options: Optional[Union[str, dict[str, Any]]] = None,
        template: Optional[Union[str, dict[str, Any]]] = None,
        figure_index: Optional[int] = None,
        verbosity: Union[int, str] = "INFO",
    ) -> None:
        super().__init__(
            color_map=color_map,
            color_cycle=color_cycle,
            label_map=label_map,
            styles=styles,
            styles_map=styles_map,
            config=config,
            config_map=config_map,
            analysis_label_options=analysis_label_options,
            template=template,
            figure_index=figure_index,
            verbosity=verbosity,
        )

        self.load(data_map)

    def load(self, data_map: dict[str, np.ndarray]) -> None:
        """
        Load and validate the class data.

        Parameters
        ----------
        data_map : dict of str to numpy.ndarray
            The two-column embedding coordinates per class, keyed by class
            name.

        Raises
        ------
        TypeError
            If the input is not a dictionary of two-column arrays.
        ValueError
            If the dictionary is empty, an array is malformed, or a class
            name is empty, reserved, or carries a domain grammar character.
        """
        self._validate_data_map(data_map)
        # Class names are naming atoms: the styles/color/label resolvers take
        # a dotted name apart and match it as a pattern, so a name carrying a
        # grammar character would silently address another class's entries
        # (e.g. 'alt.signal' stealing color_map['signal']). Registration
        # refuses such a name up front. Replacing the data releases the
        # previous class names, and a failed load restores the ledger, so
        # neither a reload nor a refused one leaves stale claims behind.
        ledger_snapshot = dict(self._name_roles)
        self._unregister_names("class")
        try:
            for name in data_map:
                self._register_name(name, "class")
        except Exception:
            self._name_roles = ledger_snapshot
            raise
        self.data_map = data_map

    # -- Validation ----------------------------------------------------------

    @staticmethod
    def _validate_data_map(data_map: dict[str, np.ndarray]) -> None:
        """Validate the input data mapping.

        Parameters
        ----------
        data_map : Dict[str, numpy.ndarray]
            The data mapping to validate.

        Raises
        ------
        TypeError
            If ``data_map`` is not a dict or values are not NumPy arrays.
        ValueError
            If any array does not have exactly two columns.
        """
        if not isinstance(data_map, dict):
            raise TypeError(
                f"data_map must be a dict, got {type(data_map).__name__}"
            )
        if not data_map:
            raise ValueError("data_map must contain at least one entry")

        for name, arr in data_map.items():
            if not isinstance(arr, np.ndarray):
                raise TypeError(
                    f"data_map['{name}'] must be a numpy.ndarray, "
                    f"got {type(arr).__name__}"
                )
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError(
                    f"data_map['{name}'] must have shape (N, 2), "
                    f"got {arr.shape}"
                )

    # -- Drawing helpers -----------------------------------------------------

    def _resolve_scatter_styles(
        self,
        class_name: str,
        class_index: int,
    ) -> dict[str, Any]:
        """Build the merged scatter keyword arguments for *class_name*.

        Resolves the ``scatter`` styles for the class's domain (the base
        entry, ``'<class>.scatter'`` keys and ``styles_map`` entries); the
        resolution injects the class's ``color_map`` color as ``'c'`` (a
        scatter's color key) and its ``label_map`` label as ``'label'``,
        with the class name as the fallback label. A class colored by no
        other source consumes the color cycle. The marker comes from the resolved styles
        when given, otherwise from the ``marker_cycle`` config (indexed by
        *class_index* when ``use_marker_cycle`` is on, its first marker
        otherwise), and the stacking order defaults to the draw order (one
        zorder step per class) unless the styles supply a ``'zorder'``.

        Parameters
        ----------
        class_name : str
            The class name (key in ``data_map``).
        class_index : int
            The ordinal index of this class (used for marker cycling and
            the default stacking order).

        Returns
        -------
        Dict[str, Any]
            Keyword arguments ready for ``ax.scatter()``.
        """
        styles = self.get_target_styles(
            "scatter", class_name, default_label=class_name
        )

        # ax.scatter refuses 'color' alongside 'c': fold the alias, keeping
        # the color precedence of color_map (already injected as 'c') over a
        # styles 'color' over a styles 'c' over the color cycle.
        color = styles.pop("color", None)
        if (color is not None) and (self.get_target_color(class_name) is None):
            styles["c"] = color
        if "c" not in styles:
            styles["c"] = self.get_next_color()

        # Marker resolution
        if "marker" not in styles:
            markers = self.get_target_config("marker_cycle", class_name)
            if self.get_target_config("use_marker_cycle", class_name):
                styles["marker"] = markers[class_index % len(markers)]
            else:
                styles["marker"] = markers[0]

        # Later classes stack above earlier ones by default; a user zorder
        # (base or per-class) wins over the derived value.
        styles.setdefault("zorder", 2 + class_index)

        return styles

    def _draw_density_contours(
        self,
        ax: Axes,
        coords: np.ndarray,
        color: Any,
        class_name: str,
    ) -> None:
        """Overlay KDE-based density contours for a single class.

        The contour styles resolve for the class's domain
        (``'<class>.contour'`` keys and ``styles_map`` entries), and the
        ``density_contour_*`` config options cascade through ``config_map``
        for the class. The contour color defaults to *color* (the class's
        scatter color, or its ``color_map`` entry when mapped) and the level
        count to the ``density_contour_levels`` config, each honoured only
        when the resolved styles do not supply ``'colors'`` / ``'levels'``.

        Parameters
        ----------
        ax : Axes
            Target axes.
        coords : numpy.ndarray
            Shape ``(N, 2)`` coordinate array.
        color : Any
            Colour specification for the contour lines.
        class_name : str
            The class name (used for per-class styles and config lookup).
        """
        from scipy.stats import gaussian_kde

        n_points = coords.shape[0]
        if n_points < 10:
            self.stdout.warning(
                f"Skipping density contours for '{class_name}': "
                f"too few points ({n_points})"
            )
            return

        bandwidth = self.get_target_config(
            "density_contour_bandwidth", class_name
        )
        try:
            kde = gaussian_kde(coords.T, bw_method=bandwidth)
        except np.linalg.LinAlgError:
            self.stdout.warning(
                f"KDE failed for '{class_name}' (singular covariance); "
                "skipping contours."
            )
            return

        n_grid = self.get_target_config(
            "density_contour_grid_points", class_name
        )
        x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
        y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
        x_pad = (x_max - x_min) * 0.1
        y_pad = (y_max - y_min) * 0.1
        xi = np.linspace(x_min - x_pad, x_max + x_pad, n_grid)
        yi = np.linspace(y_min - y_pad, y_max + y_pad, n_grid)
        xi_grid, yi_grid = np.meshgrid(xi, yi)
        zi = kde(np.vstack([xi_grid.ravel(), yi_grid.ravel()])).reshape(
            xi_grid.shape
        )

        contour_styles = self.get_target_styles("contour", class_name)
        # the resolution injects the class's mapped color as 'color' and its
        # label as 'label'; ax.contour accepts neither (its color kwarg is
        # 'colors', and contours carry no legend entry), so fold the color
        # into the 'colors' default and drop the label. setdefault keeps a
        # user 'colors' / 'levels' styles entry collision-free and winning.
        mapped_color = contour_styles.pop("color", None)
        contour_styles.pop("label", None)
        contour_styles.setdefault(
            "colors", [color if mapped_color is None else mapped_color]
        )
        contour_styles.setdefault(
            "levels", self.get_target_config("density_contour_levels", class_name)
        )

        ax.contour(xi_grid, yi_grid, zi, **contour_styles)

    # -- Main draw method ----------------------------------------------------

    def draw(
        self,
        xlabel: Optional[str] = "Dimension 1",
        ylabel: Optional[str] = "Dimension 2",
        title: Optional[str] = None,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        ymin: Optional[float] = None,
        ymax: Optional[float] = None,
        xpad: Optional[float] = 0.05,
        ypad: Optional[float] = 0.05,
        classes: Optional[Sequence[str]] = None,
        logx: bool = False,
        logy: bool = False,
        legend_order: Optional[list[str]] = None,
    ) -> Axes:
        """Draw the 2D embedding scatter plot.

        Parameters
        ----------
        xlabel : Optional[str], default "Dimension 1"
            X-axis label (e.g. ``"t-SNE 1"``).
        ylabel : Optional[str], default "Dimension 2"
            Y-axis label (e.g. ``"t-SNE 2"``).
        title : Optional[str], default None
            Axes title.
        xmin, xmax, ymin, ymax : Optional[float], default None
            Explicit axis limits.  When ``None`` the limits are derived
            automatically from the data with a small padding.
        xpad : Optional[float], default 0.05
            Fractional padding applied to the x-axis range.
        ypad : Optional[float], default 0.05
            Fractional padding applied to the y-axis range.
        classes : Optional[Sequence[str]], default None
            Subset and ordering of classes to draw.  Defaults to all classes
            in ``data_map`` order; an unknown name or a duplicate raises
            ``ValueError``.
        logx : bool, default False
            Use log scale on the x-axis.
        logy : bool, default False
            Use log scale on the y-axis.
        legend_order : Optional[List[str]], default None
            Custom legend ordering, as a list of class names (plus any
            labelled registered artist names to include).  Defaults to the
            drawn class order followed by labelled registered artists.

        Returns
        -------
        Axes
            The matplotlib axes containing the plot.
        """
        self.reset_metadata()

        ax = self.draw_frame(logx=logx, logy=logy)

        classes = self._resolve_selection(
            classes, list(self.data_map), "class"
        )

        handles: dict[str, Any] = {}
        for class_index, class_name in enumerate(classes):
            coords = self.data_map[class_name]

            # Optionally shuffle points so that no single class dominates the
            # foreground due to draw order.
            if self.get_target_config("shuffle_points", class_name):
                seed = self.get_target_config("shuffle_seed", class_name)
                rng = np.random.default_rng(seed + class_index)
                coords = coords[rng.permutation(coords.shape[0])]

            scatter_kw = self._resolve_scatter_styles(class_name, class_index)
            handles[class_name] = ax.scatter(
                coords[:, 0], coords[:, 1], **scatter_kw
            )

            if self.get_target_config("draw_density_contours", class_name):
                self._draw_density_contours(
                    ax, coords, scatter_kw["c"], class_name
                )

        # The drawn scatter artists are the legend handles, registered under
        # their class names (the display labels resolve on the artists), so
        # legend_order prunes and orders by class name.
        self.update_legend_handles(handles, ax=ax)

        # Axis configuration
        self.draw_axis_components(
            ax, xlabel=xlabel, ylabel=ylabel, title=title
        )

        self.set_axis_range(
            ax,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            xpad=xpad,
            ypad=ypad,
        )

        if not self.config["draw_spines"]:
            for spine in ax.spines.values():
                spine.set_visible(False)

        if self.config["draw_grid"]:
            grid_styles = self.get_target_styles("grid")
            ax.grid(True, **grid_styles)

        # Artists registered via add_point, add_annotation, etc. render
        # before the legend so a labelled one takes its legend entry.
        self.finalize()

        # Legend. The default order is the order the class handles were
        # registered above (the drawn `classes` order); a caller's
        # legend_order overrides it.
        if self.config["draw_legend"]:
            if legend_order is not None:
                self.legend_order = list(legend_order)
            self.draw_legend(ax)

        return ax
