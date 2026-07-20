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
from matplotlib.lines import Line2D

from quickstats.plots import AbstractPlot
from quickstats.plots.colors import ColorType, ColormapType


# Marker cycle so that even in greyscale the classes remain distinguishable.
_MARKER_CYCLE: list[str] = ["o", "s", "^", "D", "v", "P", "X", "p", "*", "h"]


class Embedding2DPlot(AbstractPlot):
    """Scatter-based visualization of 2D embeddings.

    Designed for visualizing the output of dimensionality-reduction methods
    (t-SNE, UMAP, PCA, …) where each class of events is represented as a
    separate scatter layer.

    Parameters
    ----------
    data_map : Dict[str, numpy.ndarray]
        Mapping of class labels to coordinate arrays.  Each value must be a
        NumPy array with shape ``(n_events, 2)``.
    color_map : Optional[Dict[str, ColorType]], default None
        Explicit per-class colour overrides.
    color_cycle : Optional[ColormapType], default None
        Colour cycle to use when ``color_map`` does not provide a colour for
        a given class.  Defaults to a colourblind-friendly palette.
    label_map : Optional[Dict[str, str]], default None
        Mapping from internal class names to display labels.
    styles : Optional[Dict[str, Any]], default None
        Global style overrides (merged with ``STYLES``).
    styles_map : Optional[Dict[str, Union[Dict[str, Any], str]]], default None
        Per-class style overrides keyed by class name.
    config : Optional[Dict[str, Any]], default None
        Configuration overrides (merged with ``CONFIG``).
    config_map : Optional[Dict[str, Dict[str, Any]]], default None
        Per-class configuration overrides.
    analysis_label_options : Optional[Union[str, Dict[str, Any]]], default None
        Options for analysis labels.
    figure_index : Optional[int], default None
        Index for the figure.
    verbosity : Union[int, str], default "INFO"
        Logging verbosity level.

    Attributes
    ----------
    COLOR_CYCLE : list[str]
        Default colourblind-friendly colour cycle.
    STYLES : Dict[str, Any]
        Default per-artist styles.
    CONFIG : Dict[str, Any]
        Default configuration (marker size, alpha, density contours, …).

    Examples
    --------
    >>> import numpy as np
    >>> rng = numpy.random.default_rng(42)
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
        "legend_marker_size_scale": 0.55,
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
        figure_index: Optional[int] = None,
        verbosity: Union[int, str] = "INFO",
    ) -> None:
        self._validate_data_map(data_map)
        self.data_map = data_map

        super().__init__(
            color_map=color_map,
            color_cycle=color_cycle,
            label_map=label_map,
            styles=styles,
            styles_map=styles_map,
            config=config,
            config_map=config_map,
            analysis_label_options=analysis_label_options,
            figure_index=figure_index,
            verbosity=verbosity,
        )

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

    # -- Legend helpers -------------------------------------------------------


    # -- Drawing helpers -----------------------------------------------------

    def _resolve_scatter_styles(
        self,
        class_name: str,
        class_index: int,
    ) -> dict[str, Any]:
        """Build the merged scatter keyword arguments for *class_name*.

        Merges the global ``scatter`` styles with any per-class overrides from
        ``styles_map[class_name]['scatter']``, then fills in colour and marker.

        Parameters
        ----------
        class_name : str
            The class name (key in ``data_map``).
        class_index : int
            The ordinal index of this class (used for marker cycling).

        Returns
        -------
        Dict[str, Any]
            Keyword arguments ready for ``ax.scatter()``.
        """
        styles = self.get_target_styles(
            artist="scatter", target=class_name
        )

        # Colour resolution: explicit color_map → color in per-class styles → cycle
        color = self.get_target_color(class_name)
        if color is None:
            color = styles.get("color") or styles.get("c")
        if color is None:
            color = self.get_next_color()
        styles["c"] = color
        # Remove the key "color" if present so matplotlib doesn't get both
        styles.pop("color", None)

        # Marker resolution
        if "marker" not in styles:
            if self.config.get("use_marker_cycle", False):
                markers = self.config.get("marker_cycle", _MARKER_CYCLE)
                styles["marker"] = markers[class_index % len(markers)]
            else:
                styles["marker"] = "o"

        return styles

    def _draw_density_contours(
        self,
        ax: Axes,
        coords: np.ndarray,
        color: Any,
        class_name: str,
    ) -> None:
        """Overlay KDE-based density contours for a single class.

        Parameters
        ----------
        ax : Axes
            Target axes.
        coords : numpy.ndarray
            Shape ``(N, 2)`` coordinate array.
        color : Any
            Colour specification for the contour lines.
        class_name : str
            The class name (used for per-class config lookup).
        """
        from scipy.stats import gaussian_kde

        n_points = coords.shape[0]
        if n_points < 10:
            self.stdout.warning(
                f"Skipping density contours for '{class_name}': "
                f"too few points ({n_points})"
            )
            return

        bandwidth = self.config.get("density_contour_bandwidth")
        try:
            kde = gaussian_kde(coords.T, bw_method=bandwidth)
        except np.linalg.LinAlgError:
            self.stdout.warning(
                f"KDE failed for '{class_name}' (singular covariance); "
                "skipping contours."
            )
            return

        n_grid = self.config.get("density_contour_grid_points", 100)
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

        n_levels = self.config.get("density_contour_levels", 5)
        contour_styles = self.get_target_styles(
            artist="contour", target=class_name
        )
        contour_styles.setdefault("colors", [color])
        # set levels on the copy so a user 'contour' styles entry with 'levels'
        # cannot collide with a splatted literal
        contour_styles.setdefault("levels", n_levels)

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
            in ``data_map`` order.
        logx : bool, default False
            Use log scale on the x-axis.
        logy : bool, default False
            Use log scale on the y-axis.
        legend_order : Optional[List[str]], default None
            Custom legend ordering.

        Returns
        -------
        Axes
            The matplotlib axes containing the plot.
        """
        self.reset_metadata()

        ax = self.draw_frame(logx=logx, logy=logy)

        if classes is None:
            classes = list(self.data_map.keys())

        draw_contours = self.config.get("draw_density_contours", False)
        shuffle = self.config.get("shuffle_points", True)
        seed = self.config.get("shuffle_seed", 42)

        # Track per-class scatter metadata for legend proxy construction.
        scatter_metadata: list[dict[str, Any]] = []

        for class_index, class_name in enumerate(classes):
            coords = self.data_map[class_name]

            # Optionally shuffle points so that no single class dominates the
            # foreground due to draw order.
            if shuffle:
                rng = np.random.default_rng(seed + class_index)
                order = rng.permutation(coords.shape[0])
                coords = coords[order]

            scatter_kw = self._resolve_scatter_styles(class_name, class_index)
            # assign label and z-order on the resolved copy and splat once: the
            # resolved styles already carry a 'label' when label_map maps this
            # class, so passing label= alongside **scatter_kw is a duplicate-kwarg
            # TypeError -- the crash on any real label_map
            scatter_kw["label"] = self.get_target_label(class_name) or class_name
            scatter_kw["zorder"] = 2 + class_index
            ax.scatter(coords[:, 0], coords[:, 1], **scatter_kw)
            scatter_metadata.append({
                "class_name": class_name,
                "label": scatter_kw["label"],
                "color": scatter_kw.get("c", scatter_kw.get("color")),
                "marker": scatter_kw.get("marker", "o"),
            })

            if draw_contours:
                color = scatter_kw.get("c", scatter_kw.get("color"))
                self._draw_density_contours(ax, coords, color, class_name)

        # Build Line2D proxy handles whose marker size is derived from the
        # legend font size so that they are always legible regardless of the
        # (usually tiny) scatter point size.
        legend_fontsize = self.styles.get("legend", {}).get("fontsize", 20)
        scale = self.config.get("legend_marker_size_scale", 0.55)
        legend_marker_size = legend_fontsize * scale

        legend_handles: dict[str, Line2D] = {}
        for meta in scatter_metadata:
            proxy = Line2D(
                [],
                [],
                label=meta["label"],
                color=meta["color"],
                marker=meta["marker"],
                linestyle="none",
                markersize=legend_marker_size,
            )
            legend_handles[meta["label"]] = proxy
        self.update_legend_handles(legend_handles, ax=ax)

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

        if not self.config.get("draw_spines", True):
            for spine in ax.spines.values():
                spine.set_visible(False)

        if self.config.get("draw_grid", False):
            grid_styles = self.get_target_styles(artist="grid")
            ax.grid(True, **grid_styles)

        # Legend. The default order is the order the class handles were
        # registered above (the drawn `classes` order); a caller's legend_order
        # overrides it. No get_default_legend_order hook is needed.
        if self.config.get("draw_legend", True):
            if legend_order is not None:
                self.legend_order = list(legend_order)
            self.draw_legend(ax)

        # Artists registered via add_point, add_annotation, etc.
        self.finalize()

        return ax
