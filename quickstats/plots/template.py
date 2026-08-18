from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import (
    Optional, Union, Any
)
from dataclasses import dataclass
import re
import math
from enum import Enum
from itertools import repeat
from contextlib import contextmanager

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import matplotlib.colors as mcolors
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.artist import Artist
from matplotlib.patches import Patch, Rectangle, Polygon, Ellipse
from matplotlib.lines import Line2D
from matplotlib.container import (
    Container,
    ErrorbarContainer,
    BarContainer
)
from matplotlib.image import AxesImage
from matplotlib.text import Text
from matplotlib.collections import (
    Collection,
    PolyCollection,
    LineCollection,
    PathCollection,
)
from matplotlib.ticker import (
    MaxNLocator,
    AutoLocator,
    AutoMinorLocator,
    ScalarFormatter,
    Formatter,
    LogFormatterSciNotation,
)
from matplotlib.legend_handler import (
    HandlerLineCollection,
    HandlerPathCollection,
    HandlerTuple,
    HandlerErrorbar,
)

from quickstats import DescriptiveEnum
from quickstats.core import mappings as mp
from quickstats.core.typing import is_indexable_sequence
from .colors import ColorType
from .settings import AXES_DOMAIN_FMT
from .core import AxisType
from . import template_styles

class TransformType(str, Enum):
    """Valid transform types for matplotlib coordinates."""
    FIGURE = "figure"
    AXIS = "axis"
    DATA = "data"

# Custom exceptions for better error handling
class PlottingError(Exception):
    """Base exception for plotting-related errors."""
    pass

class TransformError(PlottingError):
    """Exception raised for transform-related errors."""
    pass

class StyleError(PlottingError):
    """Exception raised for style-related errors."""
    pass

class ResultStatus(DescriptiveEnum):
    """
    Enumeration for different result statuses with descriptions and display texts.

    Attributes
    ----------
    value : int
        The enumeration value
    description : str
        Detailed description of the status
    display_text : str
        Short text for display purposes
    """

    FINAL = (0, "Finalised results", "")
    INT = (1, "Internal results", "Internal")
    WIP = (2, "Work in progress results", "Work in Progress")
    PRELIM = (3, "Preliminary results", "Preliminary")
    OPENDATA = (4, "Open data results", "Open Data")
    SIM = (5, "Simulation results", "Simulation")
    SIMINT = (6, "Simulation internal results", "Simulation Internal")
    SIMPRELIM = (7, "Simulation preliminary results", "Simulation Preliminary")

    def __new__(cls, value: int, description: str = "", display_text: str = "") -> ResultStatus:
        obj = object.__new__(cls)
        obj._value_ = value
        obj.description = description
        obj.display_text = display_text
        return obj

class NumericFormatter(ScalarFormatter):
    """
    Numeric formatter for matplotlib axis ticks.

    Displays small integers without decimal places while keeping
    scientific notation for large numbers.
    """

    def __call__(self, x: float, pos: Optional[int] = None) -> str:
        original_format = self.format
        if x.is_integer() and abs(x) < 1e3:
            self.format = re.sub(r"1\.\d+f", r"1.0f", self.format)
        result = super().__call__(x, pos)
        self.format = original_format
        return result


class LogNumericFormatter(LogFormatterSciNotation):
    """Log-scale tick formatter using scientific notation."""

    def __call__(self, x: float, pos: Optional[int] = None) -> str:
        """Format the log-scale tick value."""
        result = super().__call__(x, pos)
        # result = result.replace('10^{1}', '10').replace('10^{0}', '1')
        return result


class CustomHandlerLineCollection(HandlerLineCollection):
    """Enhanced handler for line collections in legends."""

    def create_artists(
        self,
        legend: Any,
        orig_handle: Any,
        xdescent: float,
        ydescent: float,
        width: float,
        height: float,
        fontsize: float,
        trans: transforms.Transform
    ) -> list[Line2D]:
        """Create artists for legend entries with improved centering."""
        artists = super().create_artists(
            legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
        )

        # Center lines in legend box
        for artist in artists:
            size = len(artist.get_ydata())
            artist.set_ydata([height / 2.0] * size)

        return artists


class CustomHandlerPathCollection(HandlerPathCollection):
    """Enhanced handler for path collections in legends."""

    def create_artists(
        self,
        legend: Any,
        orig_handle: Any,
        xdescent: float,
        ydescent: float,
        width: float,
        height: float,
        fontsize: float,
        trans: transforms.Transform
    ) -> list[Collection]:
        """Create artists for legend entries with improved centering."""
        artists = super().create_artists(
            legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
        )

        # Center markers in legend box
        for artist in artists:
            artist.set_offsets([(width / 2.0, height / 2.0)])

        return artists

class CustomHandlerTuple(HandlerTuple):

    def __init__(self, clip_to_patch: bool = True, **kwargs):
        super().__init__(**kwargs)
        self._clip_to_patch = clip_to_patch

    def create_artists(
        self,
        legend: Any,
        orig_handle: Any,
        xdescent: float,
        ydescent: float,
        width: float,
        height: float,
        fontsize: float,
        trans: transforms.Transform
    ) -> list[Collection]:

        artists = super().create_artists(
            legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
        )

        patch_artist = None
        line_artists = []
        for artist in artists:
            if isinstance(artist, Patch):
                patch_artist = artist
            if isinstance(artist, Line2D):
                line_artists.append(artist)

        if self._clip_to_patch:
            if patch_artist is not None:
                clip_path = patch_artist.get_path(), patch_artist.get_transform()
                for line in line_artists:
                    line.set_clip_path(*clip_path)
                    size = len(line.get_ydata())
                    line.set_ydata([height / 2.0 - ydescent] * size)

        return artists

class CustomHandlerErrorbar(HandlerErrorbar):
    """Errorbar legend handler whose tick spans track the legend handle size.

    matplotlib's default :class:`~matplotlib.legend_handler.HandlerErrorbar`
    uses fixed values for the error-bar tick size (``xerr_size``,
    ``yerr_size``), which can look disproportionately small (or large)
    whenever ``handlelength`` or ``handleheight`` is overridden in the
    legend styles. This subclass overrides
    :meth:`HandlerErrorbar.get_err_size` so that:

    * ``xerr_size`` defaults to ``legend.handlelength / 2``, half the
      legend handle's horizontal extent,
    * ``yerr_size`` defaults to ``legend.handleheight / 2``, half the
      legend handle's vertical extent.

    Either may be pinned to a fixed value by passing it to the
    constructor; only the unspecified one(s) scale dynamically.

    Parameters
    ----------
    xerr_size : float, optional
        Fixed x-direction tick size, in font-size units. When omitted
        (the default), it is computed from ``legend.handlelength`` at
        draw time.
    yerr_size : float, optional
        Fixed y-direction tick size, in font-size units. When omitted
        (the default), it is computed from ``legend.handleheight`` at
        draw time.
    **kwargs : Any
        Forwarded unchanged to the parent
        :class:`~matplotlib.legend_handler.HandlerErrorbar`, keeping
        the subclass usable across matplotlib versions that add or
        remove other constructor parameters
        (``marker_pad``, ``numpoints``, etc.).

    Notes
    -----
    Only the public extension point :meth:`get_err_size` is overridden;
    the parent's private attributes (``_xerr_size``, ``_yerr_size``) are
    never touched directly. When neither the user nor the legend can
    provide a size (e.g. ``legend.handlelength`` is ``None``), the
    parent's :meth:`get_err_size` value is used as-is, so the handler
    degrades gracefully to matplotlib's default behaviour.

    Examples
    --------
    Apply the handler to a single legend, with everything dynamic::

        from matplotlib.container import ErrorbarContainer
        from quickstats.plots.template import CustomHandlerErrorbar

        ax.legend(handler_map={ErrorbarContainer: CustomHandlerErrorbar()})

    Pin the x-tick size while letting the y-tick scale dynamically::

        ax.legend(
            handler_map={ErrorbarContainer: CustomHandlerErrorbar(xerr_size=0.8)},
        )
    """

    def __init__(
        self,
        xerr_size: Optional[float] = None,
        yerr_size: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        # Forward xerr_size / yerr_size to the parent only when the caller
        # supplied them explicitly. Anything left unspecified is filled in
        # dynamically inside ``get_err_size``; the parent's own defaults
        # for any other parameters are left untouched.
        forwarded: dict[str, Any] = dict(kwargs)
        if xerr_size is not None:
            forwarded["xerr_size"] = xerr_size
        if yerr_size is not None:
            forwarded["yerr_size"] = yerr_size
        super().__init__(**forwarded)
        self._user_xerr_size = xerr_size
        self._user_yerr_size = yerr_size

    def get_err_size(
        self,
        legend: Any,
        xdescent: float,
        ydescent: float,
        width: float,
        height: float,
        fontsize: float,
    ) -> tuple[float, float]:
        """Return ``(xerr_size, yerr_size)`` in pixels for one legend entry.

        Falls back to the parent implementation whenever a fixed
        override is in effect or the corresponding ``handlelength`` /
        ``handleheight`` attribute is unavailable on the legend.
        """
        xerr_size, yerr_size = super().get_err_size(
            legend, xdescent, ydescent, width, height, fontsize
        )
        if self._user_xerr_size is None:
            handlelength = getattr(legend, "handlelength", None)
            if handlelength is not None:
                xerr_size = handlelength / 2.0 * fontsize
        if self._user_yerr_size is None:
            handleheight = getattr(legend, "handleheight", None)
            if handleheight is not None:
                yerr_size = handleheight / 2.0 * fontsize
        return xerr_size, yerr_size

# Constants
CUSTOM_HANDLER_MAP = {
    LineCollection: CustomHandlerLineCollection(),
    PathCollection: CustomHandlerPathCollection(),
    tuple: CustomHandlerTuple(),
    ErrorbarContainer: CustomHandlerErrorbar()
}

AXIS_LOCATOR_MAP = {
    "auto": AutoLocator,
    "maxn": MaxNLocator
}

# Special text formatting patterns
SPECIAL_TEXT_PATTERNS = {
    r"\\bolditalic\{(.*?)\}": {"weight": "bold", "style": "italic"},
    r"\\italic\{(.*?)\}": {"style": "italic"},
    r"\\bold\{(.*?)\}": {"weight": "bold"},
}

SPECIAL_TEXT_REGEX = re.compile(
    "|".join(f"({pattern.replace('(', '').replace(')', '')})" for pattern in SPECIAL_TEXT_PATTERNS.keys())
)

def parse_transform(
    target: Optional[TransformType] = None,
    ax: Optional[Axes] = None
) -> Optional[transforms.Transform]:
    """Parse transform objects for coordinate system transformations."""
    try:
        if target == TransformType.FIGURE:
            fig = plt.gcf()
            if fig is None:
                raise TransformError("No current figure available")
            return fig.transFigure

        elif target == TransformType.AXIS:
            if ax is None:
                ax = plt.gca()
            if ax is None:
                raise TransformError("No current axes available")
            return ax.transAxes

        elif target == TransformType.DATA:
            if ax is None:
                ax = plt.gca()
            if ax is None:
                raise TransformError("No current axes available")
            return ax.transData

        elif target is None:
            return None

        raise TransformError(f"Invalid transform target: '{target}'")

    except Exception as e:
        raise TransformError(f"Failed to create transform: {str(e)}")


def create_transform(
    transform_x: Optional[TransformType] = TransformType.AXIS,
    transform_y: Optional[TransformType] = TransformType.AXIS,
    ax: Optional[Axes] = None
) -> transforms.Transform:
    """
    Create a blended transform from x and y components.

    Parameters
    ----------
    transform_x : TransformType
        Transform for x-axis
    transform_y : TransformType
        Transform for y-axis
    ax : Optional[Axes]
        Axes instance to use for transforms

    Returns
    -------
    transforms.Transform
        Blended transform object
    """
    return transforms.blended_transform_factory(
        parse_transform(transform_x, ax),
        parse_transform(transform_y, ax)
    )

@contextmanager
def change_axis(axis: Axes) -> None:
    """
    Context manager for temporarily changing the current axis.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        The axis to temporarily set as current
    """
    prev_axis = plt.gca()
    try:
        plt.sca(axis)
        yield
    finally:
        plt.sca(prev_axis)


def handle_has_label(handle: Artist) -> bool:
    """
    Check if an artist handle has a valid label.

    Parameters
    ----------
    handle : matplotlib.artist.Artist
        Artist to check for label

    Returns
    -------
    bool
        True if handle has a valid label
    """
    try:
        label = handle.get_label()
        return bool(label and not label.startswith('_'))
    except AttributeError:
        return False


def suggest_markersize(nbins: int) -> float:
    """
    Calculate suggested marker size based on number of bins.

    Parameters
    ----------
    nbins : int
        Number of bins

    Returns
    -------
    float
        Suggested marker size
    """
    BIN_MAX = 200
    BIN_MIN = 40
    SIZE_MAX = 8
    SIZE_MIN = 2

    if nbins <= BIN_MIN:
        return SIZE_MAX

    if nbins <= BIN_MAX:
        slope = (SIZE_MIN - SIZE_MAX) / (BIN_MAX - BIN_MIN)
        return slope * (nbins - BIN_MIN) + SIZE_MAX

    return SIZE_MIN


def get_text_extents_inches(
    texts: Iterable[Text],
    figure: Optional[Figure] = None,
) -> np.ndarray:
    """Measure the rendered size of texts, in inches.

    Parameters
    ----------
    texts : iterable of matplotlib.text.Text
        Texts to measure. Empty ones are skipped.
    figure : matplotlib.figure.Figure, optional
        Figure to render with. Defaults to the first text's figure.

    Returns
    -------
    numpy.ndarray
        Shape ``(n, 2)`` of ``(width, height)`` pairs in inches, one per
        non-empty text, in the order given. Empty when nothing to measure.

    Examples
    --------
    >>> widest = get_text_extents_inches(ax.get_yticklabels())[:, 0].max()
    """
    texts = [text for text in texts if text.get_text()]
    if not texts:
        return np.empty((0, 2))
    figure = figure if figure is not None else texts[0].figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    extents = np.array([
        [(box := text.get_window_extent(renderer)).width, box.height]
        for text in texts
    ])
    return extents / figure.dpi


def set_axes_size_inches(
    ax: Axes,
    width: Optional[float] = None,
    height: Optional[float] = None,
    grow_only: bool = False,
) -> None:
    """Resize the figure so the axes measures the given size in inches.

    The four margins are preserved in inches rather than as fractions, so
    repeated calls compose.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to resize. Its figure is resized with it.
    width, height : float, optional
        Target axes size in inches. ``None`` leaves that dimension alone.
    grow_only : bool, default False
        Ignore a target smaller than the current size.

    Examples
    --------
    >>> set_axes_size_inches(ax, height=0.35 * n_rows, grow_only=True)
    """
    figure = ax.figure
    figure.canvas.draw_idle()
    fig_w, fig_h = figure.get_size_inches()
    bbox = ax.get_position()
    current = np.array([bbox.width * fig_w, bbox.height * fig_h])
    wanted = np.array([
        current[0] if width is None else float(width),
        current[1] if height is None else float(height),
    ])
    if grow_only:
        wanted = np.maximum(wanted, current)
    if np.allclose(wanted, current) or np.any(wanted <= 0):
        return

    origin = np.array([bbox.x0 * fig_w, bbox.y0 * fig_h])
    far_margin = np.array([fig_w, fig_h]) - origin - current
    new_fig = origin + wanted + far_margin
    figure.set_size_inches(*new_fig)
    ax.set_position([*(origin / new_fig), *(wanted / new_fig)])


def set_axes_left_margin_inches(
    ax: Axes,
    margin: float,
    min_width: float = 1.0,
) -> None:
    """Move the axes' left edge, keeping the figure size and right margin.

    The margin is bounded so at least `min_width` inches of axes survive,
    the width left over depending also on the right margin.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to reposition.
    margin : float
        Target left margin in inches, measured from the figure edge.
    min_width : float, default 1.0
        Inches of axes width to preserve.

    Examples
    --------
    >>> set_axes_left_margin_inches(ax, widest_label_in + 0.2)
    """
    figure = ax.figure
    fig_w = figure.get_size_inches()[0]
    bbox = ax.get_position()
    right_in = fig_w - (bbox.x0 + bbox.width) * fig_w
    margin = min(float(margin), fig_w - right_in - float(min_width))
    if margin <= 0:
        return
    ax.set_position([
        margin / fig_w,
        bbox.y0,
        (fig_w - margin - right_in) / fig_w,
        bbox.height,
    ])


def format_axis_ticks(
    ax: Axes,
    x_axis: bool = True,
    y_axis: bool = True,
    major_length: int = 16,
    minor_length: int = 8,
    spine_width: int = 2,
    major_width: int = 2,
    minor_width: int = 1,
    direction: str = "in",
    label_bothsides: bool = False,
    tick_bothsides: bool = False,
    labelsize: Optional[int] = None,
    offsetlabelsize: Optional[int] = None,
    x_axis_styles: Optional[dict[str, Any]] = None,
    y_axis_styles: Optional[dict[str, Any]] = None,
    xtick_styles: Optional[dict[str, Any]] = None,
    ytick_styles: Optional[dict[str, Any]] = None,
) -> None:
    """Format axis ticks with comprehensive styling options."""
    if x_axis:
        _format_x_axis(
            ax, major_length, minor_length, major_width, minor_width,
            direction, label_bothsides, tick_bothsides, labelsize,
            x_axis_styles, xtick_styles
        )

    if y_axis:
        _format_y_axis(
            ax, major_length, minor_length, major_width, minor_width,
            direction, label_bothsides, tick_bothsides, labelsize,
            y_axis_styles, ytick_styles
        )

    # Format spines
    for spine in ax.spines.values():
        spine.set_linewidth(spine_width)

    _handle_offset_labels(ax, offsetlabelsize or labelsize)


def _format_x_axis(
    ax: Axes,
    major_length: int,
    minor_length: int,
    major_width: int,
    minor_width: int,
    direction: str,
    label_bothsides: bool,
    tick_bothsides: bool,
    labelsize: Optional[int],
    x_axis_styles: Optional[dict[str, Any]],
    xtick_styles: Optional[dict[str, Any]]
) -> None:
    """Helper function for formatting x-axis ticks."""
    if ax.get_xaxis().get_scale() != "log":
        ax.xaxis.set_minor_locator(AutoMinorLocator())

    x_styles = {
        "labelsize": labelsize,
        "labeltop": label_bothsides,
        "top": tick_bothsides,
        "bottom": True,
        "direction": direction,
    }

    x_axis_styles = mp.concat((x_axis_styles,), copy=True)
    if 'major_length' in x_axis_styles:
        major_length = x_axis_styles.pop('major_length')
    if 'minor_length' in x_axis_styles:
        minor_length = x_axis_styles.pop('minor_length')
    if 'major_width' in x_axis_styles:
        major_width = x_axis_styles.pop('major_width')
    if 'minor_width' in x_axis_styles:
        minor_width = x_axis_styles.pop('minor_width')

    if x_axis_styles:
        x_styles.update(x_axis_styles)

    ax.tick_params(axis="x", which="major",
                   **{**x_styles, 'length': major_length,
                      'width': major_width})
    ax.tick_params(axis="x", which="minor",
                   **{**x_styles, 'length': minor_length,
                      'width': minor_width})

    set_axis_tick_styles(ax.xaxis, xtick_styles)


def _format_y_axis(
    ax: Axes,
    major_length: int,
    minor_length: int,
    major_width: int,
    minor_width: int,
    direction: str,
    label_bothsides: bool,
    tick_bothsides: bool,
    labelsize: Optional[int],
    y_axis_styles: Optional[dict[str, Any]],
    ytick_styles: Optional[dict[str, Any]]
) -> None:
    """Helper function for formatting y-axis ticks."""
    if ax.get_yaxis().get_scale() != "log":
        ax.yaxis.set_minor_locator(AutoMinorLocator())

    y_styles = {
        "labelsize": labelsize,
        "labelleft": True,
        "left": True,
        "right": tick_bothsides,
        "direction": direction,
    }

    y_axis_styles = mp.concat((y_axis_styles,), copy=True)
    major_length = y_axis_styles.pop('major_length', major_length)
    minor_length = y_axis_styles.pop('minor_length', minor_length)
    major_width = y_axis_styles.pop('major_width', major_width)
    minor_width = y_axis_styles.pop('minor_width', minor_width)

    if y_axis_styles:
        y_styles.update(y_axis_styles)

    ax.tick_params(axis="y", which="major",
                   **{**y_styles, 'length': major_length,
                      'width': major_width})
    ax.tick_params(axis="y", which="minor",
                   **{**y_styles, 'length': minor_length,
                      'width': minor_width})

    set_axis_tick_styles(ax.yaxis, ytick_styles)


def _handle_offset_labels(ax: Axes, offsetlabelsize: Optional[int]) -> None:
    """Helper function for handling offset labels."""
    if offsetlabelsize is None:
        return

    for axis in (ax.xaxis, ax.yaxis):
        offset_text = axis.get_offset_text()
        if offset_text.get_text():
            offset_text.set_fontsize(offsetlabelsize)
            axis.labelpad += offset_text.get_fontsize()

    if (ax.xaxis.get_offset_text().get_text() or
        ax.yaxis.get_offset_text().get_text()):
        if not isinstance(plt.gca(), plt.Subplot):
            plt.tight_layout()


def set_axis_tick_styles(axis: Axis, styles: Optional[dict[str, Any]] = None) -> None:
    """
    Set advanced tick styles for an axis.

    Parameters
    ----------
    axis : matplotlib.axis.Axis
        The axis to style
    styles : Optional[Dict[str, Any]]
        Style specifications
    """
    if not styles:
        return

    try:
        _set_axis_formatter(axis, styles.get("format"))
        if axis.get_scale() != "log":
            _set_axis_locator(axis, styles)
    except Exception as e:
        raise StyleError(f"Failed to apply axis styles: {str(e)}")


def _set_axis_formatter(
    axis: Axis,
    fmt: Optional[Union[str, Formatter]]
) -> None:
    """Helper function to set axis formatter."""
    if fmt is None:
        return

    if isinstance(fmt, str):
        if fmt == "numeric":
            formatter = (
                LogNumericFormatter()
                if axis.get_scale() == "log"
                else NumericFormatter()
            )
        else:
            raise ValueError(f"Unsupported format string: '{fmt}'")
    elif isinstance(fmt, Formatter):
        formatter = fmt
    else:
        raise ValueError(f"Invalid formatter type: {type(fmt)}")

    axis.set_major_formatter(formatter)


def _set_axis_locator(axis: Axis, styles: dict[str, Any]) -> None:
    """Helper function to set axis locator."""
    locator_type = styles.get("locator", "").lower()
    if not locator_type:
        return

    new_locator_class = AXIS_LOCATOR_MAP.get(locator_type)
    if not new_locator_class:
        raise ValueError(f"Unknown locator type: {locator_type}")

    new_locator = new_locator_class()

    locator_params = {
        param: styles[param]
        for param in getattr(new_locator, "default_params", [])
        if param in styles
    }

    if locator_params:
        new_locator.set_params(**locator_params)

    axis.set_major_locator(new_locator)


def snap_axis_ticks(
    ax,
    axis: str = "x",
    *,
    snap_lower: bool = True,
    snap_upper: bool = True,
    hide_edge_marks: bool = True,
    snap_threshold: float = 0.5,
    hide_threshold: float = 0.1,
) -> None:
    """Polish axis edge ticks while respecting the installed major locator.

    Reads the major locator already on the axis (set either by
    matplotlib's default :class:`AutoLocator`, or by
    :func:`format_axis_ticks` from ``xtick_styles['locator']`` /
    ``ytick_styles['locator']`` through :func:`set_axis_tick_styles`)
    and uses *its* tick positions. Tick density, step preferences, and
    locator type therefore stay under the caller's control via the
    existing styles plumbing.

    Two thresholds shape the polish, both expressed as fractions of
    the locator's natural tick step:

    * ``snap_threshold`` controls **view-extension**: if a natural
      tick falls *just outside* a view edge, within
      ``step * snap_threshold`` of it, the view is extended outward to
      include that tick. If the outermost natural tick is farther out
      than that, the view is left alone (matplotlib will clip the
      out-of-view tick).
    * ``hide_threshold`` controls **mark hiding**: after any snap, the
      tick *mark* (not label) is hidden for any tick that lands within
      ``step * hide_threshold`` of a final view edge, inside or
      outside. This catches both the snap-to-edge case (distance ~ 0)
      and the "interior tick cramming the spine" case (a natural tick
      that fell, say, 2% of a step inside the view).

    Because the two thresholds are independent, view extension stays
    generous (often half a step) while edge-mark hiding stays
    conservative (only marks that visually sit on the spine corner
    are removed). Ticks that the locator places comfortably inside
    the view keep their marks.

    Log scales use the same algorithm in log space; ``step`` is then
    the median gap between consecutive ``log10`` tick positions
    (typically 1 for decades), and ``snap_threshold`` / ``hide_threshold``
    are fractions of that log step.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to operate on.
    axis : {'x', 'y'}, optional
        Which axis to polish. Default ``'x'``.
    snap_lower, snap_upper : bool, optional
        Whether to consider extending the lower / upper view limit
        outward. Pass ``False`` for any side where the caller pinned
        the limit to a value that must be honoured exactly. Default
        ``True`` on both sides.
    hide_edge_marks : bool, optional
        Whether to hide tick marks near the final view edges. Default
        ``True``.
    snap_threshold : float, optional
        View-extension threshold described above, as a fraction of the
        natural tick step. Default ``0.5``. Set to ``0`` to disable
        view extension while still allowing mark hiding.
    hide_threshold : float, optional
        Mark-hiding threshold described above, as a fraction of the
        natural tick step. Default ``0.1``. Set to ``0`` to hide marks
        only when a tick lies exactly on a view edge.

    Notes
    -----
    This function never modifies the orthogonal axis, never touches
    tick *styling* attributes (lengths, widths, directions, label
    sizes; those are :func:`format_axis_ticks`' responsibility), and
    never installs or replaces the major locator.
    """
    if axis == "x":
        ax_obj = ax.xaxis
        view_lo, view_hi = ax.get_xlim()
        scale = ax.get_xscale()
        set_lim = ax.set_xlim
        get_lim = ax.get_xlim
    elif axis == "y":
        ax_obj = ax.yaxis
        view_lo, view_hi = ax.get_ylim()
        scale = ax.get_yscale()
        set_lim = ax.set_ylim
        get_lim = ax.get_ylim
    else:
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")

    if view_hi <= view_lo:
        return

    locator = ax_obj.get_major_locator()
    natural_raw = locator.tick_values(view_lo, view_hi)
    if len(natural_raw) < 2:
        return

    is_log = (scale == "log")

    if is_log:
        if view_lo <= 0:
            return
        positive = sorted({float(t) for t in natural_raw if t > 0})
        if len(positive) < 2:
            return
        logs = [math.log10(t) for t in positive]
        step = float(np.median(np.diff(logs)))
        snap_dist = step * snap_threshold
        hide_dist = step * hide_threshold
        log_lo, log_hi = math.log10(view_lo), math.log10(view_hi)
        new_log_lo, new_log_hi = log_lo, log_hi
        if snap_lower:
            below = [lg for lg in logs if lg < log_lo]
            if below:
                outer = max(below)
                if log_lo - outer < snap_dist:
                    new_log_lo = outer
        if snap_upper:
            above = [lg for lg in logs if lg > log_hi]
            if above:
                outer = min(above)
                if outer - log_hi < snap_dist:
                    new_log_hi = outer
        if (new_log_lo, new_log_hi) != (log_lo, log_hi):
            set_lim(10 ** new_log_lo, 10 ** new_log_hi)
    else:
        ticks = sorted({float(t) for t in natural_raw})
        step = float(np.median(np.diff(ticks)))
        snap_dist = step * snap_threshold
        hide_dist = step * hide_threshold
        new_lo, new_hi = view_lo, view_hi
        if snap_lower:
            below = [t for t in ticks if t < view_lo]
            if below:
                outer = max(below)
                if view_lo - outer < snap_dist:
                    new_lo = outer
        if snap_upper:
            above = [t for t in ticks if t > view_hi]
            if above:
                outer = min(above)
                if outer - view_hi < snap_dist:
                    new_hi = outer
        if (new_lo, new_hi) != (view_lo, view_hi):
            set_lim(new_lo, new_hi)

    if hide_edge_marks:
        # Force tick computation so ``get_major_ticks`` reflects the
        # current locator and (possibly updated) view limits.
        ax.figure.canvas.draw_idle()
        final_lo, final_hi = get_lim()
        for tick in ax_obj.get_major_ticks():
            loc = tick.get_loc()
            if is_log and loc > 0:
                dist_lo = abs(math.log10(loc) - math.log10(final_lo))
                dist_hi = abs(math.log10(loc) - math.log10(final_hi))
            else:
                dist_lo = abs(loc - final_lo)
                dist_hi = abs(loc - final_hi)
            at_lower = snap_lower and dist_lo < hide_dist
            at_upper = snap_upper and dist_hi < hide_dist
            if at_lower or at_upper:
                tick.tick1line.set_visible(False)
                tick.tick2line.set_visible(False)


def multirow_frame(
    nrows: int = 1,
    domains: Optional[Sequence[str]] = None,
    sharex: bool = True,
    logxs: Union[bool, list[bool]] = False,
    logys: Union[bool, list[bool]] = False,
    main_styles: Optional[Union[dict[str, Any], str]] = None,
    main_prop_cycle: Optional[list[str]] = None,
    styles_map: Optional[dict[str, Union[dict[str, Any], str]]] = None,
    prop_cycle_map: Optional[dict[str, list[str]]] = None,
    analysis_label_options: Optional[Union[dict[str, Any], str]] = None,
    figure_index: Optional[int] = None
) -> tuple[Figure, Any]:
    """
    Create a figure with multi-row frame.

    Parameters
    ----------
    nrows: int, default = 1
        Number of stacked axes.
    domains : Optional[Sequence[str]]
        Custom domain names for the axes, keying the per-axis entries of
        `styles_map` and `prop_cycle_map`; must name every axis. Defaults
        to the indexed axis domains.
        Number of rows (axes) in the figure frame.
    sharex: bool, default = True
        Share the x-axis for all rows.
    logxs : bool or list of bool, default = False
        Use logarithmic x-axis. Use list type for per-axis control.
    logys : bool or list of bool, default = False
        Use logarithmic y-axis.  Use list type for per-axis control.
    main_styles : Optional[Union[Dict[str, Any], str]]
        Main plot styles inherited by all frames.
    main_prop_cycle : Optional[List[str]]
        Main color cycle inherited by all frames.
    styles_map : Optional[Dict[str, Union[Dict[str, Any], str]]]
        Plot styles for individual frames. Axis specified by index in the form "axis_{index}"
    prop_cycle_map: Optional[Dict[str, List[str]]]
        Color cycle for individual frames. Axis specified by index in the form "axis_{index}"
    analysis_label_options : Optional[Union[Dict[str, Any], str]]
        Options for drawing analysis label
    figure_index : Optional[int]
        Figure number to use
    Returns
    -------
    Tuple[Figure, Array[Axes, ...]]
        Figure and the corresponding axes
    """
    if nrows <= 0:
        raise ValueError('`nrows` must be a positive integer')
    if domains is not None:
        domains = list(domains)
        if len(domains) != nrows:
            raise ValueError(
                f'`domains` must name every axis: got {len(domains)} '
                f'domain name(s) for {nrows} row(s)'
            )

    # Only the explicit figure_index path touches global pyplot state; on the
    # default path plt.subplots() below creates a fresh figure on its own. A
    # plt.clf() here would clear the caller's *current* figure, typically a
    # previously built plot instance's, for no benefit (subplots makes a new
    # figure regardless), silently blanking every plot but the last when several
    # are assembled before saving.
    if figure_index is not None and plt.fignum_exists(figure_index):
        # release the requested figure slot so it is recreated cleanly with
        # the current figure styles
        plt.close(figure_index)

    main_styles = template_styles.parse(main_styles)
    styles_map = styles_map or {}
    prop_cycle_map = prop_cycle_map or {}

    gridspec_kw = main_styles.get('gridspec')
    figure_styles = main_styles.get('figure', {})
    if figure_index is not None:
        figure_styles = {**figure_styles, 'num': figure_index}
    figure, axes = plt.subplots(
        nrows=nrows,
        ncols=1,
        gridspec_kw=gridspec_kw,
        sharex=sharex,
        **figure_styles
    )

    if nrows == 1:
        axes = np.array([axes])

    def set_axes_logscale(
        axis_type: AxisType,
        logscales: Union[bool, list[bool]] = None
    ) -> None:
        if isinstance(logscales, bool):
            logscales = [logscales] * nrows
        logscale_str = 'logxs' if axis_type == AxisType.XAXIS else 'logys'
        if not is_indexable_sequence(logscales):
            raise TypeError(f'`{logscale_str}` must be an indexable sequence')
        func_str = 'set_xscale' if axis_type == AxisType.XAXIS else 'set_yscale'
        for axis, logscale in zip(axes, logscales):
            if logscale:
                getattr(axis, func_str)("log")

    set_axes_logscale(AxisType.XAXIS, logxs)
    set_axes_logscale(AxisType.YAXIS, logys)

    for index, axis in enumerate(axes):
        if domains is not None:
            domain = domains[index]
        else:
            domain = AXES_DOMAIN_FMT.format(index=index)
        domain_styles = styles_map.get(domain, {})
        ax_styles = mp.concat((main_styles.get("axis"), domain_styles.get("axis")), copy=True)
        xtick_styles = mp.concat((main_styles.get("xtick"), domain_styles.get("xtick")), copy=True)
        ytick_styles = mp.concat((main_styles.get("ytick"), domain_styles.get("ytick")), copy=True)
        if (index != nrows - 1) and sharex:
            ax_styles.setdefault("x_axis_styles", {})
            ax_styles["x_axis_styles"].setdefault("labelbottom", False)
        format_axis_ticks(
            axis,
            x_axis=True,
            y_axis=True,
            xtick_styles=xtick_styles,
            ytick_styles=ytick_styles,
            **ax_styles
        )
        domain_prop_cycle = prop_cycle_map.get(domain, main_prop_cycle)
        if domain_prop_cycle is not None:
            axis.set_prop_cycle(domain_prop_cycle)

    if analysis_label_options is not None:
        # the frame's text styles seed text_options, with the caller's own
        # text_options merged over them; assigned on a copy so the caller's
        # dict cannot collide with the text_options keyword
        options = dict(analysis_label_options)
        options['text_options'] = mp.concat(
            (main_styles.get("text"), options.get('text_options')), copy=True)
        draw_analysis_label(axes[0], **options)

    if nrows == 1:
        return figure, axes[0]
    return figure, axes

def single_frame(
    logx: bool = False,
    logy: bool = False,
    styles: Optional[Union[dict[str, Any], str]] = None,
    analysis_label_options: Optional[Union[dict[str, Any], str]] = None,
    prop_cycle: Optional[list[str]] = None,
    figure_index: Optional[int] = None,
) -> tuple[Figure, Axes]:
    """
    Create a single plot frame.

    Parameters
    ----------
    logx : bool
        Use logarithmic x-axis
    logy : bool
        Use logarithmic y-axis
    styles : Optional[Union[Dict[str, Any], str]]
        Plot styles
    analysis_label_options : Optional[Union[Dict[str, Any], str]]
        Options for analysis label
    prop_cycle : Optional[List[str]]
        Color cycle
    figure_index : Optional[int]
        Figure number to use

    Returns
    -------
    Tuple[Figure, Axes]:
        The figure and axis created.
    """

    return multirow_frame(
        nrows=1,
        logxs=logx,
        logys=logy,
        main_styles=styles,
        main_prop_cycle=prop_cycle,
        analysis_label_options=analysis_label_options,
        figure_index=figure_index
    )

def ratio_frame(
    logx: bool = False,
    logy: bool = False,
    logy_lower: Optional[bool] = None,
    styles: Optional[Union[dict[str, Any], str]] = None,
    styles_lower: Optional[Union[dict[str, Any], str]] = None,
    analysis_label_options: Optional[Union[dict[str, Any], str]] = None,
    prop_cycle: Optional[list[str]] = None,
    prop_cycle_lower: Optional[list[str]] = None,
    figure_index: Optional[int] = None,
) -> tuple[Axes, Any]:
    """
    Create a ratio plot frame with shared x-axis.

    Parameters
    ----------
    logx : bool
        Use logarithmic x-axis
    logy : bool
        Use logarithmic y-axis for main plot
    logy_lower : Optional[bool]
        Use logarithmic y-axis for ratio plot
    styles : Optional[Union[Dict[str, Any], str]]
        Plot styles
    styles_lower : Optional[Union[Dict[str, Any], str]]
        Plot styles for the ratio plot
    analysis_label_options : Optional[Union[Dict[str, Any], str]]
        Options for analysis label
    prop_cycle : Optional[List[str]]
        Color cycle for main plot
    prop_cycle_lower : Optional[List[str]]
        Color cycle for ratio plot
    figure_index : Optional[int]
        Figure number to use

    Returns
    -------
    Tuple[Axes, Axes]
        Main plot axes and ratio plot axes
    """
    if logy_lower is None:
        logy_lower = logy
    logys = (logy, logy_lower)
    ratio_axis_domain = AXES_DOMAIN_FMT.format(index=1)
    if styles_lower is not None:
        styles_map = {
            ratio_axis_domain: styles_lower
        }
    else:
        styles_map = None
    if prop_cycle_lower is not None:
        prop_cycle_map = {
            ratio_axis_domain: prop_cycle_lower
        }
    else:
        prop_cycle_map = None
    if styles is None:
        styles = {}
    styles = mp.concat((styles, {"gridspec": dict(styles.get("ratio_frame", {}))}),
                       copy=True)
    return multirow_frame(
        nrows=2,
        sharex=True,
        logxs=logx,
        logys=logys,
        main_styles=styles,
        main_prop_cycle=prop_cycle,
        styles_map=styles_map,
        prop_cycle_map=prop_cycle_map,
        analysis_label_options=analysis_label_options,
        figure_index=figure_index
    )

@dataclass
class AnalysisLabelConfig:
    """Configuration for analysis labels."""
    loc: tuple[float, float] = (0.05, 0.95)
    fontsize: float = 25
    status: Union[str, ResultStatus] = "int"
    energy: Optional[str] = None
    lumi: Optional[str] = None
    colab: Optional[str] = "ATLAS"
    main_text: Optional[str] = None
    extra_text: Optional[str] = None
    dy: float = 0.02
    dy_main: float = 0.01
    transform_x: TransformType = "axis"
    transform_y: TransformType = "axis"
    vertical_align: str = "top"
    horizontal_align: str = "left"
    text_options: Optional[dict[str, Any]] = None


def draw_analysis_label(
    axis: Axes,
    **kwargs: Any
) -> None:
    """
    Draw analysis label with comprehensive options.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        The axes to draw on
    **kwargs : Any
        Configuration options (see AnalysisLabelConfig)
    """
    config = AnalysisLabelConfig(**kwargs)

    try:
        status_text = ResultStatus.parse(config.status).display_text
    except (ValueError, AttributeError):
        status_text = str(config.status)

    with change_axis(axis):
        x_pos, y_pos = config.loc

        # Draw main texts
        y_pos = _draw_main_texts(
            axis,
            x_pos,
            y_pos,
            config.main_text,
            config.colab,
            status_text,
            config
        )

        # Draw additional texts
        _draw_additional_texts(
            axis,
            x_pos,
            y_pos,
            config.energy,
            config.lumi,
            config.extra_text,
            config
        )


def _draw_main_texts(
    axis: Axes,
    x_pos: float,
    y_pos: float,
    main_text: Optional[str],
    colab: Optional[str],
    status_text: str,
    config: AnalysisLabelConfig
) -> float:
    """Helper function to draw main texts of analysis label."""
    main_texts = []

    if main_text:
        main_texts.extend(main_text.split("//"))

    if colab:
        colab_text = r"\bolditalic{" + colab + "}  " + status_text
        main_texts.append(colab_text)

    current_y = y_pos
    for text in main_texts:
        _, _, current_y, _ = draw_text(
            axis,
            x_pos,
            current_y,
            text,
            fontsize=config.fontsize,
            transform_x=config.transform_x,
            transform_y=config.transform_y,
            horizontalalignment=config.horizontal_align,
            verticalalignment=config.vertical_align
        )
        current_y -= config.dy_main

    return current_y

def _draw_additional_texts(
    axis: Axes,
    x_pos: float,
    y_pos: float,
    energy: Optional[str],
    lumi: Optional[str],
    extra_text: Optional[str],
    config: AnalysisLabelConfig
) -> None:
    """Helper function to draw additional texts of analysis label."""
    texts = []

    # Combine energy and luminosity
    elumi_parts = []
    if energy:
        elumi_parts.append(r"$\sqrt{s} = $" + energy)
    if lumi:
        elumi_parts.append(lumi)

    if elumi_parts:
        texts.append(", ".join(elumi_parts))

    # Add extra text
    if extra_text:
        texts.extend(extra_text.split("//"))

    # Draw all texts
    text_options = config.text_options or {}
    current_y = y_pos

    for text in texts:
        _, _, current_y, _ = draw_text(
            axis,
            x_pos,
            current_y - config.dy,
            text,
            **text_options
        )
        current_y -= config.dy


def draw_text(
    axis: Axes,
    x: float,
    y: float,
    text_str: str,
    transform_x: TransformType = "axis",
    transform_y: TransformType = "axis",
    **styles: Any
) -> tuple[float, float, float, float]:
    """
    Draw formatted text with special styles.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        The axes to draw on
    x : float
        X-coordinate
    y : float
        Y-coordinate
    text_str : str
        Text to draw
    transform_x : TransformType
        X-coordinate transform
    transform_y : TransformType
        Y-coordinate transform
    **styles : Any
        Additional text styles

    Returns
    -------
    Tuple[float, float, float, float]
        Text dimensions (xmin, xmax, ymin, ymax)
    """
    with change_axis(axis):
        transform = create_transform(transform_x, transform_y)
        components = SPECIAL_TEXT_REGEX.split(text_str)
        current_x = x
        xmin = None
        ymin = y
        ymax = y

        for component in components:
            if not component:
                continue

            text = None
            if SPECIAL_TEXT_REGEX.match(component):
                for pattern, font_styles in SPECIAL_TEXT_PATTERNS.items():
                    match = re.match(pattern, component)
                    if match:
                        call_styles = {**styles, 'transform': transform,
                                       **font_styles}
                        text = axis.text(
                            current_x,
                            y,
                            match.group(1),
                            **call_styles
                        )
                        break
            else:
                call_styles = {**styles, 'transform': transform}
                text = axis.text(
                    current_x,
                    y,
                    component,
                    **call_styles
                )

            if text is not None:
                xmin_, current_x, ymin, ymax = get_artist_dimension(text)
            if xmin is None:
                xmin = xmin_

        return xmin, current_x, ymin, ymax


def draw_multiline_text(
    axis: Axes,
    x: float,
    y: float,
    text: str,
    dy: float = 0.01,
    transform_x: TransformType = "axis",
    transform_y: TransformType = "axis",
    **styles: Any
) -> None:
    """Draw multi-line text with special formatting."""

    current_y = y
    lines = re.split("//|\n", text)
    for line in lines:
        _, _, current_y, _ = draw_text(
            axis,
            x,
            current_y,
            line.strip(),
            transform_x=transform_x,
            transform_y=transform_y,
            **styles
        )
        current_y -= dy
        transform_x = transform_y = "axis"


def centralize_axis(
    ax: Axes,
    which: Literal["x", "y"] = "y",
    ref_value: float = 0,
    padding: float = 0.1
) -> None:
    """
    Centralize an axis around a reference value with padding.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to modify
    which : Literal["x", "y"]
        Which axis to centralize
    ref_value : float
        Reference value to center around
    padding : float
        Padding fraction
    """
    if which not in {"x", "y"}:
        raise ValueError('Axis must be either "x" or "y"')

    get_scale = ax.get_xscale if which == "x" else ax.get_yscale
    get_lim = ax.get_xlim if which == "x" else ax.get_ylim
    set_lim = ax.set_xlim if which == "x" else ax.set_ylim

    if get_scale() == "log":
        raise ValueError("Cannot centralize logarithmic axis")

    if not (0 <= padding < 1):
        raise ValueError("Padding must be between 0 and 1")

    lim = get_lim()
    delta = max(abs(ref_value - lim[0]), abs(lim[1] - ref_value))
    pad = (lim[1] - lim[0]) * padding if padding else 0.0
    new_lim = (ref_value - delta - pad, ref_value + delta + pad)
    set_lim(*new_lim)

def get_artist_dimension(
    artist: Artist,
    transform: TransformType = 'axis'
) -> tuple[float, float, float, float]:
    """
    Get dimensions of an artist's bounding box.

    Parameters
    ----------
    artist : matplotlib.artist.Artist
        The artist to measure
    transform : TransformType
        Coordinate transform for dimensions

    Returns
    -------
    Tuple[float, float, float, float]
        Dimensions (xmin, xmax, ymin, ymax)
    """

    axis = artist.axes or plt.gca()
    artist.figure.canvas.draw()

    bbox = artist.get_window_extent()

    if transform is not None:
        transform_obj = parse_transform(transform, ax=axis)
        if transform_obj is not None:
            bbox = bbox.transformed(transform_obj.inverted())

    return bbox.xmin, bbox.xmax, bbox.ymin, bbox.ymax


def draw_hatches(
    axis: Axes,
    ymax: float,
    height: float = 1.0,
    **styles: Any
) -> None:
    """
    Draw hatched pattern on axis.

    Parameters
    ----------
    axis : matplotlib.axes.Axes
        The axes to draw on
    ymax : float
        Maximum y-value
    height : float
        Height of hatch pattern
    **styles : Any
        Additional style options
    """

    y_values = np.arange(0, ymax, 2) * height - height / 2
    styles = dict(styles)
    styles.setdefault('zorder', -1)
    styles.setdefault(
        'transform', create_transform(transform_x="axis", transform_y="data")
    )
    for y in y_values:
        axis.add_patch(Rectangle((0, y), 1, height, **styles))


def is_transparent_color(color: Optional[ColorType]) -> bool:
    """
    Check if a color is transparent.

    Parameters
    ----------
    color : Optional[ColorType]
        Color to check

    Returns
    -------
    bool
        True if color is transparent
    """
    if color is None:
        raise ValueError("Color cannot be None")

    try:
        rgba = mcolors.to_rgba(color)
        return rgba[3] == 0
    except ValueError as e:
        raise ValueError(f"Invalid color format: {color}") from e


def get_artist_colors(
    artist: Artist,
    index: int = 0
) -> dict[str, Optional[ColorType]]:
    """
    Get color properties of an artist.

    Parameters
    ----------
    artist : matplotlib.artist.Artist
        The artist to analyze
    index : int
        Index for collections

    Returns
    -------
    Dict[str, Optional[ColorType]]
        Color properties
    """

    colors: dict[str, Optional[ColorType]] = {}

    if isinstance(artist, ErrorbarContainer):
        colors["color"] = artist[0].get_color()
        if artist.has_yerr:
            colors["ecolor"] = artist[2][0].get_color()
        elif artist.has_xerr:
            colors["ecolor"] = artist[1][0].get_color()
        return colors

    if isinstance(artist, Container):
        children = artist.get_children()
        if not children:
            raise IndexError("Artist has no children")
        if index >= len(children):
            raise IndexError("Index out of bounds")
        artist = children[index]

    if not isinstance(artist, Artist):
        raise TypeError("Invalid artist type")

    if isinstance(artist, Collection):
        facecolors = artist.get_facecolor()
        edgecolors = artist.get_edgecolor()
        colors["facecolor"] = (
            facecolors[index] if len(facecolors) > index else None
        )
        colors["edgecolor"] = (
            edgecolors[index] if len(edgecolors) > index else None
        )
        if hasattr(artist, 'get_color'):
            colors_ = artist.get_color()
            colors["color"] = (
                colors_[index] if len(colors_) > index else None
            )
    elif isinstance(artist, Line2D):
        colors.update({
            "color": artist.get_color(),
            "markerfacecolor": artist.get_markerfacecolor(),
            "markeredgecolor": artist.get_markeredgecolor()
        })

    elif isinstance(artist, Patch):
        colors.update({
            "facecolor": artist.get_facecolor(),
            "edgecolor": artist.get_edgecolor()
        })

    elif isinstance(artist, AxesImage):
        colors["cmap"] = artist.get_cmap()

    elif isinstance(artist, Text):
        colors["textcolor"] = artist.get_color()

    return colors


def convert_size(size_str: str) -> float:
    """
    Convert size string to float value.

    Parameters
    ----------
    size_str : str
        Size string (e.g., "50%", "0.5")

    Returns
    -------
    float
        Converted size value
    """
    try:
        if size_str.endswith('%'):
            return float(size_str.strip('%')) / 100
        return float(size_str)
    except ValueError as e:
        raise ValueError(f"Invalid size format: {size_str}") from e

def is_edgy_polygon(handle: Polygon) -> bool:
    """
    Check if a legend handle represents a polygon with only edges and no fill.

    Parameters
    ----------
    handle : matplotlib.patches.Polygon
        The legend handle to be checked

    Returns
    -------
    bool
        True if the handle is an edgy polygon (only edges, no fill)
    """
    if not isinstance(handle, Polygon):
        return False

    edgecolor = handle.get_edgecolor()
    if np.all(edgecolor == 0):
        return False

    return not handle.get_fill()

def is_valid_label(label: Optional[str]):
    return label and not label.startswith('_')

def resolve_handle_label(
    handle: Any
) -> tuple[Any, str]:
    """
    Resolve the artist handle and label for the legend.

    Parameters
    ----------
    handle : Any
        The artist handle

    Returns
    -------
    Tuple[Any, str]
        The resolved handle and its label
    """

    label = None
    if hasattr(handle, 'get_label'):
        label = handle.get_label()
    elif isinstance(handle, (list, tuple)):
        for handle_i in handle:
            _, label = resolve_handle_label(handle_i)
            if is_valid_label(label):
                break
    if not label:
        return handle, '_nolegend_'
    return handle, label

def remake_handles(
    handles: list[Any],
    polygon_to_line: bool = True,
    fill_border: bool = True,
    line2d_styles: Optional[dict[str, Any]] = None,
    border_styles: Optional[dict[str, Any]] = None,
) -> list[Any]:
    """
    Remake legend handles for better representation.

    Parameters
    ----------
    handles : List[Any]
        List of artist handles
    polygon_to_line : bool
        Convert polygon edges to lines in the legend
    fill_border : bool
        Add a border to filled patches in the legend
    line2d_styles : Optional[Dict[str, Any]]
        Styles for Line2D objects
    border_styles : Optional[Dict[str, Any]]
        Styles for border rectangles

    Returns
    -------
    List[Any]
        List of remade artist handles
    """

    new_handles = []
    for handle in handles:
        subhandles = handle if isinstance(handle, (list, tuple)) else [handle]
        new_subhandles = []
        for subhandle in subhandles:
            if polygon_to_line and is_edgy_polygon(subhandle):
                line_styles = line2d_styles or {}
                subhandle = Line2D(
                    [],
                    [],
                    color=subhandle.get_edgecolor(),
                    linestyle=subhandle.get_linestyle(),
                    label=subhandle.get_label(),
                    **line_styles
                )
            new_subhandles.append(subhandle)
            if fill_border and (
                isinstance(subhandle, (PolyCollection, BarContainer))
                or (isinstance(subhandle, Polygon) and subhandle.get_fill())
            ):
                border_style = dict(border_styles or {})
                border_style['facecolor'] = 'none'
                border_handle = Rectangle(
                    (0, 0),
                    1,
                    1,
                    **border_style
                )
                new_subhandles.append(border_handle)

        if isinstance(handle, Container):
            kwargs = {"label": handle.get_label()}
            if isinstance(handle, ErrorbarContainer):
                kwargs.update({
                    "has_xerr": handle.has_xerr,
                    "has_yerr": handle.has_yerr
                })
            new_handle = type(handle)(tuple(new_subhandles), **kwargs)
        else:
            new_handle = (
                new_subhandles[0]
                if len(new_subhandles) == 1
                else tuple(new_subhandles)
            )
        new_handles.append(new_handle)

    return new_handles


def isolate_contour_styles(
    styles: dict[str, Any]
) -> Iterator[dict[str, Any]]:
    """
    Convert contour or contourf keyword arguments to a list of styles for each level.

    Parameters
    ----------
    styles : Dict[str, Any]
        Dictionary of keyword arguments passed to contour or contourf

    Returns
    -------
    Iterator[Dict[str, Any]]
        Iterator of style dictionaries, one per contour level

    Raises
    ------
    ValueError
        If style sequences have inconsistent lengths
    """

    # Map input style names to matplotlib properties
    style_key_map = {
        "linestyles": "linestyle",
        "linewidths": "linewidth",
        "colors": "color",
        "alpha": "alpha",
    }

    # Extract relevant styles
    relevant_styles = {
        new_name: styles[old_name]
        for old_name, new_name in style_key_map.items()
        if old_name in styles
    }

    # Determine sizes
    sizes = []
    for style_value in relevant_styles.values():
        if isinstance(style_value, Sequence) and not isinstance(style_value, str):
            sizes.append(len(style_value))
        else:
            sizes.append(1)

    if not sizes:
        return repeat({})

    # Check for consistent sizes
    unique_sizes = np.unique([size for size in sizes if size != 1])
    if len(unique_sizes) > 1:
        raise ValueError("Contour styles have inconsistent sizes")

    # Get maximum size
    max_size = max(sizes)

    # Handle scalar case
    if max_size == 1:
        return repeat(relevant_styles)

    # Create style dictionaries for each level
    list_styles = []
    for i in range(max_size):
        level_styles = {
            key: value if sizes[idx] == 1 else value[i]
            for idx, (key, value) in enumerate(relevant_styles.items())
        }
        list_styles.append(level_styles)

    return list_styles

def get_axis_limits(
    ax: Axes,
    xmin: Optional[float] = None,
    xmax: Optional[float] = None,
    ymin: Optional[float] = None,
    ymax: Optional[float] = None,
    xpadlo: Optional[float] = None,
    xpadhi: Optional[float] = None,
    xpad: Optional[Union[float, tuple[float, float], list[float]]] = None,
    ypadlo: Optional[float] = None,
    ypadhi: Optional[float] = None,
    ypad: Optional[Union[float, tuple[float, float], list[float]]] = None,
) -> tuple[list[float], list[float]]:
    """
    Calculate new axis limits with optional padding.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to calculate limits for.
    xmin, xmax : Optional[float]
        X-axis limits.
    ymin, ymax : Optional[float]
        Y-axis limits.
    xpadlo : Optional[float]
        Lower x-padding fraction.
    xpadhi : Optional[float]
        Upper x-padding fraction.
    xpad : Optional[float or sequence of two floats]
        Symmetric x-padding fraction (if scalar) or a two-element sequence
        representing (lower, upper) x-padding. In the latter case, xpadlo and
        xpadhi must be None.
    ypadlo : Optional[float]
        Lower y-padding fraction.
    ypadhi : Optional[float]
        Upper y-padding fraction.
    ypad : Optional[float or sequence of two floats]
        Symmetric y-padding fraction (if scalar) or a two-element sequence
        representing (lower, upper) y-padding. In the latter case, ypadlo and
        ypadhi must be None.

    Returns
    -------
    Tuple[List[float], List[float]]
        New x and y limits.

    Raises
    ------
    ValueError
        If invalid padding values are provided.
    """
    # Start with current limits
    xlim = list(ax.get_xlim())
    ylim = list(ax.get_ylim())

    # ----- Process x-axis padding -----
    if xpad is not None:
        if isinstance(xpad, (list, tuple)):
            if len(xpad) != 2:
                raise ValueError("'xpad' must be a scalar or a sequence of length 2.")
            if xpadlo is not None or xpadhi is not None:
                raise ValueError("When 'xpad' is given as a sequence, 'xpadlo' and 'xpadhi' must be None.")
            xpadlo, xpadhi = xpad[0], xpad[1]
        else:
            if xpadhi is not None:
                raise ValueError("Cannot set both 'xpad' and 'xpadhi'.")
            xpadhi = xpad

    if xpadlo is not None or xpadhi is not None:
        xpad_lo = xpadlo or 0
        xpad_hi = xpadhi or 0

        if not (0 <= xpad_lo <= 1):
            raise ValueError("'xpadlo' must be between 0 and 1")
        if not (0 <= xpad_hi <= 1):
            raise ValueError("'xpadhi' must be between 0 and 1")

        # Handle logarithmic scale for x-axis
        if ax.get_xaxis().get_scale() == "log":
            if xlim[0] <= 0:
                raise ValueError("X minimum must be positive in log scale")
            new_xmin = xlim[1] / (xlim[1] / xlim[0]) ** (1 + xpad_lo)
            new_xmax = xlim[0] * (xlim[1] / xlim[0]) ** (1 + xpad_hi)
        else:
            # Linear scale: compute the range and then add padding.
            x_range = xlim[1] - xlim[0]
            new_xmin = xlim[0] - x_range * xpad_lo / (1 - xpad_lo - xpad_hi)
            new_xmax = xlim[1] + x_range * xpad_hi / (1 - xpad_lo - xpad_hi)

        # Apply the computed padding if nonzero.
        if xpad_lo:
            xlim[0] = new_xmin
        if xpad_hi:
            xlim[1] = new_xmax

    # ----- Process y-axis padding -----
    if ypad is not None:
        if isinstance(ypad, (list, tuple)):
            if len(ypad) != 2:
                raise ValueError("'ypad' must be a scalar or a sequence of length 2.")
            if ypadlo is not None or ypadhi is not None:
                raise ValueError("When 'ypad' is given as a sequence, 'ypadlo' and 'ypadhi' must be None.")
            ypadlo, ypadhi = ypad[0], ypad[1]
        else:
            if ypadhi is not None:
                raise ValueError("Cannot set both 'ypad' and 'ypadhi'.")
            ypadhi = ypad

    if ypadlo is not None or ypadhi is not None:
        ypad_lo = ypadlo or 0
        ypad_hi = ypadhi or 0

        if not (0 <= ypad_lo <= 1):
            raise ValueError("'ypadlo' must be between 0 and 1")
        if not (0 <= ypad_hi <= 1):
            raise ValueError("'ypadhi' must be between 0 and 1")

        # Handle logarithmic scale for y-axis
        if ax.get_yaxis().get_scale() == "log":
            if ylim[0] <= 0:
                raise ValueError("Y minimum must be positive in log scale")
            new_ymin = ylim[1] / (ylim[1] / ylim[0]) ** (1 + ypad_lo)
            new_ymax = ylim[0] * (ylim[1] / ylim[0]) ** (1 + ypad_hi)
        else:
            y_range = ylim[1] - ylim[0]
            new_ymin = ylim[0] - y_range * ypad_lo / (1 - ypad_lo - ypad_hi)
            new_ymax = ylim[1] + y_range * ypad_hi / (1 - ypad_lo - ypad_hi)

        if ypad_lo:
            ylim[0] = new_ymin
        if ypad_hi:
            ylim[1] = new_ymax

    # Finally, if explicit limits were provided, override the padded values.
    if xmin is not None:
        xlim[0] = xmin
    if xmax is not None:
        xlim[1] = xmax
    if ymin is not None:
        ylim[0] = ymin
    if ymax is not None:
        ylim[1] = ymax

    return xlim, ylim

def contour_to_shapes(
    contour: "QuadContourSet",
    alpha:float = 0.1
):
    from quickstats.core.modules import require_module
    require_module("alphashape")
    from alphashape import alphashape
    shapes = []
    for path in contour.get_paths():
        shape = alphashape(path.vertices, alpha)
        shapes.append(shape)
    return shapes

def ellipse_to_shape(
    ellipse_patch: "Ellipse",
    num_points: int = 1000
):
    from quickstats.core.modules import require_module
    require_module("shapely")
    from shapely.geometry import Polygon

    t = np.linspace(0, 2 * np.pi, num_points)

    # Ellipse parameters
    width, height = ellipse_patch.width, ellipse_patch.height
    angle_rad = np.deg2rad(ellipse_patch.angle)
    cx, cy = ellipse_patch.center

    # Parametric equation of ellipse before rotation
    x = (width / 2) * np.cos(t)
    y = (height / 2) * np.sin(t)

    # Rotation matrix
    R = np.array([
        [np.cos(angle_rad), -np.sin(angle_rad)],
        [np.sin(angle_rad),  np.cos(angle_rad)]
    ])

    # Apply rotation and translation
    points = np.column_stack((x, y)) @ R.T + np.array([cx, cy])

    return Polygon(points)
