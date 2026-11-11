"""
Figure layout in inches.

Matplotlib positions an axes as fractions of its figure, so growing a
margin or fixing an axes size means re-deriving every fraction by hand.
:class:`AxesLayout` works on one axes in inches instead: it measures
rendered artists, reads the margins, and adjusts the layout.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any, Literal

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Annotation, Text

try:
    from matplotlib.layout_engine import PlaceHolderLayoutEngine
    _PLACEHOLDER_ENGINE_TYPES = (PlaceHolderLayoutEngine,)
except ImportError:  # matplotlib before 3.6 has no layout engines
    _PLACEHOLDER_ENGINE_TYPES = ()

__all__ = ['AxesLayout']

Side = Literal['left', 'right', 'bottom', 'top']
HorizontalSide = Literal['left', 'right']

_SIDES = ('left', 'right', 'bottom', 'top')

# residual overflow below this many inches counts as fitted, both when
# deciding whether to grow and when verifying the growth achieved the fit
_FIT_TOLERANCE_IN = 1e-6


def _finite(value: Any, name: str) -> float:
    """`value` as a finite float, or a ValueError naming the argument."""
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f'{name} must be finite; got {value!r}')
    return value


class AxesLayout:
    """
    Inch-based layout control around one axes.

    :meth:`grow` and :meth:`fit` enlarge the figure, preserving the axes
    size and the untouched margins in inches; :meth:`set_margin` trades
    axes width for margin within a fixed figure, and
    :meth:`set_axes_size` sets the axes size itself. Artist measurements
    render the canvas first, so they reflect what a save would produce.

    The axes must be manually positioned on an ordinary figure. An axes
    whose position is re-derived at draw time — one on a subfigure or on
    a figure with a layout engine (constrained or tight layout), one
    with an axes locator, a fixed box aspect, or a fixed aspect ratio
    adjusted through its position box — is rejected. The requirements
    are checked at construction and again before every layout change,
    so an axes that becomes managed afterwards is refused too.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to lay out.

    Raises
    ------
    TypeError
        If the axes lives on a subfigure rather than an ordinary figure.
    ValueError
        If the figure has an active layout engine, or the axes has an
        axes locator, a fixed box aspect, or a box-adjusted fixed
        aspect ratio.

    Examples
    --------
    Grow the figure until the y tick labels fit, with a 6 pt pad::

        layout = AxesLayout(ax)
        layout.fit(ax.get_yticklabels(), side='left', pad=6 / 72)

    Fix the axes height at 0.35 inches per row, never shrinking::

        layout.set_axes_size(height=0.35 * n_rows, grow_only=True)
    """

    def __init__(self, ax: Axes) -> None:
        self._require_compatible(ax)
        self.ax = ax

    @staticmethod
    def _require_compatible(ax: Axes) -> None:
        """Refuse an axes whose position is re-derived at draw time: one
        on a subfigure or under an active layout engine, or managed by
        an axes locator or a fixed (box) aspect. Run at construction and
        before every layout change."""
        figure = ax.figure
        if not isinstance(figure, Figure):
            raise TypeError(
                'AxesLayout needs an axes on an ordinary figure; got one '
                f'on {type(figure).__name__}'
            )
        get_engine = getattr(figure, 'get_layout_engine', None)
        if get_engine is not None:
            engine = get_engine()
            # a placeholder engine (left behind by a one-shot tight_layout
            # call) executes nothing and is harmless
            if engine is not None and not isinstance(
                    engine, _PLACEHOLDER_ENGINE_TYPES):
                raise ValueError(
                    'AxesLayout adjusts manually positioned axes; the '
                    f'figure uses {type(engine).__name__}, which would '
                    're-position them. Create the figure without a layout '
                    'engine.'
                )
        elif (getattr(figure, 'get_tight_layout', lambda: False)()
                or getattr(figure, 'get_constrained_layout', lambda: False)()):
            raise ValueError(
                'AxesLayout adjusts manually positioned axes; the figure '
                'uses tight or constrained layout, which would re-position '
                'them. Create the figure without a layout mode.'
            )
        if ax.get_axes_locator() is not None:
            raise ValueError(
                'AxesLayout adjusts manually positioned axes; this axes '
                'has an axes locator that re-derives its position at draw '
                'time.'
            )
        if getattr(ax, 'get_box_aspect', lambda: None)() is not None:
            raise ValueError(
                'AxesLayout adjusts manually positioned axes; this axes '
                'keeps a fixed box aspect by re-deriving its position at '
                'draw time.'
            )
        if ax.get_aspect() != 'auto' and ax.get_adjustable() == 'box':
            raise ValueError(
                'AxesLayout adjusts manually positioned axes; this axes '
                'keeps a fixed aspect ratio by re-deriving its position '
                "box at draw time. Use adjustable='datalim' to keep the "
                'aspect through the data limits instead.'
            )

    @property
    def figure(self) -> Figure:
        """The figure the axes lives on."""
        return self.ax.figure

    def margins(self) -> dict[str, float]:
        """
        The four margins around the axes, in inches.

        Returns
        -------
        dict
            ``{'left', 'right', 'bottom', 'top'}`` mapped to the inches
            between each axes edge and the matching figure edge.
        """
        fig_w, fig_h = self.figure.get_size_inches()
        bbox = self.ax.get_position()
        return {
            'left': bbox.x0 * fig_w,
            'right': (1.0 - bbox.x1) * fig_w,
            'bottom': bbox.y0 * fig_h,
            'top': (1.0 - bbox.y1) * fig_h,
        }

    def _measurable(self, artists: Iterable[Artist]) -> list[Artist]:
        """The artists that draw something on this figure: visible ones,
        texts included only when non-empty. An artist belonging to
        another figure cannot be measured against this figure's origin
        and raises a ValueError."""
        artists = [
            artist for artist in artists
            if artist.get_visible()
            and not (isinstance(artist, Text) and not artist.get_text())
        ]
        for artist in artists:
            if artist.figure is not self.figure:
                raise ValueError(
                    f'cannot measure a {type(artist).__name__} belonging '
                    'to another figure'
                )
        return artists

    def extents(self, artists: Iterable[Artist]) -> np.ndarray:
        """
        The rendered bounding boxes of artists, in inches from the
        figure's lower-left corner.

        Parameters
        ----------
        artists : iterable of matplotlib artists
            What to measure; the artists must belong to this figure.
            Invisible artists and empty texts are skipped.

        Returns
        -------
        numpy.ndarray
            An ``(n, 4)`` array of ``(x0, y0, x1, y1)`` rows, empty when
            nothing measures.

        Raises
        ------
        ValueError
            If an artist belongs to another figure.
        """
        artists = self._measurable(artists)
        if not artists:
            return np.empty((0, 4))
        figure = self.figure
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        boxes = np.array([
            artist.get_window_extent(renderer).extents
            for artist in artists
        ])
        return boxes / figure.dpi

    def sizes(self, artists: Iterable[Artist]) -> np.ndarray:
        """The rendered ``(width, height)`` of artists, in inches, one
        row per measured artist, under the same rules as
        :meth:`extents`."""
        boxes = self.extents(artists)
        if not len(boxes):
            return np.empty((0, 2))
        return boxes[:, 2:] - boxes[:, :2]

    def grow(
        self,
        left: float = 0.0,
        right: float = 0.0,
        bottom: float = 0.0,
        top: float = 0.0,
        anchored: Iterable[Axes] = (),
    ) -> None:
        """
        Add inches to the given margins by enlarging the figure.

        The axes and the other margins keep their size in inches.

        Parameters
        ----------
        left, right, bottom, top : float, default 0.0
            Inches to add to each margin. A non-positive amount leaves
            that side alone, so the figure only ever grows.
        anchored : iterable of matplotlib.axes.Axes, optional
            Further axes that keep their position in inches while the
            figure grows — the laid-out axes always does, and every
            other axes keeps its figure fractions instead. An anchored
            axes may carry an axes locator: its stored (original) box
            is the one held in place, so a locator deriving from that
            box — a colorbar's — follows along.

        Raises
        ------
        ValueError
            If an amount is not finite, an anchored axes lives on
            another figure or is the laid-out axes itself, or the axes
            is no longer manually positioned (see the class
            description).
        """
        self._require_compatible(self.ax)
        amounts = {
            side: max(_finite(value, side), 0.0)
            for side, value in zip(_SIDES, (left, right, bottom, top))
        }
        anchored = list(anchored)
        for other in anchored:
            if other is self.ax:
                raise ValueError(
                    'the laid-out axes is always anchored; pass only '
                    'other axes'
                )
            if other.figure is not self.figure:
                raise ValueError(
                    'cannot anchor an axes living on another figure'
                )
        if not any(amounts.values()):
            return
        figure = self.figure
        fig_w, fig_h = figure.get_size_inches()
        bbox = self.ax.get_position()
        axes_w = bbox.width * fig_w
        axes_h = bbox.height * fig_h
        anchored_boxes = [
            (other, other.get_position(original=True).frozen())
            for other in anchored
        ]
        new_w = fig_w + amounts['left'] + amounts['right']
        new_h = fig_h + amounts['bottom'] + amounts['top']
        figure.set_size_inches(new_w, new_h)
        self.ax.set_position([
            (bbox.x0 * fig_w + amounts['left']) / new_w,
            (bbox.y0 * fig_h + amounts['bottom']) / new_h,
            axes_w / new_w,
            axes_h / new_h,
        ])
        for other, box in anchored_boxes:
            other.set_position([
                (box.x0 * fig_w + amounts['left']) / new_w,
                (box.y0 * fig_h + amounts['bottom']) / new_h,
                box.width * fig_w / new_w,
                box.height * fig_h / new_h,
            ])

    def fit(
        self,
        artists: Iterable[Artist],
        side: Side,
        pad: float = 0.0,
    ) -> float:
        """
        Grow the figure until the artists sit inside it on one side.

        Parameters
        ----------
        artists : iterable of matplotlib artists
            What must fit; invisible artists and empty texts are skipped.
            The artists must belong to this axes and be anchored to it
            (data or axes coordinates, tick labels, annotations): one
            owned elsewhere or positioned in the figure's own coordinates
            would not follow the axes when the figure grows, so it is
            rejected.
        side : {'left', 'right', 'bottom', 'top'}
            The figure edge the artists may not overflow.
        pad : float, default 0.0
            Clearance in inches kept between the artists and the edge.

        Raises
        ------
        ValueError
            If an artist could not follow the axes: one belonging to
            another figure or axes, anchored to the figure, or whose
            position turns out not to move with the axes. Also raised
            when the axes is no longer manually positioned (see the
            class description). Any error after the figure was touched
            restores the layout before propagating.

        Returns
        -------
        float
            The inches grown; 0.0 when everything already fits, so
            repeated calls change nothing.
        """
        self._require_compatible(self.ax)
        if side not in _SIDES:
            raise ValueError(
                f"side must be one of {', '.join(map(repr, _SIDES))}; "
                f"got {side!r}"
            )
        pad = _finite(pad, 'pad')
        artists = self._measurable(artists)
        for artist in artists:
            self._require_axes_anchored(artist)
        overflow = self._overflow(artists, side, pad)
        if overflow <= _FIT_TOLERANCE_IN:
            return 0.0
        # artists whose anchoring escapes the checks above (a lazily
        # resolved annotation, a custom transform) may not move with the
        # axes; verify the growth achieved the fit, or undo it
        with self._restoring_on_error():
            self.grow(**{side: overflow})
            if self._overflow(artists, side, pad) > _FIT_TOLERANCE_IN:
                raise ValueError(
                    'the artists did not stay with the axes when the '
                    'figure grew, so no growth can fit them; fit() '
                    'supports artists anchored to this axes (the layout '
                    'was restored)'
                )
        return overflow

    @contextmanager
    def _restoring_on_error(self) -> Iterator[None]:
        """Undo any figure-size and axes-position change if the wrapped
        block raises, restoring both position boxes and the in-layout
        flag (which set_position implicitly clears)."""
        figure = self.figure
        size = figure.get_size_inches().copy()
        active = self.ax.get_position(original=False).frozen()
        original = self.ax.get_position(original=True).frozen()
        in_layout = self.ax.get_in_layout()
        try:
            yield
        except Exception:
            figure.set_size_inches(*size)
            self.ax.set_position(original, which='original')
            self.ax.set_position(active, which='active')
            self.ax.set_in_layout(in_layout)
            raise

    def _overflow(
        self,
        artists: list[Artist],
        side: str,
        pad: float,
    ) -> float:
        """Inches by which the artists overflow the figure on a side."""
        boxes = self.extents(artists)
        if not len(boxes):
            return 0.0
        fig_w, fig_h = self.figure.get_size_inches()
        return {
            'left': pad - boxes[:, 0].min(),
            'right': boxes[:, 2].max() + pad - fig_w,
            'bottom': pad - boxes[:, 1].min(),
            'top': boxes[:, 3].max() + pad - fig_h,
        }[side]

    def _require_axes_anchored(self, artist: Artist) -> None:
        """Refuse an artist that cannot follow this axes when the figure
        grows: one owned by another axes, or anchored to the figure
        itself."""
        owner = getattr(artist, 'axes', None)
        if owner is not None and owner is not self.ax:
            raise ValueError(
                f'cannot fit a {type(artist).__name__} belonging to '
                'another axes'
            )
        figure_transform = self.figure.transFigure
        transform = artist.get_transform()
        figure_anchored = (
            transform is figure_transform
            or transform.contains_branch(figure_transform)
        )
        if not figure_anchored and isinstance(artist, Annotation):
            coords = artist.xycoords
            names = coords if isinstance(coords, tuple) else (coords,)
            figure_anchored = any(
                isinstance(name, str)
                and name.startswith(('figure', 'subfigure'))
                for name in names
            )
        if figure_anchored:
            raise ValueError(
                f'cannot fit a figure-anchored {type(artist).__name__}: '
                'fit() grows the figure, which such an artist follows, '
                'so it can never be brought inside. Anchor it to the '
                'axes instead.'
            )

    def set_margin(
        self,
        side: HorizontalSide,
        margin: float,
        min_axes: float = 1.0,
    ) -> None:
        """
        Move one axes edge to set that margin in inches, keeping the
        figure size and the opposite margin.

        Parameters
        ----------
        side : {'left', 'right'}
            The margin to set. Only the horizontal margins can be
            traded this way; use :meth:`grow` for the vertical sides.
        margin : float
            The wanted margin in inches. It is bounded so at least
            `min_axes` inches of axes survive; a bound at or below zero
            leaves the layout untouched.
        min_axes : float, default 1.0
            The narrowest the axes may become, in inches.

        Raises
        ------
        ValueError
            If `side` is vertical, `margin` is not finite, `min_axes` is
            not a positive finite number, or the axes is no longer
            manually positioned (see the class description).
        """
        self._require_compatible(self.ax)
        if side not in ('left', 'right'):
            raise ValueError(
                f"side must be 'left' or 'right'; got {side!r}"
            )
        margin = _finite(margin, 'margin')
        min_axes = _finite(min_axes, 'min_axes')
        if min_axes <= 0:
            raise ValueError(
                f'min_axes must be positive; got {min_axes!r}'
            )
        figure = self.figure
        fig_w = figure.get_size_inches()[0]
        bbox = self.ax.get_position()
        opposite = (
            (1.0 - bbox.x1) * fig_w if side == 'left' else bbox.x0 * fig_w
        )
        margin = min(margin, fig_w - opposite - min_axes)
        if margin <= 0:
            return
        left = margin if side == 'left' else opposite
        self.ax.set_position([
            left / fig_w,
            bbox.y0,
            (fig_w - margin - opposite) / fig_w,
            bbox.height,
        ])

    def set_axes_size(
        self,
        width: float | None = None,
        height: float | None = None,
        grow_only: bool = False,
    ) -> None:
        """
        Resize the figure so the axes measures the given size in inches.

        The four margins are preserved in inches rather than as
        fractions, so repeated calls compose.

        Parameters
        ----------
        width, height : float, optional
            The wanted axes dimensions in inches; ``None`` leaves a
            dimension alone.
        grow_only : bool, default False
            Ignore a target smaller than the current size.

        Raises
        ------
        ValueError
            If a given dimension is not finite, or the axes is no longer
            manually positioned (see the class description).
        """
        self._require_compatible(self.ax)
        figure = self.figure
        figure.canvas.draw_idle()
        fig_w, fig_h = figure.get_size_inches()
        bbox = self.ax.get_position()
        current = np.array([bbox.width * fig_w, bbox.height * fig_h])
        wanted = np.array([
            current[0] if width is None else _finite(width, 'width'),
            current[1] if height is None else _finite(height, 'height'),
        ])
        if grow_only:
            wanted = np.maximum(wanted, current)
        if np.allclose(wanted, current) or np.any(wanted <= 0):
            return
        origin = np.array([bbox.x0 * fig_w, bbox.y0 * fig_h])
        far_margin = np.array([fig_w, fig_h]) - origin - current
        new_fig = origin + wanted + far_margin
        figure.set_size_inches(*new_fig)
        self.ax.set_position([*(origin / new_fig), *(wanted / new_fig)])

    def fit_ticklabels(
        self,
        side: HorizontalSide,
        pad: float = 0.0,
        max_margin: float | None = None,
        min_axes: float = 1.0,
    ) -> float:
        """
        Make the y tick labels fit by widening one margin, growing the
        figure only when the margin alone cannot hold them.

        The margin first claims plotting area up to `max_margin`, keeping
        at least `min_axes` inches of axes; if the widest label still
        does not fit, the figure grows by the shortfall. Labels that
        already fit leave the layout untouched, so the margin never
        shrinks and repeated calls change nothing.

        Parameters
        ----------
        side : {'left', 'right'}
            The margin holding the labels.
        pad : float, default 0.0
            Clearance in inches kept on each side of the labels.
        max_margin : float, optional
            The widest the margin may claim from the plotting area, in
            inches; beyond it the figure grows instead. ``None`` puts no
            bound on the claim (the `min_axes` floor still applies).
        min_axes : float, default 1.0
            The narrowest the axes may become, in inches.

        Raises
        ------
        ValueError
            If `side` is vertical, an amount is not finite, `min_axes`
            is not positive, or the axes is no longer manually
            positioned (see the class description).

        Returns
        -------
        float
            The inches the figure grew; 0.0 when the margin sufficed.
        """
        self._require_compatible(self.ax)
        if side not in ('left', 'right'):
            raise ValueError(
                f"side must be 'left' or 'right'; got {side!r}"
            )
        pad = _finite(pad, 'pad')
        if max_margin is not None:
            max_margin = _finite(max_margin, 'max_margin')
        sizes = self.sizes(self.ax.get_yticklabels())
        if not len(sizes):
            return 0.0
        needed = sizes[:, 0].max() + 2 * pad
        if needed <= self.margins()[side]:
            return 0.0
        wanted = needed if max_margin is None else min(
            needed, max(max_margin, 0.0))
        if wanted > self.margins()[side]:
            self.set_margin(side, wanted, min_axes=min_axes)
        shortfall = needed - self.margins()[side]
        if shortfall > 0:
            self.grow(**{side: shortfall})
            return shortfall
        return 0.0

    def set_row_height(
        self,
        n_rows: float,
        height: float | None = None,
        leading: float = 1.0,
        grow_only: bool = True,
    ) -> None:
        """
        Size the axes so each of `n_rows` rows measures `height` inches.

        Parameters
        ----------
        n_rows : float
            How many rows the axes holds; a fractional count (part-rows
            of padding around the rows) is allowed. Must be at least one.
        height : float, optional
            Inches per row. ``None`` measures the tallest y tick label
            and multiplies it by `leading`, so rows clear their labels.
        leading : float, default 1.0
            The line-spacing factor applied to the measured label height
            when `height` is ``None``.
        grow_only : bool, default True
            Ignore a target smaller than the current row height.

        Raises
        ------
        ValueError
            If `n_rows` is less than one, an amount is not finite, or
            the axes is no longer manually positioned (see the class
            description).
        """
        self._require_compatible(self.ax)
        n_rows = _finite(n_rows, 'n_rows')
        if n_rows < 1:
            raise ValueError(f'n_rows must be at least one; got {n_rows!r}')
        if height is None:
            leading = _finite(leading, 'leading')
            sizes = self.sizes(self.ax.get_yticklabels())
            if not len(sizes):
                return
            height = sizes[:, 1].max() * leading
        self.set_axes_size(height=_finite(height, 'height') * n_rows,
                           grow_only=grow_only)
