"""A data series split by a mask into its visible and masked parts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Union
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.container import BarContainer
from matplotlib.lines import Line2D

from quickstats import stdout
from quickstats.concepts import Graph1D, Histogram1D
from quickstats.maths.errors import ErrorInput, Errors
from quickstats.maths.masking import Selection
from quickstats.maths.histograms import bin_edge_to_bin_center, bin_center_to_bin_edge
from quickstats.maths.masking import MaskCondition
from .artists import inherit_style_colors
from .core import ArtistHandle, StylesType
from .template import get_artist_colors, inherit_artist_colors

__all__ = ['MaskedSeries']

DrawInputs = tuple[tuple, dict[str, Any]]


def _draws_line(styles: StylesType) -> bool:
    """Return whether line styles draw the line through the points: a
    non-zero line width and a line style that is not none."""
    linewidth = styles.get('linewidth', styles.get('lw', 1))
    linestyle = styles.get('linestyle', styles.get('ls', '-'))
    return linewidth != 0 and linestyle not in (None, 'none', 'None', '', ' ')


def _points(series: MaskedSeries, selection: Selection) -> DrawInputs:
    x, y, _, _ = series.take(selection, raw=True)
    return (x, y), {}


def _points_with_errors(series: MaskedSeries, selection: Selection) -> DrawInputs:
    x, y, xerr, yerr = series.take(selection, raw=True)
    return (x, y), {'xerr': xerr, 'yerr': yerr}


def _band(series: MaskedSeries, selection: Selection) -> DrawInputs:
    if isinstance(selection, slice):
        x, _, low, high, _ = series.strip(selection)
    else:
        x = series.take(selection, raw=True)[0]
        low, high = series.band(selection, raw=True)
    return (x, low, high), {}


@dataclass(frozen=True)
class _RunDrawer:
    """How an artist draws the series run by run.

    `method` names the Axes method, `inputs` turns a selection of the
    points into its positional and keyword arguments, and `unwrap` takes
    the artist out of what the method returns. `covers_strip` tells from
    the styles whether the artist covers the strip of x between its
    points, a line or a band, in which case a run stops at the bin edge
    where the mask changes; `line` takes the line out of a drawn handle
    so that its ends can be moved onto those edges. An artist that covers
    no strip, markers without a line, draws its visible points and its
    masked points as one artist each.
    """
    method: str
    inputs: Callable[[MaskedSeries, Selection], DrawInputs]
    unwrap: Callable[[Any], Artist] = lambda handle: handle
    covers_strip: Callable[[StylesType], bool] = lambda styles: True
    line: Optional[Callable[[Artist], Line2D]] = None


# the artists drawn run by run, keyed by the Axes method name
_RUN_DRAWERS: dict[str, _RunDrawer] = {
    'plot': _RunDrawer('plot', _points, unwrap=lambda handles: handles[0],
                       covers_strip=_draws_line, line=lambda handle: handle),
    'errorbar': _RunDrawer('errorbar', _points_with_errors,
                           covers_strip=_draws_line, line=lambda handle: handle[0]),
    'fill_between': _RunDrawer('fill_between', _band),
}


class MaskedSeries(Graph1D):
    """A :class:`~quickstats.concepts.Graph1D` drawn region by region, its
    masked points left out or drawn in styles of their own.

    A masked series draws as the unmasked one would, with the masked
    portion left out or drawn in styles of its own, so it can carry a
    legend entry of its own. A line or a band changes over exactly at the
    bin edge between a visible and a masked point, so the series keeps
    the bin edges of its points: those of a :class:`Histogram1D` it is
    built from, or edges midway between neighbouring points otherwise.
    The data are drawn as given; the masked view of the base class
    (`masked_fill`) plays no part in drawing.

    Examples
    --------
    A curve with two masked windows, each drawn as a dashed segment that
    meets the visible curve at the bin edges::

        series = MaskedSeries(x, y, lambda x, y: ((x > 2) & (x < 3)) | ((x > 7) & (x < 8)))
        visible, masked = series.draw(ax, 'plot', {'label': 'data'},
                                      {'linestyle': '--', 'label': 'data (masked)'})

    Bars with the masked bins half-transparent::

        series = MaskedSeries(x, y, [4, 6])
        visible, masked = series.draw(ax, 'bar', {'width': 0.25},
                                      {'width': 0.25, 'alpha': 0.5})

    A masked histogram drawn as error bars joined by a line, the masked
    stretch dashed from edge to edge, and its error band over the
    visible bins::

        series = MaskedSeries.from_histogram(histogram, yerr=True)
        visible, masked = series.draw(ax, 'errorbar', {'linestyle': '-'},
                                      {'linestyle': '--'})
        band = series.draw(ax, 'fill_between', {'alpha': 0.3})

    Parameters
    ----------
    x, y : array-like
        The points of the series, sorted by `x`.
    condition : MaskCondition, optional
        The mask: a ``[min, max]`` range of x, a predicate ``f(x, y)`` or
        the boolean flags over the sorted points; None applies none.
    xerr, yerr : ErrorInput, optional
        The errors of the points, kept alongside them through every
        selection.
    edges : array-like, optional
        The edges of the bins the points are the centers of, one more
        than the points and strictly increasing. Deduced from `x` when
        not given, the edges falling midway between neighbouring points.
    masked_fill : float, optional
        What a masked point reads as through the base class's masked
        view; drawing does not use it.
    """

    def __init__(self, x: ArrayLike, y: ArrayLike, condition: Optional[MaskCondition] = None,
                 xerr: ErrorInput = None, yerr: ErrorInput = None, *,
                 edges: Optional[ArrayLike] = None, masked_fill: Optional[float] = None) -> None:
        super().__init__(x, y, xerr=xerr, yerr=yerr, masked_fill=masked_fill)
        if condition is not None:
            self.mask(condition)
        self.edges = self._resolve_edges(edges)

    def _init_normalized(self, x: np.ndarray, y: np.ndarray, xerr: Errors, yerr: Errors,
                         masked: Optional[np.ndarray], masked_fill: float,
                         edges: Optional[np.ndarray] = None) -> None:
        super()._init_normalized(x, y, xerr, yerr, masked, masked_fill)
        #: The bin edges of the points, or None.
        self.edges = edges

    def _resolve_edges(self, edges: Optional[ArrayLike]) -> Optional[np.ndarray]:
        """Return the bin edges of the points: the given ones, checked to
        bound the points, or deduced from the points when none are given
        and there are at least two of them."""
        if edges is None:
            if self.size < 2:
                return None
            return bin_center_to_bin_edge(self._x, allow_uneven=True)
        edges = np.asarray(edges, dtype=float)
        if edges.shape != (self.size + 1,):
            raise ValueError(f'the edges must number one more than the {self.size} points, '
                             f'got {edges.size}')
        if np.any(np.diff(edges) <= 0):
            raise ValueError('the edges must be strictly increasing')
        if not np.allclose(bin_edge_to_bin_center(edges), self._x):
            raise ValueError('the bin centers of the edges do not match x')
        return edges

    @classmethod
    def from_histogram(cls, histogram: Histogram1D, xerr: bool = False, yerr: bool = True,
                       condition: Optional[MaskCondition] = None) -> MaskedSeries:
        """Return the series of a :class:`Histogram1D`: its bin centers,
        content, errors and edges. A masked histogram gives its mask and
        its masked content, so data blinded before plotting stays
        blinded. A mask `condition` overrides the histogram's own mask and
        applies to the content and errors before masking; it warns when
        the histogram was masked already. `yerr` takes the bin errors;
        `xerr` takes half the bin widths."""
        xerr_ = histogram.bin_widths / 2 if xerr else None
        if condition is None:
            return cls(histogram.bin_centers, histogram.bin_content, histogram.bin_mask,
                       xerr=xerr_, yerr=histogram.bin_errors if yerr else None,
                       edges=histogram.bin_edges)
        if histogram.is_masked():
            stdout.warning('The histogram is masked already; the mask condition overrides '
                           'its mask and applies to the content before masking.')
        return cls(histogram.bin_centers, histogram.bin_content_raw, condition, xerr=xerr_,
                   yerr=histogram.bin_errors_raw if yerr else None, edges=histogram.bin_edges)

    def select(self, selection: Selection) -> MaskedSeries:
        """Return the points picked by an index or boolean selection as a new
        series, with their errors and their mask. A contiguous slice keeps
        its bin edges; any other selection carries none."""
        series = super().select(selection)
        if self.edges is not None and isinstance(selection, slice) and selection.step in (None, 1):
            start, stop, _ = selection.indices(self.size)
            series.edges = self.edges[start:stop + 1].copy()
        return series

    def copy(self) -> MaskedSeries:
        """Return an independent copy, mask and bin edges included."""
        series = super().copy()
        series.edges = None if self.edges is None else self.edges.copy()
        return series

    # ---------------------------------------------------------------- data

    def strip(self, run: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return the vertices of the strip of x a run covers as
        ``(x, y, low, high, points)``: the run's points and, at each end
        that borders another run, the bin edge between the two runs, with
        the value and the error band interpolated linearly through the
        data as given; `points` are the indices of the run's own points
        among the vertices. A run at the start or the end of the series
        is not extended there, as the unmasked series would not be.
        """
        start, stop, _ = run.indices(self.size)
        x, y, _, _ = self.take(run, raw=True)
        low, high = self.band(run, raw=True)
        points = np.arange(x.size)
        if self.edges is None or start >= stop:
            return x, y, low, high, points
        before = [self.edges[start]] if start > 0 else []
        after = [self.edges[stop]] if stop < self.size else []
        if not before and not after:
            return x, y, low, high, points
        edges = np.asarray(before + after)
        y_edges = self.interpolate(edges, respect_mask=False)
        low_edges, high_edges = self.interpolate_bounds(edges, respect_mask=False)
        lead = len(before)

        def join(values: np.ndarray, at_edges: np.ndarray) -> np.ndarray:
            return np.concatenate((at_edges[:lead], values, at_edges[lead:]))

        return (join(x, edges), join(y, y_edges), join(low, low_edges), join(high, high_edges),
                points + lead)

    # ------------------------------------------------------------- drawing

    def draw(self, ax: Axes, artist: str, styles: StylesType,
             masked_styles: Optional[StylesType] = None) -> ArtistHandle:
        """
        Draw the series onto an axes with a matplotlib artist.

        A masked series draws as the unmasked one would, with the masked
        portion left out or, given `masked_styles`, drawn in them. A line
        or a band covers the strip of x between its points, so it is drawn
        run by run and changes over at the bin edge between a visible and
        a masked point, cut there between the two; an artist of separate
        points, markers without a line or bars, draws its visible points
        and its masked points as one artist each. Every artist of a part
        takes the colors of the first one drawn, and the masked part takes
        the visible colors it does not name itself, none of them when it
        names ``color``; bars with every bar masked take the colors the
        visible styles name.

        Parameters
        ----------
        ax : Axes
            The axes to draw on.
        artist : str
            The matplotlib artist: ``'plot'``, ``'bar'``, ``'errorbar'``
            or ``'fill_between'``.
        styles : dict
            The draw options of the visible part, and of the whole series
            without a mask. Whether a ``'plot'`` or ``'errorbar'`` draws a
            line is read from them.
        masked_styles : dict, optional
            The draw options of the masked part; without them the masked
            points are not drawn.

        Returns
        -------
        ArtistHandle
            The handle of the visible part, or the ``(visible, masked)``
            pair when the masked part is drawn and a masked point exists.

        Raises
        ------
        ValueError
            If `artist` is not one of the four artists.

        Examples
        --------
        A curve with a masked window drawn dashed from the bin edge on
        one side to the bin edge on the other::

            series = MaskedSeries(x, y, [4, 6])
            visible, masked = series.draw(ax, 'plot', {'label': 'data'},
                                          {'linestyle': '--', 'label': 'data (masked)'})

        A masked histogram as error bars joined by a line, the masked
        stretch dashed; without the line, the masked points are drawn as
        markers in the masked styles::

            series = MaskedSeries.from_histogram(histogram)
            visible, masked = series.draw(ax, 'errorbar', {'linestyle': '-'},
                                          {'linestyle': '--'})
        """
        styles = dict(styles)
        masked_styles = None if masked_styles is None else dict(masked_styles)
        if artist == 'bar':
            return self._draw_bar(ax, styles, masked_styles)
        drawer = _RUN_DRAWERS.get(artist)
        if drawer is None:
            raise ValueError(f'unsupported artist "{artist}", choose between '
                             '"plot", "bar", "errorbar" and "fill_between"')
        return self._draw_runs(ax, drawer, styles, masked_styles)

    def _draw_runs(self, ax: Axes, drawer: _RunDrawer, styles: StylesType,
                   masked_styles: Optional[StylesType]) -> ArtistHandle:
        """Draw the series with a drawer: the whole series without a mask;
        the visible points and the masked points as one artist each when
        the artist covers no strip; else the visible runs and then the
        masked runs, each stopping at the bin edges where the mask
        changes. Each part draws from one styles dict, its label cleared
        and its colors pinned to the drawn ones after the first artist;
        the masked part takes the visible colors it does not name."""
        method = getattr(ax, drawer.method)

        def call(selection: Selection, options: StylesType) -> Artist:
            args, kwargs = drawer.inputs(self, selection)
            handle = drawer.unwrap(method(*args, **kwargs, **options))
            if drawer.line is not None and isinstance(selection, slice):
                self._extend_line(drawer.line(handle), selection)
            return handle

        def draw_part(selections: list, options: StylesType) -> Artist:
            first = None
            for selection in selections:
                handle = call(selection, options)
                if first is None:
                    first = handle
                    options['label'] = None
                    options.update(get_artist_colors(handle, skip_transparent=True))
            return first

        if self._masked is None:
            return call(slice(None), styles)
        if drawer.covers_strip(styles):
            visible_selections = self.runs() or [slice(0, 0)]
            masked_selections = self.runs(masked=True)
        else:
            visible_selections = [~self._masked]
            masked_selections = [self._masked] if self._masked.any() else []
        visible_handle = draw_part(visible_selections, styles)
        if masked_styles is None or not masked_selections:
            return visible_handle
        inherit_artist_colors(masked_styles, visible_handle)
        return visible_handle, draw_part(masked_selections, masked_styles)

    def _extend_line(self, line: Line2D, run: slice) -> None:
        """Move the ends of a run's line onto the bin edges bordering the
        neighbouring runs, keeping the markers on the run's own points."""
        x, y, _, _, points = self.strip(run)
        if x.size == points.size:
            return
        line.set_data(x, y)
        line.set_markevery([int(point) for point in points])

    def _draw_bar(self, ax: Axes, styles: StylesType, masked_styles: Optional[StylesType]
                  ) -> Union[BarContainer, tuple[BarContainer, BarContainer]]:
        if self._masked is None:
            return ax.bar(self._x, self._y, **styles)
        visible = ~self._masked
        if masked_styles is None or not self._masked.any():
            return ax.bar(self._x[visible], self._y[visible], **styles)
        # the masked bars follow the visible bars, whose drawn colors include
        # the one the color cycle resolved; with every bar masked the visible
        # container has no bar to read, so they take the colors `styles` names
        visible_bars = ax.bar(self._x[visible], self._y[visible], **styles)
        if len(visible_bars):
            inherit_artist_colors(masked_styles, visible_bars)
        else:
            inherit_style_colors(masked_styles, styles)
        masked_bars = ax.bar(self._x[self._masked], self._y[self._masked], **masked_styles)
        return visible_bars, masked_bars
