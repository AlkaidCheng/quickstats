"""A data series split by a mask condition into its visible and masked parts."""
from typing import Optional, Union
from collections.abc import Callable, Sequence

import numpy as np

from quickstats.maths.histograms import get_histogram_mask

__all__ = ['MaskedSeries']

ErrorType = Optional[Union[np.ndarray, tuple[np.ndarray, np.ndarray]]]


def _select_error(error: ErrorType, selection) -> ErrorType:
    """Return the entries of an error array, or of a (low, high) pair of
    error arrays, selected by an index or boolean array."""
    if error is None:
        return None
    if isinstance(error, tuple):
        return (error[0][selection], error[1][selection])
    return error[selection]


class MaskedSeries:
    """A series of points with optional errors, split by a mask condition
    into its visible and masked points and drawn region by region.

    The condition is a ``[min, max]`` range of x, masking the points
    strictly inside it, or a predicate ``f(x, y)`` returning a boolean
    mask over the points; None masks nothing. A masked series draws its
    visible points and its masked points as separate artists so the
    masked part can carry styles and a legend entry of its own.

    Examples
    --------
    A curve with two masked windows, each drawn as a dashed segment
    joined to the visible points on either side::

        series = MaskedSeries(x, y, lambda x, y: ((x > 2) & (x < 3)) | ((x > 7) & (x < 8)))
        visible, masked = series.draw(ax, 'plot', {'label': 'data'},
                                      {'linestyle': '--', 'label': 'data (masked)'})

    Bars with the masked bins half-transparent::

        series = MaskedSeries(x, y, [4, 6])
        visible, masked = series.draw(ax, 'bar', {'width': 0.25},
                                      {'width': 0.25, 'alpha': 0.5})

    Parameters
    ----------
    x, y : array-like
        The points of the series.
    condition : sequence of float or callable, optional
        The mask condition; None masks nothing.
    xerr, yerr : array-like or (low, high) pair of array-like, optional
        The errors of the points, kept alongside them through every
        selection.
    """

    def __init__(self, x, y, condition: Optional[Union[Sequence[float], Callable]] = None,
                 xerr: ErrorType = None, yerr: ErrorType = None):
        self.x = np.asarray(x)
        self.y = np.asarray(y)
        self.xerr = xerr
        self.yerr = yerr
        self.condition = condition
        if condition is None:
            self.mask = np.zeros(self.x.shape, dtype=bool)
        else:
            self.mask = np.asarray(get_histogram_mask(self.x, condition, self.y), dtype=bool)

    @property
    def has_mask(self) -> bool:
        """Whether a mask condition applies, even one masking no point."""
        return self.condition is not None

    @property
    def visible(self) -> np.ndarray:
        """The boolean mask of the points not masked."""
        return ~self.mask

    def select(self, selection) -> tuple[np.ndarray, np.ndarray, ErrorType, ErrorType]:
        """Return ``(x, y, xerr, yerr)`` restricted to an index or boolean
        selection of the points."""
        return (self.x[selection], self.y[selection],
                _select_error(self.xerr, selection), _select_error(self.yerr, selection))

    def runs(self, masked: bool = False, bridge: int = 0) -> list[slice]:
        """Return the slices of the contiguous runs of masked (or visible)
        points, each extended by `bridge` points on either side within
        the data."""
        mask = self.mask if masked else self.visible
        edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False]))))
        size = len(mask)
        return [slice(max(start - bridge, 0), min(stop + bridge, size))
                for start, stop in zip(edges[::2], edges[1::2])]

    def draw(self, ax, artist: str, styles: dict, masked_styles: Optional[dict] = None):
        """Draw the series onto `ax` with the matplotlib `artist` ``'plot'``,
        ``'bar'`` or ``'errorbar'`` and return its handle.

        Without a mask condition the series draws as one artist. With one,
        the visible points draw with `styles` and the masked points with
        `masked_styles`, and the ``(visible, masked)`` pair of handles is
        returned: a curve draws each masked run as a segment joined to the
        visible points on either side, bars draw as two bar containers, and
        error bars draw run by run. Error bars with no `masked_styles`
        draw the visible points only, as one handle. Every artist of a
        part takes the color of the first one drawn, and the masked part
        follows the visible color unless `masked_styles` sets its own.
        """
        drawer = {'plot': self._draw_plot, 'bar': self._draw_bar,
                  'errorbar': self._draw_errorbar}.get(artist)
        if drawer is None:
            raise ValueError(f'unsupported artist "{artist}", choose between '
                             '"plot", "bar" and "errorbar"')
        return drawer(ax, dict(styles), None if masked_styles is None else dict(masked_styles))

    def _draw_plot(self, ax, styles, masked_styles):
        if not self.has_mask:
            return ax.plot(self.x, self.y, **styles)[0]
        # every run shares the first run's color; only the first is labelled
        visible_handles = []
        for run in self.runs() or [slice(0, 0)]:
            line, = ax.plot(self.x[run], self.y[run], **styles)
            visible_handles.append(line)
            styles = dict(styles, color=line.get_color())
            styles.pop('label', None)
        if masked_styles is None:
            return visible_handles[0]
        # the masked part follows the visible color unless one is given
        masked_styles.setdefault('color', visible_handles[0].get_color())
        masked_handles = []
        for run in self.runs(masked=True, bridge=1) or [slice(0, 0)]:
            line, = ax.plot(self.x[run], self.y[run], **masked_styles)
            masked_handles.append(line)
            masked_styles = dict(masked_styles)
            masked_styles.pop('label', None)
        return visible_handles[0], masked_handles[0]

    def _draw_bar(self, ax, styles, masked_styles):
        if not self.has_mask:
            return ax.bar(self.x, self.y, **styles)
        # one color for both containers: an empty bar draw would otherwise
        # take a color of its own off the cycle
        if 'color' not in styles:
            styles['color'] = ax._get_patches_for_fill.get_next_color()
        visible = ax.bar(self.x[self.visible], self.y[self.visible], **styles)
        if masked_styles is None:
            return visible
        masked_styles.setdefault('color', styles['color'])
        return visible, ax.bar(self.x[self.mask], self.y[self.mask], **masked_styles)

    def _draw_errorbar(self, ax, styles, masked_styles):
        if not self.has_mask:
            return ax.errorbar(self.x, self.y, xerr=self.xerr, yerr=self.yerr, **styles)
        if masked_styles is None:
            x, y, xerr, yerr = self.select(self.visible)
            return ax.errorbar(x, y, xerr=xerr, yerr=yerr, **styles)
        visible_handles = []
        for run in self.runs() or [slice(0, 0)]:
            x, y, xerr, yerr = self.select(run)
            handle = ax.errorbar(x, y, xerr=xerr, yerr=yerr, **styles)
            visible_handles.append(handle)
            styles = dict(styles, color=handle[0].get_color())
            styles.pop('label', None)
        masked_styles.setdefault('color', visible_handles[0][0].get_color())
        masked_handles = []
        for run in self.runs(masked=True) or [slice(0, 0)]:
            x, y, xerr, yerr = self.select(run)
            masked_handles.append(ax.errorbar(x, y, xerr=xerr, yerr=yerr, **masked_styles))
            masked_styles = dict(masked_styles)
            masked_styles.pop('label', None)
        return visible_handles[0], masked_handles[0]
