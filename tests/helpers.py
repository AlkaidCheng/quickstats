"""Helpers shared by the plot test suites."""

from __future__ import annotations

from matplotlib.axes import Axes


def legend_texts(ax: Axes) -> list[str]:
    """Return the legend entry texts of `ax` in order, or ``[]`` without a legend."""
    legend = ax.get_legend()
    if legend is None:
        return []
    return [text.get_text() for text in legend.get_texts()]
