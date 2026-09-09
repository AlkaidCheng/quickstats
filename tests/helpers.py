"""Helpers shared by the plot test suites."""

from __future__ import annotations

from matplotlib.axes import Axes
from matplotlib.colors import to_hex


def legend_texts(ax: Axes) -> list[str]:
    """Return the legend entry texts of `ax` in order, or ``[]`` without a legend."""
    legend = ax.get_legend()
    if legend is None:
        return []
    return [text.get_text() for text in legend.get_texts()]


def visible_patch_colors(ax: Axes) -> set[str]:
    """Return the hex facecolours of the patches on `ax` that are not fully transparent."""
    return {to_hex(patch.get_facecolor()) for patch in ax.patches
            if patch.get_facecolor()[3] > 0}
