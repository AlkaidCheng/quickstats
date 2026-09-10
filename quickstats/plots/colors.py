"""
Color and colormap utilities for matplotlib: validation, registration,
conversion, and visualization.
"""

import math
from collections.abc import Iterator
from itertools import cycle
from typing import Optional, Union

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import (
    to_rgba,
    get_named_colors_mapping,
    Colormap,
    ListedColormap,
)
from cycler import cycler

# Type aliases for better type checking
ColorType = Union[
    str,  # Named color, hex code, or grayscale
    tuple[float, float, float],  # RGB tuple
    tuple[float, float, float, float],  # RGBA tuple
]

ColormapType = Union[
    str,
    Colormap,
    list[ColorType],
]

# Custom exceptions for better error handling
class ColorError(Exception):
    """Base exception for color-related errors."""
    pass

class ColorValidationError(ColorError):
    """Exception raised for invalid color specifications."""
    pass

class ColormapError(ColorError):
    """Exception raised for colormap-related errors."""
    pass


def get_cmap(
    source: ColormapType,
    size: Optional[int] = None,
) -> Colormap:
    """
    Get a Matplotlib colormap from a name, list of colors, or an existing colormap.

    Parameters
    ----------
    source : ColormapType
        The source for the colormap. It can be:
        - A string name of the colormap.
        - A list of color specifications.
        - An existing Colormap instance.
    size : Optional[int], default None
        The number of entries in the colormap lookup table.
        If None, the original size is used.

    Returns
    -------
    Colormap
        A Matplotlib colormap.

    Raises
    ------
    ColormapError
        If the source type is invalid, `size` is not positive, or colormap
        creation fails.
    ColorValidationError
        If a color in a list source is invalid.

    Examples
    --------
    >>> # Get a built-in colormap
    >>> cmap1 = get_cmap('viridis', size=10)

    >>> # Create from list of colors
    >>> colors = ['#FF0000', '#00FF00', '#0000FF']
    >>> cmap2 = get_cmap(colors, size=5)

    >>> # Use existing colormap
    >>> cmap3 = get_cmap(plt.cm.viridis, size=256)
    """
    try:
        # Validate size if provided
        if size is not None and size <= 0:
            raise ValueError("size must be positive")

        # Get colormap based on source type
        if isinstance(source, str):
            cmap = mpl.colormaps.get_cmap(source)
        elif isinstance(source, Colormap):
            cmap = source
        elif isinstance(source, list):
            # Validate all colors in the list
            for color in source:
                validate_color(color)
            cmap = ListedColormap(source)
        else:
            raise ColormapError(
                f"Invalid source type for colormap: {type(source)}. "
                "Expected string, Colormap, or list of colors."
            )

        # Resample if size is specified
        if size is not None:
            cmap = cmap.resampled(size)

        return cmap

    except (ValueError, TypeError) as e:
        raise ColormapError(f"Failed to create colormap: {str(e)}") from e


def get_cmap_rgba(
    source: ColormapType,
    size: Optional[int] = None,
) -> np.ndarray:
    """
    Retrieve the RGBA values from a colormap.

    Parameters
    ----------
    source : ColormapType
        The source for the colormap.
    size : Optional[int], default None
        The number of entries in the colormap lookup table.
        If None, the original size is used.

    Returns
    -------
    np.ndarray
        An array of RGBA values with shape (N, 4).

    Examples
    --------
    >>> # Get RGBA values from built-in colormap
    >>> rgba1 = get_cmap_rgba('viridis', size=10)
    >>> print(rgba1.shape)  # (10, 4)

    >>> # Get RGBA values from custom colors
    >>> colors = ['#FF0000', '#00FF00', '#0000FF']
    >>> rgba2 = get_cmap_rgba(colors, size=5)
    >>> print(rgba2.shape)  # (5, 4)
    """
    cmap = get_cmap(source, size=size)
    rgba_values = cmap(np.linspace(0, 1, cmap.N))
    return rgba_values


def get_rgba(
    color: ColorType,
    alpha: float = 1.0
) -> tuple[float, float, float, float]:
    """
    Convert a color specification to an RGBA tuple with a specified alpha value.

    Parameters
    ----------
    color : ColorType
        A color specification (e.g., 'blue', '#00FF00', (1.0, 0.0, 0.0)).
    alpha : float, default 1.0
        The alpha (transparency) value, in range [0.0, 1.0].

    Returns
    -------
    Tuple[float, float, float, float]
        An RGBA tuple (R, G, B, A) with the specified alpha value.

    Raises
    ------
    ColorValidationError
        If color is invalid or alpha is out of range.

    Examples
    --------
    >>> get_rgba('blue', alpha=0.5)  # (0.0, 0.0, 1.0, 0.5)
    >>> get_rgba('#FF5733', alpha=0.8)  # (1.0, 0.341, 0.2, 0.8)
    >>> get_rgba((1.0, 0.0, 0.0))  # (1.0, 0.0, 0.0, 1.0)
    """
    try:
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")

        rgba = to_rgba(color)
        return rgba[:3] + (alpha,)

    except ValueError as e:
        raise ColorValidationError(f"Invalid color or alpha value: {str(e)}") from e


def validate_color(color: ColorType) -> None:
    """
    Validate a color specification by attempting to convert it to RGBA.

    Parameters
    ----------
    color : ColorType
        The color specification to validate.

    Raises
    ------
    ColorValidationError
        If the color specification is invalid.

    Examples
    --------
    >>> validate_color('blue')  # OK
    >>> validate_color('#FF5733')  # OK
    >>> validate_color('not_a_color')  # Raises ColorValidationError
    """
    try:
        to_rgba(color)
    except ValueError as e:
        raise ColorValidationError(f"Invalid color value: {color}") from e


def is_transparent_color(color: ColorType) -> bool:
    """
    Check whether a color is fully transparent (zero alpha).

    Parameters
    ----------
    color : ColorType
        The color to check.

    Returns
    -------
    bool
        True if the color's alpha is zero.

    Raises
    ------
    ValueError
        If the input is not a valid color, None included.
    """
    try:
        rgba = to_rgba(color)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid color format: {color}") from e
    return rgba[3] == 0


def select_visible_colors(
    colors: dict[str, Optional[ColorType]]
) -> dict[str, ColorType]:
    """
    Return the entries of a color mapping whose color shows.

    An entry is left out when it is unspecified (``None``), not a valid
    color (a colormap, for instance) or fully transparent.

    Parameters
    ----------
    colors : dict[str, Optional[ColorType]]
        Colors keyed by property name, as :func:`get_artist_colors` returns.

    Returns
    -------
    dict[str, ColorType]
        The entries whose color shows.

    Examples
    --------
    >>> select_visible_colors({'facecolor': '#00000000', 'edgecolor': 'k', 'color': None})
    {'edgecolor': 'k'}
    """
    visible = {}
    for key, value in colors.items():
        if value is None:
            continue
        try:
            if is_transparent_color(value):
                continue
        except ValueError:
            continue
        visible[key] = value
    return visible


def register_colors(colors: dict[str, Union[ColorType, dict[str, ColorType]]]) -> None:
    """
    Register colors to Matplotlib's color registry.

    Parameters
    ----------
    colors : Dict[str, Union[ColorType, Dict[str, ColorType]]]
        A dictionary where keys are color labels and values are either:
        - Color specifications
        - Dictionaries mapping sub-labels to color specifications

    Raises
    ------
    ColorValidationError
        If any color specification is invalid.
    TypeError
        If the color values have invalid types.

    Examples
    --------
    >>> # Register simple colors
    >>> register_colors({
    ...     'primary': '#FF0000',
    ...     'secondary': '#00FF00'
    ... })

    >>> # Register color groups
    >>> register_colors({
    ...     'brand': {
    ...         'light': '#FFE4E1',
    ...         'main': '#FF4136',
    ...         'dark': '#85144B'
    ...     }
    ... })
    """
    try:
        grouped_colors = {}

        for label, color in colors.items():
            if isinstance(color, dict):
                for sublabel, subcolor in color.items():
                    validate_color(subcolor)
                    full_label = f"{label}:{sublabel}"
                    grouped_colors[full_label] = subcolor
            else:
                validate_color(color)
                grouped_colors[label] = color

        # Update the named colors mapping
        named_colors = get_named_colors_mapping()
        named_colors.update(grouped_colors)

    except (TypeError, AttributeError) as e:
        raise TypeError(
            "Colors must be color specifications or dictionaries of color specifications"
        ) from e


def register_cmaps(
    listed_colors: dict[str, list[ColorType]],
    force: bool = True,
) -> None:
    """
    Register listed colormaps to the Matplotlib registry.

    Parameters
    ----------
    listed_colors : Dict[str, List[ColorType]]
        A dictionary mapping colormap names to lists of color specifications.
    force : bool, default True
        Whether to overwrite existing colormaps with the same name.

    Raises
    ------
    ColormapError
        If colormap creation fails.

    Examples
    --------
    >>> # Register simple sequential colormap
    >>> register_cmaps({
    ...     'red_to_blue': ['#FF0000', '#0000FF']
    ... })

    >>> # Register multiple colormaps
    >>> register_cmaps({
    ...     'sunset': ['#FF7E5F', '#FEB47B', '#FFE66D'],
    ...     'ocean': ['#1A2980', '#26D0CE']
    ... })
    """
    try:
        for name, colors in listed_colors.items():
            # Validate all colors before creating colormap
            for color in colors:
                validate_color(color)

            cmap = ListedColormap(colors, name=name)
            mpl.colormaps.register(cmap, name=name, force=force)

    except Exception as e:
        raise ColormapError(f"Failed to register colormaps: {str(e)}") from e

def get_color_brightness(r: float, g: float, b: float) -> float:
    """
    Return a perceived-brightness measure for an RGB color.

    Uses the weighted root mean square
    ``sqrt(0.299*r^2 + 0.587*g^2 + 0.114*b^2)``, which approximates how
    the eye weighs the channels (more on green, less on blue).

    Parameters
    ----------
    r, g, b : float
        Color components, each in [0, 1].

    Returns
    -------
    float
        The brightness, from 0.0 (darkest) to 1.0 (brightest).
    """

    return math.sqrt((0.299 * r * r) + (0.587 * g * g) + (0.114 * b * b))

def inverse_brightness_color(bg_brightness: float, min_contrast: float = 0.0) -> str:
    """
    Return a grayscale color of inverse brightness to the input value.

    Bright inputs produce dark outputs and vice versa, keeping an element
    visible against a background of varying brightness.

    Parameters
    ----------
    bg_brightness : float
        Input brightness, from 0.0 (black) to 1.0 (white).
    min_contrast : float, default 0.0
        Minimum contrast offset in [0, 1]; higher values push the result
        further from middle gray.

    Returns
    -------
    str
        Hex color string of the form ``"#RRGGBB"``.

    Examples
    --------
    >>> inverse_brightness_color(0.9)
    '#191919'
    >>> inverse_brightness_color(0.1)
    '#E6E6E6'
    """
    # Ensure brightness is within valid range
    bg_brightness = max(0.0, min(1.0, bg_brightness))

    # Invert brightness for contrast
    inverted_brightness = 1.0 - bg_brightness

    # Apply minimum contrast if specified
    if min_contrast > 0:
        if inverted_brightness < 0.5:
            inverted_brightness = max(inverted_brightness - min_contrast, 0.0)
        else:
            inverted_brightness = min(inverted_brightness + min_contrast, 1.0)

    # Convert to 8-bit RGB value (0-255)
    rgb_value = int(round(inverted_brightness * 255))

    # Return hex color string
    return f"#{rgb_value:02X}{rgb_value:02X}{rgb_value:02X}"

def get_color_cycle(
    source: ColormapType,
    size: Optional[int] = None,
) -> cycler:
    """Convert a color source to a Matplotlib cycler object.

    Parameters
    ----------
    source : ColormapType
        The source of colors. Can be:
        - A list of color specifications
        - A string name of a colormap
        - A Colormap instance
    size : Optional[int], default None
        Number of colors in the cycle. If omitted, listed colormaps retain
        their own colors and continuous colormaps use their lookup-table size.

    Returns
    -------
    cycler
        A cycler object containing colors from the source.

    Raises
    ------
    ColormapError
        If `source` is invalid or `size` is not positive.

    Examples
    --------
    >>> # Create from list of colors
    >>> cycle1 = get_color_cycle(['#FF0000', '#00FF00', '#0000FF'])
    >>> plt.rc('axes', prop_cycle=cycle1)

    >>> # Create from built-in colormap
    >>> cycle2 = get_color_cycle('viridis')
    >>> plt.rc('axes', prop_cycle=cycle2)
    """
    cmap = get_cmap(source, size=size)
    colors = (
        cmap.colors
        if hasattr(cmap, "colors")
        else cmap(np.linspace(0, 1, cmap.N))
    )
    return cycler(color=colors)


def get_color_iterator(
    source: ColormapType,
    size: Optional[int] = None,
) -> Iterator[ColorType | np.ndarray]:
    """Return an infinite iterator over colors from a colormap source.

    Parameters
    ----------
    source : ColormapType
        A colormap name, Matplotlib colormap, or list of colors.
    size : Optional[int], default None
        Number of colors sampled before the iterator repeats. If omitted,
        listed colormaps retain their own colors and continuous colormaps use
        their lookup-table size.

    Returns
    -------
    Iterator[ColorType or numpy.ndarray]
        An infinite, repeating color iterator.

    Raises
    ------
    ColormapError
        If `source` is invalid or `size` is not positive.

    Examples
    --------
    >>> colors = get_color_iterator(['tab:blue', 'tab:orange'])
    >>> [next(colors) for _ in range(3)]
    ['tab:blue', 'tab:orange', 'tab:blue']
    """
    return cycle(get_color_cycle(source, size=size).by_key()['color'])


def plot_color_gradients(
    cmap_list: list[str],
    size: Optional[int] = None,
    figsize: Optional[tuple[float, float]] = None,
) -> None:
    """
    Plot a series of color gradients for the given list of colormap names.

    Parameters
    ----------
    cmap_list : List[str]
        List of colormap names to visualize.
    size : Optional[int], default None
        The colormap will be resampled to have `size` entries.
    figsize : Optional[Tuple[float, float]], default None
        Custom figure size (width, height). If None, size is computed automatically.

    Examples
    --------
    >>> # Plot standard colormaps
    >>> plot_color_gradients(['viridis', 'plasma', 'inferno'])

    >>> # Plot custom sized gradients
    >>> plot_color_gradients(
    ...     ['Blues', 'Greens', 'Reds'],
    ...     size=128,
    ...     figsize=(8, 6)
    ... )
    """
    # Create gradient array
    gradient = np.linspace(0, 1, 256)
    gradient = np.vstack((gradient, gradient))

    # Calculate figure dimensions
    nrows = len(cmap_list)
    if figsize is None:
        fig_height = 0.35 + 0.15 + (nrows + (nrows - 1) * 0.1) * 0.22
        figsize = (6.4, fig_height)

    # Create figure and subplots
    fig, axs = plt.subplots(nrows=nrows, figsize=figsize)
    if nrows == 1:
        axs = [axs]

    # Adjust layout
    fig.subplots_adjust(
        top=1 - 0.35 / figsize[1],
        bottom=0.15 / figsize[1],
        left=0.2,
        right=0.99,
        hspace=0.4,
    )

    # Plot each colormap
    for ax, name in zip(axs, cmap_list):
        cmap = get_cmap(name, size=size)
        ax.imshow(gradient, aspect="auto", cmap=cmap)
        ax.text(
            -0.01,
            0.5,
            name,
            va="center",
            ha="right",
            fontsize=10,
            transform=ax.transAxes,
        )
        ax.set_axis_off()
