


import os
import sys
from pathlib import Path
from typing import Any, Union
from collections.abc import Callable

import numpy as np
import pandas as pd
from matplotlib.artist import Artist

import quickstats
from quickstats import DescriptiveEnum
from quickstats.core.root_specs import get_rootsys

from .colors import (
    register_colors, register_cmaps,
    plot_color_gradients, get_cmap,
    get_rgba, get_cmap_rgba,
    get_color_cycle
)

#: Artist options by name, the form every styles entry takes.
StylesType = dict[str, Any]
#: The handle a draw returns: a single artist, or a tuple of artists that
#: together form one composite handle.
ArtistHandle = Union[Artist, tuple[Artist, ...]]

#: The Helvetica clones ROOT installs in its font directory, by file pattern:
#: TeX Gyre Heros, which ROOT draws its fonts 42 and 72 with since 6.32, and
#: GNU FreeSans, which it drew them with before (Root.TTFont.4 and
#: Root.TTFont.7 in graf2d/graf/src/TTF.cxx at the v6-30-00 and v6-32-00 tags,
#: https://github.com/root-project/root/blob/v6-32-00/graf2d/graf/src/TTF.cxx).
ROOT_FONT_PATTERNS = ('texgyreheros-*.otf', 'FreeSans*.otf')

__all__ = ["StylesType", "ArtistHandle",
           "ErrorDisplayFormat", "PlotFormat", "DataFormat",
           "as_dataframe", "as_array", "as_instance_of",
           "reload_styles", "use_style", "register_root_fonts",
           "register_colors", "register_cmaps",
           "plot_color_gradients", "get_cmap",
           "get_rgba", "get_cmap_rgba", "get_color_cycle"]

class ErrorDisplayFormat(DescriptiveEnum):
    ERRORBAR = (0, "Error bar", "errorbar")
    FILL     = (1, "Fill interpolated error range across bins", "fill_between")
    SHADE    = (2, "Shade error range in each bin", "bar")

    def __new__(cls, value:int, description:str="", artist:str=""):
        obj = object.__new__(cls)
        obj._value_ = value
        obj.description = description
        obj.artist = artist
        return obj

class PlotFormat(DescriptiveEnum):
    ERRORBAR = (0, "Error bar", "errorbar")
    HIST     = (1, "Histogram", "hist")

    def __new__(cls, value:int, description:str="", artist:str=""):
        obj = object.__new__(cls)
        obj._value_ = value
        obj.description = description
        obj.artist = artist
        return obj

class DataFormat(DescriptiveEnum):
    """
    The form a plot's input may take (see ``AbstractPlot.DATA_FORMAT``).

    Under ``ANY`` a dict is read as a mapping of named datasets, so a dataset
    that is itself built from a mapping (a frame from its columns) is passed
    already built.
    """
    SINGLE  = (0, "a single dataset")
    MAPPING = (1, "a mapping of named datasets")
    ANY     = (2, "a single dataset or a mapping of named datasets")


def as_dataframe(data: Any) -> pd.DataFrame:
    """
    Read `data` as a pandas DataFrame: a frame is taken as it is, and anything
    a frame is directly constructed from (a mapping of columns, a sequence of
    records) is converted.

    Three shapes pandas would otherwise take are refused, because a plot reads
    named columns and none of them carries any: a Series is one column, a
    mapping of frames is one frame per key rather than one frame, and a path
    names a file rather than holding data.
    """
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, pd.Series):
        raise TypeError(
            'cannot read a Series as DataFrame: it holds a single column, '
            'where the data is a table of named columns.'
        )
    if isinstance(data, (str, os.PathLike)):
        raise TypeError(
            f'cannot read {type(data).__name__} as DataFrame: a path names a '
            'file rather than holding data; read it and pass the frame.'
        )
    if isinstance(data, dict) and any(
        isinstance(value, pd.DataFrame) for value in data.values()
    ):
        raise TypeError(
            'cannot read a mapping of frames as DataFrame: pass one frame '
            'holding every column, which pandas.concat builds from several.'
        )
    try:
        return pd.DataFrame(data)
    except Exception as exc:
        raise TypeError(
            f'cannot read {type(data).__name__} as DataFrame: {exc}'
        ) from exc


def as_array(data: Any) -> np.ndarray:
    """
    Read `data` as a NumPy array: an array is taken as it is, and any sequence
    is converted.
    """
    try:
        return np.asarray(data)
    except Exception as exc:
        raise TypeError(
            f'cannot read {type(data).__name__} as ndarray: {exc}'
        ) from exc


def as_instance_of(dtype: type) -> Callable[[Any], Any]:
    """
    A dataset reader taking only instances of `dtype`, for a plot whose data
    has no conversion from anything else.
    """
    def read(data: Any) -> Any:
        if not isinstance(data, dtype):
            raise TypeError(
                f'cannot read {type(data).__name__} as {dtype.__name__}'
            )
        return data
    return read


class AxisType(DescriptiveEnum):
    XAXIS = (0, 'x-axis')
    YAXIS = (1, 'y-axis')
    ZAXIS = (2, 'z-axis')

class FrameType(DescriptiveEnum):
    __aliases__ = {
        'RATIO': 'DOUBLE'
    }
    SINGLE = (0, 'single frame')
    DOUBLE = (1, 'double frame (top-bottom)')
    MULTIROW = (2, 'multirow frame')

def reload_styles():
    from matplotlib import style
    # USER_LIBRARY_PATHS lives on style.core (< 3.11) or style (>= 3.11);
    # reload_library is on matplotlib.style in both.
    user_library_paths = getattr(style, "core", style).USER_LIBRARY_PATHS
    user_library_paths.append(quickstats.stylesheet_path)
    style.reload_library()

def use_style(name:str='quick_default'):
    from matplotlib import style
    style.use(name)

def register_root_fonts() -> list[str]:
    """
    Make the Helvetica clones that ROOT installs available to matplotlib.

    The font files are taken from ``$ROOTSYS/fonts`` or, when that holds
    none, from the ``fonts`` directory of the Python prefix, where a conda
    environment installs ROOT. With them, the sans-serif families of the
    quickstats styles resolve to TeX Gyre Heros, the font of ROOT's own
    plots, in its regular, bold, italic and bold italic faces.

    Returns
    -------
    list of str
        The registered font files; empty when no ROOT font directory
        holds them.
    """
    from matplotlib import font_manager
    rootsys = get_rootsys()
    directories = [rootsys / 'fonts'] if rootsys is not None else []
    directories.append(Path(sys.prefix) / 'fonts')
    for directory in directories:
        paths = sorted(str(path) for pattern in ROOT_FONT_PATTERNS
                       for path in directory.glob(pattern))
        if paths:
            for path in paths:
                font_manager.fontManager.addfont(path)
            return paths
    return []
