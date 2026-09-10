


import os
from typing import Any, Optional, Union
from collections.abc import Callable

import numpy as np
import pandas as pd
from matplotlib.artist import Artist

import quickstats
from quickstats import DescriptiveEnum

from .colors import (
    register_colors, register_cmaps,
    plot_color_gradients, get_cmap,
    get_rgba, get_cmap_rgba,
    get_color_cycle
)

#: Artist options by name, the form every styles entry takes.
StylesType = dict[str, Any]
#: Errors of a series of points: one array, a (low, high) pair, or none.
ErrorType = Optional[Union[np.ndarray, tuple[np.ndarray, np.ndarray]]]
#: The handle a draw returns: a single artist, or a tuple of artists that
#: together form one composite handle.
ArtistHandle = Union[Artist, tuple[Artist, ...]]

__all__ = ["StylesType", "ErrorType", "ArtistHandle",
           "ErrorDisplayFormat", "PlotFormat", "DataFormat",
           "as_dataframe", "as_array", "as_instance_of",
           "reload_styles", "use_style",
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
