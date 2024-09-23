from typing import Optional, Union, Dict, List, Tuple, Sequence, Any
import re
from itertools import repeat
from contextlib import contextmanager

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle, Polygon
from matplotlib.collections import (PolyCollection, LineCollection, PathCollection)
from matplotlib.lines import Line2D
from matplotlib.container import Container
from matplotlib.ticker import (MultipleLocator, FormatStrFormatter,
                               AutoMinorLocator, ScalarFormatter,
                               Locator, Formatter, AutoLocator,
                               LogFormatter, LogFormatterSciNotation,
                               MaxNLocator)
from matplotlib.legend_handler import (HandlerTuple,
                                       HandlerLine2D,
                                       HandlerLineCollection,
                                       HandlerPathCollection)
from quickstats.utils.common_utils import combine_dict
from quickstats import DescriptiveEnum

class ResultStatus(DescriptiveEnum):
    
    FINAL     = (0, "Finalised results", "")
    INT       = (1, "Internal results", "Internal")
    WIP       = (2, "Work in progress results", "Work in Progress")
    PRELIM    = (3, "Preliminary results", "Preliminary")
    OPENDATA  = (4, "Open data results", "Open Data")
    SIM       = (5, "Simulation results", "Simulation")
    SIMINT    = (6, "Simulation internal results", "Simulation Internal")
    SIMPRELIM = (7, "Simulation preliminary results", "Simulation Preliminary")

    def __new__(cls, value:int, description:str="", display_text:str=""):
        obj = object.__new__(cls)
        obj._value_ = value
        obj.description = description
        obj.display_text = display_text
        return obj
        
class NumericFormatter(ScalarFormatter):
    """
    Custom numeric formatter for matplotlib axis ticks.

    It adjusts the formatting of tick labels for integer values with an absolute magnitude less than
    1000 to display as integers without decimal places (e.g., 5 instead of 5.0). This enhances the
    readability of tick labels for small integer values.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots()
    >>> ax.plot([1, 2, 3], [100, 200, 300])
    >>> ax.yaxis.set_major_formatter(NumericFormatter())

    """
    
    def __call__(self, x, pos=None):
        tmp_format = self.format
        if (x.is_integer() and abs(x) < 1e3):
            self.format = re.sub(r"1\.\d+f", r"1.0f", self.format)
        result = super().__call__(x, pos)
        self.format = tmp_format
        return result
    
class LogNumericFormatter(LogFormatterSciNotation):
    def __call__(self, x, pos=None):
        result = super().__call__(x, pos)
        #result = result.replace('10^{1}', '10').replace('10^{0}', '1')
        return result
        
class CustomHandlerLineCollection(HandlerLineCollection):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        artists = super().create_artists(legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans)
        # Adjust line height to center in legend
        for artist in artists:
            artist.set_ydata([height / 2.0, height / 2.0])
        return artists

class CustomHandlerPathCollection(HandlerPathCollection):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        artists = super().create_artists(legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans)
        # Modify the path collection offsets to center the markers in the legend
        for artist in artists:
            offsets = np.array([[width / 2.0, height / 2.0]])
            artist.set_offsets(offsets)
        return artists

CUSTOM_HANDLER_MAP = {LineCollection: CustomHandlerLineCollection(),
                      PathCollection: CustomHandlerPathCollection()}

TEMPLATE_STYLES = {
    'default': {
        'figure':{
            'figsize': (11.111, 8.333),
            'dpi': 72,
            'facecolor': "#FFFFFF"
        },
        'legend_Line2D': {
            'linewidth': 3
        },
        'legend_border': {
            'edgecolor' : 'black',
            'linewidth' : 1
        },        
        'annotation':{
            'fontsize': 12
        },
        'axis': {
            'major_length': 16,
            'minor_length': 8,
            'major_width': 2,
            'minor_width': 1,
            'spine_width': 2,
            'labelsize': 20,
            'offsetlabelsize': 20,
            'tick_bothsides': True,
            'x_axis_styles': {},
            'y_axis_styles': {}
        },
        'xtick':{
            'format': 'numeric',
            'locator': 'auto',
            'steps': None,
            'prune': None,
            'integer': False
        },
        'ytick':{
            'format': 'numeric',
            'locator': 'auto',
            'steps': None,
            'prune': None,
            'integer': False
        },        
        'xlabel': {
            'fontsize': 22,
            'loc' : 'right',
            'labelpad': 10
        },
        'ylabel': {
            'fontsize': 22,
            'loc' : 'top',
            'labelpad': 10
        },
        'title':{
            'fontsize': 20,
            'loc': 'center',
            'pad': 10
        },
        'text':{
            'fontsize': 20,
            'verticalalignment': 'top',
            'horizontalalignment': 'left'
        },
        'plot':{
            'linewidth': 2
        },
        'hist': {
            'linewidth': 2
        },
        'errorbar': {
            "marker": 'x',
            "linewidth": 0,
            "markersize": 0,
            "elinewidth": 1,
            "capsize": 2,
            "capthick": 1
        },
        'fill_between': {
            "alpha": 0.5
        },
        'legend':{
            "fontsize": 20,
            "columnspacing": 0.8
        },
        'ratio_frame':{
            'height_ratios': (3, 1),
            'hspace': 0.07            
        },
        'barh': {
            'height': 0.5
        },
        'bar': {
        },
        'colorbar': {
            'fraction': 0.15, 
            'shrink': 1.
        },
        'contour':{
            'linestyles': 'solid',
            'linewidths': 3            
        },
        'contourf':{
            'alpha': 0.5,
            'zorder': 0
        },
        'colorbar_axis': {
            'labelsize': 20,
            'y_axis_styles': {
                'labelleft': False,
                'labelright': True,
                'left': False,
                'right': True,
                'direction': 'out'
            }
        },
        'colorbar_label': {
            'fontsize': 22,
            'labelpad': 0
        },
        'clabel': {
            'inline': True,
            'fontsize': 10            
        },
        'line': {
        },
        'line_collection': {
        },
        'comp.hist': {
        }
    }
}

TEMPLATE_ANALYSIS_LABEL_OPTIONS = {
    'default': {
        'status': 'int',
        'loc': (0.05, 0.95),
        'fontsize': 25
    },
    'ATLAS_Run2': {
        'colab': 'ATLAS',
        'status': 'int', 
        'energy' : '13 TeV', 
        'lumi' : "140 fb$^{-1}$",
        'fontsize': 25
    }
}

AXIS_LOCATOR_MAPS = {
    'auto': AutoLocator,
    'maxn': MaxNLocator
}

def handle_has_label(handle):
    try:
        label = handle.get_label()
        has_label = (label and not label.startswith('_'))
    except:
        has_label = False
    return has_label

def parse_templated_options(template: Dict[str, Dict],
                            inst_value: Optional[Union[Dict, str]] = None,
                            cls_value: Optional[Union[Dict, str]] = None,
                            use_default: bool = True):
    if use_default:
        default_value = template.get('default', {})
    else:
        default_value = {}

    mapping = {
        'instance': inst_value,
        'class': cls_value,
        'default': default_value
    }

    options = {}
    copied = False
    for key, value in mapping.items():
        if not value:
            continue
        if isinstance(value, str):
            if value not in template:
                raise ValueError(f'Undefined template: {value}')
            value = template[value]
        assert isinstance(value, dict)
        if not options:
            options = value
        else:
            options = combine_dict(value, options)
            copied = True
    if not copied:
        options = combine_dict(options)
    return options 
    
def parse_styles(inst_value: Optional[Union[Dict, str]] = None,
                 cls_value: Optional[Union[Dict, str]] = None,
                 use_default: bool = True):
    return parse_templated_options(template=TEMPLATE_STYLES,
                                   inst_value=inst_value,
                                   cls_value=cls_value,
                                   use_default=use_default)

def parse_analysis_label_options(inst_value: Optional[Union[Dict, str]] = None,
                                 cls_value: Optional[Union[Dict, str]] = None,
                                 use_default: bool = True):
    # do not draw analysis label
    if (inst_value is None) and (cls_value is None) and (not use_default):
        return None
    return parse_templated_options(template=TEMPLATE_ANALYSIS_LABEL_OPTIONS,
                                   inst_value=inst_value,
                                   cls_value=cls_value,
                                   use_default=use_default)

def ratio_frame(logx:bool=False, logy:bool=False,
                logy_lower:Optional[bool]=False,
                styles:Optional[Union[Dict, str]]=None,
                analysis_label_options:Optional[Union[Dict, str]]=None,
                prop_cycle:Optional[List[str]]=None,
                prop_cycle_lower:Optional[List[str]]=None,
                figure_index:Optional[int]=None):
    if figure_index is None:
        plt.clf()
    else:
        plt.figure(figure_index)
    styles = parse_styles(styles)
    gridspec_kw = {
        "height_ratios": styles['ratio_frame']['height_ratios'],
        "hspace": styles['ratio_frame']['hspace']
    }
    fig, (ax_main, ax_ratio) = plt.subplots(nrows=2, ncols=1, gridspec_kw=gridspec_kw,
                                            sharex=True, **styles['figure'])
    
    if logx:
        ax_main.set_xscale('log')
        ax_ratio.set_xscale('log')

    if logy_lower is None:
        logy_lower = logy
        
    if logy:
        ax_main.set_yscale('log')

    if logy_lower:
        ax_ratio.set_yscale('log')
    
    ax_main_styles = combine_dict(styles['axis'], {"x_axis_styles": {"labelbottom": False}})
    format_axis_ticks(ax_main, x_axis=True, y_axis=True, xtick_styles=styles['xtick'],
                      ytick_styles=styles['ytick'], **ax_main_styles)
    format_axis_ticks(ax_ratio, x_axis=True, y_axis=True, xtick_styles=styles['xtick'],
                      ytick_styles=styles['ytick'], **styles['axis'])
    
    if analysis_label_options is not None:
        draw_analysis_label(ax_main, text_options=styles['text'], **analysis_label_options)
        
    if prop_cycle is not None:
        ax_main.set_prop_cycle(prop_cycle)

    if prop_cycle_lower is None:
        prop_cycle_lower = prop_cycle

    if prop_cycle_lower is not None:
        ax_ratio.set_prop_cycle(prop_cycle_lower)
    
    return ax_main, ax_ratio

def single_frame(logx:bool=False, logy:bool=False, 
                 styles:Optional[Union[Dict, str]]=None,
                 analysis_label_options:Optional[Union[Dict, str]]=None,
                 prop_cycle:Optional[List[str]]=None,
                 figure_index:Optional[int]=None):
    if figure_index is None:
        plt.clf()
    else:
        plt.figure(figure_index)
    styles = parse_styles(styles)
    fig, ax = plt.subplots(nrows=1, ncols=1, **styles['figure'])
    
    if logx:
        ax.set_xscale('log')
    if logy:
        ax.set_yscale('log')
        
    format_axis_ticks(ax, x_axis=True, y_axis=True, xtick_styles=styles['xtick'],
                      ytick_styles=styles['ytick'], **styles['axis'])
    
    if analysis_label_options is not None:
        draw_analysis_label(ax, text_options=styles['text'], **analysis_label_options)
        
    if prop_cycle is not None:
        ax.set_prop_cycle(prop_cycle)
    
    return ax

def suggest_markersize(nbins:int):
    bin_max  = 200
    bin_min  = 40
    size_max = 8
    size_min = 2
    if nbins <= bin_min:
        return size_max
    elif (nbins > bin_min) and (nbins <= bin_max):
        return ((size_min - size_max) / (bin_max - bin_min))*(nbins - bin_min) + size_max
    return size_min

def format_axis_ticks(ax, x_axis=True, y_axis=True, major_length:int=16, minor_length:int=8,
                      spine_width:int=2, major_width:int=2, minor_width:int=1, direction:str='in',
                      label_bothsides:bool=False, tick_bothsides:bool=False,
                      labelsize:Optional[int]=None,
                      offsetlabelsize:Optional[int]=None,
                      x_axis_styles:Optional[Dict]=None, 
                      y_axis_styles:Optional[Dict]=None,
                      xtick_styles:Optional[Dict]=None,
                      ytick_styles:Optional[Dict]=None):
    if x_axis:
        if (ax.get_xaxis().get_scale() != 'log'):
            ax.xaxis.set_minor_locator(AutoMinorLocator())
        styles = {"labelsize":labelsize}
        styles['labeltop'] = label_bothsides
        #styles['labelbottom'] = True
        styles['top'] = tick_bothsides
        styles['bottom'] = True
        styles['direction'] = direction
        if x_axis_styles is not None:
            styles.update(x_axis_styles)
        ax.tick_params(axis="x", which="major", length=major_length,
                       width=major_width, **styles)
        ax.tick_params(axis="x", which="minor", length=minor_length,
                       width=minor_width, **styles)
    if y_axis:
        if (ax.get_yaxis().get_scale() != 'log'):
            ax.yaxis.set_minor_locator(AutoMinorLocator())    
        styles = {"labelsize":labelsize}
        #styles['labelleft'] = True
        styles['labelright'] = label_bothsides
        styles['left'] = True
        styles['right'] = tick_bothsides
        styles['direction'] = direction
        if y_axis_styles is not None:
            styles.update(y_axis_styles)
        ax.tick_params(axis="y", which="major", length=major_length,
                       width=major_width, **styles)
        ax.tick_params(axis="y", which="minor", length=minor_length,
                       width=minor_width, **styles)
        
    for axis in ['top','bottom','left','right']:
        ax.spines[axis].set_linewidth(spine_width)
        
    set_axis_tick_styles(ax.xaxis, xtick_styles)
    set_axis_tick_styles(ax.yaxis, ytick_styles)

    # take care of offset labels
    if offsetlabelsize is None:
        offsetlabelsize = labelsize

    xaxis_offset_text = ax.xaxis.get_offset_text().get_text()
    if xaxis_offset_text:
        ax.xaxis.get_offset_text().set_fontsize(offsetlabelsize)
        ax.xaxis.labelpad = ax.xaxis.labelpad + ax.xaxis.get_offset_text().get_fontsize()
    yaxis_offset_text = ax.yaxis.get_offset_text().get_text()
    if yaxis_offset_text:
        ax.yaxis.get_offset_text().set_fontsize(offsetlabelsize)
        ax.yaxis.labelpad = ax.yaxis.labelpad + ax.yaxis.get_offset_text().get_fontsize()

    if (xaxis_offset_text or yaxis_offset_text) and (plt.gca().__class__.__name__ != "AxesSubplot"):
        plt.tight_layout()

def set_axis_tick_styles(ax, styles=None):   
    if styles is None:
        return None
  
    fmt = styles['format']
    if fmt is not None:
        formatter = None
        if isinstance(fmt, str):
            if fmt == 'numeric':
                if ax.get_scale() == "log":
                    formatter = LogNumericFormatter()
                else:
                    formatter = NumericFormatter()
        if isinstance(fmt, Formatter):
            formatter = fmt
        if formatter is None:
            raise ValueError(f"unsupported axis tick format {fmt}")
        ax.set_major_formatter(formatter)
        
    if ax.get_scale() == "log":
        return None
    
    locator = ax.get_major_locator()
    
    if isinstance(locator, (AutoLocator, MaxNLocator)):
        new_locator = AXIS_LOCATOR_MAPS.get(styles['locator'].lower(), type(locator))()
        try:
            available_params = list(new_locator.default_params)
        except:
            available_params = ['steps', 'prune', 'integer']
        locator_params = {}
        for param in available_params:
            value = styles.get(param, None)
            if value is not None:
                locator_params[param] = value
        new_locator.set_params(**locator_params)
        ax.set_major_locator(new_locator)

def centralize_axis(ax: Axes, which: str = 'y', ref_value: float = 0, padding: float = 0.1) -> None:
    """
    Centralize the axis around a reference value.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axis to be centralized.
    which : str, optional
        The axis to centralize. 'x' for x-axis, 'y' for y-axis. Default is 'y'.
    ref_value : float, optional
        The reference value around which the axis will be centralized. Default is 0.
    padding : float, optional
        The padding applied around the data to create space. Default is 0.1.
    
    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots()
    >>> ax.plot([1, 2, 3], [2, 4, 6])
    >>> centralize_axis(ax, which='y', ref_value=3)
    """
    if which not in {'x', 'y'}:
        raise ValueError('axis to centralize must be either "x" or "y"')
    
    if which == 'x':
        get_scale = ax.get_xscale
        get_lim = ax.get_xlim
        set_lim = ax.set_xlim
    elif which == 'y':
        get_scale = ax.get_yscale
        get_lim = ax.get_ylim
        set_lim = ax.set_ylim
        
    if get_scale() == 'log':
        raise ValueError('cannot centralize on a logarithmic axis')
    
    lim = get_lim()
    delta = max(abs(ref_value - lim[0]), abs(lim[1] - ref_value))
    pad = (lim[1] - lim[0]) * padding if padding else 0.
    new_lim = (ref_value - delta - pad, ref_value + delta + pad)
    set_lim(*new_lim)

def parse_transform(target: Optional[str] = None) -> Optional[transforms.Transform]:
    """
    Parse a string into a Matplotlib transform.

    Parameters
    ----------
    target : Optional[str], default: None
        The string representation of the transformation target.
        Possible values: 'figure', 'axis', 'data', or an empty string.
        
        - 'figure': Transform relative to the figure.
        - 'axis': Transform relative to the axes.
        - 'data': Transform relative to the data coordinates.
        - None or '': Returns None.

    Returns
    -------
    transform : Optional[transforms.Transform]
        The corresponding transformation object. Returns None if the input is None or an empty string.

    Examples
    --------
    >>> transform_figure = parse_transform('figure')
    >>> transform_data = parse_transform('data')
    """
    if target == 'figure':
        fig = plt.gcf()
        if fig is None:
            raise ValueError("No current figure available for 'figure' transform")
        return fig.transFigure
    elif target == 'axis':
        ax = plt.gca()
        if ax is None:
            raise ValueError("No current axis available for 'axis' transform")
        return ax.transAxes
    elif target == 'data':
        ax = plt.gca()
        if ax is None:
            raise ValueError("No current axis available for 'data' transform")
        return ax.transData
    elif not target:
        return None
    else:
        raise ValueError(f"Invalid transform target: '{target}'")

def create_transform(transform_x: str = 'axis', transform_y: str = 'axis') -> transforms.Transform:
    """
    Create a composite transformation from two string representations of transformations.

    Parameters
    ----------
    transform_x : str, optional
        The string representation of the transformation for the x-direction.
    transform_y : str, optional
        The string representation of the transformation for the y-direction.

    Returns
    -------
    transform : matplotlib.transforms.Transform
        The composite transformation object.

    Examples
    --------
    >>> combined_transform = create_transform('axis', 'data')

    """
    transform = transforms.blended_transform_factory(parse_transform(transform_x),
                                                     parse_transform(transform_y))
    return transform

def get_artist_dimension(artist):
    """
    Get the dimensions of an artist's bounding box in axis coordinates.

    This function calculates the dimensions (x-min, x-max, y-min, y-max) of an artist's
    bounding box in axis coordinates based on the provided artist.

    Parameters
    ----------
    artist : matplotlib.artist.Artist
        The artist for which dimensions need to be calculated.

    Returns
    -------
    xmin, xmax, ymin, ymax : float
        The calculated dimensions of the artist's bounding box in axis coordinates.

    Example
    -------
    >>> from matplotlib.patches import Rectangle
    >>> rectangle = Rectangle((0.2, 0.3), 0.4, 0.4)
    >>> xmin, xmax, ymin, ymax = get_artist_dimension(rectangle)

    """

    axis = plt.gca()
    plt.gcf().canvas.draw()

    # Get the bounding box of the artist in display coordinates
    box = artist.get_window_extent()

    # Transform the bounding box to axis coordinates
    points = box.transformed(axis.transAxes.inverted()).get_points().transpose()

    xmin = np.min(points[0])
    xmax = np.max(points[0])
    ymin = np.min(points[1])
    ymax = np.max(points[1])

    return xmin, xmax, ymin, ymax

def draw_sigma_bands(axis, ymax:float, height:float=1.0):
    # +- 2 sigma band
    axis.add_patch(Rectangle((-2, -height/2), 2*2, ymax + height/2, fill=True, color='yellow'))
    # +- 1 sigma band
    axis.add_patch(Rectangle((-1, -height/2), 1*2, ymax + height/2, fill=True, color='lime'))
    
def draw_sigma_lines(axis, ymax:float, height:float=1.0, **styles):
    y = [-height/2, ymax*height - height/2]
    axis.add_line(Line2D([-1, -1], y, **styles))
    axis.add_line(Line2D([+1, +1], y, **styles))
    axis.add_line(Line2D([0, 0], y, **styles)) 
    
def draw_hatches(axis, ymax, height=1.0, **styles):
    x_min    = axis.get_xlim()[0]
    x_max    = axis.get_xlim()[1]
    x_range  = x_max - x_min
    y_values = np.arange(0, height*ymax, 2*height) - height/2
    transform = create_transform(transform_x='axis', transform_y='data')
    for y in y_values:
        axis.add_patch(Rectangle((0, y), 1, 1, **styles, zorder=-1, transform=transform))

special_text_fontstyles = {
    re.compile(r'\\bolditalic\{(.*?)\}'): {
        "weight":"bold", "style":"italic"
    },
    re.compile(r'\\italic\{(.*?)\}'): {
        "style":"italic"
    },
    re.compile(r'\\bold\{(.*?)\}'): {
        "weight":"bold"
    }    
}
special_text_regex = re.compile("|".join([f"({regex.pattern.replace('(', '').replace(')', '')})" 
                                          for regex in special_text_fontstyles.keys()]))

def draw_text(axis, x:float, y:float, s:str,
              transform_x:str='axis',
              transform_y:str='axis',
              **styles):
    with change_axis(axis):
        transform = create_transform(transform_x, transform_y)
        components = special_text_regex.split(s)
        components = [component for component in components]
        xmax = x
        xmin = None
        for component in components:
            if component and special_text_regex.match(component):
                for regex, fontstyles in special_text_fontstyles.items():
                    match = regex.match(component)
                    if match:
                        text = axis.text(xmax, y, match.group(1), transform=transform,
                                         **styles, **fontstyles)
                        break
            else:
                text = axis.text(xmax, y, component, transform=transform, **styles)
            xmin_, xmax, ymin, ymax = get_artist_dimension(text)
            if xmin is None:
                xmin = xmin_
    return xmin, xmax, ymin, ymax

def draw_multiline_text(axis, x:float, y:float,
                        s:str, dy:float=0.01,
                        transform_x:str='axis',
                        transform_y:str='axis',
                        **styles):
    components = s.split("//")
    for component in components:
        _, _, y, _ = draw_text(axis, x, y, component,
                                  transform_x=transform_x,
                                  transform_y=transform_y,
                                  **styles)
        y -= dy
        transform_x, transform_y = 'axis', 'axis'
        
@contextmanager
def change_axis(axis):
    """
    Temporarily change the current axis to the specified axis within a context.

    Parameters
    ----------
    axis : matplotlib.axes._base.Axes
        The axis to which the current axis will be temporarily changed.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from contextlib import contextmanager

    >>> @contextmanager
    ... def change_axis(axis):
    ...     current_axis = plt.gca()
    ...     plt.sca(axis)
    ...     yield
    ...     plt.sca(current_axis)

    >>> fig, axes = plt.subplots(1, 2)
    >>> with change_axis(axes[0]):
    ...     plt.plot([1, 2, 3], [4, 5, 6])
    ...     plt.title('First Axis')
    
    """
    current_axis = plt.gca()
    plt.sca(axis)
    yield
    plt.sca(current_axis)

def draw_analysis_label(axis, loc=(0.05, 0.95), fontsize:float=25, status:str='int',
                        energy:Optional[str]=None, lumi:Optional[str]=None,
                        colab:Optional[str]='ATLAS', main_text:Optional[str]=None,
                        extra_text:Optional[str]=None, dy:float=0.02, dy_main:float=0.01,
                        transform_x:str='axis', transform_y:str='axis',
                        vertical_align:str='top', horizontal_align:str='left',
                        text_options:Optional[Dict]=None):
    r"""
    Draw analysis label and additional texts on a given axis.
    
    Parameters
    ---------------------------------------------------------------
    axis: matplotlib.pyplot.axis
        Axis to be drawn on.
    loc: (float, float), default = (0.05, 0.95)
        The location of the analysis label and additional texts.
    fontsize: float, default = 25
        Font size of the analysis label and the status label.
    status: str or ResultStatus, default = 'int'
        Display text for the analysis status. Certain keywords can be used to convert
        automatically to the corresponding built-in status texts
        (see `ResultStatus`).
    energy: (optional) str
        Display text for the Center-of-mass energy. A prefix of "\sqrt{s} = " will be
        automatically appended to the front of the text.
    lumi: (optional) str
        Display text for the luminosity. It will be displayed as is.
    colab: (optional) str
        Display text for the collaboration involved in the analysis. It will be
        bolded and italised.
    main_text: (optional) str
        Main text to be displayed before the colab text. A new line
        can be added by adding a double-slash, i.e. "//". Use the "\bolditalic{<text>}"
        keyword for bold-italic styled text.            
    extra_text: (optional) str
        Extra text to be displayed after energy and luminosity texts. A new line
        can be added by adding a double-slash, i.e. "//". Use the "\bolditalic{<text>}"
        keyword for bold-italic styled text.
    dy: float, default = 0.05
        Vertical separation between each line of the sub-texts in the axis coordinates.
    dy_main: float, default = 0.02
        Vertical separation between each line of the main-texts in the axis coordinates.
    transform_x: str, default = 'axis'
        Coordinate transform for the x location of the analysis label.
    transform_y: str, default = 'axis'
        Coordinate transform for the y location of the analysis label.
    vertical_align: str, default = 'top'
        Vertical alignment of the analysis label.
    horizontal_align: str, default = 'top'
        Horizontal alignment of the analysis label.
    text_options: (optional), dict
        A dictionary specifying the styles for drawing texts.
    """
    try:
        status_text = ResultStatus.parse(status).display_text
    except:
        status_text = status
    
    with change_axis(axis):
        xmin, ymin = loc
        main_texts = []
        if main_text is not None:
            main_texts.extend(main_text.split("//"))
        if colab is not None:
            # add collaboration and status text
            colab_text = r"\bolditalic{" + colab + "}  " + status_text
            main_texts.append(colab_text)
        for text in main_texts:
            _, _, ymin, _ = draw_text(axis, xmin, ymin, text,
                                      fontsize=fontsize,
                                      transform_x=transform_x,
                                      transform_y=transform_y,
                                      horizontalalignment=horizontal_align,
                                      verticalalignment=vertical_align)
            ymin -= dy_main
            transform_x, transform_y = 'axis', 'axis'
        
    # draw energy and luminosity labels as well as additional texts
    elumi_text = []
    if energy is not None:
        elumi_text.append(r"$\sqrt{s} = $" + energy )
    if lumi is not None:
        elumi_text.append(lumi)
    elumi_text = ", ".join(elumi_text)

    all_texts = []
    if elumi_text:
        all_texts.append(elumi_text)

    if extra_text is not None:
        all_texts.extend(extra_text.split("//"))

    if text_options is None:
        text_options = {}

    for text in all_texts:
        _, _, ymin, _ = draw_text(axis, xmin, ymin - dy, text, **text_options)

def is_edgy_polygon(handle):
    """
    Check if a legend handle represents a polygon with only edges and no fill.

    Parameters
    ----------
    handle : matplotlib.patches.Polygon
        The legend handle to be checked.

    Returns
    -------
    bool
        True if the provided legend handle represents an edgy polygon (only edges, no fill).
        False if the provided legend handle does not meet the criteria of an edgy polygon.

    Examples
    --------
    >>> from matplotlib.patches import Polygon
    >>> polygon_handle = Polygon([(0, 0), (1, 1), (2, 0)], edgecolor='black', fill=False)
    >>> is_edgy_polygon(polygon_handle)
    True
    """
    if not isinstance(handle, Polygon):
        return False

    if np.sum(handle.get_edgecolor()) == 0:
        return False

    if handle.get_fill():
        return False

    return True

def resolve_handle_label(handle, raw: bool = False):
    if raw:
        if hasattr(handle, 'get_label'):
            return handle, handle.get_label()
        return handle, '_nolegend_'
    if isinstance(handle, Container):
        label = handle.get_label()
        if label.startswith('_'):
            return resolve_handle_label(handle[0])
    elif isinstance(handle, list):
        return resolve_handle_label(handle[0])
    elif isinstance(handle, tuple):
        _, label = resolve_handle_label(handle[0])
        handle = tuple([h[0] if (isinstance(h, list) and len(h) == 1) \
                        else h for h in handle])
    elif hasattr(handle, 'get_label'):
        label = handle.get_label()
    else:
        raise RuntimeError('unable to extract label from the handle')
    return handle, label
    
def remake_handles(handles:List, polygon_to_line:bool=True, fill_border:bool=True,
                   line2d_styles:Optional[Dict]=None, border_styles:Optional[Dict]=None):
    new_handles = []
    for handle in handles:
        new_subhandles = []
        if isinstance(handle, (list, tuple)):
            subhandles = handle
        else:
            subhandles = [handle]
        for subhandle in subhandles:
            if ((polygon_to_line) and is_edgy_polygon(subhandle)):
                    line2d_styles = combine_dict(line2d_styles)
                    subhandle = Line2D([], [], color=subhandle.get_edgecolor(),
                                       linestyle=subhandle.get_linestyle(),
                                       label=subhandle.get_label(),
                                       **line2d_styles)
            new_subhandles.append(subhandle)
            if fill_border and isinstance(subhandle, PolyCollection):
                border_styles = combine_dict(border_styles)
                border_handle = Rectangle((0, 0), 1, 1, facecolor='none',
                                          **border_styles)
                new_subhandles.append(border_handle)
        if len(new_subhandles) == 1:
            new_subhandles = new_subhandles[0]
        else:
            new_subhandles = tuple(new_subhandles)
        new_handles.append(new_subhandles)
    return new_handles


def isolate_contour_styles(styles: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Converts keyword arguments for contour or contourf to a list of 
    styles for each contour level, ensuring that styles are consistently applied
    across different levels.

    Parameters
    ----------
    styles : dict
        Dictionary of keyword arguments passed to contour or contourf. Keys can include
        'linestyles', 'linewidths', 'colors', and 'alpha', each of which can be a single value 
        or a sequence of values.

    Returns
    -------
    list of dict
        A list of dictionaries, each corresponding to the styles for one contour level. If
        all styles are single values, the same dictionary is repeated for each contour level.
        If sequences are passed for any styles, the function ensures that the lengths of 
        those sequences are consistent.

    Raises
    ------
    ValueError
        If the lengths of the sequences for different styles are inconsistent.
    """
    # Map input style names to matplotlib properties
    style_key_map = {
        'linestyles': 'linestyle',
        'linewidths': 'linewidth',
        'colors': 'color',
        'alpha': 'alpha'
    }

    # Extract relevant styles from the input dictionary
    relevant_styles = {
        new_name: styles[old_name] for old_name, new_name in style_key_map.items() if old_name in styles
    }

    # Determine the size (length) of each style property
    sizes = []
    for style in relevant_styles.values():
        if isinstance(style, Sequence) and not isinstance(style, str):
            sizes.append(len(style))
        else:
            sizes.append(1)

    # Handle case where there are no styles provided
    if not sizes:
        return repeat({})

    # Check for consistent sizes (if multiple sequences are provided)
    unique_sizes = np.unique([size for size in sizes if size != 1])
    if len(unique_sizes) > 1:
        raise ValueError("Contour styles have inconsistent sizes.")
    
    # Get the maximum size (this will determine the number of contour levels)
    max_size = np.max(sizes)

    # If all styles are scalar, repeat the same dictionary
    if max_size == 1:
        return repeat(relevant_styles)

    # Create a list of dictionaries, each corresponding to a contour level
    list_styles = []
    for i in range(max_size):
        level_styles = {
            key: value if sizes[j] == 1 else value[i]
            for j, (key, value) in enumerate(relevant_styles.items())
        }
        list_styles.append(level_styles)

    return list_styles

def get_axis_limits(ax, xmin: Optional[float] = None, xmax: Optional[float] = None,
                    ymin: Optional[float] = None, ymax: Optional[float] = None,
                    ypadlo: Optional[float] = None, ypadhi: Optional[float] = None,
                    ypad: Optional[float] = None):
    
    xlim = list(ax.get_xlim())
    ylim = list(ax.get_ylim())

    # Update x-limits if provided
    if xmin is not None:
        xlim[0] = xmin
    if xmax is not None:
        xlim[1] = xmax

    # Check conflicting padding values
    if (ypad is not None) and (ypadhi is not None):
        raise ValueError(f'Cannot set both `ypad` and `ypadhi`.')

    # If ypad is set, use it for upper padding
    if ypad is not None:
        ypadhi = ypad

    # Determine the lower and upper paddings
    if (ypadhi is not None) or (ypadlo is not None):
        
        ypads = (ypadlo or 0, ypadhi or 0)
    
        if not (0 <= ypads[0] <= 1):
            raise ValueError('`ypadlo` must be between 0 and 1.')
        if not (0 <= ypads[1] <= 1):
            raise ValueError('`ypadhi` must be between 0 and 1.')

        # Logarithmic scale adjustment
        if ax.get_yaxis().get_scale() == "log":
            if ylim[0] <= 0:
                raise ValueError("ymin must be positive in a logscale plot")
            new_ymin = ylim[1] / (ylim[1] / ylim[0]) ** (1 + ypads[0])
            new_ymax = ylim[0] * (ylim[1] / ylim[0]) ** (1 + ypads[1])
        else:
            # Linear scale adjustment
            range_y = ylim[1] - ylim[0]
            new_ymin = ylim[0] - range_y * ypads[0] / (1 - ypads[0] - ypads[1])
            new_ymax = ylim[1] + range_y * ypads[1] / (1 - ypads[0] - ypads[1])

        # Apply padding only if the corresponding value is set
        if ypads[0]:
            ylim[0] = new_ymin
        if ypads[1]:
            ylim[1] = new_ymax

    # Override y-limits if explicitly provided
    if ymin is not None:
        ylim[0] = ymin
    if ymax is not None:
        ylim[1] = ymax

    # Return the calculated xlim and ylim values
    return xlim, ylim
