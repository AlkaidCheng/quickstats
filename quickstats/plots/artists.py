from typing import Optional, Union, Any

from matplotlib.patches import Ellipse as Ellipse_mpl

from quickstats.core import mappings as mp
from quickstats.core.decorators import enhanced_dataclass
from quickstats.core.typing import ArrayLike
from .template import (
    TransformType,
    draw_multiline_text
)

StylesType = dict[str, Any]
StylesMapType = dict[str, StylesType]

def select_styles(
    styles_map: Optional[StylesMapType],
    keys: Union[str, tuple[str, ...]]
) -> tuple[Optional[StylesType], ...]:
    if styles_map is None:
        return (None,)
    if not keys:
        raise ValueError('Failed to selecte styles: no keys given')
    if isinstance(keys, str):
        keys = [keys]
    return (styles_map.get(key) for key in keys)

@enhanced_dataclass(kw_only=True)
class LazyArtist:

    label: Optional[str] = None
    # the artist's *kind*: a shared-defaults domain resolved beneath the
    # per-instance `domain` (its registry name), so every artist of a kind
    # inherits the kind's '<base_domain>.<key>' styles regardless of its name.
    # Distinct from the name -- it names the shared defaults, not the instance.
    base_domain: Optional[str] = None
    # include the un-domained base '<key>' entry underneath the kind, domain and
    # per-artist styles; set False for a self-contained artist that draws only
    # from its kind/domain (and its own) styles
    merge_base: bool = True
    # the style key the major color (resolved from color_map by draw_artists)
    # fills; 'color' works for every matplotlib artist, so subclasses rarely
    # override it (e.g. a scatter artist to 'c')
    color_key: str = 'color'

    def select_base_styles(
        self,
        base_styles_map: Optional[StylesMapType],
        keys: Union[str, tuple[str, ...]],
        domain: Optional[str] = None
    ) -> tuple[Optional[StylesType], ...]:
        """
        Resolve the base style components for `keys`, in increasing precedence:
        the plain '<key>' entry (when `merge_base`), then the kind
        '<base_domain>.<key>' entry, then the instance '<domain>.<key>' entry
        (when `domain` is given -- the artist's registry name). A single name
        drives its styles, label and color resolution, mirroring how
        AbstractPlot.get_target_styles resolves '<domain>.<artist>' entries and
        get_target_label / get_target_color resolve '<domain>.<name>'.
        """
        if base_styles_map is None:
            return (None,)
        if not keys:
            raise ValueError('Failed to select styles: no keys given')
        if isinstance(keys, str):
            keys = (keys,)
        components: list[Optional[StylesType]] = []
        for key in keys:
            if self.merge_base:
                components.append(base_styles_map.get(key))
            if self.base_domain is not None:
                components.append(base_styles_map.get(f'{self.base_domain}.{key}'))
            if domain is not None:
                components.append(base_styles_map.get(f'{domain}.{key}'))
        return tuple(components)

    def merge_styles(
        self,
        *components,
        label: Optional[str] = None,
        color: Optional[str] = None
    ) -> StylesType:
        styles = mp.concat(components, copy=True)
        effective_label = label if label is not None else self.label
        if effective_label:
            styles.setdefault('label', effective_label)
        if color is not None:
            styles[self.color_key] = color
        return styles

    def draw(
        self,
        ax,
        base_styles_map: Optional[StylesMapType],
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        raise NotImplementedError

@enhanced_dataclass(kw_only=True)
class SingleArtist(LazyArtist):

    styles: Optional[StylesType] = None

    def resolve_styles(
        self,
        base_styles_map: Optional[StylesMapType],
        keys: Union[str, tuple[str, ...]],
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ) -> dict[str, Any]:
        base_components = self.select_base_styles(base_styles_map, keys, domain)
        return self.merge_styles(*base_components, self.styles, label=label, color=color)

@enhanced_dataclass(kw_only=True)
class MixedArtist(LazyArtist):

    styles_map: Optional[StylesMapType] = None

    def resolve_styles(
        self,
        base_styles_map: Optional[StylesMapType],
        keys: Union[str, tuple[str, ...]],
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ) -> dict[str, Any]:
        base_components = self.select_base_styles(base_styles_map, keys, domain)
        custom_components = select_styles(self.styles_map, keys)
        return self.merge_styles(*base_components, *custom_components, label=label, color=color)

@enhanced_dataclass(kw_only=True)
class Point(SingleArtist):
    """Data structure for plot points."""

    x: float
    y: float

    label: Optional[str] = None
    styles: Optional[StylesType] = None

    def draw(
        self,
        ax,
        base_styles_map: Optional[StylesMapType] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(base_styles_map, keys=('plot', 'point'), domain=domain, label=label, color=color)
        handle = ax.plot(
            self.x,
            self.y,
            **styles
        )[0]
        return handle

@enhanced_dataclass(kw_only=True)
class VLine(SingleArtist):

    x: float
    ymin: float
    ymax: float

    def draw(
        self,
        ax,
        base_styles_map: Optional[StylesMapType] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(base_styles_map, keys=('line', 'vline'), domain=domain, label=label, color=color)
        handle = ax.axvline(
            self.x,
            self.ymin,
            self.ymax,
            **styles
        )
        return handle

@enhanced_dataclass(kw_only=True)
class HLine(SingleArtist):

    y: float
    xmin: float
    xmax: float

    def draw(
        self,
        ax,
        base_styles_map: Optional[StylesMapType] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(base_styles_map, keys=('line', 'hline'), domain=domain, label=label, color=color)
        handle = ax.axhline(
            self.y,
            self.xmin,
            self.xmax,
            **styles
        )
        return handle

@enhanced_dataclass(kw_only=True)
class FillBetween(SingleArtist):

    x: ArrayLike
    y1: ArrayLike
    y2: ArrayLike

    def draw(
        self,
        ax,
        base_styles_map: Optional[StylesMapType] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(base_styles_map, keys='fill_between', domain=domain, label=label, color=color)
        handle = ax.fill_between(
            self.x,
            self.y1,
            self.y2,
            **styles
        )
        return handle

@enhanced_dataclass(kw_only=True)
class Ellipse(SingleArtist):

    xy: tuple[float, float]
    width: float
    height: float
    angle: float

    def draw(
        self,
        ax,
        base_styles_map: Optional[StylesMapType] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(base_styles_map, keys='ellipse', domain=domain, label=label, color=color)
        handle = Ellipse_mpl(
            xy=self.xy,
            width=self.width,
            height=self.height,
            angle=self.angle,
            **styles
        )
        ax.add_patch(handle)
        return handle

@enhanced_dataclass(kw_only=True)
class ErrorBand(MixedArtist):

    x: ArrayLike
    y: ArrayLike
    yerrlo: Optional[ArrayLike] = None
    yerrhi: Optional[ArrayLike] = None
    xerr: Optional[ArrayLike] = None
    # when drawn without an error band, the line takes the band's fill color
    # (resolved at draw time from the same styles) instead of the plot color
    line_takes_fill_color: bool = False

    def draw(
        self,
        ax,
        base_styles_map: Optional[StylesMapType] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        plot_styles = self.resolve_styles(base_styles_map, keys='plot', domain=domain, label=label, color=color)
        fill_styles = self.resolve_styles(base_styles_map, keys='fill_between', domain=domain, label=label, color=color)
        no_band = (self.yerrlo is None) and (self.yerrhi is None)
        if no_band and self.line_takes_fill_color:
            fill_color = fill_styles.get('color')
            if fill_color is not None:
                plot_styles['color'] = fill_color
        handle_plot = ax.plot(
            self.x,
            self.y,
            **plot_styles
        )[0]

        if no_band:
            return handle_plot
        xerr = self.xerr or self.x
        handle_fill = ax.fill_between(
            xerr,
            self.yerrlo,
            self.yerrhi,
            **fill_styles
        )
        # the line handle goes last so it draws on top of the band in the
        # legend swatch (the band is otherwise opaque and hides the line)
        handle = (handle_fill, handle_plot)
        return handle

@enhanced_dataclass(kw_only=True)
class Annotation(SingleArtist):
    """Data structure for creating annotations."""

    text: str
    xy: tuple[float, float]

    def draw(
        self,
        ax,
        base_styles_map: Optional[StylesMapType] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(base_styles_map, keys='annotate', domain=domain, label=label, color=color)
        ax.annotate(
            self.text,
            self.xy,
            **styles
        )
        # handle for annotation is not supported
        return None

@enhanced_dataclass(kw_only=True)
class Text(SingleArtist):
    """Data structure for creating texts."""

    text: str
    x: float
    y: float
    dy: float = 0.01
    transform_x: Union[str, TransformType] = "axis"
    transform_y: Union[str, TransformType]= "axis"

    def draw(
        self,
        ax,
        base_styles_map: Optional[StylesMapType] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(base_styles_map, keys='text', domain=domain, label=label, color=color)
        draw_multiline_text(
            axis=ax,
            x=self.x,
            y=self.y,
            text=self.text,
            dy=self.dy,
            transform_x=self.transform_x,
            transform_y=self.transform_y,
            **styles
        )
        return None
