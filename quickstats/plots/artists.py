from typing import Optional, Union, Any, ClassVar

from matplotlib.patches import Ellipse as Ellipse_mpl

from quickstats import ScopeMap
from quickstats.core import mappings as mp
from quickstats.core.decorators import enhanced_dataclass
from quickstats.core.registries import get_registry, create_registry_metaclass
from quickstats.core.typing import ArrayLike, Real
from quickstats.concepts import Graph1D
from .core import StylesType
from .template import (
    PlottingError,
    ResultStatus,
    TransformType,
    draw_multiline_text,
    draw_text,
    normalize_text_styles,
)

StylesMapType = dict[str, StylesType]

# Registry of the plot artists, keyed by name: the matplotlib artist name
# (``'fill_between'``, ``'scatter'``, ...) or, for a composite artist with no
# single matplotlib counterpart, a descriptive name (``'error_band'``). Each
# concrete :class:`LazyArtist` auto-registers under its ``__registry_key__`` and
# declares the ``color_keys`` that ``color_map`` fills; retrieve a class by name
# with :func:`get_artist_class` and its color keys with
# :func:`get_artist_color_keys`.
_ARTIST_REGISTRY = get_registry('plot_artists')
_ArtistMeta = create_registry_metaclass(_ARTIST_REGISTRY)


def get_artist_class(name: Optional[str]) -> Optional[type]:
    """Return the registered artist class for the matplotlib artist ``name``, or None."""
    if name is None:
        return None
    return _ARTIST_REGISTRY.get(name)


def get_artist_color_keys(
    name: Optional[str],
    default: tuple[str, ...] = ('color',)
) -> tuple[str, ...]:
    """
    Return the styles keys that ``color_map`` fills for the artist named
    ``name``: e.g. ``('facecolor',)`` for a fill, ``('c',)`` for a scatter,
    ``('color',)`` (the default) for a line/marker or an unregistered name.
    """
    artist = get_artist_class(name)
    return artist.color_keys if artist is not None else default


# the styles keys, besides 'color', that pin the color an artist reads as,
# by matplotlib artist name: the marker edge and face of a line, the edge
# and face of a patch or collection, the 'colors' of a line collection
IDENTITY_COLOR_KEYS: dict[str, tuple[str, ...]] = {
    'plot': ('markeredgecolor', 'markerfacecolor'),
    'errorbar': ('markeredgecolor', 'markerfacecolor'),
    'step': ('markeredgecolor', 'markerfacecolor'),
    'axhline': ('markeredgecolor', 'markerfacecolor'),
    'axvline': ('markeredgecolor', 'markerfacecolor'),
    'bar': ('edgecolor', 'facecolor'),
    'barh': ('edgecolor', 'facecolor'),
    'hist': ('edgecolor', 'facecolor'),
    'stairs': ('edgecolor', 'facecolor'),
    'fill': ('edgecolor', 'facecolor'),
    'fill_between': ('edgecolor', 'facecolor'),
    'fill_betweenx': ('edgecolor', 'facecolor'),
    'scatter': ('edgecolor', 'facecolor'),
    'hlines': ('colors', 'edgecolor'),
    'vlines': ('colors', 'edgecolor'),
    'text': (),
    'annotate': (),
}

# matplotlib's short color aliases, read as their long names
COLOR_KEY_ALIASES: dict[str, str] = {
    'c': 'color',
    'fc': 'facecolor',
    'ec': 'edgecolor',
    'mfc': 'markerfacecolor',
    'mec': 'markeredgecolor',
}


#: The styles keys matplotlib artists take a color through, by long name.
COLOR_KEYS: frozenset[str] = frozenset({
    'color', 'facecolor', 'edgecolor', 'facecolors', 'edgecolors', 'colors',
    'markerfacecolor', 'markeredgecolor', 'ecolor',
})

# the spellings of the color key, the one that sets every component
_COLOR_SPELLINGS = frozenset({'color', *(short for short, long in COLOR_KEY_ALIASES.items() if long == 'color')})


def inherit_style_colors(styles: StylesType, source: StylesType) -> None:
    """
    Fill in the colors a styles dict does not name from another styles
    dict for the same artist.

    Every color key `source` names (:data:`COLOR_KEYS`, under either
    spelling) is set on `styles` unless `styles` names it under either
    spelling, keeping the spelling `source` uses. A `styles` naming
    ``color`` inherits nothing, since ``color`` sets every component.
    Complements :func:`~quickstats.plots.template.inherit_artist_colors`,
    which reads the colors off a drawn artist instead.

    Parameters
    ----------
    styles : StylesType
        The draw options to complete, changed in place.
    source : StylesType
        The draw options of the same artist to take the colors from.

    Examples
    --------
    >>> masked = {'alpha': 0.5, 'ec': 'blue'}
    >>> inherit_style_colors(masked, {'fc': 'red', 'edgecolor': 'black'})
    >>> masked
    {'alpha': 0.5, 'ec': 'blue', 'fc': 'red'}
    """
    if styles.keys() & _COLOR_SPELLINGS:
        return
    named = {COLOR_KEY_ALIASES.get(key, key) for key in styles}
    for key, value in source.items():
        name = COLOR_KEY_ALIASES.get(key, key)
        if name in COLOR_KEYS and name not in named:
            styles[key] = value


def has_color_specification(
    styles: StylesType,
    artist: Optional[str] = None
) -> bool:
    """
    Return whether a styles dict pins the color an artist reads as.

    ``color`` sets every component of any artist and always counts. So does
    a key the identity of `artist` is read from (:data:`IDENTITY_COLOR_KEYS`):
    the marker edge or face of a line or error bar, the edge or face of a
    bar, histogram, fill or scatter, ``colors`` of a line collection. A key
    that colors another component only, such as ``ecolor`` on an error bar,
    is not a specification: the artist's own color stays open to be taken
    from the color cycle or inherited from another artist. matplotlib's
    short aliases (``c``, ``fc``, ``ec``, ``mfc``, ``mec``) read as their
    long names.

    Parameters
    ----------
    styles : StylesType
        The styles the artist is drawn with.
    artist : str, optional
        The matplotlib artist name the styles are for. Without it, or for a
        name not listed, any of the identity keys counts.

    Returns
    -------
    bool
        True if the styles name the artist's color.

    Examples
    --------
    >>> has_color_specification({'ecolor': 'k'}, 'errorbar')
    False
    >>> has_color_specification({'mec': 'k'}, 'errorbar')
    True
    >>> has_color_specification({'facecolor': 'red'}, 'fill_between')
    True
    """
    keys = {COLOR_KEY_ALIASES.get(key, key) for key in styles}
    if 'color' in keys:
        return True
    if artist in IDENTITY_COLOR_KEYS:
        identity = IDENTITY_COLOR_KEYS[artist]
    else:
        identity = {key for keys_ in IDENTITY_COLOR_KEYS.values() for key in keys_}
    return not keys.isdisjoint(identity)


# The matplotlib artists that color a scalar field through a colormap
# (``cmap`` and ``norm``) instead of taking a discrete color: a mesh, an
# image, a contour set. A mapped color has no key to fill on one; a mapped
# colormap fills its ``cmap``.
FIELD_ARTISTS: frozenset[str] = frozenset({
    'contour',
    'contourf',
    'hexbin',
    'imshow',
    'pcolor',
    'pcolormesh',
    'tricontour',
    'tricontourf',
})


def is_field_artist(name: Optional[str]) -> bool:
    """
    Whether ``name`` names a field artist: one whose color is a colormap over
    a scalar field rather than a discrete color (see :data:`FIELD_ARTISTS`).
    """
    return name in FIELD_ARTISTS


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

class _GlobalBase:
    """The default :attr:`LazyArtist.base_domain`: merge onto the first-level
    ``'<key>'`` entry."""
    def __repr__(self) -> str:
        return 'GLOBAL_BASE'


GLOBAL_BASE = _GlobalBase()
BaseDomainType = Union[str, None, _GlobalBase]


@enhanced_dataclass(kw_only=True)
class LazyArtist(metaclass=_ArtistMeta):

    # the registry name of a concrete artist: its matplotlib artist name, or a
    # descriptive name for a composite (see the module registry). The base
    # classes keep '_base' so they are not registered.
    __registry_key__ = '_base'
    # the styles keys the major color (resolved from color_map, by draw_artists
    # here and by get_target_styles for plot-class artists) fills; 'color' works
    # for every line/marker, a fill overrides to 'facecolor', a scatter to 'c'
    color_keys: ClassVar[tuple[str, ...]] = ('color',)

    label: Optional[str] = None
    # what the artist's own styles are merged onto, in one of three states:
    #   GLOBAL_BASE (the default): the first-level '<key>' entry
    #   '<domain>': the '<domain>.<key>' entry, in its place
    #   None: nothing; the artist's styles stand alone
    base_domain: BaseDomainType = GLOBAL_BASE

    def select_base_styles(
        self,
        style_map: Optional[ScopeMap[StylesType]],
        keys: Union[str, tuple[str, ...]],
        domain: Optional[str] = None
    ) -> tuple[Optional[StylesType], ...]:
        """
        Resolve the base style components for `keys`, in increasing precedence:
        the artist's base entry, named by :attr:`base_domain` and absent when
        that is None, then the '<domain>.<key>' entry when `domain` is given.
        """
        if style_map is None:
            return (None,)
        if not keys:
            raise ValueError('Failed to select styles: no keys given')
        if isinstance(keys, str):
            keys = (keys,)
        components: list[Optional[StylesType]] = []
        for key in keys:
            if self.base_domain is GLOBAL_BASE:
                components.append(style_map.get(key))
            elif self.base_domain is not None:
                components.append(style_map.get(
                    style_map.join(self.base_domain, key)
                ))
            if domain is not None:
                components.append(style_map.get(style_map.join(domain, key)))
        return tuple(components)

    def _color_keys_for(self, keys: Union[str, tuple[str, ...]]) -> tuple[str, ...]:
        """
        The color keys a ``color`` override fills when resolving ``keys``: a
        single registered artist name resolves that artist's color keys; a
        tuple falls back to this artist's :attr:`color_keys`.
        """
        return get_artist_color_keys(keys) if isinstance(keys, str) else self.color_keys

    def merge_styles(
        self,
        *components,
        label: Optional[str] = None,
        color: Optional[str] = None,
        color_keys: Optional[tuple[str, ...]] = None
    ) -> StylesType:
        styles = mp.concat(components, copy=True)
        effective_label = label if label is not None else self.label
        if effective_label:
            styles.setdefault('label', effective_label)
        if color is not None:
            for color_key in (self.color_keys if color_keys is None else color_keys):
                styles[color_key] = color
        return styles

    def draw(
        self,
        ax,
        style_map: Optional[ScopeMap[StylesType]],
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        """
        Draw the artist on ``ax``, resolving styles from ``style_map``;
        returns the handle for the legend entry, or None for artists with no
        legend representation.
        """
        raise NotImplementedError

@enhanced_dataclass(kw_only=True)
class SingleArtist(LazyArtist):

    styles: Optional[StylesType] = None

    def resolve_styles(
        self,
        style_map: Optional[ScopeMap[StylesType]],
        keys: Union[str, tuple[str, ...]],
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ) -> dict[str, Any]:
        base_components = self.select_base_styles(style_map, keys, domain)
        return self.merge_styles(*base_components, self.styles, label=label, color=color,
                                 color_keys=self._color_keys_for(keys))

@enhanced_dataclass(kw_only=True)
class MixedArtist(LazyArtist):

    styles_map: Optional[StylesMapType] = None

    def resolve_styles(
        self,
        style_map: Optional[ScopeMap[StylesType]],
        keys: Union[str, tuple[str, ...]],
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ) -> dict[str, Any]:
        base_components = self.select_base_styles(style_map, keys, domain)
        custom_components = select_styles(self.styles_map, keys)
        return self.merge_styles(*base_components, *custom_components, label=label, color=color,
                                 color_keys=self._color_keys_for(keys))

@enhanced_dataclass(kw_only=True)
class Point(SingleArtist):
    """Data structure for plot points."""

    __registry_key__ = 'point'

    x: Real
    y: Real

    label: Optional[str] = None
    styles: Optional[StylesType] = None

    def draw(
        self,
        ax,
        style_map: Optional[ScopeMap[StylesType]] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(style_map, keys=('plot', 'point'), domain=domain, label=label, color=color)
        handle = ax.plot(
            self.x,
            self.y,
            **styles
        )[0]
        return handle

@enhanced_dataclass(kw_only=True)
class VLine(SingleArtist):

    __registry_key__ = 'vline'

    x: Real
    ymin: Real
    ymax: Real

    def draw(
        self,
        ax,
        style_map: Optional[ScopeMap[StylesType]] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(style_map, keys=('line', 'vline'), domain=domain, label=label, color=color)
        handle = ax.axvline(
            self.x,
            self.ymin,
            self.ymax,
            **styles
        )
        return handle

@enhanced_dataclass(kw_only=True)
class HLine(SingleArtist):

    __registry_key__ = 'hline'

    y: Real
    xmin: Real
    xmax: Real

    def draw(
        self,
        ax,
        style_map: Optional[ScopeMap[StylesType]] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(style_map, keys=('line', 'hline'), domain=domain, label=label, color=color)
        handle = ax.axhline(
            self.y,
            self.xmin,
            self.xmax,
            **styles
        )
        return handle

@enhanced_dataclass(kw_only=True)
class FillBetween(SingleArtist):

    # a fill's color is its face, not the line 'color' (which would also color
    # the edge and hatch)
    __registry_key__ = 'fill_between'
    color_keys: ClassVar[tuple[str, ...]] = ('facecolor',)

    x: ArrayLike
    y1: ArrayLike
    y2: ArrayLike

    def draw(
        self,
        ax,
        style_map: Optional[ScopeMap[StylesType]] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(style_map, keys='fill_between', domain=domain, label=label, color=color)
        handle = ax.fill_between(
            self.x,
            self.y1,
            self.y2,
            **styles
        )
        return handle

@enhanced_dataclass(kw_only=True)
class Ellipse(SingleArtist):

    __registry_key__ = 'ellipse'

    xy: tuple[Real, Real]
    width: Real
    height: Real
    angle: Real

    def draw(
        self,
        ax,
        style_map: Optional[ScopeMap[StylesType]] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(style_map, keys='ellipse', domain=domain, label=label, color=color)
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
    """A curve with a shaded band over its y errors."""
    # a composite line + fill band with no single matplotlib counterpart; the
    # color resolves per sub-part through each sub-artist's registered color
    # keys: the line's 'color' and the band's 'facecolor'
    __registry_key__ = 'error_band'
    #: The curve; its y errors, when it has them, bound the band.
    graph: Graph1D
    # when drawn without a band, the line takes the band's fill color
    # (resolved at draw time from the same styles) instead of the plot color
    line_takes_fill_color: bool = False

    def draw(
        self,
        ax,
        style_map: Optional[ScopeMap[StylesType]] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        plot_styles = self.resolve_styles(style_map, keys='plot', domain=domain, label=label, color=color)
        fill_styles = self.resolve_styles(style_map, keys='fill_between', domain=domain, label=label, color=color)
        no_band = not self.graph.has_yerr
        if no_band and self.line_takes_fill_color:
            # the band colors its facecolor (its registered color key); fall
            # back to a styles-supplied 'color' for the fill face
            fill_color = fill_styles.get('facecolor') or fill_styles.get('color')
            if fill_color is not None:
                plot_styles['color'] = fill_color
        x = self.graph.x
        handle_plot = ax.plot(x, self.graph.y, **plot_styles)[0]
        if no_band:
            return handle_plot
        low, high = self.graph.y_bounds
        handle_fill = ax.fill_between(x, low, high, **fill_styles)
        # the line handle goes last so it draws on top of the band in the
        # legend swatch (the band is otherwise opaque and hides the line)
        return (handle_fill, handle_plot)


@enhanced_dataclass(kw_only=True)
class VerticalBand(MixedArtist):
    """A vertical line at `x` from `ymin` to `ymax`, in data coordinates,
    with an optional band from `xlow` to `xhigh` over the same height."""
    __registry_key__ = 'vertical_band'
    x: Real
    ymin: Real
    ymax: Real
    xlow: Optional[Real] = None
    xhigh: Optional[Real] = None

    def draw(
        self,
        ax,
        style_map: Optional[ScopeMap[StylesType]] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        plot_styles = self.resolve_styles(style_map, keys='plot', domain=domain, label=label, color=color)
        handle_plot = ax.plot([self.x, self.x], [self.ymin, self.ymax], **plot_styles)[0]
        if self.xlow is None and self.xhigh is None:
            return handle_plot
        if self.xlow is None or self.xhigh is None:
            raise ValueError('xlow and xhigh must be given together')
        fill_styles = self.resolve_styles(style_map, keys='fill_between', domain=domain, label=label, color=color)
        handle_fill = ax.fill_betweenx([self.ymin, self.ymax], self.xlow, self.xhigh, **fill_styles)
        return (handle_fill, handle_plot)


@enhanced_dataclass(kw_only=True)
class Annotation(SingleArtist):
    """Data structure for creating annotations."""

    __registry_key__ = 'annotate'

    text: str
    xy: tuple[Real, Real]

    def draw(
        self,
        ax,
        style_map: Optional[ScopeMap[StylesType]] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(style_map, keys='annotate', domain=domain, label=label, color=color)
        ax.annotate(
            self.text,
            self.xy,
            **styles
        )
        # a text artist has no matplotlib legend representation: no handle is
        # returned and the artist registers no legend entry
        return None

@enhanced_dataclass(kw_only=True)
class Text(SingleArtist):
    """Data structure for creating texts."""

    __registry_key__ = 'text'

    text: str
    x: Real
    y: Real
    dy: Real = 0.01
    transform_x: Union[str, TransformType] = "axis"
    transform_y: Union[str, TransformType]= "axis"

    def draw(
        self,
        ax,
        style_map: Optional[ScopeMap[StylesType]] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = normalize_text_styles(self.resolve_styles(
            style_map, keys='text', domain=domain, label=label, color=color))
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
        # a text artist has no matplotlib legend representation: no handle is
        # returned and the artist registers no legend entry
        return None

@enhanced_dataclass(kw_only=True)
class AnalysisLabel(SingleArtist):
    """
    The analysis label block: the collaboration name and result status,
    the energy / luminosity line, and any extra text.

    Every line takes the text properties of the ``'text'`` and
    ``'analysis_label.text'`` styles entries and of the `styles` field,
    merged in that order, so a color or font set there reaches the
    collaboration name as well as the lines below it. The main lines
    (`main_text`, then the collaboration name with the result status)
    are sized by `fontsize`, and `vertical_align` places the first of
    them at `loc`; the additional lines (energy / luminosity,
    `extra_text`) take their size and vertical alignment from the
    styles, each `dy` below the line above. `horizontal_align`,
    `transform_x` and `transform_y` apply to every line; left as None,
    each takes the styles' ``horizontalalignment``, ``transform_x`` or
    ``transform_y``, else left alignment in axes coordinates.

    `loc` stays in the `transform_x` / `transform_y` coordinates, and each
    line is placed below the one before it by measured distances in
    points, so the label keeps its place at a data position when the
    axis range or the axes size changes after it is drawn.

    At least one of `collab`, `energy` or `lumi` must be given: the label
    refuses to draw as pure free text (`status` renders only alongside
    `collab`; `main_text` and `extra_text` only surround the label).
    """

    __registry_key__ = 'analysis_label'

    loc: tuple[Real, Real] = (0.05, 0.95)
    # the size of the default analysis label preset
    # (template_analysis_label_options)
    fontsize: Real = 28
    status: Optional[Union[str, ResultStatus]] = None
    energy: Optional[str] = None
    lumi: Optional[str] = None
    collab: Optional[str] = None
    main_text: Optional[str] = None
    extra_text: Optional[str] = None
    dy: Real = 0.02
    dy_main: Real = 0.01
    transform_x: Optional[Union[str, TransformType]] = None
    transform_y: Optional[Union[str, TransformType]] = None
    vertical_align: str = "top"
    horizontal_align: Optional[str] = None

    def __post_init__(self):
        if not (self.collab or self.energy or self.lumi):
            raise PlottingError(
                'an analysis label needs at least one of `collab`, `energy` '
                'or `lumi` (`status` renders only alongside `collab`); '
                'standalone text belongs to a text artist'
            )

    def _draw_main_texts(self, ax, anchor: dict[str, Any], styles: StylesType) -> float:
        """Draw the main lines and return the offset, in points from the
        anchor, of the position below them."""
        texts = []
        if self.main_text:
            texts.extend(self.main_text.split("//"))
        if self.collab:
            collab_text = r"\bolditalic{" + self.collab + "}"
            if self.status is not None:
                try:
                    status_text = ResultStatus.parse(self.status).display_text
                except (ValueError, AttributeError):
                    status_text = str(self.status)
                if status_text:
                    collab_text += "  " + status_text
            texts.append(collab_text)
        main_styles = dict(styles, fontsize=self.fontsize,
                           verticalalignment=self.vertical_align)
        # the space between one main line and the next, `dy_main` of the
        # axes height: the height is in pixels and the line offsets are in
        # points, hence * 72 / dpi
        gap = self.dy_main * ax.bbox.height * 72 / ax.figure.dpi
        offset = 0.0
        for text in texts:
            _, _, bottom, _ = draw_text(ax, text_str=text, offset=(0.0, offset),
                                        **anchor, **main_styles)
            offset = bottom - gap
        return offset

    def _draw_additional_texts(
        self,
        ax,
        anchor: dict[str, Any],
        offset: float,
        styles: StylesType
    ) -> None:
        """Draw the energy / luminosity line and the extra text lines."""
        texts = []
        elumi_parts = []
        if self.energy:
            elumi_parts.append(r"$\sqrt{s} = $" + self.energy)
        if self.lumi:
            elumi_parts.append(self.lumi)
        if elumi_parts:
            texts.append(", ".join(elumi_parts))
        if self.extra_text:
            texts.extend(self.extra_text.split("//"))
        gap = self.dy * ax.bbox.height * 72 / ax.figure.dpi
        for text in texts:
            _, _, bottom, _ = draw_text(ax, text_str=text, offset=(0.0, offset - gap),
                                        **anchor, **styles)
            offset = bottom - gap

    def draw(
        self,
        ax,
        style_map: Optional[ScopeMap[StylesType]] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = normalize_text_styles(
            self.resolve_styles(style_map, keys='text', domain=domain))
        styles_transform_x = styles.pop('transform_x', None)
        styles_transform_y = styles.pop('transform_y', None)
        transform_x = self.transform_x or styles_transform_x or TransformType.AXIS
        transform_y = self.transform_y or styles_transform_y or TransformType.AXIS
        if self.horizontal_align is not None:
            styles['horizontalalignment'] = self.horizontal_align
        x, y = self.loc
        anchor = {'x': x, 'y': y, 'transform_x': transform_x, 'transform_y': transform_y}
        offset = self._draw_main_texts(ax, anchor, styles)
        self._draw_additional_texts(ax, anchor, offset, styles)
        # a text artist has no matplotlib legend representation: no handle is
        # returned and the artist registers no legend entry
        return None

@enhanced_dataclass(kw_only=True)
class Scatter(SingleArtist):
    """Data structure for a scatter of points."""

    # a scatter's color is its 'c' (the per-point color kwarg of ax.scatter)
    __registry_key__ = 'scatter'
    color_keys: ClassVar[tuple[str, ...]] = ('c',)

    x: ArrayLike
    y: ArrayLike

    def draw(
        self,
        ax,
        style_map: Optional[ScopeMap[StylesType]] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(style_map, keys='scatter', domain=domain, label=label, color=color)
        handle = ax.scatter(
            self.x,
            self.y,
            **styles
        )
        return handle

@enhanced_dataclass(kw_only=True)
class Fill(SingleArtist):
    """Data structure for a filled polygon (ax.fill)."""

    # a fill's color is its face, not the line 'color'
    __registry_key__ = 'fill'
    color_keys: ClassVar[tuple[str, ...]] = ('facecolor',)

    x: ArrayLike
    y: ArrayLike

    def draw(
        self,
        ax,
        style_map: Optional[ScopeMap[StylesType]] = None,
        domain: Optional[str] = None,
        label: Optional[str] = None,
        color: Optional[str] = None
    ):
        styles = self.resolve_styles(style_map, keys='fill', domain=domain, label=label, color=color)
        handle = ax.fill(
            self.x,
            self.y,
            **styles
        )[0]
        return handle
