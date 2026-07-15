"""
Forest plot for displaying central values with one or more uncertainty bands.

This module provides :class:`ForestPlot`, a generic forest-plot implementation
for visually comparing point estimates and their associated uncertainties
across a number of entries. Each row of the input DataFrame becomes one
stacked entry with a central marker and one or more horizontal uncertainty
bands.
"""

from typing import Any, Optional, Union
from collections.abc import Sequence

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from quickstats.core.mappings import concat
from quickstats.core.typing import Real, ARRAY_TYPES
from .abstract_plot import AbstractPlot, LegendEntry
from .colors import ColorType
from .template import create_transform, remake_handles, snap_axis_ticks


# A single uncertainty band as a (lower_column, upper_column) pair.
# Symmetric bands have ``lower_column == upper_column``.
BandSpec = tuple[str, str]

# Accepted forms for the ``error_columns`` argument of :meth:`ForestPlot.draw`.
ErrorColumnSpec = Union[
    str,                                      # single symmetric band
    tuple[str, str],                          # single asymmetric band
    Sequence[Union[str, tuple[str, str]]],    # one or more bands
]

# Accepted forms for the ``row_spacing`` argument of :meth:`ForestPlot.draw`.
RowSpacingSpec = Union[Real, Sequence[Real]]

# A group label entry: ``(start_index, end_index, label_text)``. The
# range is inclusive on both ends and identifies a contiguous block of
# target rows; ``label_text`` is rendered at the vertical midpoint of
# the block.
GroupLabelSpec = tuple[int, int, str]

# An x-axis blanking range: ``(xmin, xmax)`` in data coordinates. Any
# major or minor tick whose position falls within the range has its
# tick mark, label and gridline hidden.
XTickBlankingSpec = tuple[Real, Real]


class ForestPlot(AbstractPlot):
    """Forest plot for comparing point estimates with one or more uncertainty bands.

    Each row of the input DataFrame is rendered as a horizontal error bar
    (or filled-band) centred on a nominal value. Targets are laid out
    vertically in the order supplied to :meth:`draw`, top-to-bottom.

    Multiple uncertainty bands can be drawn on top of each other by
    passing a list of ``(lower, upper)`` column pairs. Bands are drawn
    in the order given, so the first band is drawn underneath subsequent
    bands.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing the data. Rows are indexed by target name;
        columns hold the nominal value and uncertainty components.
    color_map : dict[str, ColorType], optional
        Per-target colour overrides. Keys may be either ``<target>``
        (applies to the data point only) or any of the dotted forms
        ``<target>.plot`` / ``<target>.label`` / ``<target>.value`` for
        the data point, the y-axis tick label, and the value text
        respectively. Global defaults can be set with the same dotted
        forms under the ``default`` prefix.
    label_map : dict[str, str], optional
        Display-name overrides. Two key conventions live in the same
        dict:

        * **Bare keys** — ``label_map["<target_name>"] = "<display>"``
          remaps a DataFrame index entry to its display string
          everywhere the target name appears (y-tick labels and
          inline target labels). Example:
          ``label_map["CMS_2024"] = "CMS 2024"`` lets you keep an
          ASCII-friendly, programmatic index key in the DataFrame
          while showing a display version in the plot.
        * **Dotted ``legend.*`` keys** —
          ``label_map["legend.<alias>"] = "<display>"`` labels the
          corresponding legend entry. Built-in aliases are
          ``"legend.value"``, ``"legend.unc_1"``, ``"legend.unc_2"``,
          ... and per-target ``"legend.<target>.<alias>"`` for
          target-specific overrides. Any ``new_key`` you introduce
          via :meth:`draw`'s ``legend_combinations`` argument can
          also be labelled here with ``"legend.<new_key>"``.

        Keys not present in the map fall through to the default names
        (raw DataFrame index strings for row labels; the alias itself
        for legend entries), so a minimal call doesn't need a
        ``label_map`` at all.
    styles : dict, optional
        Global styles for plot elements. Keys follow the convention
        ``<role>.<artist_kind>`` whenever multiple text-rendering
        elements exist, so the matplotlib artist is always explicit.
        Recognised sub-keys:

        * **Drawn artists** (one matplotlib call per row):

          - ``plot`` — central value :class:`Line2D`, drawn via
            ``ax.plot``.
          - ``errorbar`` — error-bar uncertainty band (marker keys
            ignored; the marker comes from ``styles['plot']``).
          - ``fill_between`` — filled uncertainty band.
          - ``hline`` — separator lines drawn by ``ax.axhline``.

        * **Text elements** (all drawn via ``ax.text``, hence the
          ``.text`` suffix):

          - ``value.text`` — the inline value text (when
            ``show_values=True``).
          - ``group_label.text`` — group labels rendered inside the
            plot when ``group_labels`` is supplied.
          - ``target_label_inside.text`` — the **per-row target
            labels** (one per row, names each entry, from the
            DataFrame index) when drawn inline via
            ``target_label_xpos`` rather than as y-tick labels in
            the left margin.

        * **Other** — ``legend``, ``legend_border``, ``figure``,
          ``axis``, ``xtick``.

        Note that ``xlabel`` and ``target_label`` are conceptually
        orthogonal: ``xlabel`` is the *axis title* (one string per
        plot, forwarded directly to ``ax.set_xlabel``), while target
        labels are the *row names* (one per DataFrame index entry,
        rendered as y-tick labels by default or inline via
        ``target_label_xpos``).
    config : dict, optional
        Plot configuration. See :attr:`ForestPlot.CONFIG`. Notable
        defaults: ``draw_legend=False`` (forest plots are usually
        self-explanatory) and ``box_legend_border=False`` (set ``True``
        to add a rectangle border around filled-band legend handles).
        The legend's error-bar tick spans track
        ``styles['legend']['handlelength']`` and ``handleheight``
        automatically via the package-wide
        :class:`~quickstats.plots.template.CustomHandlerErrorbar`.
    styles_map : dict, optional
        Hierarchical per-target / per-band style overrides. Recognised
        keys, in increasing order of specificity:

        * ``"<target>"`` — every artist of one target. Example:
          ``styles_map["target_a"] = {"errorbar": {...}, "plot": {...}}``.
        * ``"default.unc_<n>"`` — band *n* of every target. Example:
          ``styles_map["default.unc_2"] = {"fill_between": {"alpha": 0.5}}``.
        * ``"<target>.unc_<n>"`` — band *n* of one target. Example:
          ``styles_map["target_a.unc_1"] = {"errorbar": {"elinewidth": 2}}``.

        The four sources are concatenated by
        :func:`quickstats.core.mappings.concat` from least-specific to
        most-specific, so the most-specific match wins per key.
    analysis_label_options : dict or str, optional
        Options for analysis-label rendering, forwarded to the base class.
    """

    STYLES = {
        "figure": {
            "figsize": (10.0, 7.5),
            "dpi": 72,
            "facecolor": "#FFFFFF",
        },
        "axis": {
            "major_width": 2,
            "minor_width": 1,
            "labelsize": 16,
            "offsetlabelsize": 16,
            "tick_bothsides": False,
            "x_axis_styles": {
                "direction": "in",
                "major_length": 12,
                "minor_length": 6,
                "top": False,
                "bottom": True,
            },
            "y_axis_styles": {
                "direction": "out",
                "major_length": 6,
                "minor_length": 0,
                "left": True,
                "right": False,
            },
        },
        "xtick": {
            "steps": [2, 5],
        },
        "legend": {
            "handlelength": 3,
            "fontsize": 16,
        },
        "plot": {
            "marker": "o",
            "markersize": 10,
            "markeredgecolor": "k",
            "markeredgewidth": 1.0,
            "linestyle": "None",
            "zorder": 3,
        },
        "errorbar": {
            "ecolor": "k",
            "linestyle": "none",
            "linewidth": 0,
            "elinewidth": 1.5,
            "capsize": 5,
            "capthick": 1.5,
            "zorder": 3,
        },
        "fill_between": {
            "height": 0.5,
            "alpha": 0.5,
            "linewidth": 0,
            "zorder": 2,
        },
        "legend_border": {
            "edgecolor": "black",
            "linewidth": 1,
        },
        "value.text": {
            "fontsize": 18,
            "verticalalignment": "center",
            "horizontalalignment": "left",
            "clip_on": False,
        },
        "group_label.text": {
            "fontsize": 16,
            "verticalalignment": "center",
            "horizontalalignment": "center",
            "multialignment": "center",
            "clip_on": False,
        },
        "target_label_inside.text": {
            "fontsize": 14,
            "horizontalalignment": "left",
            "verticalalignment": "center",
            "clip_on": False,
        },
        "hline": {
            "linestyle": "--",
            "linewidth": 1,
            "color": "k",
            "zorder": 1,
        },
    }

    CONFIG = {
        # 'errorbar' or 'fill_between', or a per-band sequence of those.
        "error_artist": "errorbar",
        # whether to render the formatted value next to each row.
        "show_values": False,
        # x position of the value text in axis coordinates.
        "value_xpos": 1.02,
        # default value format string.
        "value_fmt": "${value:.2f} \\pm {upper_unc_1:.2f}$",
        # whether to draw the legend at all when ``legend_order`` is not
        # explicitly provided. The forest-plot convention is that the
        # meaning of the bars is self-evident, so the default is off.
        "draw_legend": False,
        # when True, post-process every polygon/bar legend handle by
        # appending a rectangle border (drawn from ``styles['legend_border']``).
        "box_legend_border": False,
    }

    COLOR_MAP = {
        "default.plot": "hdbs:starcommandblue",
        "default.label": "k",
        "default.value": "k",
    }

    LABEL_MAP: dict[str, str] = {}

    _SUPPORTED_ARTISTS = ("errorbar", "fill_between")

    def __init__(
        self,
        df: pd.DataFrame,
        color_map: Optional[dict[str, ColorType]] = None,
        label_map: Optional[dict[str, str]] = None,
        styles: Optional[dict[str, Any]] = None,
        config: Optional[dict[str, Any]] = None,
        styles_map: Optional[dict[str, dict[str, Any]]] = None,
        analysis_label_options: Optional[Union[dict[str, Any], str]] = None,
    ) -> None:
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"`df` must be a pandas DataFrame, got {type(df).__name__}."
            )
        self.df = df
        super().__init__(
            color_map=color_map,
            label_map=label_map,
            styles=styles,
            config=config,
            styles_map=styles_map,
            analysis_label_options=analysis_label_options,
        )

    # ------------------------------------------------------------------ #
    # input normalisation                                                #
    # ------------------------------------------------------------------ #

    @staticmethod
    def normalize_error_columns(
        error_columns: ErrorColumnSpec,
    ) -> list[BandSpec]:
        """Normalise an ``error_columns`` argument to a list of column pairs.

        Strict rules — no ambiguous form:

        * ``str`` (e.g. ``"unc"``) — one symmetric band, the column
          name used for both the lower and upper extent.
        * ``tuple[str, str]`` (e.g. ``("low", "high")``) — one
          asymmetric band. The ``tuple`` type is meaningful: it
          signals "the two strings name the lower and upper extents
          of *one* band".
        * ``list[...]`` of band specifications — multiple bands.
          Each list entry is itself a ``str`` (symmetric band) or a
          ``tuple[str, str]`` (asymmetric band). A list of strings
          such as ``["a", "b"]`` is therefore *two symmetric bands*
          (one named ``"a"``, one named ``"b"``); to specify one
          asymmetric band use the tuple form, not a list.

        Parameters
        ----------
        error_columns : str, tuple[str, str], or list of those.

        Returns
        -------
        list[tuple[str, str]]
            Canonical list ``[(lower, upper), ...]`` with one tuple per
            band. Symmetric bands have ``lower == upper``.

        Raises
        ------
        TypeError
            If the input does not match any supported form.
        ValueError
            If a list form contains no bands.
        """
        # Form 1: single symmetric band, given as a column name.
        if isinstance(error_columns, str):
            return [(error_columns, error_columns)]

        # Form 2: single asymmetric band, given as a tuple of two strings.
        if (
            isinstance(error_columns, tuple)
            and len(error_columns) == 2
            and all(isinstance(entry, str) for entry in error_columns)
        ):
            lower, upper = error_columns
            return [(lower, upper)]

        # Form 3: a list of band specifications. Tuples in any other
        # shape (e.g. a 3-tuple, or a tuple-of-tuples) fall through to
        # the TypeError below.
        if not isinstance(error_columns, list):
            raise TypeError(
                "`error_columns` must be one of: a string (one "
                "symmetric band), a 2-tuple of strings (one asymmetric "
                "band), or a list whose entries are strings and/or "
                "2-tuples of strings (multiple bands); got "
                f"{type(error_columns).__name__}."
            )

        bands: list[BandSpec] = []
        for index, entry in enumerate(error_columns):
            if isinstance(entry, str):
                bands.append((entry, entry))
                continue
            if (
                isinstance(entry, tuple)
                and len(entry) == 2
                and all(isinstance(name, str) for name in entry)
            ):
                bands.append((entry[0], entry[1]))
                continue
            raise TypeError(
                f"`error_columns[{index}]` must be a string (symmetric "
                "band) or a 2-tuple of strings (asymmetric band); got "
                f"{entry!r} (type {type(entry).__name__})."
            )

        if not bands:
            raise ValueError("`error_columns` must contain at least one band.")
        return bands

    def _validate_columns(
        self,
        nominal_column: str,
        bands: Sequence[BandSpec],
    ) -> None:
        """Ensure all referenced columns exist in :attr:`df`."""
        required = {nominal_column}
        for lower, upper in bands:
            required.update((lower, upper))
        missing = sorted(required.difference(self.df.columns))
        if missing:
            raise ValueError(
                f"DataFrame is missing required column(s): {', '.join(missing)}"
            )

    def resolve_targets(
        self,
        targets: Optional[Sequence[str]] = None,
    ) -> list[str]:
        """Validate and return the list of targets to render.

        Parameters
        ----------
        targets : sequence of str, optional
            Subset of ``df.index`` values to plot, in display order
            (top-to-bottom). If ``None``, all rows are plotted in the
            DataFrame order.

        Returns
        -------
        list[str]
            The validated target list.

        Raises
        ------
        RuntimeError
            If any of the requested targets is not in the DataFrame.
        ValueError
            If `targets` contains duplicate names.
        """
        if targets is None:
            return list(self.df.index)
        targets = list(targets)
        invalid = [name for name in targets if name not in self.df.index]
        if invalid:
            raise RuntimeError(
                f"Target(s) not found in DataFrame: {', '.join(invalid)}"
            )
        if len(set(targets)) != len(targets):
            raise ValueError("`targets` must not contain duplicates.")
        return targets

    # ------------------------------------------------------------------ #
    # colour / style resolution                                          #
    # ------------------------------------------------------------------ #

    def _resolve_color(self, target: str, element: str) -> Optional[str]:
        """Resolve a colour for a ``(target, element)`` pair.

        Lookup order:
        1. ``color_map[<target>.<element>]`` (explicit per-target override)
        2. ``color_map[<target>]`` (only for ``element == 'plot'``)
        3. ``color_map[default.<element>]`` (global default)
        """
        explicit = self.color_map.get(f"{target}.{element}")
        if explicit is not None:
            return explicit
        if element == "plot":
            target_only = self.color_map.get(target)
            if target_only is not None:
                return target_only
        return self.color_map.get(f"default.{element}")

    def _resolve_artist_for_band(
        self,
        band_index: int,
        n_bands: int,
    ) -> str:
        """Return the artist name (``'errorbar'`` or ``'fill_between'``) for a band."""
        spec = self.config["error_artist"]
        if isinstance(spec, str):
            artist_name = spec
        elif isinstance(spec, (list, tuple)):
            if len(spec) != n_bands:
                raise ValueError(
                    "`config['error_artist']` is a sequence of length "
                    f"{len(spec)} but {n_bands} band(s) were requested."
                )
            artist_name = spec[band_index]
        else:
            raise TypeError(
                "`config['error_artist']` must be a string or a sequence "
                f"of strings, got {type(spec).__name__}."
            )

        if artist_name not in self._SUPPORTED_ARTISTS:
            raise ValueError(
                f"Unknown error artist {artist_name!r}; "
                f"expected one of {self._SUPPORTED_ARTISTS}."
            )
        return artist_name

    def _build_unc_styles(
        self,
        artist_name: str,
        target: str,
        band_index: int,
    ) -> dict[str, Any]:
        """Resolve styles for one uncertainty band via hierarchical lookup.

        Sources are concatenated from least-specific to most-specific using
        :func:`quickstats.core.mappings.concat`, so the *most-specific*
        match wins on a per-key basis:

        1. ``styles[artist_name]`` — global default for the artist.
        2. ``styles_map[target][artist_name]`` — every band of this
           target.
        3. ``styles_map[f"default.unc_{n}"][artist_name]`` — band *n*
           for every target.
        4. ``styles_map[f"{target}.unc_{n}"][artist_name]`` — band *n*
           of this target (most specific; wins).

        ``color_map`` is applied on top of the resolved dict, so the
        ``color_map > styles_map > styles`` precedence for the *colour*
        key is preserved.
        """
        band_alias = f"unc_{band_index + 1}"
        styles = concat(
            [
                self.styles.get(artist_name, {}),
                self.styles_map.get(target, {}).get(artist_name, {}),
                self.styles_map.get(f"default.{band_alias}", {}).get(
                    artist_name, {}
                ),
                self.styles_map.get(f"{target}.{band_alias}", {}).get(
                    artist_name, {}
                ),
            ]
        )

        color = self._resolve_color(target, "plot")
        if color is not None:
            styles["color"] = color
        return dict(styles)

    def _build_value_styles(self, target: str) -> dict[str, Any]:
        """Resolve styles for the central-value marker artist.

        The value point is drawn separately from any uncertainty band,
        so its lookup is simpler than the band lookup (no per-band
        dimension): only the global ``styles['plot']`` and any
        per-target override are consulted.

        Sources are concatenated from least-specific to most-specific:

        1. ``styles['plot']`` — global default for the value artist.
        2. ``styles_map[target]['plot']`` — per-target override.

        ``color_map[<target>.plot]`` (or ``color_map['default.plot']``)
        overrides the resolved ``color`` key, preserving the
        ``color_map > styles_map > styles`` precedence.
        """
        styles = concat(
            [
                self.styles.get("plot", {}),
                self.styles_map.get(target, {}).get("plot", {}),
            ]
        )
        color = self._resolve_color(target, "plot")
        if color is not None:
            styles["color"] = color
        return dict(styles)

    # ------------------------------------------------------------------ #
    # main entry point                                                   #
    # ------------------------------------------------------------------ #

    def draw(
        self,
        nominal_column: str,
        error_columns: ErrorColumnSpec,
        targets: Optional[Sequence[str]] = None,
        show_values: Optional[bool] = None,
        value_fmt: Optional[str] = None,
        value_xpos: Optional[Real] = None,
        line_indices: Optional[Sequence[int]] = None,
        row_spacing: Optional[RowSpacingSpec] = None,
        group_labels: Optional[Sequence[GroupLabelSpec]] = None,
        group_label_xpos: Union[Real, Sequence[Real]] = 0.85,
        target_label_xpos: Optional[Real] = None,
        xtick_blanking: Optional[Sequence[XTickBlankingSpec]] = None,
        xlabel: Optional[str] = None,
        xmin: Optional[Real] = None,
        xmax: Optional[Real] = None,
        xpad: Union[float, tuple[float, float]] = (0.1, 0.1),
        ypad: Union[float, tuple[float, float]] = (0.05, 0.05),
        logx: bool = False,
        legend_order: Optional[Sequence[str]] = None,
        legend_combinations: Optional[dict[str, Sequence[str]]] = None,
    ) -> Axes:
        """Render the forest plot.

        Parameters
        ----------
        nominal_column : str
            Column holding the central value for each target.
        error_columns : str, tuple[str, str], or list of those
            Uncertainty column specification, normalised by
            :meth:`normalize_error_columns`. Three accepted forms:

            * ``"unc"`` — one symmetric band (column ``unc`` used for
              both extents).
            * ``("low", "high")`` — one asymmetric band, with explicit
              lower and upper columns. ``tuple`` is meaningful: it
              denotes the lower/upper pair of a single band.
            * ``["a", "b"]`` or ``[("low_1", "high_1"), ("low_2",
              "high_2")]`` or any mix — multiple bands, one per list
              entry. A list of strings is *multiple symmetric bands*,
              not one asymmetric band.

            Bands are drawn in the supplied order; the first band is
            drawn first (underneath subsequent bands).
        targets : sequence of str, optional
            Targets to render, in display order top-to-bottom. Defaults
            to all DataFrame rows in their existing order.
        show_values : bool, optional
            Whether to draw the formatted value next to each row. Defaults
            to ``config['show_values']`` (which is ``False``).
        value_fmt : str, optional
            Python format string used to render each value. Available
            substitution keys are ``value`` and, for every band ``n``,
            ``lower_unc_<n>`` and ``upper_unc_<n>``.
        value_xpos : float, optional
            X-coordinate (axis fraction) of the value text. Defaults to
            ``config['value_xpos']``. Values > 1 place the text outside
            the right edge of the data area.
        line_indices : sequence of int, optional
            Indices at which to draw a separating horizontal line. Each
            value ``k`` puts a line *above* row ``k`` of the layout.
            Valid range is ``0 <= k <= n_targets``:

            * ``k = 0`` — above the first (top) row.
            * ``1 <= k <= n_targets - 1`` — between row ``k - 1`` and
              row ``k``.
            * ``k = n_targets`` — below the last row.
        row_spacing : float or sequence of float, optional
            Vertical spacing between successive rows. If a scalar, it
            applies uniformly (default 1.0). If a sequence, it must
            have length ``n_targets - 1`` and ``row_spacing[i]`` is
            the gap between targets ``i`` and ``i + 1`` from top to
            bottom. The figure height is rescaled so the *visual* gap
            between rows tracks these values: a uniform value of
            ``R`` multiplies the axis height by ``R`` (e.g. ``2``
            doubles row separation on screen), and a non-uniform
            sequence scales the axis by its mean. Figure margins are
            preserved in inches across the resize.
        group_labels : sequence of (int, int, str), optional
            Labels to render inside the plot area for contiguous groups
            of rows. Each entry is ``(start_index, end_index, label)``;
            both indices are inclusive and refer to positions in
            ``targets``. The label is placed at the vertical midpoint of
            the row range.
        group_label_xpos : float or sequence of float, default 0.85
            X-position(s) of group labels in **axis fraction**
            coordinates (``0`` = left edge, ``1`` = right edge). A
            scalar applies to all labels; a sequence must match the
            length of ``group_labels`` to set a per-label x-position.
        target_label_xpos : float, optional
            X-position (axis fraction) at which to render the per-row
            target names *inside* the plot area. When ``None`` (the
            default), the target names are placed as y-tick labels in
            the left margin (the standard layout). When set, the
            left-margin y-ticks and y-tick labels are suppressed and
            each target name is drawn at ``(target_label_xpos,
            y_position)`` using ``styles['target_label_inside']``
            (default: left-aligned, vertically centred, fontsize 14).
            Per-target colour (``color_map['<target>.label']``) and
            per-target style overrides (``styles_map['<target>']
            ['label_text']``) are honoured exactly as for the
            left-margin labels.
        xtick_blanking : sequence of (float, float), optional
            X-axis ranges in **data** coordinates where major and minor
            ticks (marks, labels and gridlines) should be hidden. Useful
            to clear visual clutter behind a ``group_labels`` entry
            placed near an x-tick position.
        xlabel : str, optional
            X-axis label.
        xmin, xmax : float, optional
            Hard x-axis limits. When supplied, the corresponding side of
            the axis is fixed to this value and the matching component of
            ``xpad`` is ignored. Either, neither, or both may be given.
        xpad : float or (float, float), default ``(0.1, 0.1)``
            Padding for x-axis limits; forwarded to
            :meth:`AbstractPlot.set_axis_range`. Ignored on a side where
            ``xmin`` / ``xmax`` is provided.
        ypad : float or (float, float), default (0.05, 0.05)
            Padding for y-axis limits; forwarded to
            :meth:`AbstractPlot.set_axis_range`.
        logx : bool, default False
            Whether to use a log scale on the x-axis.
        legend_order : sequence of str, optional
            Ordered list of legend keys to display. Passing any value
            here forces the legend to be drawn even if
            ``config['draw_legend']`` is ``False``. When omitted, the
            legend is drawn only if ``config['draw_legend']`` is ``True``.

            Aliases registered for every target are ``'value'``,
            ``'unc_1'``, ``'unc_2'``, ... where the number on
            ``unc_<n>`` matches the order of the bands in
            ``error_columns`` starting from ``1`` (so the first band
            is ``unc_1``, the second ``unc_2``, and so on).
            Target-specific variants are also available as
            ``'<target>.value'``, ``'<target>.unc_1'``, ...  Any new
            keys defined through ``legend_combinations`` are valid here
            too.
        legend_combinations : dict, optional
            Map of new legend key to the sequence of existing keys it
            should combine, for example
            ``{"value": ("value", "unc_1")}`` — note that an
            ``new_key`` matching an existing alias *replaces* the
            isolated entry, so the example here turns the legend's
            ``value`` slot from a marker-only entry into a marker +
            errorbar tuple. Use a different ``new_key`` (e.g.
            ``{"combined": ("value", "unc_1")}``) to keep both the
            isolated and the combined entries. Each combination
            registers a legend entry whose handle is a matplotlib
            tuple-of-handles, rendered by
            :class:`~matplotlib.legend_handler.HandlerTuple` (registered
            globally through ``CUSTOM_HANDLER_MAP``). The entry's
            label is looked up in
            ``label_map['legend.<new_key>']`` with fallback to
            ``new_key`` itself.

            The default ordering (when ``legend_order`` is not supplied)
            lists the combination keys first, then any natural key that
            wasn't consumed by a combination. Combinations whose
            components are missing raise ``ValueError``; non-tuple/list
            component sequences raise ``TypeError``. When this argument
            is ``None`` (the default), every band's legend entry stays
            isolated.

        Returns
        -------
        matplotlib.axes.Axes
            The main plot axes.
        """
        bands = self.normalize_error_columns(error_columns)
        self._validate_columns(nominal_column, bands)
        targets = self.resolve_targets(targets)
        if not targets:
            raise RuntimeError("No targets to draw.")

        n_targets = len(targets)
        n_bands = len(bands)
        show_values = (
            self.config["show_values"] if show_values is None else show_values
        )
        value_fmt = value_fmt or self.config["value_fmt"]
        value_xpos = (
            self.config["value_xpos"] if value_xpos is None else value_xpos
        )
        line_indices = list(line_indices) if line_indices else []
        self._validate_line_indices(line_indices, n_targets)

        gaps = self._normalize_row_spacing(row_spacing, n_targets)
        y_positions = self._compute_y_positions(gaps, n_targets)

        self.reset_metadata()
        ax = self.draw_frame(logx=logx)

        for index, target in enumerate(targets):
            y_pos = float(y_positions[index])
            self._draw_target(
                ax=ax,
                target=target,
                y_pos=y_pos,
                nominal_column=nominal_column,
                bands=bands,
                is_first_target=(index == 0),
                show_values=show_values,
                value_fmt=value_fmt,
                value_xpos=value_xpos,
            )

        for line_index in line_indices:
            ax.axhline(
                self._line_y_position(line_index, y_positions, gaps),
                **self.styles["hline"],
            )

        self.finalize()

        use_inside_target_labels = target_label_xpos is not None

        if use_inside_target_labels:
            yticklabels: list[str] = [""] * n_targets
        else:
            yticklabels = [self.label_map.get(name, name) for name in targets]

        self.draw_axis_components(
            ax,
            xlabel=xlabel,
            yticks=y_positions,
            yticklabels=yticklabels,
        )

        if use_inside_target_labels:
            # Hide both the tick marks and the empty-string label slots,
            # so the left margin collapses entirely.
            ax.tick_params(
                axis="y",
                which="both",
                left=False,
                right=False,
                labelleft=False,
                labelright=False,
            )
        else:
            self._style_target_labels(ax, targets)

        self.set_axis_range(ax, xmin=xmin, xmax=xmax, xpad=xpad, ypad=ypad)
        snap_axis_ticks(
            ax,
            axis="x",
            snap_lower=(xmin is None),
            snap_upper=(xmax is None),
        )

        self._maybe_draw_legend(
            ax=ax,
            legend_order=legend_order,
            n_bands=n_bands,
            legend_combinations=legend_combinations,
        )

        if use_inside_target_labels:
            self._draw_target_labels_inside(
                ax=ax,
                targets=targets,
                y_positions=y_positions,
                xpos=float(target_label_xpos),
            )

        if group_labels:
            self._draw_group_labels(
                ax=ax,
                group_labels=group_labels,
                group_label_xpos=group_label_xpos,
                y_positions=y_positions,
                n_targets=n_targets,
            )

        if xtick_blanking:
            self._apply_xtick_blanking(ax, xtick_blanking)

        self._apply_row_spacing_height(ax, gaps, n_targets)

        return ax

    # ------------------------------------------------------------------ #
    # per-target rendering                                               #
    # ------------------------------------------------------------------ #

    def _draw_target(
        self,
        *,
        ax: Axes,
        target: str,
        y_pos: float,
        nominal_column: str,
        bands: Sequence[BandSpec],
        is_first_target: bool,
        show_values: bool,
        value_fmt: str,
        value_xpos: float,
    ) -> None:
        """Render every artist for a single target row.

        Order matters: uncertainty bands are drawn first so the central
        value marker sits visually on top of them (no zorder gymnastics
        needed in the typical case).
        """
        row = self.df.loc[target]
        nominal_value = float(row[nominal_column])
        n_bands = len(bands)

        band_handles: list[Any] = []
        for band_index, (lower_col, upper_col) in enumerate(bands):
            lower_err = float(row[lower_col])
            upper_err = float(row[upper_col])
            if lower_err < 0 or upper_err < 0:
                raise ValueError(
                    "Uncertainties must be non-negative; got "
                    f"({lower_err}, {upper_err}) for target {target!r}, "
                    f"band {band_index + 1}."
                )
            artist_name = self._resolve_artist_for_band(band_index, n_bands)
            handle = self._draw_band(
                ax=ax,
                x=nominal_value,
                y=y_pos,
                lower_err=lower_err,
                upper_err=upper_err,
                target=target,
                band_index=band_index,
                artist_name=artist_name,
            )
            band_handles.append(handle)

        value_handle = self._draw_value_marker(
            ax=ax, x=nominal_value, y=y_pos, target=target
        )

        if show_values:
            self._draw_value_text(
                ax=ax,
                y=y_pos,
                nominal_value=nominal_value,
                bands=bands,
                row=row,
                value_fmt=value_fmt,
                target=target,
                value_xpos=value_xpos,
            )

        self._register_legend_handles(
            ax=ax,
            target=target,
            value_handle=value_handle,
            band_handles=band_handles,
            is_first_target=is_first_target,
        )

    def _draw_band(
        self,
        *,
        ax: Axes,
        x: float,
        y: float,
        lower_err: float,
        upper_err: float,
        target: str,
        band_index: int,
        artist_name: str,
    ) -> Any:
        """Render one uncertainty band and return its artist handle.

        The central marker is drawn separately by :meth:`_draw_value_marker`,
        so this method never emits a marker. For the ``errorbar`` artist
        ``marker`` is forced to ``"none"`` regardless of the resolved
        styles.
        """
        styles = self._build_unc_styles(artist_name, target, band_index)

        if artist_name == "errorbar":
            styles["marker"] = "none"
            return ax.errorbar(
                [x],
                [y],
                xerr=[[lower_err], [upper_err]],
                **styles,
            )

        # artist_name == "fill_between"
        # ``height`` is a ForestPlot-specific knob (controls the band's
        # vertical extent in data units); it isn't a matplotlib parameter,
        # so we pop it before forwarding the remaining styles to ax.fill_between.
        height = styles.pop(
            "height", self.styles["fill_between"].get("height", 0.5)
        )
        y_lo = y - height / 2.0
        y_hi = y + height / 2.0
        x_arr = [x - lower_err, x + upper_err]
        return ax.fill_between(x_arr, y_lo, y_hi, **styles)

    def _draw_value_marker(
        self,
        *,
        ax: Axes,
        x: float,
        y: float,
        target: str,
    ) -> Any:
        """Render the central value as an isolated marker artist.

        Uses :meth:`_build_value_styles` for the visual properties and
        ``ax.plot`` (not ``ax.errorbar``) so the returned handle is a
        bare :class:`~matplotlib.lines.Line2D` with no error-bar machinery
        attached. The marker is drawn after the uncertainty bands so that
        it sits visually on top.
        """
        styles = self._build_value_styles(target)
        return ax.plot([x], [y], **styles)[0]

    def _draw_value_text(
        self,
        *,
        ax: Axes,
        y: float,
        nominal_value: float,
        bands: Sequence[BandSpec],
        row: pd.Series,
        value_fmt: str,
        target: str,
        value_xpos: float,
    ) -> None:
        """Render the formatted value next to the row."""
        fmt_kwargs: dict[str, Any] = {"value": nominal_value}
        for band_index, (lower_col, upper_col) in enumerate(bands):
            n = band_index + 1
            fmt_kwargs[f"lower_unc_{n}"] = float(row[lower_col])
            fmt_kwargs[f"upper_unc_{n}"] = float(row[upper_col])
        try:
            text = value_fmt.format(**fmt_kwargs)
        except KeyError as exc:
            raise KeyError(
                f"`value_fmt` references unknown key {exc.args[0]!r}; "
                f"available keys are: {sorted(fmt_kwargs)}"
            ) from exc

        text_styles = dict(self.styles["value.text"])
        text_styles.update(
            self.get_target_styles("value.text", target=target, merge=False)
        )
        color = self._resolve_color(target, "value")
        if color is not None:
            text_styles["color"] = color

        transform = create_transform(transform_x="axis", transform_y="data")
        ax.text(value_xpos, y, text, transform=transform, **text_styles)

    def _style_target_labels(self, ax: Axes, targets: Sequence[str]) -> None:
        """Apply per-target colours and styles to the y-tick labels."""
        for tick_label, target in zip(ax.get_yticklabels(), targets):
            color = self._resolve_color(target, "label")
            if color is not None:
                tick_label.set_color(color)
            extra = self.get_target_styles(
                "label_text", target=target, merge=False
            )
            for prop, value in extra.items():
                setter = getattr(tick_label, f"set_{prop}", None)
                if callable(setter):
                    setter(value)

    # ------------------------------------------------------------------ #
    # inline target labels, group labels & x-tick blanking               #
    # ------------------------------------------------------------------ #

    def _draw_target_labels_inside(
        self,
        *,
        ax: Axes,
        targets: Sequence[str],
        y_positions: np.ndarray,
        xpos: float,
    ) -> None:
        """Render per-row target labels inside the plot at axis-fraction ``xpos``.

        The base style comes from ``styles['target_label_inside.text']``;
        per-target colour (``color_map['<target>.label']``) and
        per-target style overrides (``styles_map['<target>']
        ['label_text']``) are applied on top so that all the
        customization paths available for the standard left-margin
        labels also work for the inline placement.

        The y-coordinate is in data space (target row positions); the
        x-coordinate is in axis-fraction space.
        """
        base_styles = dict(self.styles.get("target_label_inside.text", {}))
        transform = create_transform(transform_x="axis", transform_y="data")

        for target, y in zip(targets, y_positions):
            styles = dict(base_styles)
            color = self._resolve_color(target, "label")
            if color is not None:
                styles["color"] = color
            extra = self.get_target_styles(
                "label_text", target=target, merge=False
            )
            styles.update(extra)
            text = self.label_map.get(target, target)
            ax.text(xpos, float(y), text, transform=transform, **styles)

    def _draw_group_labels(
        self,
        *,
        ax: Axes,
        group_labels: Sequence[GroupLabelSpec],
        group_label_xpos: Union[Real, Sequence[Real]],
        y_positions: np.ndarray,
        n_targets: int,
    ) -> None:
        """Render labels for groups of rows inside the plot area.

        Each label is centred vertically between ``y_positions[start]``
        and ``y_positions[end]`` (inclusive) and placed horizontally at
        the requested axis-fraction position. The text-rendering style
        comes from ``styles['group_label.text']``.
        """
        xpos_list = self._normalize_group_label_xpos(
            group_label_xpos, n_labels=len(group_labels)
        )
        styles = dict(self.styles.get("group_label.text", {}))
        transform = create_transform(transform_x="axis", transform_y="data")

        for (start, end, label), xpos in zip(group_labels, xpos_list):
            self._validate_group_label_range(start, end, n_targets)
            y_mid = (
                float(y_positions[int(start)])
                + float(y_positions[int(end)])
            ) / 2.0
            ax.text(xpos, y_mid, str(label), transform=transform, **styles)

    @staticmethod
    def _normalize_group_label_xpos(
        group_label_xpos: Union[Real, Sequence[Real]],
        n_labels: int,
    ) -> list[float]:
        """Return a list of x-positions aligned with ``group_labels``."""
        if isinstance(
            group_label_xpos, (int, float, np.integer, np.floating)
        ):
            return [float(group_label_xpos)] * n_labels
        if not isinstance(group_label_xpos, ARRAY_TYPES):
            raise TypeError(
                "`group_label_xpos` must be a number or a sequence of "
                f"numbers; got {type(group_label_xpos).__name__}."
            )
        xpos_list = [float(x) for x in group_label_xpos]
        if len(xpos_list) != n_labels:
            raise ValueError(
                "`group_label_xpos` sequence length must match the number "
                f"of group labels ({n_labels}); got {len(xpos_list)}."
            )
        return xpos_list

    @staticmethod
    def _validate_group_label_range(start: Any, end: Any, n_targets: int) -> None:
        """Validate a single ``(start, end)`` group-label index range."""
        if not isinstance(start, (int, np.integer)) or not isinstance(
            end, (int, np.integer)
        ):
            raise TypeError(
                "`group_labels` entries must have integer start/end indices; "
                f"got {start!r} ({type(start).__name__}), "
                f"{end!r} ({type(end).__name__})."
            )
        start_i, end_i = int(start), int(end)
        if not (0 <= start_i <= end_i < n_targets):
            raise ValueError(
                f"Group label range ({start_i}, {end_i}) is out of range; "
                f"requires 0 <= start <= end <= {n_targets - 1}."
            )

    @staticmethod
    def _apply_xtick_blanking(
        ax: Axes,
        ranges: Sequence[XTickBlankingSpec],
    ) -> None:
        """Hide x-ticks, labels and gridlines that fall within ``ranges``.

        Each entry in ``ranges`` is a ``(xmin, xmax)`` pair in data
        coordinates; ranges may be supplied in any order and are clamped
        to ``[min(xmin, xmax), max(xmin, xmax)]`` internally. Both major
        and minor ticks are scanned; ``tick.set_visible(False)`` hides
        the mark, label, *and* gridline associated with each matched
        tick.

        Notes
        -----
        ``ax.get_xticks(...)`` is used to obtain the resolved tick
        positions because ``tick.get_loc()`` may return zero before the
        axis has been rendered (the locator is lazy). The returned
        positions are paired with the parallel
        ``ax.xaxis.get_major_ticks() / get_minor_ticks()`` lists.
        """
        normalized: list[tuple[float, float]] = []
        for entry in ranges:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise TypeError(
                    "`xtick_blanking` entries must be (xmin, xmax) pairs; "
                    f"got {entry!r}."
                )
            lo, hi = float(entry[0]), float(entry[1])
            if lo > hi:
                lo, hi = hi, lo
            normalized.append((lo, hi))

        def in_any_range(x: float) -> bool:
            return any(lo <= x <= hi for lo, hi in normalized)

        for minor in (False, True):
            locs = ax.get_xticks(minor=minor)
            ticks = (
                ax.xaxis.get_minor_ticks()
                if minor
                else ax.xaxis.get_major_ticks()
            )
            for loc, tick in zip(locs, ticks):
                if in_any_range(float(loc)):
                    tick.set_visible(False)

    # ------------------------------------------------------------------ #
    # legend bookkeeping                                                 #
    # ------------------------------------------------------------------ #

    def _register_legend_handles(
        self,
        *,
        ax: Axes,
        target: str,
        value_handle: Any,
        band_handles: Sequence[Any],
        is_first_target: bool,
    ) -> None:
        """Register isolated legend entries under namespaced and bare keys.

        Every target gets entries ``<target>.value``, ``<target>.unc_1``,
        ``<target>.unc_2``, ... The first target additionally populates
        the bare aliases (``value``, ``unc_1``, ...), which feed the
        default ``legend_order``.

        The semantic mapping is:

        * ``value`` is the central marker artist alone — a
          :class:`~matplotlib.lines.Line2D` produced by
          :meth:`_draw_value_marker` via ``ax.plot``.
        * ``unc_<n>`` is the *uncertainty band* artist with no central
          marker — an :class:`~matplotlib.container.ErrorbarContainer`
          (with ``marker="none"``) or a
          :class:`~matplotlib.collections.PolyCollection` from
          ``fill_between``. The marker isn't part of the band artist by
          construction, so no post-hoc surgery is required to keep it
          out of the legend.

        Combining ``"value"`` with any ``"unc_<n>"`` via
        ``legend_combinations`` therefore yields exactly one marker plus
        the chosen band, regardless of which artist type the band uses.

        All entries are registered in isolation; merging multiple
        aliases into a single combined legend entry is opt-in via the
        ``legend_combinations`` argument of :meth:`draw`.
        """
        axis_index = self.get_axis_index(ax)

        named_handles: dict[str, Any] = {"value": value_handle}
        for band_index, handle in enumerate(band_handles):
            named_handles[f"unc_{band_index + 1}"] = handle

        for alias, handle in named_handles.items():
            full_key = f"{target}.{alias}"
            self.legend_data[full_key] = LegendEntry(
                handle=handle,
                label=self._lookup_legend_label(alias, target=target),
                axis_index=axis_index,
            )
            if is_first_target:
                self.legend_data[alias] = LegendEntry(
                    handle=handle,
                    label=self._lookup_legend_label(alias),
                    axis_index=axis_index,
                )

    def _lookup_legend_label(self, alias: str, target: Optional[str] = None) -> str:
        """Return the legend label for ``alias`` (optionally per-target).

        The legend aliases live under their own ``'legend.'``-prefixed
        ``label_map`` keys and fall back to the alias itself. This must not
        be named ``_lookup_label``: that is the base ``label_map`` hook,
        which the styles and label resolvers call with a different
        signature.
        """
        if target is not None:
            specific = self.label_map.get(f"legend.{target}.{alias}")
            if specific is not None:
                return specific
        return self.label_map.get(f"legend.{alias}", alias)

    # ------------------------------------------------------------------ #
    # legend drawing                                                     #
    # ------------------------------------------------------------------ #

    def _apply_legend_combinations(
        self,
        *,
        ax: Axes,
        combinations: dict[str, Sequence[str]],
    ) -> None:
        """Post-process ``legend_data`` to add combined entries.

        Each entry of ``combinations`` becomes one new legend handle
        whose value is the ``tuple`` of its component handles. The
        ``tuple`` is rendered by
        :class:`~matplotlib.legend_handler.HandlerTuple` (registered
        globally through the package's ``CUSTOM_HANDLER_MAP``), so the
        combined entry shows every component overlaid in a single slot,
        useful for showing e.g. a central marker sitting in front of
        an error band.

        Raises
        ------
        TypeError
            If a value in ``combinations`` is not a tuple or list.
        ValueError
            If a value is empty or references an unknown component key.
        """
        axis_index = self.get_axis_index(ax)
        for new_key, components in combinations.items():
            if not isinstance(components, (tuple, list)):
                raise TypeError(
                    f"legend_combinations[{new_key!r}] must be a tuple or "
                    f"list of component keys; got "
                    f"{type(components).__name__}."
                )
            if len(components) == 0:
                raise ValueError(
                    f"legend_combinations[{new_key!r}] is empty; "
                    "supply at least one component key."
                )
            handles: list[Any] = []
            for component in components:
                entry = self.legend_data.get(component)
                if entry is None:
                    available = sorted(
                        k for k in self.legend_data if "." not in k
                    )
                    raise ValueError(
                        f"legend_combinations[{new_key!r}] references "
                        f"unknown component key {component!r}; "
                        f"available bare keys are {available}."
                    )
                handles.append(entry.handle)
            self.legend_data[new_key] = LegendEntry(
                handle=tuple(handles),
                label=self._lookup_legend_label(new_key),
                axis_index=axis_index,
            )

    def _maybe_draw_legend(
        self,
        *,
        ax: Axes,
        legend_order: Optional[Sequence[str]],
        n_bands: int,
        legend_combinations: Optional[dict[str, Sequence[str]]],
    ) -> None:
        """Apply combinations, set ``legend_order``, and draw the legend.

        The legend is drawn when either ``legend_order`` is supplied
        explicitly or ``config['draw_legend']`` is True. Otherwise the
        plot is left clean (the forest-plot convention is that the
        meaning of the bars is self-evident).

        When ``config['box_legend_border']`` is True, the legend handles
        are post-processed with
        :func:`~quickstats.plots.template.remake_handles` to append a
        rectangle border around every filled polygon/bar legend handle.
        """
        if legend_combinations:
            self._apply_legend_combinations(
                ax=ax, combinations=legend_combinations
            )

        if legend_order is None:
            self.legend_order = self._default_legend_order(
                n_bands, legend_combinations
            )
            if not self.config["draw_legend"]:
                return
        else:
            self.legend_order = list(legend_order)

        handles, labels = self.get_legend_handles_labels()
        if self.config.get("box_legend_border", False):
            handles = remake_handles(
                handles,
                polygon_to_line=False,
                fill_border=True,
                border_styles=self.styles.get("legend_border", {}),
            )
        self.draw_legend(ax, handles=handles, labels=labels)

    @staticmethod
    def _default_legend_order(
        n_bands: int,
        legend_combinations: Optional[dict[str, Sequence[str]]],
    ) -> list[str]:
        """Return the default ordered list of legend aliases.

        With no combinations, the order is the isolated
        ``["value", "unc_1", "unc_2", ...]`` list. With combinations,
        the combined keys come first (in insertion order) followed by
        any isolated keys not consumed by a combination.
        """
        default = ["value", *[f"unc_{n + 1}" for n in range(n_bands)]]
        if not legend_combinations:
            return default
        consumed: set = set()
        for components in legend_combinations.values():
            consumed.update(components)
        order = list(legend_combinations.keys())
        for key in default:
            if key not in consumed:
                order.append(key)
        return order

    # ------------------------------------------------------------------ #
    # y-axis layout                                                      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _normalize_row_spacing(
        row_spacing: Optional[RowSpacingSpec],
        n_targets: int,
    ) -> np.ndarray:
        """Normalise ``row_spacing`` into a (n_targets - 1,) array of gaps.

        When ``n_targets == 1`` returns an array of length 1 (the value is
        used only for symmetric line-index placement above/below the
        single row) so callers can index it safely.
        """
        n_gaps = max(n_targets - 1, 1)
        if row_spacing is None:
            return np.ones(n_gaps, dtype=float)

        if isinstance(row_spacing, (int, float, np.integer, np.floating)):
            value = float(row_spacing)
            if value <= 0:
                raise ValueError(
                    f"`row_spacing` must be positive; got {value}."
                )
            return np.full(n_gaps, value, dtype=float)

        if not isinstance(row_spacing, ARRAY_TYPES):
            raise TypeError(
                "`row_spacing` must be a positive number or a sequence of "
                f"positive numbers; got {type(row_spacing).__name__}."
            )

        gaps = np.asarray(row_spacing, dtype=float)
        if gaps.ndim != 1:
            raise ValueError(
                "`row_spacing` sequence must be one-dimensional; got "
                f"shape {gaps.shape}."
            )
        if n_targets >= 2 and gaps.size != n_targets - 1:
            raise ValueError(
                "`row_spacing` sequence must have length n_targets - 1 "
                f"({n_targets - 1}); got length {gaps.size}."
            )
        if (gaps <= 0).any():
            raise ValueError("All `row_spacing` entries must be positive.")
        return gaps

    @staticmethod
    def _compute_y_positions(gaps: np.ndarray, n_targets: int) -> np.ndarray:
        """Return per-row y-coordinates, top-to-bottom in display order.

        The last (bottom) target sits at ``y = 0``; positions above it
        accumulate the gaps in reverse.
        """
        if n_targets == 1:
            return np.zeros(1, dtype=float)
        y = np.zeros(n_targets, dtype=float)
        # Fill from bottom (index n-1) upward, accumulating gaps[i].
        for i in range(n_targets - 2, -1, -1):
            y[i] = y[i + 1] + gaps[i]
        return y

    @staticmethod
    def _apply_row_spacing_height(
        ax: Axes,
        gaps: np.ndarray,
        n_targets: int,
    ) -> None:
        """Scale the figure height so visual row gaps track the gap values.

        With no scaling the axis spans the same number of inches
        regardless of the gap values, which means doubling ``row_spacing``
        doubles the data-coordinate y-range but matplotlib renders it
        into the same axis height — leaving visual row separation
        unchanged.

        This helper resizes the figure so the axis height grows by
        ``sum(gaps) / (n_targets - 1)`` (a scalar ``row_spacing`` of
        ``R`` yields scale ``R``; a non-uniform sequence yields a scale
        equal to its mean). Margins on the four sides are preserved in
        inches.

        No-op for ``n_targets < 2`` or when the scale equals ``1``.
        """
        if n_targets < 2:
            return
        scale = float(np.sum(gaps)) / (n_targets - 1)
        if abs(scale - 1.0) < 1e-12:
            return

        fig = ax.figure
        fig.canvas.draw_idle()

        fig_w, fig_h = fig.get_size_inches()
        bbox = ax.get_position()
        left_in = bbox.x0 * fig_w
        bottom_in = bbox.y0 * fig_h
        width_in = bbox.width * fig_w
        height_in = bbox.height * fig_h
        top_margin_in = fig_h - bottom_in - height_in

        new_height_in = height_in * scale
        new_fig_h = bottom_in + new_height_in + top_margin_in

        fig.set_size_inches(fig_w, new_fig_h)
        ax.set_position([
            left_in / fig_w,
            bottom_in / new_fig_h,
            width_in / fig_w,
            new_height_in / new_fig_h,
        ])

    @staticmethod
    def _line_y_position(
        line_index: int,
        y_positions: np.ndarray,
        gaps: np.ndarray,
    ) -> float:
        """Return the y-coordinate of a separating line.

        Convention: ``line_index`` denotes the position *above* row
        ``line_index``, where rows are indexed ``0`` (top) to
        ``n_targets - 1`` (bottom).

        * ``line_index == 0`` -> above the first (top) row, at
          ``y_positions[0] + gaps[0] / 2``.
        * ``1 <= line_index <= n_targets - 1`` -> midway between row
          ``line_index - 1`` and row ``line_index``.
        * ``line_index == n_targets`` -> below the last row, at
          ``y_positions[-1] - gaps[-1] / 2``.
        """
        n_targets = len(y_positions)
        if line_index == 0:
            return float(y_positions[0]) + float(gaps[0]) / 2.0
        if line_index == n_targets:
            return float(y_positions[-1]) - float(gaps[-1]) / 2.0
        # line_index in [1, n_targets - 1]
        return (
            float(y_positions[line_index - 1])
            + float(y_positions[line_index])
        ) / 2.0

    # ------------------------------------------------------------------ #
    # helpers                                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _validate_line_indices(
        line_indices: Sequence[int],
        n_targets: int,
    ) -> None:
        """Validate that all ``line_indices`` lie in ``[0, n_targets]``.

        ``line_indices[i]`` puts a horizontal separator *above* row
        ``i``. ``0`` is above the first (top) row; ``n_targets`` is
        below the last row; any value in between marks a separator
        between two adjacent rows.
        """
        for value in line_indices:
            if not isinstance(value, (int, np.integer)):
                raise TypeError(
                    "`line_indices` must contain integers; got "
                    f"{value!r} (type {type(value).__name__})."
                )
            if not 0 <= int(value) <= n_targets:
                raise ValueError(
                    f"`line_indices` value {value} is out of range; "
                    f"valid range is [0, {n_targets}] (0 = above the "
                    f"first row, {n_targets} = below the last row)."
                )
