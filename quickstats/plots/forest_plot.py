"""
Forest plot for displaying central values with one or more uncertainty bands.

This module provides :class:`ForestPlot`, a generic forest-plot implementation
for visually comparing point estimates and their associated uncertainties
across a number of entries. Each row becomes one stacked entry carrying one or
more **series** (named measurements), each with a central marker and any number
of named uncertainty bands.

The naming grammar, its fallback chains and the legend model are documented in
``docs/plotting/forest-series-grammar.md``.
"""

import re
from typing import Any, Optional, Union
from collections.abc import Sequence

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from quickstats.core.typing import Real, ARRAY_TYPES
from .abstract_plot import AbstractPlot
from .artists import get_artist_color_keys
from .colors import ColorType, ColormapType
from .template import (
    create_transform,
    get_text_extents_inches,
    set_axes_left_margin_inches,
    set_axes_size_inches,
    snap_axis_ticks,
)


# A per-series column specification: the reserved key ``'value'`` maps to the
# nominal column; every other key names one uncertainty, whose value is a
# single column (symmetric magnitude) or a ``(lower, upper)`` column pair.
SeriesSpec = dict[str, Union[str, tuple[str, str]]]

# Accepted forms for the ``row_spacing`` argument of :meth:`ForestPlot.draw`.
RowSpacingSpec = Union[Real, Sequence[Real]]

# A group label entry: ``(start_index, end_index, label_text)``. The
# range is inclusive on both ends and identifies a contiguous block of
# rows; ``label_text`` is rendered at the vertical midpoint of the block.
GroupLabelSpec = tuple[int, int, str]

# A group label vertical placement: a fraction of the block's vertical
# extent (0 the top edge, 1 the bottom edge) or one of the named
# strategies below; ``None`` keeps the midpoint of the block's terminal
# rows. Accepted per label or as one value for all labels.
GroupLabelYPosSpec = Optional[Union[Real, str, Sequence[Union[Real, str]]]]

# The named ``group_label_ypos`` strategies, as fractions of the block
# extent.
GROUP_LABEL_YPOS_STRATEGIES = {
    "top": 0.0,
    "center": 0.5,
    "middle": 0.5,
    "bottom": 1.0,
}

# An x-axis blanking range: ``(xmin, xmax)`` in data coordinates. Any
# major or minor tick whose position falls within the range has its
# tick mark, label and gridline hidden.
XTickBlankingSpec = tuple[Real, Real]

# The ``legend_merge`` argument: per-series, ``True`` (merge the marker with
# every uncertainty) or a sequence naming which uncertainties to merge.
LegendMergeSpec = dict[str, Union[bool, Sequence[str]]]

# the positional value-template aliases (%(unc<N>), %(unc<N>_lo/_hi)) reserve
# this name shape; an uncertainty must not use it or its number could be
# silently shadowed in a rendered value text
_POSITIONAL_ALIAS_RE = re.compile(r"unc\d+$")


class ForestPlot(AbstractPlot):
    """Forest plot: point estimates with error bands, one row per compared item.

    The pieces of the plot:

    * **Row** — one horizontal line of the plot, holding the results of one
      compared item (one analysis, one channel, one parameter, ...). The
      rows come from the DataFrame index and are laid out top-to-bottom.
    * **Series** — one named set of results with one value per row, for
      example the observed measurements across all analyses. A series draws
      one marker per row; when several series are declared, each row shows
      one marker per series, offset vertically around the row's position.
    * **Uncertainty** — a named error band belonging to a series, for
      example its statistical or systematic error. A series may carry any
      number of them; each draws as an error bar or a filled band around
      the marker, stacked in declaration order, and each appears in the
      legend under its name.
    * **Value text** — an optional numeric annotation next to each marker,
      e.g. ``1.09 ± 0.12`` (``config['show_values']``).
    * **Row band** — the alternating background shading behind the rows
      that makes long plots easier to read across.
    * **Group label** — a text label spanning a contiguous block of rows,
      e.g. an experiment name over its analyses (the `group_labels` draw
      option).

    The columns of `data` bind to series in one of two ways. To draw a
    single series — one value per row — name the columns at draw time:

    >>> ForestPlot(df).draw("mu", errors="err")

    For multiple series, reuse across draws, and full customization,
    declare them up front through `series_map`:

    >>> ForestPlot(df, series_map={
    ...     "observed": {"value": "obs", "stat": "obs_stat"},
    ...     "expected": {"value": "exp", "stat": "exp_stat"},
    ... }).draw(legend_merge={"observed": True})

    Every customization map (`color_map`, `label_map`, dotted `styles` keys,
    `legend_order`, `config_map`) is keyed by the same names (rows, series
    and uncertainties), optionally combined into dotted scopes such as
    ``'bbyy.observed.stat'``; see the Notes for the full grammar. `config_map`
    is the exception: only the domain-scoped options
    (:attr:`DOMAIN_SCOPED_CONFIG`) take a scope.

    Parameters
    ----------
    data : pandas.DataFrame or dict[str, pandas.DataFrame]
        A single wide DataFrame (all series read their columns from it;
        rows are its index), or a dict keyed by series name with one
        DataFrame per series (rows are the index union in first-seen
        order). Dict keys must match the `series_map` keys.
    series_map : dict[str, SeriesSpec] or SeriesSpec, optional
        The series to draw and the columns each one reads, keyed by series
        name. In each spec, the reserved ``'value'`` key names the column
        holding the series' central values; every other key declares one
        uncertainty band — the key is the band's name (it labels the band
        in the legend and keys its colour/label/style overrides), and its
        entry names the column(s) holding the error sizes: a single column
        for a symmetric error, or a ``(lower, upper)`` pair of columns for
        an asymmetric one (the downward and upward error sizes). A series
        may declare any number of uncertainty entries::

            series_map={
                "observed": {
                    "value": "obs",            # central values
                    "stat": "obs_stat",        # symmetric band from one column
                    "syst": ("s_lo", "s_hi"),  # asymmetric band from two
                },
                "expected": {"value": "exp", "total": "exp_err"},
            }

        Spec insertion order is the band stacking order (first underneath).
        With dict-form `data` and identical column layouts, a single
        ``SeriesSpec`` may be passed and is applied to every dict key.
        Series may also be added incrementally with :meth:`add_series`, or
        a single series bound at draw time through
        ``draw(value=..., errors=...)``.
    color_map : dict[str, ColorType], optional
        Colour overrides keyed by the grammar above. The marker resolves
        ``<row>.<series>`` -> ``<series>``; a band resolves
        ``<row>.<series>.<unc>`` -> ``<series>.<unc>`` -> ``<unc>`` and then
        *inherits the marker chain* (so a bare series colour is the series'
        identity: marker and bands together), before falling back to the
        styles and finally the colour cycle (one cycle colour per drawn
        series, in draw order). Texts resolve their full domain, then their
        role word (``value_text``, ``target_label``, ``group_label``).
    color_cycle : ColormapType, optional
        The colour cycle unmapped series fall back to, consumed one colour
        per drawn series in draw order. Defaults to the class palette
        (:attr:`ForestPlot.COLOR_CYCLE`).
    label_map : dict[str, str], optional
        Label overrides keyed by the grammar above. Bare ``<row>`` keys
        rename a row everywhere it is displayed. Legend entries resolve
        their registered key with suffix fallback (e.g.
        ``<row>.<series>.<unc>`` -> ``<series>.<unc>`` -> ``<unc>``) and
        default to the series / uncertainty name itself. The
        ``'value_text'`` key holds the value-text template, a ``%(name)s``
        format string filled per (row, series) with ``%(value)``, and per
        uncertainty ``u`` with ``%(u)`` (symmetric only), ``%(u_lo)`` and
        ``%(u_hi)``; the positional aliases ``%(unc1)``, ``%(unc1_lo)``,
        ``%(unc1_hi)`` (and so on, in spec order) work across series, and
        the ``unc<N>`` name shape is reserved for them. The default
        template renders the value followed by its uncertainty: its
        ``%(uncertainty_text)s`` placeholder pulls the
        ``'uncertainty_text'`` entry, which renders the
        ``\\pm <uncertainty>`` part of the text. For a series without
        uncertainties that entry is filled with an empty string, so the
        annotation shows the bare value.
    styles : dict, optional
        Global styles. Artist entries: ``plot`` (the marker), ``errorbar``
        / ``fill_between`` (bands), ``hline`` (separators),
        ``row_band.axhspan`` (the alternating row shading),
        ``group_label_frame`` (the :class:`~matplotlib.patches.FancyBboxPatch`
        behind each group label; its ``boxstyle`` key takes matplotlib's
        own box-style names ``'square'``, ``'round'``, ``'round4'``, ...,
        sized by ``pad``), and the text roles ``value_text.text``,
        ``target_label.text``, ``group_label.text``.
        Any entry can be scoped with the grammar's dotted keys, e.g.
        ``styles['stat.errorbar']`` (every series' stat band),
        ``styles['CMS.plot']`` (one series' markers),
        ``styles['ATLAS.stat.errorbar']`` (one series' stat band).
    config : dict, optional
        Plot configuration. Each option is documented at its default in
        :attr:`ForestPlot.CONFIG`; the sizing options are covered in
        ``docs/plotting/forest-series-grammar.md``. A domain-scoped option may
        also be given here as a dotted ``config['<domain>.<option>']`` key;
        this is `config_map` shorthand, exactly as a dotted `styles` key is
        `styles_map` shorthand.
    styles_map : dict, optional
        Exact-key per-object style overrides, e.g.
        ``styles_map['comb.ATLAS'] = {'plot': {'markersize': 14}}``.
        Unlike the dotted `styles` keys, `styles_map` does not cascade.
    config_map : dict, optional
        Per-scope overrides for the domain-scoped config options only
        (:attr:`DOMAIN_SCOPED_CONFIG`); every other option is global and must
        be set through `config`. The innermost (last) scope of each key names
        the object the option addresses:

        * ``show_values`` and ``band_color_follows_series`` address a series
          marker: scope ``'<series>'``, ``'<row>.<series>'`` or ``'<row>.*'``.
        * ``error_artist`` addresses an uncertainty band: scope ``'<unc>'``
          or ``'<series>.<unc>'``.

        A bare ``config_map['<row>']`` (a row where a series is required) and
        any scoping of a global option are rejected.
    analysis_label_options : dict or str, optional
        Options for analysis-label rendering, forwarded to the base class.
    template : dict or str, optional
        Template configuration merged beneath the explicit options: the
        name of a class template, the path to a configuration file (JSON,
        YAML or TOML), or a dict of override fragments (``styles``,
        ``styles_map``, ``color_map``, ``label_map``, ``config``).
    figure_index : int, optional
        Index of the matplotlib figure to draw on.
    verbosity : int or str, default 'INFO'
        Logging verbosity, forwarded to the base class.

    Notes
    -----
    **The naming grammar.** Three name categories combine into one dotted
    domain per drawable object: ``<row>`` (an index entry), ``<series>`` (a
    key of `series_map`, or the value column of the single-series
    ``draw(value=...)`` shortcut) and ``<unc>`` (a
    series-spec key other than the ``'value'`` binding keyword). That domain
    (or a suffix of it) is the key in *every* map:

    ================  ==============================  =========================
    object            full domain                     generic forms
    ================  ==============================  =========================
    series marker     ``<row>.<series>``              ``<series>``
    uncertainty band  ``<row>.<series>.<unc>``        ``<series>.<unc>``, ``<unc>``
    value text        ``<row>.<series>.value_text``   ``<series>.value_text``, ``value_text``
    row-name text     ``<row>.target_label``          ``target_label``
    row band          ``<row>.<phase>.row_band``      ``<phase>.row_band``, ``row_band``
    group label       ``<group>.group_label``         ``group_label``
    ================  ==============================  =========================

    Legend entries are registered under exactly these strings (``<series>``,
    ``<series>.<unc>``, ``<row>.<series>``, ``<row>.<series>.<unc>``), so the
    key written in `label_map` / `legend_order` is the entry seen in the
    legend. Row, series and uncertainty names must be dot-free and pairwise
    distinct across categories (validated; uncertainty names may repeat
    across series). ``'value_text'``, ``'target_label'`` and
    ``'group_label'`` are reserved role words. The full reference, with the colour and label chains,
    lives in ``docs/plotting/forest-series-grammar.md``.

    Examples
    --------
    A minimal single-series plot, binding the columns at draw time::

        df = pd.DataFrame({"mu": [1.09, 0.98], "err": [0.12, 0.21]},
                          index=["Combined", "ggF"])
        ForestPlot(df).draw("mu", errors="err", xlabel=r"$\\hat{\\mu}$")

    The same data with value texts next to the markers, a separating line
    above the first row, and a group label spanning both rows::

        ForestPlot(df, config={"show_values": True}).draw(
            "mu", errors="err", xlabel=r"$\\hat{\\mu}$",
            line_indices=[1], group_labels=[(0, 1, "Run 2")])

    Two series with stat/syst bands and merged, custom-labelled legend
    entries::

        plotter = ForestPlot(
            df,
            series_map={
                "observed": {"value": "obs", "stat": "obs_stat",
                             "syst": ("s_lo", "s_hi")},
                "expected": {"value": "exp", "stat": "exp_stat",
                             "syst": ("e_lo", "e_hi")},
            },
            color_map={"observed": "k"},
            label_map={"observed": r"Observed (stat $\\oplus$ syst)"},
        )
        plotter.draw(legend_merge={"observed": True, "expected": ["stat"]},
                     legend_order=["observed", "expected", "expected.syst"])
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
        "value_text.text": {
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
        "target_label.text": {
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
        "row_band.axhspan": {
            "linewidth": 0,
            "zorder": 0,
        },
        "group_label_frame": {
            "boxstyle": "square",
            "pad": 0.5,
            "facecolor": "white",
            "edgecolor": "black",
            "linewidth": 1.0,
        },
    }

    CONFIG = {
        # 'errorbar' or 'fill_between'; per-band choices go through
        # config_map['<series>.<unc>'] / config_map['<unc>'].
        "error_artist": "errorbar",
        # whether to render the formatted value next to each (row, series);
        # per-marker toggles go through config_map['<series>'] /
        # '<row>.<series>' / '<row>.*' (see DOMAIN_SCOPED_CONFIG).
        "show_values": False,
        # x position of the value text in axis coordinates.
        "value_xpos": 1.02,
        # vertical gap between a row's series, in y data units;
        # None auto-sizes it from the row gap and the series count
        "series_offset": None,
        # shade alternating rows with full-width 'primary' / 'secondary'
        # bands, styled by the 'row_band' chain
        "draw_row_bands": False,
        # box each group label with the 'group_label_frame' styles
        "draw_group_label_frame": False,
        # 'auto' draws the legend only when several series are drawn
        "draw_legend": "auto",
        # 'auto' colours a series' bands only when several series are drawn;
        # per-marker overrides go through config_map['<series>'] /
        # '<row>.<series>' / '<row>.*' (see DOMAIN_SCOPED_CONFIG).
        "band_color_follows_series": "auto",
        # minimum height per row: 'auto' fits the row labels, or inches
        "row_height": "auto",
        # row height as a multiple of the label height when 'auto'
        "row_height_leading": 1.2,
        # y-limit padding beyond the first and last row, in row gaps
        "row_pad": 0.5,
        # widen the left margin to fit the row names
        "autosize_row_labels": True,
        # cap on the row-name margin, as a fraction of the figure width
        "row_label_max_width": 0.4,
        # inches of plotting area the row-name margin must leave
        "min_axes_width": 1.0,
    }

    # the config options a caller may scope in config_map, each mapped to the
    # atom role its innermost (last) scope must name. 'show_values' and
    # 'band_color_follows_series' address a series marker (scope '<series>',
    # '<row>.<series>' or '<row>.*'); 'error_artist' addresses an uncertainty
    # band (scope '<unc>' or '<series>.<unc>'). Every other CONFIG option is
    # global and must be set through `config`.
    DOMAIN_SCOPED_CONFIG = {
        "show_values": "series",
        "band_color_follows_series": "series",
        "error_artist": "uncertainty",
    }

    COLOR_MAP = {
        "target_label": "k",
        "value_text": "k",
        "group_label": "k",
        "primary.row_band": "none",
        "secondary.row_band": "#EBEBEB",
    }

    LABEL_MAP: dict[str, str] = {
        # the value-text template; the uncertainty half of the text is
        # delegated to the 'uncertainty_text' entry below
        "value_text": r"$%(value).2f%(uncertainty_text)s$",
        # the '\pm <uncertainty>' part of the value text; %(unc1_hi) is the
        # first uncertainty's upper magnitude, present for both symmetric
        # and asymmetric specs. Filled with an empty string for a series
        # without uncertainties, so the value text shows the bare value.
        "uncertainty_text": r" \pm %(unc1_hi).2f",
    }

    # the default palette with the forest identity colour promoted to the
    # front, so a single unmapped series keeps the class's traditional blue
    COLOR_CYCLE = [
        "hdbs:starcommandblue",
        "hdbs:spacecadet",
        "hdbs:pictorialcarmine",
        "#3CAEA3",
        "hdbs:outrageousorange",
        "#BF51A0",
        "#F6D55C",
        "#E88EED",
    ]

    RESERVED_NAMES = frozenset(
        {"value_text", "target_label", "group_label", "row_band",
         "uncertainty_text"}
    )

    _SUPPORTED_ARTISTS = ("errorbar", "fill_between")

    def __init__(
        self,
        data: Union[pd.DataFrame, dict[str, pd.DataFrame]],
        series_map: Optional[Union[dict[str, SeriesSpec], SeriesSpec]] = None,
        color_map: Optional[dict[str, ColorType]] = None,
        color_cycle: Optional[ColormapType] = None,
        label_map: Optional[dict[str, str]] = None,
        styles: Optional[dict[str, Any]] = None,
        config: Optional[dict[str, Any]] = None,
        styles_map: Optional[dict[str, dict[str, Any]]] = None,
        config_map: Optional[dict[str, dict[str, Any]]] = None,
        analysis_label_options: Optional[Union[dict[str, Any], str]] = None,
        template: Optional[Union[dict, str]] = None,
        figure_index: Optional[int] = None,
        verbosity: Union[int, str] = "INFO",
    ) -> None:
        self._shared_frame, self._data_map = self._normalize_data(data)
        self._series_specs: dict[str, dict[str, Any]] = {}

        effective: dict[str, SeriesSpec] = {}
        if series_map:
            # a bare SeriesSpec (its 'value' entry is a column name, not a
            # nested spec) is shared across every dict-form series
            if "value" in series_map and not any(
                isinstance(value, dict) for value in series_map.values()
            ):
                if self._shared_frame is not None:
                    raise ValueError(
                        "a single shared SeriesSpec requires dict-form "
                        "`data` (one DataFrame per series); with a single "
                        "DataFrame pass series_map={<series name>: <spec>}."
                    )
                effective.update(dict.fromkeys(self._data_map, series_map))
            else:
                effective.update(series_map)

        super().__init__(
            color_map=color_map,
            color_cycle=color_cycle,
            label_map=label_map,
            styles=styles,
            config=config,
            styles_map=styles_map,
            config_map=config_map,
            analysis_label_options=analysis_label_options,
            template=template,
            figure_index=figure_index,
            verbosity=verbosity,
        )

        for name, spec in effective.items():
            self.add_series(name, spec)

        if self._data_map and set(self._data_map) - set(self._series_specs):
            unmatched = sorted(set(self._data_map) - set(self._series_specs))
            raise ValueError(
                f"`data` holds frames for series without a spec: {unmatched}; "
                "declare them in `series_map` (or pass one shared spec)."
            )

    # ------------------------------------------------------------------ #
    # input validation & series bookkeeping                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _normalize_data(
        data: Union[pd.DataFrame, dict[str, pd.DataFrame]],
    ) -> tuple[Optional[pd.DataFrame], dict[str, pd.DataFrame]]:
        """Return ``(shared_frame, {series: frame})`` for either data form.

        For a single wide frame, ``shared_frame`` is that frame and the map
        is empty until series are declared; for dict-form data,
        ``shared_frame`` is None and the map holds one frame per series.
        """
        if isinstance(data, pd.DataFrame):
            return data, {}
        if isinstance(data, dict):
            for key, frame in data.items():
                if not isinstance(frame, pd.DataFrame):
                    raise TypeError(
                        f"`data[{key!r}]` must be a pandas DataFrame, got "
                        f"{type(frame).__name__}."
                    )
            return None, dict(data)
        raise TypeError(
            "`data` must be a pandas DataFrame or a dict of DataFrames "
            f"keyed by series name; got {type(data).__name__}."
        )

    def add_series(self, name: str, spec: SeriesSpec,
                   transient: bool = False) -> None:
        """Declare one series: its name and its column bindings.

        Parameters
        ----------
        name : str
            The series name, a naming atom: dot-free, non-empty, not one
            of the reserved role words, distinct from every row and
            uncertainty name.
        spec : SeriesSpec
            The columns the series reads. The reserved ``'value'`` key
            names the column holding the central values. Every other key
            declares one uncertainty band: the key is the band's name
            (shown in the legend and used to key its colour/label/style
            overrides), and its entry names the column(s) holding the
            error sizes — one column for a symmetric error, or a
            ``(lower, upper)`` pair of columns for an asymmetric one (the
            downward and upward error sizes). Any number of uncertainty
            entries may be given; their insertion order is the band
            stacking order (first underneath)::

                {'value': 'mu',
                 'stat': 'stat_err',            # symmetric
                 'syst': ('sys_lo', 'sys_hi')}  # asymmetric

        transient : bool, default False
            Register the series' names for the current draw only, so a
            redraw drops them (used by the single-series
            ``draw(value=..., errors=...)`` shortcut).

        Raises
        ------
        ValueError
            On a malformed spec, a name collision, a reserved or dotted
            name, a respecified series, or missing columns.
        TypeError
            On wrong spec types.
        """
        if name in self._series_specs:
            raise ValueError(
                f"series {name!r} is already declared; series cannot be "
                "respecified."
            )
        if not isinstance(spec, dict):
            raise TypeError(
                f"series spec for {name!r} must be a dict, got "
                f"{type(spec).__name__}."
            )
        if "value" not in spec:
            raise ValueError(
                f"series spec for {name!r} is missing the reserved 'value' "
                "key (the nominal column)."
            )
        value_column = spec["value"]
        if not isinstance(value_column, str):
            raise TypeError(
                f"series {name!r}: the 'value' entry must be a column name "
                f"(str), got {type(value_column).__name__}."
            )
        uncertainties: dict[str, tuple[str, str]] = {}
        symmetric: dict[str, bool] = {}
        for unc_name, columns in spec.items():
            if unc_name == "value":
                continue
            if isinstance(columns, str):
                uncertainties[unc_name] = (columns, columns)
                symmetric[unc_name] = True
            elif (
                isinstance(columns, tuple)
                and len(columns) == 2
                and all(isinstance(col, str) for col in columns)
            ):
                uncertainties[unc_name] = (columns[0], columns[1])
                symmetric[unc_name] = False
            else:
                raise TypeError(
                    f"series {name!r}: uncertainty {unc_name!r} must be a "
                    "column name (str, symmetric) or a (lower, upper) "
                    f"2-tuple of column names, got {columns!r}."
                )

        frame = self._data_map.get(name, self._shared_frame)
        if frame is None:
            raise ValueError(
                f"series {name!r} has no data: dict-form `data` holds no "
                "frame under this name."
            )

        # Rows are looked up whole (never parsed as dotted scopes), so a
        # non-string index (e.g. integer mass points) is a legal set of
        # row names. Coerce it to str on a copy so name registration, the
        # `rows` property and the `frame.loc[row]` lookups in draw all agree
        # on str labels, without mutating the caller's frame; an all-str index
        # is left untouched. The duplicate check runs afterwards so a collision
        # the coercion creates (e.g. 1 and '1') is still caught.
        if any(not isinstance(label, str) for label in frame.index):
            frame = frame.rename(index=str)

        if frame.index.has_duplicates:
            duplicated = sorted(map(str, frame.index[frame.index.duplicated()]))
            raise ValueError(
                f"series {name!r}: the DataFrame index contains duplicate "
                f"row name(s): {duplicated}; row names must be unique."
            )
        required = {value_column}
        for lower, upper in uncertainties.values():
            required.update((lower, upper))
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(
                f"series {name!r}: DataFrame is missing required "
                f"column(s): {', '.join(missing)}"
            )

        # register this call's atoms atomically: the series name, then the
        # uncertainties (guarded by the positional-alias check), then the rows.
        # Any of these can raise after earlier ones have been recorded, so on
        # failure roll back only the names THIS call newly added, leaving no
        # phantom behind. A name already in the ledger (e.g. a row shared
        # with a series added earlier) is left untouched.
        newly_registered: list[str] = []

        def register(atom: Any, role: str) -> None:
            already_present = atom in self._name_roles
            self._register_name(atom, role, transient=transient)
            if not already_present:
                newly_registered.append(atom)

        try:
            register(name, "series")
            for unc in uncertainties:
                if _POSITIONAL_ALIAS_RE.match(unc):
                    raise ValueError(
                        f"uncertainty name {unc!r} matches the positional "
                        "value-template alias pattern ('unc<N>'), which is "
                        "reserved; give the uncertainty a meaningful name "
                        "such as 'stat' or 'syst'."
                    )
                register(unc, "uncertainty")
            for row in frame.index:
                register(row, "row")
        except Exception:
            for atom in newly_registered:
                self._name_roles.pop(atom, None)
            raise

        self._series_specs[name] = {
            "value": value_column,
            "uncs": uncertainties,
            "symmetric": symmetric,
            "frame": frame,
        }
        if name not in self._data_map:
            self._data_map[name] = frame

    def _register_series_atoms(self, name: str, transient: bool = False) -> None:
        """Bind a declared series' naming atoms — its name, its uncertainty
        names and its row names — under the roles :meth:`add_series`
        validated them for."""
        spec = self._series_specs[name]
        self._register_name(name, "series", transient=transient)
        for unc in spec["uncs"]:
            self._register_name(unc, "uncertainty", transient=transient)
        for row in spec["frame"].index:
            self._register_name(row, "row", transient=transient)

    @property
    def rows(self) -> list[str]:
        """All row names: the index union across series, first-seen order."""
        seen: dict[str, None] = {}
        for spec in self._series_specs.values():
            for row in spec["frame"].index:
                seen.setdefault(str(row))
        return list(seen)

    def resolve_targets(
        self,
        targets: Optional[Sequence[str]] = None,
    ) -> list[str]:
        """Validate and return the rows to render, top-to-bottom.

        ``None`` selects every row in first-seen order across the series'
        frames; an unknown name or a duplicate raises ``ValueError``.
        """
        return self._resolve_selection(targets, self.rows, "target row")

    def _resolve_series(
        self,
        series: Optional[Sequence[str]] = None,
    ) -> list[str]:
        """Validate and return the series to render, in order."""
        if not self._series_specs:
            raise RuntimeError(
                "no series declared; pass `series_map` to the constructor "
                "or call add_series() before draw()."
            )
        return self._resolve_selection(
            series, list(self._series_specs), "series"
        )

    # ------------------------------------------------------------------ #
    # main entry point                                                   #
    # ------------------------------------------------------------------ #

    def draw(
        self,
        value: Optional[str] = None,
        errors: Optional[Union[str, tuple[str, str], SeriesSpec]] = None,
        *,
        targets: Optional[Sequence[str]] = None,
        series: Optional[Sequence[str]] = None,
        line_indices: Optional[Sequence[int]] = None,
        row_spacing: Optional[RowSpacingSpec] = None,
        group_labels: Optional[Sequence[GroupLabelSpec]] = None,
        group_label_xpos: Union[Real, Sequence[Real]] = 0.85,
        group_label_ypos: GroupLabelYPosSpec = None,
        target_label_xpos: Optional[Real] = None,
        xtick_blanking: Optional[Sequence[XTickBlankingSpec]] = None,
        xlabel: Optional[str] = None,
        title: Optional[str] = None,
        xmin: Optional[Real] = None,
        xmax: Optional[Real] = None,
        xpad: Union[float, tuple[float, float]] = (0.1, 0.1),
        ypad: Optional[Union[float, tuple[float, float]]] = None,
        logx: bool = False,
        legend_order: Optional[Sequence[str]] = None,
        legend_merge: Optional[LegendMergeSpec] = None,
    ) -> Axes:
        """Render the forest plot.

        Parameters
        ----------
        value : str, optional
            Shortcut for drawing a single series — one value per row —
            without declaring it in `series_map`: the name of the column
            holding the values (``ForestPlot(df).draw("mu",
            errors="err")``). The binding lasts for this draw only, and
            the series takes the column's name. Cannot be combined with
            declared series; a column whose name is itself reserved
            (e.g. a column named ``'value'``) needs the `series_map`
            form, which names the series freely.
        errors : str, (str, str), or dict, optional
            The error bands accompanying `value`. A single column name
            draws a symmetric band named after the column: the column
            holds the size of the error, applied below and above each
            value. A ``(lower, upper)`` pair of column names draws an
            asymmetric band named ``'error'``: the first column holds
            the downward error sizes and the second the upward ones. A
            dict declares several named bands, each entry shaped exactly
            like an uncertainty entry of a `series_map` spec
            (``{<band name>: <column> or (<lower column>, <upper
            column>), ...}``). Requires `value`.
        targets : sequence of str, optional
            Rows to render, in display order top-to-bottom. Defaults to
            all rows (the index union across series, first-seen order).
        series : sequence of str, optional
            Series to render, in order. Defaults to every declared series
            in specification order. Within a row, series are dodged
            vertically (``config['series_offset']``, auto-sized by default),
            first series on top.
        line_indices : sequence of int, optional
            Indices at which to draw a separating horizontal line. Each
            value ``k`` puts a line *above* row ``k`` of the layout.
            Valid range is ``0 <= k <= n_targets``:

            * ``k = 0``: above the first (top) row.
            * ``1 <= k <= n_targets - 1``: between row ``k - 1`` and
              row ``k``.
            * ``k = n_targets``: below the last row.
        row_spacing : float or sequence of float, optional
            Vertical spacing between successive rows. If a scalar, it
            applies uniformly (default 1.0). If a sequence, it must
            have length ``n_targets - 1`` and ``row_spacing[i]`` is
            the gap between rows ``i`` and ``i + 1`` from top to
            bottom. The figure height is rescaled so the *visual* gap
            between rows tracks these values; figure margins are
            preserved in inches across the resize.
        group_labels : sequence of (int, int, str), optional
            Labels to render inside the plot area for contiguous groups
            of rows. Each entry is ``(start_index, end_index, text)``;
            both indices are inclusive and refer to positions in
            `targets`. The text resolves key-first through `label_map`
            (so it can be a label key) with fallback to the literal
            string, is styled by ``styles['group_label.text']``, and its
            colour resolves ``color_map['<text>.group_label']`` ->
            ``color_map['group_label']``.
        group_label_xpos : float or sequence of float, default 0.85
            X-position(s) of group labels in **axis fraction**
            coordinates. A scalar applies to all labels; a sequence must
            match the length of `group_labels`.
        group_label_ypos : float, str, or sequence, optional
            Vertical placement of each group label within its block. The
            default (``None``) centres the label between the block's
            first and last row. A number places it at that fraction of
            the block's vertical extent: 0 the top edge, 1 the bottom
            edge, the extent running half a row gap beyond the terminal
            rows exactly as the row bands do. The strategy strings
            ``'top'``, ``'center'``, ``'middle'`` and ``'bottom'`` stand
            for the fractions 0, 0.5, 0.5 and 1. A scalar applies to all
            labels; a sequence (numbers and strategies may mix) gives one
            placement per label and must match the length of
            `group_labels`.
        target_label_xpos : float, optional
            X-position (axis fraction) at which to render the per-row
            names *inside* the plot area. When ``None`` (the default), the
            row names are placed as y-tick labels in the left margin.
            When set, the left-margin y-ticks are suppressed and each row
            name is drawn at ``(target_label_xpos, y)`` using
            ``styles['target_label.text']``. Both placements resolve the
            display string from the bare ``label_map['<row>']`` key and
            the colour from ``color_map['<row>.target_label']`` ->
            ``color_map['target_label']``.
        xtick_blanking : sequence of (float, float), optional
            X-axis ranges in **data** coordinates where major and minor
            ticks (marks, labels and gridlines) are hidden.
        xlabel : str, optional
            X-axis label.
        title : str, optional
            Plot title, styled by ``styles['title']``.
        xmin, xmax : float, optional
            Hard x-axis limits. When supplied, the corresponding side of
            the axis is fixed and the matching component of `xpad` is
            ignored.
        xpad : float or (float, float), default ``(0.1, 0.1)``
            Padding for x-axis limits; forwarded to
            :meth:`AbstractPlot.set_axis_range`.
        ypad : float or (float, float), optional
            Fractional padding for the y-axis limits. By default the
            y-limits instead leave ``config['row_pad']`` row-gaps above the
            first row and below the last; a fraction is the wrong unit for
            an axis whose unit is a row, and grows without bound as rows are
            added. An explicit `ypad` restores the fractional behaviour.
        logx : bool, default False
            Whether to use a log scale on the x-axis.
        legend_order : sequence of str, optional
            Ordered list of legend keys to display, validated against the
            registered entries (an unknown key raises, listing what is
            available). Registered keys are ``'<series>'``,
            ``'<series>.<unc>'`` and the per-row
            ``'<row>.<series>[.<unc>]'`` forms. Passing any value here
            forces the legend even when ``config['draw_legend']`` is
            ``False``. The default order lists, per drawn series: the
            series entry, then each *unmerged* uncertainty in spec order.
        legend_merge : dict, optional
            Per-series legend merging: ``{'<series>': True}`` merges the
            series' value marker with **all** of its uncertainties into
            one legend entry; ``{'<series>': ['<unc>', ...]}`` merges the
            marker with the named uncertainties only, while the others
            keep their own entries. A merged entry is always anchored on
            the value marker: the marker is implicitly included and may
            not be listed (listing ``'value'`` raises); merging across
            series is not expressible. The merged entry keeps the series
            key, so ``label_map['<series>']`` labels it, merged or not.

        Returns
        -------
        matplotlib.axes.Axes
            The main plot axes.

        Raises
        ------
        RuntimeError
            If no series is declared or no row is drawable.
        ValueError
            On invalid `targets` / `series` / `legend_order` /
            `legend_merge` arguments, or a negative or NaN uncertainty
            under a present nominal value.
        """
        if errors is not None and value is None:
            raise ValueError("`errors` requires `value` (the single-series "
                             "shortcut).")
        if value is not None:
            if self._series_specs:
                raise ValueError(
                    "value=/errors= is the single-series shortcut and "
                    "cannot be combined with declared series; use "
                    "series_map / add_series for multi-series plots."
                )
            if value in self.RESERVED_NAMES:
                raise ValueError(
                    f"column name {value!r} collides with the reserved "
                    "role words, so it cannot name the shortcut's "
                    "series; declare the series instead, e.g. "
                    f"series_map={{'bestfit': {{'value': {value!r}, ...}}}}."
                )
            if errors is None:
                spec: SeriesSpec = {"value": value}
            elif isinstance(errors, str):
                spec = {"value": value, errors: errors}
            elif isinstance(errors, tuple):
                spec = {"value": value, "error": errors}
            elif isinstance(errors, dict):
                spec = {"value": value, **errors}
            else:
                raise TypeError(
                    "`errors` must be a column name, a (lower, upper) "
                    "column pair, or a {name: column | (lower, upper)} "
                    f"dict; got {type(errors).__name__}."
                )
            # the shortcut binds its series for this draw only
            self.add_series(value, spec, transient=True)
        try:
            targets = self.resolve_targets(targets)
            drawn_series = self._resolve_series(series)
            # the series, row and uncertainty atoms are now bound, the
            # shortcut's included (reset_metadata drops the transient ones
            # later);
            # validate every config_map scope before any option is consulted
            self._validate_config_scope_names()
            merge_map = self._normalize_legend_merge(legend_merge, drawn_series)
            if not targets:
                raise RuntimeError("No target rows to draw.")

            n_targets = len(targets)
            line_indices = list(line_indices) if line_indices else []
            for line_index in line_indices:
                if not isinstance(line_index, (int, np.integer)) or not (
                    0 <= int(line_index) <= n_targets
                ):
                    raise ValueError(
                        f"`line_indices` value {line_index!r} is out of range; "
                        f"valid range is [0, {n_targets}] (0 = above the first "
                        f"row, {n_targets} = below the last row)."
                    )

            gaps = self._normalize_row_spacing(row_spacing, n_targets)
            # rows sit top-to-bottom, the last at y = 0, gaps accumulating upward
            y_positions = np.zeros(n_targets)
            if n_targets > 1:
                y_positions[:-1] = np.cumsum(gaps[::-1])[::-1]
            # within a row, series dodge vertically, first series on top
            offsets = self._series_offsets(len(drawn_series), gaps)

            self.reset_metadata()
            ax = self.draw_frame(logx=logx)
            if value is not None:
                # draw_frame's reset drops transient atoms, the shortcut's
                # included; rebind them so the one-role name guard covers the
                # rest of this draw (group labels, per-row scopes) exactly as
                # it does for declared series
                self._register_series_atoms(value, transient=True)

            if self.config["draw_row_bands"]:
                self._draw_row_bands(ax, targets, y_positions, gaps)

            # one cycle colour per drawn series (in draw order, stable across
            # rows); a series with its own color_map entry consumes no slot
            series_cycle_color = {
                name: (None if self.get_target_color(name) is not None
                       else self.get_next_color())
                for name in drawn_series
            }

            multi_series = len(drawn_series) > 1

            generic_registered: set[str] = set()
            drawn_any = False
            for index, target in enumerate(targets):
                y_row = float(y_positions[index])
                for series_index, series_name in enumerate(drawn_series):
                    drawn = self._draw_entry(
                        ax=ax,
                        row=target,
                        series=series_name,
                        y_pos=y_row + offsets[series_index],
                        merge_map=merge_map,
                        cycle_color=series_cycle_color[series_name],
                        follow_series=self._resolve_auto(
                            "band_color_follows_series", multi_series,
                            f"{target}.{series_name}",
                        ),
                        register_generic=series_name not in generic_registered,
                    )
                    if drawn:
                        drawn_any = True
                        generic_registered.add(series_name)
            if not drawn_any:
                raise RuntimeError(
                    "nothing to draw: every (row, series) pair is missing or "
                    "has a NaN nominal value."
                )

            hline_styles = self.get_target_styles("hline")
            hline_styles.pop("label", None)
            for line_index in line_indices:
                ax.axhline(
                    self._line_y_position(line_index, y_positions, gaps),
                    **hline_styles,
                )

            self.finalize()

            use_inside_target_labels = target_label_xpos is not None

            if use_inside_target_labels:
                yticklabels: list[str] = [""] * n_targets
            else:
                yticklabels = [
                    self.get_target_label(name) or name for name in targets
                ]

            self.draw_axis_components(
                ax,
                xlabel=xlabel,
                title=title,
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

            if ypad is None:
                # pad in row-gap units: explicit limits bypass the
                # fractional autoscale margin entirely
                pad = float(self.config["row_pad"])
                span = max(abs(offsets[0]), abs(offsets[-1])) if offsets else 0.0
                ymin = float(y_positions[-1]) - span - pad * float(gaps[-1])
                ymax = float(y_positions[0]) + span + pad * float(gaps[0])
                self.set_axis_range(ax, xmin=xmin, xmax=xmax, xpad=xpad,
                                    ymin=ymin, ymax=ymax)
            else:
                self.set_axis_range(ax, xmin=xmin, xmax=xmax, xpad=xpad,
                                    ypad=ypad)
            snap_axis_ticks(
                ax,
                axis="x",
                snap_lower=(xmin is None),
                snap_upper=(xmax is None),
            )

            self._draw_legend_from_registry(
                ax=ax,
                legend_order=legend_order,
                drawn_series=drawn_series,
                merge_map=merge_map,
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
                    group_label_ypos=group_label_ypos,
                    y_positions=y_positions,
                    n_targets=n_targets,
                    gaps=gaps,
                )

            if xtick_blanking:
                self._apply_xtick_blanking(ax, xtick_blanking)

            self._apply_row_spacing_height(ax, gaps, n_targets)
            self._apply_row_height_floor(ax, n_targets)
            if not use_inside_target_labels and self.config["autosize_row_labels"]:
                self._apply_row_label_margin(ax)

            return ax
        finally:
            if value is not None:
                # the shortcut's series is bound for this draw only: drop
                # its spec, its frame binding and its transient atoms, so a
                # later add_series is free to reuse the names
                spec = self._series_specs.pop(value, None)
                self._data_map.pop(value, None)
                if spec is not None:
                    for atom in {value, *spec["uncs"], *spec["frame"].index}:
                        entry = self._name_roles.get(atom)
                        if entry is not None and entry.transient:
                            self._name_roles.pop(atom)

    def _resolve_auto(
        self,
        option: str,
        auto_value: bool,
        target: Optional[str] = None,
    ) -> bool:
        """Resolve a tri-state config option: ``True`` / ``False`` win,
        ``'auto'`` takes the caller's context-derived value. Resolved
        through ``config_map`` when a `target` scope is given.
        """
        setting = self.get_target_config(option, target)
        if isinstance(setting, str):
            if setting != "auto":
                raise ValueError(
                    f"config option {option!r} must be True, False or "
                    f"'auto'; got {setting!r}."
                )
            return auto_value
        return bool(setting)

    def _series_offsets(
        self,
        n_series: int,
        gaps: np.ndarray,
    ) -> list[float]:
        """Vertical offsets of a row's series, first series on top.

        With ``config['series_offset']`` unset, the step is
        ``gap / (n_series + 1)``, sized so the gap between two rows stays
        at least twice the gap between two series of one row; this keeps
        the rows readable as groups at any series count and under any
        ``row_spacing``. An explicit ``series_offset`` is used verbatim.
        """
        if n_series < 2:
            return [0.0]
        step = self.config["series_offset"]
        if step is None:
            step = float(np.min(gaps)) / (n_series + 1)
        step = float(step)
        return [
            step * ((n_series - 1) / 2.0 - index) for index in range(n_series)
        ]

    def _normalize_legend_merge(
        self,
        legend_merge: Optional[LegendMergeSpec],
        drawn_series: Sequence[str],
    ) -> dict[str, list[str]]:
        """Validate `legend_merge` and normalise it to ``{series: [uncs]}``."""
        if not legend_merge:
            return {}
        merge_map: dict[str, list[str]] = {}
        for series_name, selection in legend_merge.items():
            if series_name not in drawn_series:
                raise ValueError(
                    f"legend_merge key {series_name!r} is not a drawn "
                    f"series; drawn series are {list(drawn_series)}."
                )
            uncs = list(self._series_specs[series_name]["uncs"])
            if selection is True:
                merge_map[series_name] = uncs
                continue
            if not isinstance(selection, (list, tuple)):
                raise TypeError(
                    f"legend_merge[{series_name!r}] must be True or a "
                    "sequence of that series' uncertainty names, got "
                    f"{type(selection).__name__}."
                )
            if not selection:
                raise ValueError(
                    f"legend_merge[{series_name!r}] is empty; use True to "
                    "merge every uncertainty, or omit the series."
                )
            for unc in selection:
                if unc == "value":
                    raise ValueError(
                        "the value marker is always part of a merged "
                        "entry; list only uncertainties in "
                        f"legend_merge[{series_name!r}]."
                    )
                if unc not in uncs:
                    raise ValueError(
                        f"legend_merge[{series_name!r}] names {unc!r}, "
                        f"which is not one of that series' uncertainties "
                        f"{uncs}."
                    )
            merge_map[series_name] = list(selection)
        return merge_map

    # ------------------------------------------------------------------ #
    # per-entry rendering                                                #
    # ------------------------------------------------------------------ #

    def _draw_entry(
        self,
        *,
        ax: Axes,
        row: str,
        series: str,
        y_pos: float,
        merge_map: dict[str, list[str]],
        cycle_color: Optional[ColorType],
        follow_series: bool,
        register_generic: bool,
    ) -> bool:
        """Render one (row, series) entry; return whether it was drawn.

        A missing row or a NaN nominal value skips the entry (the sparse
        mechanism for series that do not cover every row); a NaN or
        negative uncertainty under a present nominal raises. Bands are
        drawn first so the central marker sits visually on top.
        """
        spec = self._series_specs[series]
        frame = spec["frame"]
        if row not in frame.index:
            return False
        data = frame.loc[row]
        nominal = float(data[spec["value"]])
        if np.isnan(nominal):
            return False

        band_handles: dict[str, Any] = {}
        for unc, (lower_col, upper_col) in spec["uncs"].items():
            lower = float(data[lower_col])
            upper = float(data[upper_col])
            if np.isnan(lower) or np.isnan(upper):
                raise ValueError(
                    f"NaN uncertainty for row {row!r}, series {series!r}, "
                    f"band {unc!r} under a present nominal value."
                )
            if lower < 0 or upper < 0:
                raise ValueError(
                    "Uncertainties must be non-negative; got "
                    f"({lower}, {upper}) for row {row!r}, series "
                    f"{series!r}, band {unc!r}."
                )
            band_handles[unc] = self._draw_band(
                ax=ax,
                x=nominal,
                y=y_pos,
                lower_err=lower,
                upper_err=upper,
                row=row,
                series=series,
                unc=unc,
                cycle_color=cycle_color,
                follow_series=follow_series,
            )

        marker_handle = self._draw_value_marker(
            ax=ax, x=nominal, y=y_pos, row=row, series=series,
            cycle_color=cycle_color,
        )

        if self.get_target_config("show_values", f"{row}.{series}"):
            self._draw_value_text(
                ax=ax,
                y=y_pos,
                nominal=nominal,
                data=data,
                row=row,
                series=series,
            )

        self._register_entry_handles(
            ax=ax,
            row=row,
            series=series,
            marker_handle=marker_handle,
            band_handles=band_handles,
            merge_map=merge_map,
            register_generic=register_generic,
        )
        return True

    def _draw_band(
        self,
        *,
        ax: Axes,
        x: float,
        y: float,
        lower_err: float,
        upper_err: float,
        row: str,
        series: str,
        unc: str,
        cycle_color: Optional[ColorType],
        follow_series: bool,
    ) -> Any:
        """Render one uncertainty band and return its artist handle.

        Styles resolve through the ``<row>.<series>.<unc>`` domain (the
        framework layers the ``<unc>.<artist>`` and
        ``<series>.<unc>.<artist>`` scopes underneath). The colour chain:
        a band-scoped ``color_map`` hit, else the series' identity (the
        marker chain), either of which overrides the styles colour,
        including an errorbar's ``ecolor``; else the styles colour stands
        (the class default draws black error bars), else the series'
        cycle colour.
        The central marker is drawn separately, so the ``errorbar``
        artist never emits one.
        """
        artist = self.get_target_config("error_artist", f"{series}.{unc}")
        if artist not in self._SUPPORTED_ARTISTS:
            raise ValueError(
                f"unknown error artist {artist!r} for band "
                f"{series!r}.{unc!r}; expected one of "
                f"{self._SUPPORTED_ARTISTS}."
            )
        domain = f"{row}.{series}.{unc}"
        styles = self.get_target_styles(artist, domain)
        styles.pop("label", None)
        # an errorbar band's visible colour is its 'ecolor' (the class
        # styles pin it black), so a mapped colour must override both keys
        # to actually show; a fill's is its 'facecolor'
        color_keys = (
            ("color", "ecolor") if artist == "errorbar"
            else get_artist_color_keys(artist)
        )
        mapped = self.get_target_color(unc, f"{row}.{series}")
        if mapped is None:
            mapped = self.get_target_color(series, row)
        if mapped is not None:
            for color_key in color_keys:
                styles[color_key] = mapped
        elif cycle_color is not None:
            for color_key in color_keys:
                if follow_series:
                    # the class styles pin a black 'ecolor'; assign past
                    # it so the cycle colour reaches the band
                    styles[color_key] = cycle_color
                else:
                    styles.setdefault(color_key, cycle_color)

        if artist == "errorbar":
            styles["marker"] = "none"
            return ax.errorbar(
                [x],
                [y],
                xerr=[[lower_err], [upper_err]],
                **styles,
            )

        # artist == "fill_between"
        # ``height`` is a ForestPlot-specific knob (the band's vertical
        # extent in data units), not a matplotlib parameter; pop it before
        # forwarding the remaining styles.
        height = styles.pop("height", 0.5)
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
        row: str,
        series: str,
        cycle_color: Optional[ColorType],
    ) -> Any:
        """Render the central value as an isolated marker artist.

        Styles resolve through the ``<row>.<series>`` domain; the colour
        chain is ``color_map['<row>.<series>']`` -> ``color_map['<series>']``
        (overlaid by the framework), then a styles colour, then the series'
        cycle colour. Drawn with ``ax.plot`` so the handle is a bare
        :class:`~matplotlib.lines.Line2D`, after the bands so it sits on
        top.
        """
        styles = self.get_target_styles("plot", f"{row}.{series}")
        styles.pop("label", None)
        if (
            self.get_target_color(series, row) is None
            and cycle_color is not None
        ):
            styles.setdefault("color", cycle_color)
        return ax.plot([x], [y], **styles)[0]

    def _draw_value_text(
        self,
        *,
        ax: Axes,
        y: float,
        nominal: float,
        data: pd.Series,
        row: str,
        series: str,
    ) -> None:
        """Render the formatted value text next to one (row, series).

        The text template resolves ``label_map['<row>.<series>.value_text']`` ->
        ``['<series>.value_text']`` -> ``['value_text']`` and is filled with
        ``%(value)`` plus, per uncertainty ``u``: ``%(u)`` (symmetric
        only), ``%(u_lo)`` and ``%(u_hi)``, along with the positional
        aliases ``%(unc<i>)`` / ``%(unc<i>_lo)`` / ``%(unc<i>_hi)``.
        """
        spec = self._series_specs[series]
        values: dict[str, Any] = {}
        for position, (unc, (lower_col, upper_col)) in enumerate(
            spec["uncs"].items(), start=1
        ):
            entries = {
                f"unc{position}_lo": float(data[lower_col]),
                f"unc{position}_hi": float(data[upper_col]),
                f"{unc}_lo": float(data[lower_col]),
                f"{unc}_hi": float(data[upper_col]),
            }
            if spec["symmetric"][unc]:
                entries[f"unc{position}"] = float(data[upper_col])
                entries[unc] = float(data[upper_col])
            values.update(entries)
        values["value"] = nominal
        if not spec["uncs"]:
            # nothing to fill the uncertainty text with: blank it so the
            # value text shows the bare value
            values["uncertainty_text"] = ""

        # the styles overlay resolves the value template (with the per-draw
        # values threaded through) and injects it as the 'label' entry: the
        # injected label IS the text to render
        styles = self.get_target_styles(
            "text", f"{row}.{series}.value_text", values=values
        )
        text = styles.pop("label", None)
        if text is None:
            return
        styles["transform"] = create_transform(
            transform_x="axis", transform_y="data"
        )
        ax.text(float(self.config["value_xpos"]), y, text, **styles)

    def _style_target_labels(self, ax: Axes, targets: Sequence[str]) -> None:
        """Apply per-row colours and styles to the y-tick labels.

        Each label resolves overrides through the ``<row>.target_label``
        domain: the colour chain ``color_map['<row>.target_label']`` ->
        ``['target_label']`` and any ``styles['<row>.target_label.
        yticklabel']`` / ``styles_map`` entries, applied via the label's
        property setters on top of the global ``styles['yticklabel']``
        that :meth:`draw_axis_components` already forwarded.
        """
        for tick_label, target in zip(ax.get_yticklabels(), targets):
            extra = self.get_target_styles(
                "yticklabel", f"{target}.target_label", merge=False
            )
            extra.pop("label", None)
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
        """Render per-row names inside the plot at axis-fraction ``xpos``.

        The display string, colour and styling resolve exactly as for the
        left-margin labels: the bare ``label_map['<row>']`` key, the
        ``<row>.target_label`` colour chain, and the
        ``target_label.text`` styles entry (with per-row dotted or
        `styles_map` overrides on top).
        """
        transform = create_transform(transform_x="axis", transform_y="data")
        for target, y in zip(targets, y_positions):
            styles = self.get_target_styles(
                "text", f"{target}.target_label"
            )
            styles.pop("label", None)
            styles["transform"] = transform
            text = self.get_target_label(target) or target
            ax.text(xpos, float(y), text, **styles)

    @staticmethod
    def _resolve_group_label_ypos(value: Union[Real, str, None]) -> Optional[float]:
        """A single ``group_label_ypos`` entry as a block-extent fraction."""
        if value is None:
            return None
        if isinstance(value, str):
            try:
                return GROUP_LABEL_YPOS_STRATEGIES[value]
            except KeyError:
                raise ValueError(
                    f"unknown `group_label_ypos` strategy {value!r}; valid "
                    f"strategies are {sorted(set(GROUP_LABEL_YPOS_STRATEGIES))}."
                ) from None
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
        raise TypeError(
            "`group_label_ypos` entries must be numbers or strategy "
            f"strings; got {type(value).__name__}."
        )

    def _draw_group_labels(
        self,
        *,
        ax: Axes,
        group_labels: Sequence[GroupLabelSpec],
        group_label_xpos: Union[Real, Sequence[Real]],
        group_label_ypos: GroupLabelYPosSpec,
        y_positions: np.ndarray,
        n_targets: int,
        gaps: np.ndarray,
    ) -> None:
        """Render labels for groups of rows inside the plot area.

        Each label is centred vertically between ``y_positions[start]``
        and ``y_positions[end]`` (inclusive) unless ``group_label_ypos``
        places it at a fraction of the block's vertical extent, which
        runs half a row gap beyond the terminal rows exactly as the
        row-band slots do. The text resolves key-first
        through `label_map` with fallback to the literal string; styling
        comes from ``styles['group_label.text']`` and the colour from the
        ``<text>.group_label`` chain. With ``config['draw_group_label_frame']``
        the text gets a :class:`~matplotlib.patches.FancyBboxPatch` behind
        it, styled by ``styles['group_label_frame']``, unless the resolved
        text styles already carry a ``bbox``; ``boxstyle`` takes
        matplotlib's own box-style names (``'square'``, ``'round'``, ...)
        and ``pad`` sizes it.
        """
        if isinstance(group_label_xpos, (int, float, np.integer, np.floating)):
            xpos_list = [float(group_label_xpos)] * len(group_labels)
        elif isinstance(group_label_xpos, ARRAY_TYPES):
            xpos_list = [float(x) for x in group_label_xpos]
            if len(xpos_list) != len(group_labels):
                raise ValueError(
                    "`group_label_xpos` sequence length must match the "
                    f"number of group labels ({len(group_labels)}); got "
                    f"{len(xpos_list)}."
                )
        else:
            raise TypeError(
                "`group_label_xpos` must be a number or a sequence of "
                f"numbers; got {type(group_label_xpos).__name__}."
            )
        if group_label_ypos is None or isinstance(
            group_label_ypos, (str, int, float, np.integer, np.floating)
        ):
            ypos_list = (
                [self._resolve_group_label_ypos(group_label_ypos)]
                * len(group_labels)
            )
        elif isinstance(group_label_ypos, ARRAY_TYPES):
            ypos_list = [
                self._resolve_group_label_ypos(value) for value in group_label_ypos
            ]
            if len(ypos_list) != len(group_labels):
                raise ValueError(
                    "`group_label_ypos` sequence length must match the "
                    f"number of group labels ({len(group_labels)}); got "
                    f"{len(ypos_list)}."
                )
        else:
            raise TypeError(
                "`group_label_ypos` must be a number, a strategy string or "
                f"a sequence of them; got {type(group_label_ypos).__name__}."
            )
        transform = create_transform(transform_x="axis", transform_y="data")

        for (start, end, label), xpos, ypos in zip(
            group_labels, xpos_list, ypos_list
        ):
            if not isinstance(start, (int, np.integer)) or not isinstance(
                end, (int, np.integer)
            ):
                raise TypeError(
                    "`group_labels` entries must have integer start/end "
                    f"indices; got {start!r} ({type(start).__name__}), "
                    f"{end!r} ({type(end).__name__})."
                )
            if not (0 <= int(start) <= int(end) < n_targets):
                raise ValueError(
                    f"Group label range ({start}, {end}) is out of range; "
                    f"requires 0 <= start <= end <= {n_targets - 1}."
                )
            # the text is a naming atom of the colour/label grammar
            # (<text>.group_label), so it goes through the same ledger as
            # series / row / uncertainty names: dot-free, non-reserved and
            # one-role. transient=True lets reset_metadata drop it before the
            # next draw.
            self._register_name(label, "group_label", transient=True)
            y_first = float(y_positions[int(start)])
            y_last = float(y_positions[int(end)])
            if ypos is None:
                y_label = (y_first + y_last) / 2.0
            else:
                # the block extent mirrors the row-band slots: half the
                # adjacent gap beyond each terminal row
                gap_above = float(gaps[int(start) - 1]) if int(start) > 0 \
                    else float(gaps[0])
                gap_below = float(gaps[int(end)]) if int(end) < n_targets - 1 \
                    else float(gaps[-1])
                top_edge = y_first + gap_above / 2.0
                bottom_edge = y_last - gap_below / 2.0
                y_label = top_edge + ypos * (bottom_edge - top_edge)
            styles = self.get_target_styles(
                "text", f"{label}.group_label"
            )
            styles.pop("label", None)
            if self.config["draw_group_label_frame"]:
                styles.setdefault(
                    "bbox", dict(self.get_target_styles("group_label_frame"))
                )
            styles["transform"] = transform
            text = self.get_target_label(str(label)) or str(label)
            ax.text(xpos, y_label, text, **styles)

    def _draw_row_bands(
        self,
        ax: Axes,
        targets: Sequence[str],
        y_positions: np.ndarray,
        gaps: np.ndarray,
    ) -> None:
        """Shade the rows with alternating full-width bands.

        Every row gets a band covering its full slot (from half a gap
        below to half a gap above, so adjacent bands touch seamlessly)
        in one of two alternating phases: ``primary`` (the first, third,
        ... row) and ``secondary``. Each band styles through its
        ``<row>.<phase>.row_band`` domain: the ``'row_band.axhspan'``
        styles entry (with the dotted phase/row scopes layered on top)
        plus the colour chain ``color_map['<row>.<phase>.row_band']`` ->
        ``['<phase>.row_band']`` -> ``['row_band']``. By default the
        primary phase is transparent and the secondary a light grey. A
        ``'height'`` styles key (y data units) overrides the slot-sized
        vertical extent.
        """
        n_targets = len(targets)
        for index, target in enumerate(targets):
            phase = "primary" if index % 2 == 0 else "secondary"
            gap_above = float(gaps[index - 1]) if index > 0 else float(gaps[0])
            gap_below = float(gaps[index]) if index < n_targets - 1 \
                else float(gaps[-1])
            styles = self.get_target_styles(
                "axhspan", f"{target}.{phase}.row_band"
            )
            styles.pop("label", None)
            height = styles.pop("height", None)
            y_row = float(y_positions[index])
            if height is None:
                y_lo = y_row - gap_below / 2.0
                y_hi = y_row + gap_above / 2.0
            else:
                y_lo = y_row - height / 2.0
                y_hi = y_row + height / 2.0
            ax.axhspan(y_lo, y_hi, **styles)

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
        ``ax.get_xticks(...)`` supplies the resolved tick positions
        because ``tick.get_loc()`` may return zero before the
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
    # legend registration & drawing                                      #
    # ------------------------------------------------------------------ #

    def _register_entry_handles(
        self,
        *,
        ax: Axes,
        row: str,
        series: str,
        marker_handle: Any,
        band_handles: dict[str, Any],
        merge_map: dict[str, list[str]],
        register_generic: bool,
    ) -> None:
        """Register one entry's legend handles through the framework registry.

        Every (row, series) registers the per-row keys
        ``'<row>.<series>'`` (the marker or, when the series is merged,
        a ``(bands..., marker)`` tuple rendered overlaid in one legend
        slot, marker last so it paints on top) and
        ``'<row>.<series>.<unc>'`` per band. The first drawn row of each
        series also registers the generic ``'<series>'`` and
        ``'<series>.<unc>'`` keys, sharing the same artists but carrying
        series-level labels (via the registry's per-name label overrides,
        so the shared artist is never mutated). The registry's duplicate
        guard stays armed throughout: no direct ``legend_data`` writes.
        """
        merged_uncs = merge_map.get(series)
        if merged_uncs:
            series_handle: Any = tuple(
                [band_handles[unc] for unc in merged_uncs] + [marker_handle]
            )
        else:
            series_handle = marker_handle

        handles: dict[str, Any] = {series: series_handle}
        row_labels = {
            series: self.get_target_label(series, row) or series
        }
        for unc, handle in band_handles.items():
            name = f"{series}.{unc}"
            handles[name] = handle
            row_labels[name] = (
                self.get_target_label(unc, f"{row}.{series}") or unc
            )
        self.update_legend_handles(
            handles, domain=row, ax=ax, labels=row_labels
        )

        if register_generic:
            generic_labels = {
                series: self.get_target_label(series) or series
            }
            for unc in band_handles:
                name = f"{series}.{unc}"
                generic_labels[name] = (
                    self.get_target_label(unc, series) or unc
                )
            self.update_legend_handles(
                handles, ax=ax, labels=generic_labels
            )

    def _draw_legend_from_registry(
        self,
        *,
        ax: Axes,
        legend_order: Optional[Sequence[str]],
        drawn_series: Sequence[str],
        merge_map: dict[str, list[str]],
    ) -> None:
        """Set ``legend_order`` and draw the legend from the registry.

        The legend is drawn when `legend_order` is supplied explicitly, or
        when ``config['draw_legend']`` resolves true (``'auto'`` meaning
        "only with several series"). A supplied order is validated against
        the registered entries. The default order lists, per drawn series,
        the series entry followed by each unmerged uncertainty in
        specification order; the ``'auto'`` legend instead names the series
        alone, since the band entries would repeat one swatch per series.
        A labelled framework artist (a user ``add_vline`` / ``add_artist``)
        trails those entries, so it appears in the default legend as it does
        under an explicit order.
        """
        if legend_order is None:
            # default order, per drawn series: the series entry, then each
            # unmerged uncertainty in specification order
            self.legend_order = [
                key
                for series in drawn_series
                for key in (
                    series,
                    *(
                        f"{series}.{unc}"
                        for unc in self._series_specs[series]["uncs"]
                        if unc not in set(merge_map.get(series, ()))
                    ),
                )
            ]
            if not self._resolve_auto("draw_legend", len(drawn_series) > 1):
                return
            if self.config["draw_legend"] == "auto":
                # the band entries would repeat one swatch per series,
                # so the auto legend names the series alone
                self.legend_order = list(drawn_series)
            # a labelled framework artist (a user add_vline / add_artist, drawn
            # by finalize) lists last, so it shows in the default legend just as
            # it does under an explicit order; an unlabelled artist is anonymous
            # and pruned when the legend is built.
            self.legend_order.extend(
                name for name in self._artists
                if not name.startswith("_") and name not in self.legend_order
            )
        else:
            registered = set(self.get_labelled_legend_domains())
            unknown = [key for key in legend_order if key not in registered]
            if unknown:
                raise ValueError(
                    f"unknown legend_order key(s) {unknown}; available "
                    f"entries are {sorted(registered)}."
                )
            self.legend_order = list(legend_order)

        self.draw_legend(ax)

    # ------------------------------------------------------------------ #
    # y-axis layout                                                      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _normalize_row_spacing(
        row_spacing: Optional[RowSpacingSpec],
        n_targets: int,
    ) -> np.ndarray:
        """Normalise ``row_spacing`` into a (n_targets - 1,) array of gaps.

        When ``n_targets == 1`` returns an array of length 1 so callers
        can index it safely; the value sizes the symmetric space above
        and below the single row (the line-index placement and the
        y-limit padding).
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
        if gaps.size == 0:
            raise ValueError("`row_spacing` sequence must not be empty.")
        if n_targets >= 2 and gaps.size != n_targets - 1:
            raise ValueError(
                "`row_spacing` sequence must have length n_targets - 1 "
                f"({n_targets - 1}); got length {gaps.size}."
            )
        if (gaps <= 0).any():
            raise ValueError("All `row_spacing` entries must be positive.")
        return gaps

    def _apply_row_label_margin(self, ax: Axes) -> None:
        """Widen the left margin toward the row names."""
        extents = get_text_extents_inches(ax.get_yticklabels(), ax.figure)
        if not len(extents):
            return
        cap = float(self.config["row_label_max_width"])
        if not np.isfinite(cap):
            raise ValueError(
                f"config option 'row_label_max_width' must be a finite "
                f"fraction of the figure width; got {cap!r}."
            )
        fig_w = ax.figure.get_size_inches()[0]
        # the pad tracks the rendered y-tick length: format_axis_ticks reads
        # 'y_axis_styles' first and falls back to the flat 'axis' value
        axis_styles = self.get_target_styles("axis")
        y_axis_styles = axis_styles.get("y_axis_styles") or {}
        pad_in = float(
            y_axis_styles.get("major_length",
                              axis_styles.get("major_length", 6))
        ) / 72.0
        wanted_in = min(
            extents[:, 0].max() + 2 * pad_in, max(cap, 0.0) * fig_w
        )
        if wanted_in <= ax.get_position().x0 * fig_w:      # never shrinks
            return
        set_axes_left_margin_inches(
            ax, wanted_in, min_width=float(self.config["min_axes_width"])
        )

    def _resolve_row_height(self, ax: Axes) -> float:
        """Minimum inches per row, measured when set to ``'auto'``."""
        setting = self.config["row_height"]
        if not isinstance(setting, str):
            return float(setting)
        if setting != "auto":
            raise ValueError(
                f"config option 'row_height' must be a number or 'auto'; "
                f"got {setting!r}."
            )
        # rows are cramped once their pitch drops below the label
        # height, so the floor tracks the label fontsize
        extents = get_text_extents_inches(ax.get_yticklabels(), ax.figure)
        if not len(extents):
            return 0.0
        return extents[:, 1].max() * float(self.config["row_height_leading"])

    def _apply_row_height_floor(self, ax: Axes, n_targets: int) -> None:
        """Grow the figure until every row clears the row-label height."""
        floor = self._resolve_row_height(ax)
        if floor > 0:
            set_axes_size_inches(ax, height=floor * n_targets, grow_only=True)

    @staticmethod
    def _apply_row_spacing_height(
        ax: Axes,
        gaps: np.ndarray,
        n_targets: int,
    ) -> None:
        """Scale the axes height so visual row gaps track the gap values.

        Without this the axis spans the same inches whatever the gaps are,
        so ``row_spacing`` would stretch the data range but not the render.
        """
        if n_targets < 2:
            return
        scale = float(np.sum(gaps)) / (n_targets - 1)
        if abs(scale - 1.0) < 1e-12:
            return
        fig_h = ax.figure.get_size_inches()[1]
        set_axes_size_inches(
            ax, height=ax.get_position().height * fig_h * scale
        )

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

        * ``line_index == 0``: above the first (top) row, at
          ``y_positions[0] + gaps[0] / 2``.
        * ``1 <= line_index <= n_targets - 1``: midway between row
          ``line_index - 1`` and row ``line_index``.
        * ``line_index == n_targets``: below the last row, at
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
