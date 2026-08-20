# The forest-plot series grammar

`ForestPlot` renders point estimates with uncertainty bands: every **row** (a
DataFrame index entry) carries one or more **series** — independent named
measurements, each with a central marker and any number of **named
uncertainties**. This note records the naming grammar that keys every
customization surface, the input specification, and the legend model.

## The atoms

Three name categories, declared by the input, are the whole vocabulary:

| atom       | declared by                                   | example            |
|------------|-----------------------------------------------|--------------------|
| `<row>`    | the DataFrame index                           | `bbyy`             |
| `<series>` | a key of `series_map`                         | `observed`         |
| `<unc>`    | a series-spec key other than `'value'`        | `stat`, `syst`     |

Plus five reserved role words: `value_text`, `target_label`, `group_label`
and `row_band` for the non-data objects, and `uncertainty_text` for the value
text's uncertainty-half label entry. (`'value'` itself is only the spec
binding keyword — a column, series or row named `value` is fine.)

Validation makes the atoms usable as key components: each must be a dot-free,
non-empty, non-reserved string, and the three categories must be pairwise
disjoint (uncertainty names may repeat across series — a shared `stat` is a
feature). A row name that needs dots or LaTeX in its *display* string keeps a
clean index key and puts the display form in a `label_map` value:

```python
label_map={"mH": r"$m_H = 125.09$"}
```

## One rule: the dotted domain

Every drawable object has one dotted domain, and that domain — or a suffix of
it — is the key in **every** map (`label_map`, `color_map`, dotted `styles`
keys, `legend_order`, `config_map`):

| object           | full domain               | generic forms                  |
|------------------|---------------------------|--------------------------------|
| series marker    | `<row>.<series>`          | `<series>`                     |
| uncertainty band | `<row>.<series>.<unc>`    | `<series>.<unc>`, `<unc>`      |
| value text       | `<row>.<series>.value_text` | `<series>.value_text`, `value_text` |
| row-name text    | `<row>.target_label`      | `target_label`                 |
| row band         | `<row>.<phase>.row_band`  | `<phase>.row_band`, `row_band` |
| group label      | `<group>.group_label`     | `group_label`                  |

Resolution cascades through the dotted suffixes (the framework rule from
[domains and the map stores](domains-and-maps.md)): a band looks up
`bbyy.observed.stat` → `observed.stat` → `stat`. The suffix levels are what
make the grammar scale — `color_map={"syst": "gray"}` grays every series' syst
band; `styles={"ATLAS.stat.errorbar": {"elinewidth": 2.5}}` thickens one
series' stat bands on every row.

### Colors

- **Marker**: `color_map['<row>.<series>']` → `['<series>']` → a styles
  color → the series' cycle color (one color per drawn series, in draw
  order; a series with its own `color_map` entry consumes no cycle slot).
- **Band**: the band chain (`<row>.<series>.<unc>` → `<series>.<unc>` →
  `<unc>`), else the *marker chain* — so a bare series color is the series'
  **identity**, coloring marker and bands together. A mapped color
  overrides the styles color, including an errorbar's `ecolor`, which the
  class styles pin black. With no map hit, `config['band_color_follows_
  series']` decides: `'auto'` (the default) gives the band its series' cycle
  color only when several series are drawn — one series keeps the
  traditional black bars, several need the bars to tell them apart.
- **Texts**: the full domain, then the role word (`value_text`,
  `target_label`, `group_label`); class defaults are black. The row bands
  (`config['draw_row_bands']`) alternate between the `primary` and
  `secondary` phases, resolving `<row>.<phase>.row_band` →
  `<phase>.row_band` → `row_band` — by default the primary phase is
  transparent and the secondary a light gray.

### Labels

Legend entries default to the series / uncertainty name itself; `label_map`
entries override by registered key with suffix fallback. Bare
`label_map['<row>']` keys rename a row everywhere it is displayed. The
`value_text` key holds the value-text template — a `%(name)s` format
string (see the label-template machinery in `AbstractPlot.get_target_label`)
filled per (row, series) with `%(value)`, per uncertainty `u` with `%(u)`
(symmetric specs only), `%(u_lo)` and `%(u_hi)`, and the positional aliases
`%(unc1)` / `%(unc1_lo)` / `%(unc1_hi)` (in spec order) that work across
series:

```python
label_map={"value_text": r"$%(value).2f\,^{+%(stat_hi).2f}_{-%(stat_lo).2f}$"}
```

## The input specification

```python
SeriesSpec = dict[str, Union[str, tuple[str, str]]]

ForestPlot(
    data,                                   # DataFrame | dict[str, DataFrame]
    series_map={
        "observed": {"value": "obs",              # nominal column (required)
                     "stat": "obs_stat",          # symmetric: one column
                     "syst": ("s_lo", "s_hi")},   # asymmetric: (lo, hi)
    },
)
```

Spec insertion order is the band stacking order (first underneath). Two data
layouts, one contract: a single wide frame (all series read from it), or a
dict keyed by series name — the two-experiments reality — whose rows are the
index union in first-seen order. With dict data and identical column layouts,
one shared `SeriesSpec` may be passed for all keys. Series can also be added
incrementally with `add_series(name, spec)`, or — for a quick single-series
plot — bound at draw time:

```python
ForestPlot(df).draw("mu", errors="err")                  # symmetric band
ForestPlot(df).draw("mu", errors=("lo", "hi"))           # asymmetric band
ForestPlot(df).draw("mu", errors={"stat": "s", "syst": ("lo", "hi")})
```

The quick form defines one series named after the value column, for this
draw only; a plot that already declares series rejects it.

**Sparse series**: a (row, series) whose row is missing from the series'
frame, or whose nominal value is NaN, is skipped — no marker, bands or value
text. A NaN or negative uncertainty under a present nominal raises: a hole in
the inputs is legal, a corrupt band is not.

**Size**: a forest plot is as tall as it has rows. `config['row_height']`
defaults to `'auto'`: the minimum height per row is read from the rendered
row-label height (scaled by `config['row_height_leading']`) and the figure
grows to honour it. The floor is derived rather than fixed so that it tracks
the label fontsize: rows are cramped once their pitch drops below the label
height. It therefore engages only when the labels
would collide (24 rows at the default fontsize, 16 at 24pt, 35 at 10pt), and
a plot that already reads — or one made taller with `row_spacing` — is
untouched. A number forces inches per row. The y-limits leave
`config['row_pad']` row-gaps at each end rather than a fraction of the range,
which is the wrong unit for an axis whose unit is a row; an explicit `ypad`
opts back into fractional padding. `config['autosize_row_labels']` widens the
left margin toward the row names, bounded by `config['row_label_max_width']`
of the figure width and by the room the right margin leaves; a name wider
than that bound grows the figure so every label fits. Value texts get the
same treatment on the right through `config['autosize_value_texts']`.

**Layout**: rows top-to-bottom; within a row, the drawn series dodge
vertically, first series on top; a single series sits exactly on the row.
`config['series_offset']` sizes the dodge and defaults to `None` = auto:
`gap / (n_series + 1)`, which keeps the gap *between* rows at twice the gap
*within* one at any series count and under any `row_spacing`, so rows always
read as groups. An explicit number is used verbatim.
`config['draw_row_bands']` shades the rows with alternating full-width
bands — the `primary` (first, third, ...) and `secondary` phases, each a
separately-addressable domain (styles `row_band.axhspan` plus dotted
scopes; colors through the phase chains). `config['draw_group_label_frame']` draws a
`FancyBboxPatch` behind each group label, styled by the
`group_label_frame` styles entry — its `boxstyle` key takes matplotlib's
own box-style names (`'square'`, `'round'`, `'round4'`, `'sawtooth'`,
...), sized by `pad`.

## The legend model

All registration goes through `AbstractPlot.update_legend_handles` — the
duplicate-name guard is always armed, and the per-name label channel
(`labels=`) lets the same artist serve a generic and a per-row entry with
different labels, unmutated.

Registered keys, per drawn (row, series): `'<row>.<series>'` (the marker) and
`'<row>.<series>.<unc>'` per band; the first drawn row of each series also
registers the generic `'<series>'` and `'<series>.<unc>'`. The key written in
`label_map` or `legend_order` is exactly the entry seen.

**Merging** (`draw(legend_merge=...)`) is anchored on the value marker: the
entry under the series key becomes a `(bands..., marker)` tuple rendered
overlaid in one legend slot (marker last, painting on top). `True` merges all
of a series' uncertainties; a list names which ones — the rest keep their own
entries and stay in the default order:

```python
draw(legend_merge={"observed": ["stat"]})   # marker ⊕ stat; syst separate
```

The marker is implicitly included and may not be listed (`'value'` in the
list raises); merging across series is unrepresentable. The merged entry
keeps the series key, so `label_map['<series>']` labels it, merged or not.
Two shapes are deliberately not expressible: a merged series' bare marker as
a second entry in the same legend, and a bands-only merge without the marker.

`config['draw_legend']` defaults to `'auto'`: the legend is drawn only when
several series are drawn — one series needs no key, several have no other
way to be told apart — and the auto legend names the series alone, since the
band entries would repeat one swatch per series. `True` / `False` force it,
and passing `legend_order` always draws (validated against the registered
entries — an unknown key raises, listing what is available). The full default
order lists, per drawn series: the series entry, then each unmerged
uncertainty in spec order.

## Reference lines and other artists

The forest plot draws rows and series; anything else on the axes comes from
the shared artist registry, keyed by the same grammar. A null line and
gridlines are `VLine` artists, styled by their registered name:

```python
from quickstats.plots.artists import VLine

plotter.add_artist(VLine(x=0.0, ymin=0.0, ymax=1.0), name="null")
plotter.add_artist(VLine(x=1.0, ymin=0.0, ymax=1.0), name="unity")
# styles={"null.vline": {"color": "black"}, "unity.vline": {"linestyle": "--"}}
```

`draw()` renders them (via `finalize`), and each artist's name is also its
legend key, so a reference line can carry a `label_map` entry and appear in
`legend_order` like any other object.

## Scoped configuration

Config options resolve through the same grammar: `get_target_config` cascades
`config_map['<scope>'][option]` through the dotted suffixes of the scope down
to the global `config[option]`. For a band, that gives per-band artist choice
by name — `config_map['ATLAS.syst'] = {'error_artist': 'fill_between'}` for
one series' band, `config_map['syst']` for the band across every series — and
`config_map['<series>']` toggles per-series options such as `show_values`.
