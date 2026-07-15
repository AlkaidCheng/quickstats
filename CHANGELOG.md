# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project's history predates formal changelog-keeping; entries for releases up to 0.8.5.6 were reconstructed retroactively from the merge-request and commit history and grouped by minor-version line. Every released version is tagged in the repository, and entries link the merge requests they came from.

## [Unreleased]

### Added

- `quickstats.plots.template` gains three figure-sizing helpers shared by every plot class: `get_text_extents_inches` measures the rendered width and height of texts (tick labels, annotations) in inches; `set_axes_size_inches` resizes the figure so the axes reaches a given size, preserving the margins in inches so repeated calls compose; and `set_axes_left_margin_inches` moves the axes' left edge while holding the figure size, bounded so a runaway margin cannot squeeze the axes away. `ForestPlot`'s row sizing is built on them. (!436)
- This changelog, backfilled across the project's release history.
- An `all` optional-dependency extra bundling the full feature stack (`pip install quickstats[all]`: scipy, sympy, numba, pydantic, awkward, uproot, h5py, scikit-learn, xgboost, shapely, alphashape, tinydb, servicex, colstore, ipython). (!368)
- Lazy, reusable range views on `MultiRange`: `ranges()`, `intervals()`, and `astuples()` return `RangeView` objects — re-iterable, sized (`len()`), and integer/slice-indexable — replacing the removed `to_list()`. `NamedRanges` gains a name-preserving `items()` view yielding `(name, Range)` pairs, and `Range` gains `astuple()` returning the full `(min, max, lbound, rbound)` record. (!380)
- `BumpHunt1DPlot` registers the comparison-panel bump-edge lines as the legend handle `comp_bump`, available to custom legend orders; the default legend is unchanged. (!403)
- Styles entries `xticklabel` / `yticklabel` controlling the options of `ax.set_xticklabels` / `ax.set_yticklabels` (e.g. rotation, fontsize), forwarded by `draw_axis_components`; and domain-qualified styles keys — `styles['<domain>.<artist>']` (e.g. `'secondary.legend'`, `'2sigma.fill'`) resolved by `get_target_styles` with fallback to the base artist entry. (!406)
- `HypoTestInverterPlot` accepts a `label_map` option: all legend labels (`2sigma`, `1sigma`, `expected`, `CLs`, `CLb`, `CLsplusb`) now live in the class `LABEL_MAP` and are user-overridable. (!406)
- Lazy plot artists (`quickstats.plots.artists`, drawn through the `add_artist` registry) resolve their styles from domain-qualified keys: an artist with a `styles_domain` also reads `styles['<domain>.<artist>']`, and `merge_base=False` makes it self-contained — drawing from its domain (and per-artist) styles only, skipping the plain `<artist>` base entry. This extends the `<domain>.<artist>` styles design into the central artist registry so plot classes can register curves, markers and bands that carry their own styling. (!408)
- `TestStatisticDistributionPlot` accepts a `label_map` option: the distribution, asymptotic-curve, quantile-line and comparison-header labels now live in the class `LABEL_MAP` as `str.format` templates with `{teststat}` / `{annotate}` placeholders, user-overridable including per-`secondary`-domain overrides that fall back to the base key. (!411)
- `TestStatisticDistributionPlot.draw` gains a `draw_annotation` option (default `True`) toggling the fit-statistics annotation. (!411)
- `TestStatisticDistributionPlot.draw` gains a `merge_quantile_legend` option (default `True`) collapsing a comparison plot's two datasets' shared quantile lines into one set plus a solid/dashed linestyle key, auto-disabled when custom styles make the datasets' quantile lines differ in more than linestyle. (!411)
- `TwoAxis1DPlot.draw` gains a `legend_order` argument controlling the combined-legend entry order, and exposes the two y-axes' tick/label side configuration as the `primary_axis` / `secondary_axis` `styles_map` domains. (!412)
- `CorrelationPlot` styles entries `matshow` (default `cmap`), `values` (per-cell value text and its `color`, default `'auto'` per-cell contrast), `gridline` (separator lines), and `xticklabel` / `yticklabel` (tick-label `rotation`, `fontsize`, `pad` and axis-side `position`) — exposing every heatmap artist option to the `styles` option — plus a `draw_gridlines` config toggle, and a `'colorbar'` key in `label_map` that sets the colorbar label. (!413)
- `UpperLimitBenchmarkPlot.__init__` accepts a `styles_map` argument (forwarded to the base plot), so every per-element style option is overridable through the standard `styles` / `styles_map` surface; filled legend handles are boxed through the shared `fill_polygon_border` config (default `True`), the built-in `draw_legend` handle remake also used by `HypoTestInverterPlot`. (!417)
- `AbstractPlot` registry-artist mutation API: `remove_artist(name)` and `has_artist(name)`, and an `overwrite` argument on `add_artist` (default `False` raises on a duplicate name; `True` replaces). (!418)
- Central plot artists (`quickstats.plots.artists.LazyArtist`) gain a `base_domain` (their *kind*) that resolves shared `'<base_domain>.<key>'` defaults beneath the per-instance name, and `ErrorBand` gains `line_takes_fill_color` (a no-band line takes the band's fill colour, resolved at draw). (!418)
- Plotting design notes under `docs/`: `docs/plotting/styles-resolution.md` (the artist styles resolution layer, with a diagram) and `docs/plotting/domains-and-maps.md` (the `<target>.<key>` domain vocabulary and the six map stores — styles, color, label, cmap, config, legend handles). (!418)
- `UpperLimit2DPlot.add_curve` and `add_highlight` accept a `name` and support any number of theory curves / highlighted markers, replacing the single fixed `'curve'` / `'highlight'` slots. The `name` is the artist's target identity; every curve / marker inherits its kind's (`'curve'` / `'highlight'`) shared defaults with per-name `'<name>.<key>'` overrides on top, and its label defaults to `label_map[name]`. Styles, kind defaults and label all resolve at draw time, so `styles` / `label_map` edits made before `draw()` take effect; a name that collides with a built-in legend entry (`observed`, `expected`, `1sigma`, `2sigma`) raises when drawn rather than silently clobbering it. (!419)
- `UpperLimit2DPlot.draw` accepts a `legend_order` argument to set the legend entry order verbatim; without it the legend follows the order handles are registered. (!420)
- A `docs/plotting/color-resolution.md` design note: how `color_map` resolves to a matplotlib colour attribute through the artist registry's `color_keys` (`'facecolor'` for a fill, `'c'` for a scatter), and how a composite artist such as `ErrorBand` colours each of its sub-parts through the right attribute. (!424)
- `AbstractPlot.update_legend_handles` accepts a `labels` argument: per-name label overrides that register with the given label instead of the one read off the artist, so one artist can serve several legend entries with different labels (e.g. a generic entry and a domain-scoped one) without being mutated. A `None` override falls back to the artist's label; overrides are validated before anything is registered — an empty label (use a `_`-prefixed label to hide the entry), a non-string label, or a name absent from the handles raises. (!432)
- `AbstractPlot.get_target_label` resolves `%(name)s` placeholders in a label template. Each `%(name)conv` placeholder is filled first from a per-draw `values` dict — numbers derived from the data, formatted with the `printf` conversion, e.g. `%(bestfit).2f` — and then from the label map (recursively, with a cycle guard and the `<target>.` domain fallback), so a template `label_map['x'] = r'$f(%(teststat)s|\mu)$'` with `label_map['teststat']` set resolves automatically. Everything that is not a `%(...)` placeholder is left untouched — LaTeX braces (`x^{obs}`, nested `\frac{a}{b}`) and `str.format` fields (`{level:.0%}`) pass through verbatim, so placeholders never collide with or are defeated by braces — and an unresolved placeholder is replaced with an empty string and a warning. (!426, !427)

### Changed

- `ForestPlot`'s zero-configuration defaults are reworked so a plot is legible without customization. This changes how existing forest plots render; each change below names the setting that restores the previous behaviour. The y-limits now pad in row-gap units — `config['row_pad']`, half a gap at each end — instead of a fraction of the range, which was the wrong unit for an axis whose unit is a row and left roughly four empty row-slots at each end of a 40-row plot: this moves the y-limits of *every* plot (a 5-row plot goes from `(-0.444, 4.444)` to `(-0.5, 4.5)`), and passing an explicit `ypad` restores the fractional padding. The figure height follows the row count: `config['row_height']` defaults to `'auto'`, deriving the minimum height per row from the rendered row-label height scaled by `config['row_height_leading']`, and the figure grows to honour it. Because the floor is measured rather than fixed it tracks the row-label fontsize, engaging exactly when the labels would otherwise collide — at the default fontsize that is 24 rows, so plots of 23 rows or fewer, and any plot made taller through `row_spacing`, render unchanged; a number forces inches per row instead. `config['draw_legend']` and the new `config['band_color_follows_series']` default to `'auto'`: with one series the legend stays off and the error bars stay black (unchanged), while a plot with several series gains a legend naming the series and colours each series' bands, where previously every bar drew black regardless of series. `config['autosize_row_labels']` widens the left margin toward the row names, which otherwise run off the figure, capped by `config['row_label_max_width']` as a fraction of the figure width and by the room the right margin leaves — this shifts the axes of any plot whose row names exceed the default margin, and past roughly 25 characters the cap narrows the overflow rather than removing it. (!436)
- `ForestPlot` is rebuilt on a series grammar supporting multiple values per row. Data comes as one wide DataFrame or a dict of frames keyed by series (rows = the index union), with columns bound per series through the new `series_map` option — `{'observed': {'value': 'obs', 'stat': 'obs_stat', 'syst': ('lo', 'hi')}}` — replacing `draw(nominal_column=, error_columns=)`; uncertainties are named (retiring the positional `unc_N` aliases), and `add_series` declares series incrementally. A quick single-series form binds the columns at draw time instead — `ForestPlot(df).draw('mu', errors='err')` (one column, a `(lower, upper)` pair, or a `{name: column}` dict) — defining, for that draw only, one series named after the value column. Every drawable object is keyed by one dotted domain — `<row>.<series>[.<unc>]`, plus the text roles `value`, `target_label`, `group_label` — and that key (or a suffix) works uniformly in `label_map`, `color_map`, dotted `styles` keys, `legend_order` and `config_map`, replacing the `legend.*` / `default.*` prefixes, the `label_text` styles key and the `<target>.plot/label/value` colour elements. A bare series colour is the series' identity (marker and bands, overriding the default black error bars); unmapped series draw from the colour cycle (first colour pinned to the traditional forest blue). Legend entries are registered through the shared registry under exactly these keys — the duplicate-name guard is armed, `legend_order` is validated (unknown keys raise, listing what is available) — and the new `draw(legend_merge=)` collapses a series' marker with its own uncertainties (all, or a named subset) into one overlaid legend entry labelled by the series key; `legend_combinations` is retired, and cross-series or marker-less merges are not expressible. The value text template moves from `config['value_fmt']` into `label_map['value_text']` as a `%(name)s` template filled per (row, series) with named and positional uncertainty values; `show_values` and the band `error_artist` are per-scope through `config_map`. Rows, series and uncertainty names are validated dot-free, non-reserved and pairwise distinct (a dotted display string belongs in a `label_map` value). Sparse series are supported: a row missing from a series' frame (or a NaN nominal) is skipped, while a NaN or negative uncertainty under a present nominal raises. `draw` accepts a `title`, styled by the `title` styles entry. Rows with multiple series dodge vertically by `config['series_offset']`, which by default auto-sizes from the row gap and the series count so the gap between rows stays twice the gap within one (at any series count, under any `row_spacing`); `config['draw_row_bands']` shades the rows with alternating `primary` / `secondary` full-width bands, each phase separately addressable through the `row_band` colour chain; `config['draw_group_label_frame']` draws a `FancyBboxPatch` behind each group label, styled by the `group_label_frame` styles entry (its `boxstyle` key takes matplotlib's own box-style names, sized by `pad`). The grammar, chains and legend model are documented in `docs/plotting/forest-series-grammar.md`, and the guide notebook is rewritten around the new API. (!434)
- `AbstractPlot.get_target_styles` accepts a `values` argument, forwarded to the label resolution so a `%(name)s` label template resolves with per-draw numbers during the styles overlay instead of warning about unresolved placeholders. (!433)
- `AbstractPlot` keeps a naming-atom ledger: `_register_atom(name, role)` validates the names that become dotted-domain components (non-empty, dot-free, outside the class's `RESERVED_NAMES`) and rejects a name carrying two roles, keeping every dotted key unambiguous; `ForestPlot`'s rows / series / uncertainties are the first adopter. (!433)
- `AbstractPlot.get_target_config` cascades through the dotted suffixes of its target — `config_map['a.b']` then `config_map['b']`, then the global `config` — matching the label / colour / styles resolution rule, so an intermediate scope can hold a config default (e.g. a per-band `error_artist` under `config_map['<unc>']` spanning every series). Flat and exact-key lookups resolve as before. (!433)
- Plot domain lookups cascade through every dotted suffix of the target instead of jumping from the full key to the bare one: `get_target_label` / `get_target_color` with a target `'a.b'` now try `'a.b.<name>'`, `'b.<name>'`, then `'<name>'`, and `get_target_styles` layers one `'<suffix>.<artist>'` styles entry per suffix (shortest to longest) between the base entry and the per-target `styles_map` override. For the flat and two-level domains every plot class uses today the resolution is unchanged; intermediate-level keys (e.g. a `'series.stat'` default under `'row.series.stat'`) become addressable. A map entry that only exists as a prefix of a deeper key no longer shadows the fallback (previously such a lookup returned no value instead of falling back to the bare name). The looked-up name itself never splits, so dotted names keep resolving whole. `styles_map` stays exact-key. (!431)
- Packaging migrated from `setup.py` to `pyproject.toml` (PEP 621) on the setuptools backend; the `quickstats` CLI now installs via a console entry point. (!358)
- Version is now derived from git tags via setuptools_scm instead of a hand-maintained `quickstats/_version.py` (which is generated at build time). Installed distributions report the tag-derived version; an uninstalled source checkout reports `0.0.0+unknown`. (!363)
- `NamedRanges` now iterates as bare `Range` objects, consistent with its `MultiRange` base (previously `(name, Range)` tuples); use `items()` for name-carrying iteration. `NamedRanges.to_dict()` no longer accepts an `orient` argument and always returns `{name: Range}`. (!380)
- `PValueToys` computes its p-value and significance through the `quickstats.maths.statistics` helpers (`significance_to_pvalue` / `pvalue_to_significance`) instead of direct ROOT calls — numerically identical, and computed via scipy when it is available. (!403)
- The limit and hypothesis-test plot family resolves colors through the canonical color map: `UpperLimit3DPlot` takes a `color_map` option (replacing `color_pallete` / `color_pallete_sec`), `UpperLimit2DPlot.add_data` takes `colors` (replacing `color_pallete`), and `TestStatisticDistributionPlot`'s secondary-overlay colors are keyed `'secondary.null'` / `'secondary.alt'` (replacing `'null_sec'` / `'alt_sec'`). Colors of secondary/additional datasets use domain-qualified keys (`'extra_data_<N>.<key>'`) with fallback to the standard colors — so a base-key override now also reaches additional datasets without a domain-specific entry. The red expected/observed defaults of the first additional dataset are ordinary domain-qualified `COLOR_MAP` entries, customizable like any other color; datasets beyond the first follow the standard colors unless overridden. (!407)
- `HypoTestInverterPlot` draws every line target — the observed `CLs` / `CLb` / `CLs+b` and the expected median — as an `errorbar` (the median a marker-less dashed errorbar without errors), so all line artists share the width and markers of the base `errorbar` entry, with per-target `'<target>.errorbar'` overrides; `COLOR_MAP` carries all targets including an `'expected'` median color on a refreshed palette. In the legend only the filled sigma bands are boxed (the `fill_polygon_border` config, default `True` for this plot) while the line handles stay plain, and `get_default_legend_order` is `CLs`, `CLb`, `CLs+b`, median, ±1σ, ±2σ — replacing the per-`nsig` index-arithmetic reorder over `ax.get_legend_handles_labels()`. (!410)
- `TestStatisticDistributionPlot` reworks its legend. Entries are ordered so each row pairs a −/+ quantile (observed / expected, then ±1σ, then ±2σ). In a comparison plot the `merge_quantile_legend` draw option (default `True`) shows the six quantile lines — identical in color and label across the two datasets, differing only in linestyle — once with a linestyle key (solid / dashed → primary / secondary dataset) rather than duplicated, with the two datasets' `f(q|μ)` / `f(q|0)` distributions in their own legend; it falls back to the full per-dataset legend when disabled or when custom styles give the datasets different quantile colors or the same linestyle. The per-dataset quantile linestyle and color now come from the `quantile` / `secondary.quantile` styles and the `<key>` / `secondary.<key>` colors (replacing `draw_quantiles`'s `linestyle` argument). Both legends move inside the axes at the top right, left-aligned (shared left edge) and stacked. Previously the legend sat in the right margin, filled its columns in draw order (splitting the −/+ pairs), and duplicated every quantile line per dataset. (!411)
- `TestStatisticDistributionPlot` moves the fit-statistics annotation into the right margin outside the axes, the two datasets' blocks stacked vertically in a single column, positioned through the native `xy` option of each `annotate` styles domain (`annotate`, `secondary.annotate`, `header.annotate`, `secondary_header.annotate`). Previously the annotation boxes were inside the axes, side by side. (!411)
- `TestStatisticDistributionPlot` adopts a refreshed color palette: blue `f(q|μ)` / red `f(q|0)` distributions with lighter tints for the secondary (asimov) overlay, and purple expected / green ±1σ / gold ±2σ quantile lines. (!411)
- `CorrelationPlot` is conformed to the styles-first plot design: `draw()` builds its figure through the shared `draw_frame()` (so `figure` styles apply) instead of a hand-rolled `plt.subplots(...)`, and resolves every artist option from the class `STYLES` through `get_target_styles` copies. Only `cmap` and `value_color` remain style-carrying `draw()` arguments; both default to `None` and fall back to the `matshow` / `values` styles. The default heatmap is refreshed to a modern look — a soft `RdBu_r` diverging colormap, 45°-rotated x tick labels along the bottom, dotted grey cell separators, and auto-contrast value text. (!413)
- The `np_correlation` CLI command replaces its `--plot_style` preset option (which drove the removed `draw_style` presets) with a `--cmap` colormap option that defaults to the `CorrelationPlot` default colormap. (!413)
- `UpperLimitBenchmarkPlot` expresses all per-element styling through the canonical styles system: the `CUSTOM_STYLES` / `CUSTOM_STYLES_EXTRA` class dictionaries are replaced by class-level `STYLES_MAP` entries keyed per element and artist, with alternative-dataset defaults under the dataset's `'<target>.<key>'` keys in the same central map. `add_alternative_data` takes `color_map` / `label_map` / `styles_map` overrides following the same contract as the constructor's — keyed by the standard key, with the dataset's `name` (its `target` domain, default `'alt'`) prepended automatically to `'<target>.<key>'`, which is also the key an alternative dataset's legend handles register under. Default rendering is unchanged. (!417)
- `UpperLimitBenchmarkPlot` registers each benchmark row's sigma bands under a per-row legend domain (`'<benchmark>.1sigma'` / `'.2sigma'`), with the first drawn row also providing the default un-scoped `1sigma` / `2sigma` entry, so each row's bands stay individually addressable and multi-benchmark plots register without a shared-key clash. (!417)
- Every plot redraw starts from a clean legend registry: `AbstractPlot.draw_frame` resets the legend/handle metadata at the start of each draw (for all `AbstractPlot` subclasses), and `update_legend_handles` no longer silently overwrites an already-registered legend entry — a duplicate key raises unless `overwrite=True`. This makes name collisions between registry artists and built-in handles fail loudly instead of clobbering, and stops legend entries accumulating across redraws. (!418)
- Central plot artists (`quickstats.plots.artists`) take their styles domain from the name they are registered under: `AbstractPlot.draw_artists` passes each artist's registry `name` as its resolution domain, so an artist added under a name resolves `styles['<name>.<artist>']` over the kind (`base_domain`) and base entries — the same identity `get_target_label` / `get_target_color` use for labels and colours — and its label is resolved at draw time (an explicit label wins, else `label_map[name]`) rather than baked when it is added. This replaces the per-artist `styles_domain` field introduced with the domain-aware artists (!408); `merge_base=False` still selects a self-contained artist that skips the base entry. (!418)
- `AbstractPlot.get_target_config`'s first parameter is renamed `key` → `name`, matching `get_target_color` / `get_target_label` and the documented domain convention (the plotted object / base key is `name`, the input is `target`); callers pass it positionally, so behaviour is unchanged. (!418)
- `UpperLimit2DPlot` resolves its expected/observed limit lines, theory curve, highlighted marker and sigma-band fills through the styles system (`expected.plot`, `observed.plot`, `curve.plot`, `curve.fill_between`, `highlight.plot` and the base `fill_between` entry), so every artist option is customizable via `styles` and the draw sites are collision-safe. The theory curve and highlighted marker are registered through the central `add_artist` registry (as `ErrorBand` / `Point` artists) and drawn by the shared path. The hatch and transparency that distinguish overlaid datasets move to domain-qualified fill styles (`overlaid.fill_between`, `extra_data_1.fill_between`; further datasets fall back to the base entry, mirroring `COLOR_MAP`), gated by `draw_hatch`. The line and band colours and labels layer `color_map` / `label_map` over the styles-resolved value — precedence is the STYLES base entry, then the `styles_map` domain, then `color_map` / `label_map` on top (each wins when it has an entry, else the value below it stands). (!419)
- `UpperLimit2DPlot`'s theory-curve label moved from the `label_map` key `'theory'` to `'curve'` (the curve artist's name) and a `'highlight'` key was added for the highlighted marker, so `label_map={'curve': ...}` / `{'highlight': ...}` relabel them; `draw_single_data`'s `styles_domain` argument is renamed `fill_domain` (it targets only the sigma-band fill hatch, distinct from the colour / label `domain`). (!419)
- `UpperLimit2DPlot` orders legend entries by insertion (the order handles are registered — observed, expected, the sigma bands, then curves / highlights) instead of a fixed list, so extra curves / markers and additional datasets appear automatically; the legacy fixed `get_default_legend_order` override is dropped in favour of this default plus the new `legend_order` draw argument. (!420)
- `General1DPlot` resolves an error band's styles, colour and label from its own `'<target>.error'` sub-domain, so `styles_map['<target>.error']`, `color_map['<target>.error']` and `label_map['<target>.error']` now style, colour and label it independently of the data series (previously `color_map` / `styles_map` were ignored for the error, and only the raw `'<target>.error'` label string was honoured). Rendering with no error-specific overrides is unchanged. (!425)
- `TestStatisticDistributionPlot` resolves its distribution errorbar, asymptotic curves and quantile lines through the styles system (`get_target_styles`) instead of resolving their colour inline and splatting the raw styles entry, so `styles_map` and domain-qualified `'<domain>.<artist>'` keys now reach these artists. `draw_distribution`'s `color` argument is replaced by a `target`. Rendering is unchanged. (!428)
- `TestStatisticDistributionPlot` drops its `teststat_str` / `sec_teststat_str` / `annotate_str` / `sec_annotate_str` `__init__` arguments: the test-statistic string and the distribution-source tag are now `label_map` entries (`'teststat'` / `'source'`, and `'secondary.teststat'` / `'secondary.source'`), filled into the label templates' `%(teststat)s` / `%(source)s` placeholders automatically. Customise them through `label_map` like any other label. Rendering is unchanged. (!428)
- `TestStatisticDistributionPlot`'s `draw_distribution`, `draw_quantiles` and `draw_asymptotic` return a name-keyed dict of the handles they draw and register them in the shared `legend_data` registry, so the legends are assembled by target name rather than by positional handle lists; `draw_quantiles`'s dataset argument is renamed `domain` → `target` to match `draw_distribution` and the `get_target_*` resolvers. Default rendering is unchanged; a `_`-prefixed `label_map` value is now hidden from the legend (matplotlib's convention, as for the other registry-based plots) instead of being shown literally. (!428)

### Removed

- `ForestPlot`'s pre-series interface: the `draw` arguments `nominal_column`, `error_columns`, `show_values`, `value_fmt`, `value_xpos` and `legend_combinations` (the toggles live in `config` / `config_map`, the template in `label_map['value_text']`, the merging in `legend_merge`); the `legend.*` / `default.*` map-key conventions; the `label_text` and `target_label_inside.text` styles keys (now the `yticklabel` hook and `target_label.text`); the config options `value_fmt` and `box_legend_border` (the shared `fill_polygon_border`) and the sequence form of `error_artist`; and the positional `unc_N` legend aliases. (!434)
- Support for Python 3.9. The minimum supported version is now Python 3.10, and support is advertised through Python 3.14. (!364)
- `MultiRange.to_list()` (both the `orient=` form and the endpoints-only form); use `intervals()`, `astuples()`, or `ranges()` instead. (!380)
- The `draw_legend` argument of `General2DPlot.draw` — legend drawing is toggled by the `draw_legend` config option, the single source of truth across plot classes. (!406)
- The `leg_loc` / `sec_leg_loc` arguments of `TestStatisticDistributionPlot.draw` — the legend locations live in the `primary.legend` / `secondary.legend` styles entries, over the global `legend` entry. (!406)
- The `xticklabel_rotation` config option of `BidirectionalBarChart` (now the `xticklabel` styles entry) and the `primary/secondary_hatch`/`_alpha` config options of `UpperLimit3DPlot` (now the `fill` styles family) — artist options belong to the styles system. (!406)
- The `color_pallete`-based color interface: `UpperLimit3DPlot`'s `color_pallete` / `color_pallete_sec` constructor options, `UpperLimit2DPlot.add_data`'s `color_pallete` argument, the `COLOR_PALLETE*` class attributes, and `UpperLimit3DPlot`'s dead `observed_marker` draw argument. (!407)
- `CorrelationPlot`'s `draw_style` / `parse_style` methods and `STYLE_PRESETS` presets (the preset `cmap` / `value_color` bundles now live in the `matshow` / `values` styles), and the `draw()` arguments `xlabel_rotation`, `ylabel_rotation`, `xlabelpad`, `ylabelpad`, `xlabelpos`, `ylabelpos`, `gridline` and `gridcolor` — these tick-label and grid-line options are set through the `xticklabel` / `yticklabel` / `gridline` styles entries. (!413)
- `UpperLimitBenchmarkPlot`'s `custom_styles` constructor argument and its `CUSTOM_STYLES` / `CUSTOM_STYLES_EXTRA` class attributes — main-dataset per-element styling is now customised through `styles` / `styles_map`. (!417)
- The `styles_domain` field of `quickstats.plots.artists.LazyArtist` — an artist's styles domain is now the name it is registered under (see the Changed entry). (!418)
- `UpperLimit2DPlot` CONFIG keys `primary_hatch`, `secondary_hatch`, `primary_alpha`, `secondary_alpha`, `errorband_plot_styles`, `expected_plot_styles`, `observed_plot_styles`, `curve_line_styles`, `curve_fill_styles` and `highlight_styles` (and their per-dataset `add_data(config=...)` overrides) — these artist options are now configured through the `styles` surface. (!419)

### Fixed

- The plot template's type hierarchy is no longer inverted: `title` (24) now outranks `xlabel` / `ylabel` (22), where the template previously set a title smaller than the axis labels it heads, so every plot class rendered its axis labels larger than its own title. `CorrelationPlot`'s `title` entry, which repeated the old template value verbatim and would have shadowed the fix, is dropped. Plots that pass no title are unaffected; a plot that passes `draw(title=)` renders it at 24 instead of 20, and a class or user `styles['title']` entry overrides as before. (!435)
- `AbstractPlot.get_target_label` rejects an empty label (raises `PlottingError`) instead of silently producing an unlabelled — and therefore hidden — legend entry. To hide a legend entry, use a `_`-prefixed label (matplotlib's convention). (!429)
- The fallback sentinel for an unlabelled legend handle was misspelled `_nolengend_`; it is now matplotlib's `_nolegend_`. Both are excluded from the legend (any `_`-prefixed label is), so rendering is unchanged. (!429)
- Registry artists added via `AbstractPlot.add_artist` (e.g. a plot's theory curves and highlighted markers) now take their colour from `color_map`, keyed by the registry name — mirroring how their label already resolves from `label_map`; previously `color_map` was ignored for them and they drew only from the styles. (!421)
- `General1DPlot` no longer overrides a user-supplied `styles` / `styles_map` label with the raw target name for a target absent from `label_map`: the label precedence is now `label_map` > the styles label > the target name. Colours and all mapped-target labels are unchanged. (!422)
- `color_map` now colours each artist through its correct major attribute — `facecolor` for a fill (`fill_between`, `fill`), `c` for a scatter, `color` otherwise — resolved from an artist-name registry rather than always the universal `color`. A colour-mapped fill no longer also picks up a same-colour edge and, when hatched, keeps the default (black) hatch colour instead of taking the fill colour; `UpperLimitBenchmarkPlot`'s sigma bands lose the faint same-colour edge they had gained from the colour injection. (!423)
- A composite `ErrorBand` artist (line + fill band, e.g. a colour-mapped theory curve or reference-limit band) now colours its band through `facecolor` and its line through `color`, each resolved from the sub-artist's registered colour keys, so a colour-mapped band no longer draws a faint same-colour edge over its translucent face. A band whose colour comes from the styles is unchanged. (!424)
- Restore RooFit object-map imports (datasets, data hists, PDFs) under ROOT 6.40: cppyy there no longer accepts constructing a `std::pair<const string, T*>` from Python, which broke `get_std_object_map` and, with it, workspace building and the CLs-limit Asimov path. The map is now populated by index assignment, which works across ROOT 6.32–6.40. (!366)
- Corrected a duplicated `green` key in the built-in `series` color scheme, where a stray bright `#00ff26` shadowed the intended muted `#9bc57f`; the palette's green now renders as designed. (!369)
- Runtime type validation now treats PEP 585 builtin generics and their `typing` aliases identically: `get_type_hint_str` renders `list[int]` and `List[int]` both as `List[int]` (and variadic tuples as `Tuple[int, ...]` rather than `Tuple[int, Ellipsis]`), and `check_type` validates the element type of `set` / `frozenset` annotations (previously `Set[int]` fell through to an incorrect check). (!372)
- Replaced bare `except:` clauses in the ROOT / data-processing interfaces with `except Exception:`, so `KeyboardInterrupt` and `SystemExit` propagate (Ctrl-C, in particular) instead of being silently swallowed. (!375)
- Runtime type validation now accepts PEP 604 unions (`X | Y`, `X | None`, whose origin is `types.UnionType`), not only `typing.Union` / `Optional`: `check_type` validates them and `get_type_hint_str` renders them, matching the `typing` spelling. Previously e.g. `check_type([1.0, 2], list[float | int])` — a form the config schemas already use — wrongly returned `False`. (!377)
- Workspace category decomposition (`ws_decomposer`) now correctly parses string integer-index and range expressions such as `"3"` and `"3-5"`. These were tested with `is_integer`, but a same-named numeric helper (a whole-number check) shadowed the intended string parser — so an index string compared unequal (`"3" == 3` is `False`) and a range expression crashed at the index-check guard before it was ever split (`int("3-5")` raised `ValueError`). The string check is now the distinct `is_integer_string`. (!381)
- Indexing a `MultiRange` / `NamedRanges` with a list, tuple, or array of positions (e.g. `mr[[0, 2]]` or `.select([0, 1])`) no longer raises `NameError: name 'Sequence' is not defined`. The `_get_indices` helper tested for `collections.abc.Sequence` without importing it, so every list/tuple/array index crashed; the check now uses `(list, tuple, np.ndarray)`, matching the rest of the module and rejecting `str` / `bytes` indices with a clear `TypeError` instead of mis-handling them. (!383)
- The `dump()` method generated for enhanced dataclasses (`core/decorators.py`) no longer raises `NameError: name '_dump_value' is not defined` when serializing a field that has no custom encoder. A second `dump` definition shadowed the working implementation with an incomplete copy that dropped the nested `_dump_value` helper it calls; the broken duplicate is removed, restoring the complete version. (!384)
- Weighted (sumw2) histograms now use their bin errors as the per-bin variance in the Neyman chi-squared: `Histogram1D.compute_chi2` computed the variance but passed an untouched placeholder, so weighted data silently fell back to the default Poisson variance. Masked bins are excluded from the variance to match the filtered bin contents. (!385)
- `RooProcessor.display(frame)` now displays the requested frame; it previously ignored the `frame` argument and always showed the frame from the last processing step. (!386)
- `AnalysisObject.set_parameters` — and its `fix_parameters` / `profile_parameters` delegates — now return the list of modified parameters as annotated, instead of `None`. (!387)
- Viewing workspace PDFs or functions as a dataframe (`ExtendedModel.as_dataframe`) no longer crashes: the RooPrintable flags were from-imported, which raises `ModuleNotFoundError` under modern PyROOT, and `kSingleLine` was never in scope in any case. The flags are now read off the cached ROOT module. (!388)
- `General2DPlot.draw` now applies the resolved per-target styles, so the shared colour normalization (`zmin`/`zmax`/`norm`), colormap, contour levels and contour-label options actually take effect; previously each target was drawn with its own auto-scaled norm and the default colormap. (!389)
- `UpperLimit2DPlot` applies the configured `primary_alpha` / `secondary_alpha` to the sigma bands when hatching is enabled; the values were previously selected but never reached the drawing call. (!390)
- `UpperLimit3DPlot.return_points` now returns the (outer, inner) contour pair for two open paths: an undefined-name typo and an ambiguous per-coordinate array comparison made every call fall into the fallback that concatenates the contours. (!391)
- `PdfDistributionPlot` with the fill error-display format now combines the error band and the data points into a single legend entry; the band handle was previously dropped, so the legend showed the points only. (!392)
- `UpperLimit2DPlot` and `UpperLimit3DPlot` are constructible again — broken since 0.8.0 by the plotting refactor (removed `color_pallete` constructor options, the read-only `labels` accessor, the removed `get_legend_domains`, and a missing `axis_index` in legend decorations). Their label handling is rebuilt on the `label_map` design: the standard keys (`2sigma`, `1sigma`, `expected`, `observed`, `theory`) live in `LABEL_MAP` and are remapped via the `label_map` option (replacing `labels` / `labels_sec`), with per-dataset remaps under `extra_data_<N>.<key>` legend domains falling back to the standard labels. (!393)
- Workspace generation at DEBUG verbosity no longer raises `NameError` in the per-category debug print of the XML workspace builders (an incomplete `ws_i` → `ws_cat` rename in both v1 and v2). (!394)
- `CollectiveDataPlot`, `HypoTestInverterPlot` and `TestStatisticDistributionPlot` are constructible again — all three still forwarded the `color_pallete` option removed from `AbstractPlot` in the 0.8.0 refactor (now `color_map`), and the latter two never initialised the merged palettes their draw methods read. `HypoTestInverterPlot.draw()` additionally referenced undefined legend options from an earlier rework, and its dead `nsig` constructor parameter is dropped. (!396)
- `UpperLimitBenchmarkPlot.draw()` works again — the 0.8.0 refactor migrated the constructor to the `color_map`/`label_map` interface but left the draw path reading never-initialised palette attributes. The draw path now resolves colours and labels from the canonical `color_map`/`label_map` stores, where a zero-depth key names a standard column (`2sigma`, `1sigma`, `expected`, `observed`, `theory`, `theory_unc`) and a `<target>.<column>` key names that column for an alternative dataset, falling back to the standard entry; `add_alternative_data` regains per-dataset colour/label overrides. The mismatched benchmark-count guard now raises instead of silently mis-rendering. (!397)
- `UpperLimit3DPlot.draw()` works on matplotlib ≥ 3.10 again: the band-filling step read contour paths via `ContourSet.collections`, removed in matplotlib 3.10. Contour paths are now obtained version-awarely — the modern `get_paths()` API where available, the legacy attribute on older matplotlib. (!398)
- Importing `quickstats.concurrent.runners` no longer raises `NameError`: the `run_task` signature annotated a task class that was never defined; the annotation is now a quoted forward reference. (!399)
- The `freeze_var` context manager no longer raises `NameError` on exit (masking in-context exceptions and leaving variables frozen): the `finally` block restored the variable's constness from an undefined name instead of the saved one. (!400)
- The test suite collects again: `tests/test_NamedTreeNode.py` imported a module that never existed (its 14 tests targeting an abandoned API draft are dropped; the 22 valid ones are kept against `quickstats.core.trees`), and `tests/test_abstract_plot.py` is updated to the current `AbstractPlot` API. `LegendEntry` and `PlottingError` are now importable from `quickstats.plots`. (!401)
- `quickstats.analysis.systematics` imports again: `gaussian_shape_systematics` imported `get_sys_err_rel_effect_uncorr`, a helper that no longer exists in `statistics_jitted`, so importing the subpackage raised `ImportError`; the dead import and the unused assignment that consumed it are removed. (!403)
- `ExtendedModel.get_category_pdf_distributions` no longer raises `NameError`: a guard left over from the `weight_scales` → `scale_factors` parameter rename read the removed name on every call, breaking the PDF-distribution plotting path; the dead stanza is removed. (!403)
- PDF distribution and histogram extraction (`RooAbsPdf.get_distribution_1d` / `get_histogram`) works again: leftovers of the removed `weight_scale` parameter raised `NameError` on every call, and the default `scale_factor=None` was forwarded into the C++ `PdfBinner` signature that requires a number. (!404)
- `WSComparer.save_excel` now honors the requested `target_items` — the filter promised by its comment was never applied, so every comparison item was exported — and finalizes the Excel writer with `close()`, as `ExcelWriter.save()` was removed in pandas 2.0. (!404)
- Workspace combination now validates that each declared constraint PDF actually depends on its declared nuisance parameter and global observable (a warning, or an error in strict mode); the checks were computed but never consumed, so a misdeclared mapping passed silently. The validation loop also migrates from the legacy `serverIterator()` API, removed from `RooAbsArg` in recent ROOT, to `servers()`, so channel validation no longer crashes on modern ROOT. (!404)
- `BaseRunner.run_task` returns the run results as annotated instead of discarding them. (!404)
- `BidirectionalBarChart` is constructible again: the constructor forwarded a `label_map` option it never accepted, raising `NameError` on every instantiation. (!405)
- `Likelihood2DPlot` no longer crashes on two draw paths: shading NaN regions (`shade_nan_points`) read two undefined names in `draw_nan_shapes` (the shape label now resolves through `get_target_label('polygon', ...)`), and `draw(zmax=...)` used `Normalize` without importing it. (!405)
- `HistogramPlot.resolve_ylabel`'s error path raises the intended `PlottingError` instead of `NameError` — the exception class was never imported. (!405)
- `UpperLimit3DPlot.draw(draw_sm_line=True)` no longer raises `KeyError`: the SM-line configuration it reads now has defaults (`sm_values=(1.0, 1.0)`, gray dashed `sm_line_styles`), overridable via the `config` option. (!405)
- `TestStatisticDistributionPlot` draws the secondary legend at its own `sec_leg_loc` instead of stacking it on the primary legend's location. (!405)
- `TwoPanel1DPlot` no longer duplicates the figure title onto the lower panel through a stale loop variable. (!405)
- `Likelihood1DPlot.draw` forwards its `title` argument, which was accepted and documented but silently dropped. (!405)
- `NPRankingPlot.plot` no longer rewrites the module-level style presets (or the caller's style dict) in place when `label_fontsize` is given — one call permanently changed the default for every later plot in the process. (!405)
- `UpperLimit2DPlot.draw_curve` no longer mutates the shared curve-style configuration in place, which persisted a color rewrite across draws and clobbered the caller's `add_curve` styles dict; the legend-border rectangle now follows `styles['legend_border']` instead of hardcoded values. (!406)
- `UpperLimit3DPlot` applies the band alpha and hatching when a secondary dataset is drawn — previously configured but never reaching the fills — now styled through the `fill` styles family: the `overlaid` domain covers the primary dataset under an overlay and `extra_data_1` the secondary, overridable per band, per dataset, or both; the legend-border rectangle follows `styles['legend_border']`. (!406)
- `HypoTestInverterPlot` honors `styles['fill_between']` for the sigma bands, `styles['plot']` for the expected-limit line (previously a hardcoded `'k--'`), and `styles['legend_border']` for the legend border; the observed-curve linestyles moved into the styles system (the dotted CLs+b line via the `CLsplusb.errorbar` entry); default rendering is unchanged, including band colors carrying their own transparency. (!406)
- `TestStatisticDistributionPlot` sources its legend placement/columns and annotation alignment/box from the class styles (a global `legend` entry with `primary.legend` / `secondary.legend` domain overrides, and `annotate`) instead of hardcoded call-site values that unconditionally overrode — or raised on collision with — user styles. (!406)
- `ScoreDistributionPlot` merges `styles['hist']` / `styles['errorbar']` into its draw calls (a user zorder previously raised `TypeError` against the hardcoded value) and moves its tick locators into the class styles so user tick styles apply; unset histogram/errorbar options now follow the framework template look. (!406)
- `PdfDistributionPlot` no longer overrides a user `markersize` from `styles['errorbar']` with the automatic bin-based suggestion, which now also derives from the true bin count instead of the filtered data length. (!406)
- `SamplePurityPlot` is drawable again: the palette call passed a keyword that no longer exists in `get_cmap_rgba` (category colors keep the historic first-`k` palette picks), and the category legend — dropped in the legend-system rework — is restored by registering the bar handles; the in-bar percentage labels are stylable via the new `purity_text` styles entry. (!406)
- `General2DPlot.draw(cmap=...)` takes effect (an explicit value now overrides the styles entry; it was silently ignored whenever the styles carried a colormap); the contour colormap default (`'GnBu'`) lives in the class styles, and a `colors` entry in the contour styles safely drops the colormap instead of crashing matplotlib. (!406)
- `HistogramPlot` consults the `color_map` option for target colors before falling back to the color cycle. (!406)
- `BidirectionalBarChart.draw(xticklabel_rotation=...)` takes effect, overriding the new `xticklabel` styles entry (class default 90°). (!406)
- `Likelihood2DPlot`'s `color_map['bestfit']` can take effect (the default color moved from the styles entry into `COLOR_MAP`), and colormesh draws honor the documented `'GnBu'` default and user `pcolormesh` styles — the dead signature default previously let the base class's `'plasma'` leak into rendering while overriding any user colormap on every draw. (!406)
- `Likelihood1DPlot`'s confidence-interval annotations honor user and per-domain `annotate` styles without raising on an `xycoords` entry — the annotation position stays in axes fractions by construction. (!406)
- `UpperLimit3DPlot` draws the secondary dataset with its own colors: the secondary palette never reached the drawing code, so overlaid datasets were distinguishable only by hatching (the secondary expected/observed lines now default to red); the expected/observed lines are also stylable through the `plot` / `expected.plot` / `observed.plot` styles entries, and an explicit `facecolor` in the band fill styles keeps its pre-migration precedence over the color map. (!407)
- `TestStatisticDistributionPlot`'s quantile marker lines take their colors from the color map ('observed', 'expected', '1sigma', '2sigma') instead of hardcoded values. (!407)
- Error-band legend swatches (the `ErrorBand` artist, used by the upper-limit plots) draw the line over the band instead of behind it, so the curve remains visible in the legend when the band fill is opaque. (!408)
- `HypoTestInverterPlot` no longer thins the expected-median curve on the canvas when 1σ/2σ bands are drawn: the previous legend-reorder step mutated the live median artist with `set_linewidth(1.0)`, silently overriding the configured width. The median is now a plain `errorbar` line whose legend handle is never a mutated copy of the drawn artist, so its on-canvas width follows the `errorbar` styles. (!410)
- `TestStatisticDistributionPlot` no longer draws its final legend twice: the legend installed as `ax.legend_` was also re-added via `add_artist`, compositing its semi-transparent frame on itself (effective frame opacity ~0.96 instead of 0.80). Both the single-result plot's legend and the comparison plot's secondary legend are now drawn exactly once, with both legends still visible in comparison mode. (!411)
- `TwoAxis1DPlot.draw()` works again — the 0.8.0 plotting refactor removed `General1DPlot.draw_single_data`, which the twin-axis draw path still called, and dropped the writable `styles` property it used to save and restore per-axis y-axis styling, so every draw raised an error. The draw path is rebuilt on the modern target/domain flow (`draw_single_target`): both y-axes draw from the shared `styles` / `color_map` / `label_map` stores, the secondary axis continues the primary axis' color cycle (which `ax.twinx()` does not inherit) so twin-axis targets stay distinctly colored, and a single combined legend spans both axes. The per-axis y-tick/label sides are resolved into a fresh combined-styles copy from the new `primary_axis` / `secondary_axis` `STYLES_MAP` domains, replacing the in-place mutation of the shared styles. (!412)
- `PdfDistributionPlot.draw` no longer crashes with `AttributeError: 'list' object has no attribute 'get_children'` when a blinded distribution (`blind_range` set) is drawn for a target without error data. The blind sideband/blind draw now returns a `(sideband, blind)` handle tuple — consistent with the `(fill, errorbar)` band+points handle — instead of a bare list, so a single resolution path handles every case: colour comes from the tuple's last element, and the two-entry blind legend split fires only for a tuple of plain lines (whose main handle has no child artists), never for the `(fill, errorbar)` combined entry. The non-blind, errorbar and fill draw paths are unaffected. (!414)
- Unified the duplicate `PlottingError` exception in the plotting module: `quickstats.plots.PlottingError` now refers to the single definition in `template.py` instead of a second, distinct class in `abstract_plot.py`. Previously `except PlottingError` could silently miss errors raised inside `template.py` — including its `TransformError` / `StyleError` subclasses — because those derived from a different base class than the one the package exported; all three access paths now resolve to the same class. (!414)
- `PdfDistributionPlot.draw(plot_type='hist')` works again: it draws bars through `ax.bar` (it previously misused `ax.stairs` with bar-style arguments and raised a `ValueError`, and the error-free branch was a bare `pass` that left the handle unbound), and records the bar facecolor as the target color instead of the transparent bar edge. (!415)
- `PdfDistributionPlot.draw` no longer raises `IndexError` on degenerate inputs: a blind range at or beyond an edge of the data (an empty sideband), a symmetric per-point or all-zero `yerr` under the fill error format, and single-point or empty data now render without crashing. The fill band also honors a full symmetric `yerr` array rather than only its first element. (!415)
- `AbstractPlot.reset_color_cycle` works again: it assigned the read-only `color_cycle` property (an `AttributeError` that crashed `BumpHunt1DPlot.draw` at its final cycle reset). It now rebuilds the cycle on the underlying map and resets the color index. (!416)
- A continuous colormap without a `colors` attribute (a `LinearSegmentedColormap` such as `'jet'` / `'coolwarm'`) passed as `color_cycle` no longer raises on construction: the sampled-cycle branch referenced `self.cmap` before it was initialized. (!416)
- `UpperLimitBenchmarkPlot` draw sites resolve artist options through copy-and-override, so user-supplied `styles` entries carrying `facecolor`, `label`, `marker*` or `ecolor` no longer raise a duplicate-keyword `TypeError`; the errorbar legend handler map is declared as a class attribute instead of an inline call-site literal. (!417)

## [0.8.5] — 2026-02-24

*Versions 0.8.5.0 … 0.8.5.6.*

ROOT 6.38+ support, a new chi-squared/goodness-of-fit and DataModelling framework, and expanded plotting

### Added

- A chi-squared estimation framework: a new estimators module that cross-validates ROOT's built-in chi2 methods against manual and raw-numpy implementations, plus compute_chi2 and to_histogram / to_histogram1d conversion interfaces spanning Histogram1D, TF1, TH1, RooRealVar, RooDataHist and RooAbsPdf for a unified goodness-of-fit pipeline across numpy arrays, ROOT histograms and RooFit objects. (!321, !325, !323)
- Interpolation for Histogram1D, including nearest-bin lookup and evaluating average bin content over arbitrary intervals or remapping onto a different binning. (!320)
- Export of a Histogram1D to a ROOT histogram via to_root. (!314)
- A Python interface for RooAbsBinning. (!328)
- Awkward Array as an output format when converting ROOT file data. (!336)
- Saving RooProcessor output in the ColStore file format. (!348)
- Embedding2DPlot for visualizing 2D embeddings such as t-SNE and UMAP, with vector output left unrasterized by default. (!335, !338)
- ForestPlot for displaying point estimates with uncertainty bands, for comparing measurements or parameter constraints across analyses. (!346, !347)
- An optional axis grid in plots, toggled with the draw_grid config option and styled via the grid style entry. (!345)
- A LaTeX matplotlib style, with math expressions rendered in italic by default in LaTeX mode. (!339, !342)

### Changed

- Support ROOT >= 6.38 as a new major version line, with compatibility updates for RooAbsPdf::getAllConstraints across ROOT versions, the unfoldConstraints signature, the renamed RooFit NumericIntegration message topic, and updated cppyy integer type codes. (!307, !308, !310, !316, !327)
- More flexible Poisson interval computation: choose when the asymptotic approximation is used and fall back to exact intervals where possible. (!312, !315)
- Overhaul the DataModelling fitting pipeline and chi-squared goodness-of-fit, correcting a bin-evaluation bias for peaked PDFs (issue #12), adding support for binned data inputs and correct goodness-of-fit for blinded and sideband fits, plus a new user-guide notebook and additions such as nbin_eff, RooDataSet.to_histogram1d, predefined model maps and automatic rebinning. (!329, !334)
- Default the Neyman chi-squared variance estimator to Garwood intervals instead of the Wald approximation, rename PoissonVarianceType.PLUG_IN to WALD, and propagate the variance_type option through the high-level chi-squared wrappers. (!326)
- get_binning can now retrieve a RooRealVar's named binning. (!324)
- RDataFrame.as_numpy_batches accepts a string expression for batch_size. (!353)
- Raise the minimum supported Python version to 3.9. (!333)
- (internal) Restructure the ROOT C++ macro layer into per-domain headers with namespace reorganisation and new utilities, refactor the cppyy vector-conversion module, move type_map to core, and add more robust nullptr checks. (!317, !311, !313, !318, !322)

### Removed

- Remove the redundant 'binning' option from the limit-setting CLI. (!319)

### Fixed

- Decompress the extraConstraints product for RooSimultaneousOpt so constrained-nuisance-parameter inspection works again. (!280)
- Update ServiceX file handling for the latest LCG releases. (!290)
- Resolve Chi2Method.AUTO to the Neyman chi-squared so the custom SumW2-based variance is used for weighted data. (!331)
- Accept model parameters given as strings. (!332)
- Allow artist styles in VariableDistributionPlot to be customized via styles / styles_map passed at initialization. (!343)
- Correct the default y-axis label for variable-binning histograms to 'Bin Width'. (!344)
- Restore importability under matplotlib >= 3.11 by updating reload_styles() for the removed matplotlib.style.core submodule, and replace the deprecated numpy.in1d with numpy.isin. (!350, !351)
- Add include guards and a macOS libc++ availability flag when compiling the ROOT macros. (!354, !356)

## [0.8.4] — 2025-06-20

*Versions 0.8.4.0 … 0.8.4.1.*

New RooFit modeling "concept" framework and DataModelling overhaul, plus core dataclass and container infrastructure

### Added

- New object-model "concept" framework wrapping ROOT/RooFit objects: AnalyticModel and ExtendedModel pdf wrappers, RealVariable/RealVariableSet/ArgumentSet with constant-state awareness, factory-string construction, snapshots and locking, autogenerated-name detection, and ROOT-object conversion mixins. (!297, !298, !299, !300, !303)
- DataModelling overhaul built on AnalyticModel, adding a library of predefined analytic shapes (Gaussian, DSCB, Crystal Ball, Bukin, exponential, exponential-polynomial, ExpGaussExp, Bernstein, power-law and more) and mixture-model (sum-of-pdfs) fitting. (!301, !304, !305)
- enhanced_dataclass decorator superseding the earlier dataclass_ex/strongdataclass, with optional runtime type validation, richer attribute docstrings and help, a kw_only backport for Python < 3.10, copy/dump methods, and encoder/decoder serialization. (!256, !258, !260, !266, !271)
- Owner-aware ManagedList and ManagedDict containers that link items to an owner object and fire callbacks on mutation, with Pydantic V2 validation and serialization support and rollback when an insertion callback fails. (!283, !284, !287, !289)
- Statistics helpers for CLs limits: a two-tailed significance_to_pvalue, sigma_to_confidence_level to estimate sigma from a median limit, and cls_expected_bands to compute expected-limit bands. (!263)
- freeze_var helper to temporarily freeze a RooRealVar. (!264)
- RooArgSet helpers rename_with_suffix and select_by_prefixes to support workspace building. (!294)
- Logger context support: attach a string or callable context to formatted messages, plus a ContextLoggerWrapper so multiple objects can share one logger with different contexts. (!285)
- LBNL color scheme for plots. (!252)
- LazyType for lazy resolution of ROOT class types without importing them until an isinstance check is performed. (!267)
- Histogram helper bin_center_to_bin_width that converts bin centers to the corresponding bin widths. (!273)
- String utility helpers: a maxsplit option for split_str, PascalCase-to-words conversion, and repr-aware value formatting in format_delimited_dict. (!270, !282)
- Typing utilities: a BoolOrInt type, a generic recursive ArrayLike, and Array1DLike. (!261, !262)

### Changed

- Plot style enhancements to General1DPlot: x-error-bar support, a fill (instead of shade) default error style for analytic models, a shade error-style option, and a default legend handle height. (!253, !275)
- Module version lookup now returns None when a version cannot be determined instead of erroring. (!292)
- (internal) Macro management improvements and a QuickstatsCore build refactor that links via a LinkDef.h file. (!257, !268)
- (internal) Workspace and model configuration refactor introducing WorkspaceNamingScheme, ExtendedModelConfig and reworked ExtendedModel/ExtendedMinimizer, plus cleanup of the pydantic-based workspace builder. (!259, !295)
- (internal) Logger forced to use the sys.stdout streamer to keep it picklable, and forward references removed from the logger module. (!272, !274)
- (internal) cppyy interface cleanup: use cppyy.nullptr for null-pointer checks and drop a ghost import. (!288, !293)

### Removed

- Removed the deprecated strongdataclass decorator, now superseded by enhanced_dataclass. (!286)

### Fixed

- Plotting fixes: histogram binning display, General1DPlot color inheritance from the color map, and float-typed defaults for abstract-plot reference lines. (!243, !254, !296)
- Pulls / NP-ranking plot: show the pre-fit Poisson uncertainty variation as 1, and fix a bug in NPRankingPlot initialization. (!255)
- ROOT message-service stream selection now inspects every available stream's topics individually instead of assuming a fixed stream. (!250)
- load_library now checks that the library path exists before loading and returns cppyy's load result. (!265)
- Corrected the scipy import path used by poisson_interval. (!277, !278, !279)
- Data-modeling now deduces the data error type more reliably. (!244)
- Increased the absolute tolerance for binning comparison to avoid false mismatches. (!245)
- Fixed a wrong variable passed to a method in RooDataSet handling. (!248)
- Renamed an additional constraint for the ATLAS+CMS combination. (!249)
- Restored compatibility with newer ROOT releases. (!242)

## [0.8.3] — 2025-02-17

*Versions 0.8.3.0 … 0.8.3.6.*

ATLAS+CMS combination support, a big DataModelling and plotting expansion, and CLs-limit/fit robustness fixes

### Added

- Support for combined ATLAS+CMS workspaces: selectable Asimov-generation methods, addExtraConstraints and eval_backend options when combining, and analytic Barlow-Beeston statistical uncertainties for CMS categories. (!203, !223, !241)
- Option to relax constraint-PDF widths (constraint sigma) to model reduced uncertainties for HL-LHC projections. (!196)
- CLs limit setting can produce pre-fit (Asimov) expected limit bands, mirroring the existing median-limit workflow. (!232)
- Workspace building and modification handle multiple model configurations (in ExtendedModel and XMLWSModifier), workspaces without POIs, overwriting an existing dataset, PiecewiseInterpolation response functions when building XML workspaces, and adding a ResponseFunction or removing fixed nuisance parameters when modifying a workspace. (!207, !208, !214, !215)
- DataModelling gains RooCrystalBall and RooDSCB shapes, configurable evaluation bin range and number of bins, and per-fit choice of symmetric/asymmetric and data errors. (!215, !226, !236, !240)
- New multi-axis plotting: a MultiPanel1DPlot class, generalized multi-axes figure drawing, and horizontal-line (HLine) and ellipse artists usable across plots. (!237, !233)
- Expanded plot styling: a nice_rainbow colormap, color brightness/gradient helpers, per-domain color cycles, significant-digit rounding, title options for General1DPlot/Likelihood1DPlot, logx for histogram plots, polygon-legend border lines, legend-handle filtering by target name, and CorrelationPlot colorbar customization with automatic or callable cell coloring. (!210, !222, !201)
- General1DPlot can express point errors as relative or absolute effects, and 1D histograms support ghost weights and rebinning. (!202, !197)
- Fitting can fix a parameter to its current value (target None). (!211)
- Utility helpers: conversion between nested dictionaries of arrays and HDF5 files, 1D minimum finding, partial formatting of parameterized paths, and removal or alias-listing of registry items. (!202, !201, !206)

### Changed

- ATLAS+CMS combination behavior: cms_opt_pdf now defaults off and is enabled automatically only for CMS workspaces, the automatic use_cms_opt_pdf decision was dropped, and a CMS runtime flag silences CachingNLL noise. (!203, !241, !208)
- More robust minimization: failed fits are retried with a larger tolerance (eps) under a new retry policy, the pre-fit step is folded into robust_minimize, and Asimov datasets may now contain empty (<=0) bins. (!235, !241, !232)
- General1DPlot draws markers by default. (!202)
- DataModelling fits default to SumW2 with symmetric errors. (!236)
- More accurate determination of constraint-PDF types. (!221)
- Configurable flexible dumper and optional silent parsing of Enums. (!198)
- (internal) Enhanced NamedTreeNode, NamedObject (now supporting aliases), and ArgumentSet. (!239, !215)
- (internal) Generalized the multi-axes figure-drawing code and made StackedHistogram inherit from Histogram1D. (!237, !238)
- (internal) CI now builds against ROOT 6.30.02 (alma9). (!234)

### Fixed

- Fixed kw_only dataclass support on Python 3.7 to 3.9. (!198, !199)
- Corrected Asimov dataset generation so PDF values are computed correctly in the new method, and the Asimov NLL is re-minimized so CLs limits use the true minimum (observed with the CMS bbyy Asimov dataset). (!204, !232)
- Restored the broken TwoPanel1DPlot and UpperLimit2DPlot, and fixed histograms built from ExtendedModel not recognizing ghost weights. (!197)
- Compatibility with newer ROOT and NumPy: dropped useless RooFormula dependents, fixed the ResponseFunction macro, handled legacy CMS RooFormulaVar, silenced discrete-nuisance-PDF and componentIterator warnings, and fixed float_to_str under NumPy 2.0. (!219, !236, !224, !207, !217, !202)
- Range objects can be initialized from lists/arrays, get_intervals handles y-values exactly on the requested level, partial string formatter bugs were fixed, and an empty-list-to-dictionary edge case was corrected. (!202, !206, !209, !201)
- Plotting fixes: the unit option now propagates in ExtendedModel.plot_distributions, nbins propagates from RealVariable to the underlying RooRealVar, legend line-artist and target-passing issues were fixed, Likelihood contour level names format correctly for integers, and plot-option propagation, comparison-option, and drawing errors in HistogramPlot/VariableDistributionPlot were resolved. (!220, !222, !201, !233, !238, !239, !240, !225)
- DataModelling fixes: corrected distribution masking during plots, chi2 computation for binned and ranged fits, and an out-of-range warning when setting RealVariable data. (!227, !240, !215)

## [0.8.2] — 2024-10-30

*Versions 0.8.2.0 … 0.8.2.9.*

DataModelling and piecewise-interpolation additions, a wave of plotting fixes, and newer-ROOT compatibility

### Added

- Expanded the DataModelling toolkit: piecewise interpolation methods, generation of randomized RealVariable values and of RooFitResult parameters via piecewise interpolation, creation of extended pdfs with an explicit normalization term, and helper methods for building pdf histograms. (!185, !187, !188, !191)
- Ranged likelihood fits that restrict a fit to a named or explicit sub-range, selectable by range name from the CLI. (!184, !185)
- Two additional CLs entries in the plot interval formats, for combining all scenarios at a single confidence level (68% or 95%) in limit plots. (!190)
- Custom artists (Point, VLine, FillBetween, ErrorBand, Text, Annotation) can now be added to any plot before its draw step. (!193)
- Saving of contour shapes from 2D plots. (!176)
- Tutorial notebooks for the 1D upper-limit plot and the piecewise-interpolation / data-modelling workflows. (!191, !193)

### Changed

- Enhanced the systematics evaluation tool. (!177)
- Renamed the plotting style key "annotation" to "annotate" for consistency. (!193)
- (internal) Skip loading precompiled macros when importing cppyy, and rework module version checks and version handling. (!176)
- (internal) Added a hashing utility module. (!176)

### Fixed

- Numerous plotting fixes: the show_error option now propagates in VariableDistributionPlot, the analysis label and empty-text placement draw correctly, a missing VariableDistributionPlot argument is supplied, and the y-axis label now shows while save_as works in ExtendedModel.plot_distributions. (!173, !174, !175, !176, !180, !184, !186)
- Restored the broken 1D upper-limit plot (UpperLimit1DPlot, issue #4). (!193)
- Restored workspace comparison and other compatibility under newer ROOT versions, including adapting to a renamed logger class. (!178, !181, !182)
- Fixed a ModuleNotFoundError for quickstats.concepts.constraints by moving the constraints module back into core. (!192)
- Corrected bugs in the histogram algorithms. (!195)

## [0.8.1] — 2024-10-27

*Versions 0.8.0.0 … 0.8.1.0.*

Data-vs-model plotting overhaul (DataModelingPlot), array-backed workspace datasets, and a target-driven plotting framework

### Added

- DataModelingPlot, a new plot class for overlaying data against a fitted model — supports both binned and analytic-PDF models, separate data/model targets, region masking, and ratio/difference comparison panels; it now backs ExtendedModel.plot_distributions and the DataModelling fit plot. (!172)
- An "array" workspace data source: a category dataset can now be built directly from in-memory NumPy arrays of observable values plus optional weights (Type "array", with X/Y fields), alongside the existing counting/ascii/histogram/ntuple sources. (!172)
- RooFit-to-histogram conversion helpers pdf_to_histogram, dataset_to_histogram, and export_histograms in roofit_utils, turning RooAbsPdf distributions and RooDataSets into Histogram1D objects. (!172)
- Histogram1D gains reweight() (scale one histogram to match another's integral) and remove_errors() methods. (!172)
- bin_center_to_bin_edge accepts an allow_uneven flag to reconstruct bin edges from unevenly spaced bin centers. (!172)
- A deferred add_text() plot method for placing multiline text with configurable axis- or data-coordinate transforms, drawn at figure finalization. (!172)
- A partial_format string utility (PartialFormatter) that fills a subset of {placeholders} and leaves the rest intact for later formatting. (!172)

### Changed

- The histogram() and histogram2d() binning helpers now default to normalize=False, so histograms are no longer scaled to unit area unless explicitly requested. (!172)
- The plotting framework moved to a target-driven model: per-target style and config maps (STYLES_MAP/CONFIG_MAP with get_target_styles/get_target_config/get_target_label), automatic per-target color assignment (get_next_color/reset_color_index), and new figure/handles/labels accessors on plots. (!172)
- ExtendedModel.plot_distributions was reworked onto DataModelingPlot: the n_pdf_bins argument is renamed nbins_pdf, an analytic toggle selects binned vs analytic model rendering, and the ad-hoc blind/logx/logy/show_error arguments were dropped in favor of init_options/draw_options. (!172)
- DataModelling fit and plot options were restructured — show_error split into show_fit_error and show_bin_error, options nested under init_options/draw_options, and an "Exponential" alias added for the exponential PDF. (!172)
- VariableDistributionPlot now shows errors by default, derives its y-axis label automatically for normalized vs unnormalized histograms, and shares the reworked comparison-axis handling. (!172)
- Histogram1D division now yields NaN for empty-denominator bins instead of zero, so ratio comparisons leave empty bins blank rather than plotting them as 0. (!172)

### Removed

- The immediate-draw draw_text() plot method was removed; use the deferred add_text() instead. (!172)

### Fixed

- Domain enumeration on the internal named-tree structure now lists any namespace that carries data, not only leaf namespaces without sub-domains, fixing incorrect domain listings for nodes holding both data and children. (!172)
- Enum parsing (GeneralEnum.parse) now rejects a value belonging to a different Enum type instead of silently mishandling it. (!172)

## [0.7] — 2024-03-24

*Versions 0.7.0.0 … 0.7.0.8.*

New bump-hunting toolkit and data blinder, RooProcessor overhaul, and broad plotting/ROOT/matplotlib compatibility fixes

### Added

- Bump-hunting toolkit: a BumpHunt1D analyzer backed by a new Histogram1D class, plus TomographyPlot and Bump1DPlot for visualizing bump-hunt scans. (!165, !167)
- Data blinder module for blinding selected regions of a dataset. (!165)
- Registry of common I/O formats with a helper for switching the active I/O format. (!165)
- scipy-based Poisson confidence-interval computation. (!166)
- RooProcessor can now source data through ServiceX. (!153)
- MINOS error estimation can be enabled in ParameterisedSignificance. (!150)
- General2DPlot can now draw contours. (!143)
- VariableDistributionPlot gained on-the-fly data selection when drawing, error bars on stacked histograms, and direct editing of its config by assignment. (!152, !163)

### Changed

- Major updates and feature enhancements to RooProcessor and its RDataFrame utilities, including improved remote-file and data-processing support. (!143, !152, !153, !156, !160)
- Improved the likelihood-fit command-line interface. (!153)
- Reworked the workspace-building modules and extended RooDataSet handling. (!165)
- Added ROOT diagnostic methods for inspecting workspaces, and improved legend handling across plots. (!152, !156)
- (internal) Delay importing ROOT until it is needed, speeding up package import. (!165)
- (internal) Silenced compiler warnings when building the ResponseFunction macro. (!143)

### Fixed

- Corrected the p-value and significance calculation for arbitrary numbers of degrees of freedom and mu hypotheses in likelihood fits. (!152)
- Fixed histogram bin-error calculation, including a missing bin-width normalization factor, in histogram and histogram2d. (!167)
- Corrected the Poisson interval for the zero-event case. (!167)
- Fixed memory (axis) ordering in the TH2 interface. (!153)
- Fixed remote-file handling and other bugs in RooProcessor. (!144, !146)
- Restored compatibility with ROOT 6.24, fixed a formula-string error on newer ROOT versions, and fixed ROOT module detection. (!152, !167, !169)
- Fixed compatibility with newer matplotlib versions (a deprecated method and an import error). (!165, !166)
- Restored compatibility with Python versions older than 3.10. (!149)
- Various plotting fixes: a value shift in the upper-limit (upperLimit1D) plot, legend drawing in the upper-limit benchmark plot, style overwriting in General2DPlot, raw string literals for LaTeX labels, and other plotting-update regressions. (!147, !151, !154, !155, !168, !171)

## [0.6.9] — 2023-07-24

*Versions 0.6.9.0 … 0.6.9.9.*

Workspace-building and ROOT-version-compatibility fixes, ATLAS+CMS combination support, and 2D-plotting enhancements

### Added

- Scatter-plot support in the general 2D plot, plus the ability to overlay multiple datasets on a shared axis. (!99)
- CMS workspace support in the XML workspace combiner, handling both RooSimultaneousOpt and RooSimultaneous models for ATLAS+CMS combinations. (!120)
- Threshold option for the correlation matrix to suppress entries below a chosen magnitude. (!127)
- Cache-only mode for the concurrent runner, reusing previously cached results without recomputation. (!131, !133)

### Changed

- Faster and improved discrete minimization: skips the redundant final fit, works with RooSimultaneous models, and speeds up logging. (!120)

### Fixed

- Renaming a variable in a workspace now also updates the expressions of dependent RooFormulaVar objects, so renamed variables no longer break formula evaluation. (!113)
- Workspace modification preserves the constant state of parameters of interest and allows setting unconstrained nuisance parameters as POIs. (!117)
- Compatibility with ROOT versions above 6.29.2, dropping the removed RooFormula dependence and correctly parsing the new root-config version format. (!118, !119)
- Dependent objects are now renamed together with their targets when combining workspaces. (!123)
- Several workspace-building fixes: datasets are no longer prematurely deleted, data points outside the observable range are skipped, and a missing workspace-building CLI option was restored. (!130, !136)
- Corrected Asimov dataset generation. (!104)
- Fixed nuisance-parameter ranking. (!126)
- Plotting fixes: guarded 2D interpolation when fewer than four points are available, corrected rasterization in the general 2D plot, and resolved a missing method and conflicting plotting options. (!101, !121, !132, !133)
- Input DataFrames are no longer modified in place. (!134)
- Fixed blind sample name handling for AnalysisBase workspaces. (!135)
- (internal) Repaired broken imports and references left by module reorganization. (!106, !108)

## [0.6.8] — 2023-05-20

*Versions 0.6.8.0 … 0.6.8.9.*

Nuisance-parameter pulls/ranking CLI revamp, a reworked 2D upper-limit plot, and assorted plotting and statistics fixes.

### Added

- RooProcessor `load_macro` action for loading a compiled C++ macro from within a processor configuration. (!86)
- `reset_parameters` option for modifying workspace parameters while leaving their value mode unchanged, so already-post-fit or pruned nuisance parameters (alpha_*, gamma_*) are not re-floated as `profile_parameter` would. (!95)
- `logx` and `logy` axis-scale options for the 2D upper-limit plot. (!97)
- Option to control the font size of the text beneath the analysis label in the nuisance-parameter ranking plot. (!97)
- Direct access to theory scale factors from the upper-limit benchmark plot. (!97)

### Changed

- Revamped the nuisance-parameter pulls and ranking CLI and its plotting to match the reworked underlying implementation. (!90)
- Reimplemented the 2D upper-limit plot; the previous version is retained as a deprecated variant. (!94)
- p-value and significance calculations now handle a negative best-fit parameter of interest by default. (!97)
- Faster selection of NaN regions. (!97)

### Deprecated

- Previous 2D upper-limit plot implementation, kept alongside its replacement pending removal. (!94)

### Fixed

- Correct the output file basename from ParamParser when the input filename contains more than one dot. (!97)
- Fix a syntax error in the setup script. (!97)

## [0.6.7] — 2023-01-09

*Versions 0.6.7.0 … 0.6.7.9.*

Workspace-building overhaul on a new ResponseFunction class, a systematics-evaluation framework, and broad plotting/RooFit-interface expansion

### Added

- Systematics evaluation framework: a new analysis.systematics subpackage covering base, Gaussian-shape and normalization systematics, a systematics-evaluation tool, and supporting statistics routines for computing per-sample systematic variations (including extracting variations from the ResponseFunction). (!75, !78, !80, !83)
- SamplePolyParamTool for polynomial parameterization of sample yields across mass points. (!68)
- Workspace decomposition tool (ws_decomposer) that splits a combined workspace into its component parts. (!85)
- New plot types: a sample-purity plot and a bidirectional (two-sided) bar chart, plus multi-stacked histogram support in the variable distribution plot. (!67, !78, !84)
- CLI option to choose which version of the XML workspace builder to use. (!67)
- ExtendedModel can generate toy datasets from the observed data and load a RooDataSet directly from a text file. (!82)
- Multithreaded ROOT-ntuple (root2*) conversion. (!68)
- New ROOT interface helpers: a RooCategory interface, category filtering for RooDataSet, and macros to extract the components of a RooProdPdf and to select RooArgSet members by their constant state. (!76, !82, !85)
- Additional color palettes and color-manipulation utilities for plotting. (!67)

### Changed

- Workspace-building overhaul: the workspace modules were migrated onto a new ResponseFunction class with a refactored XML workspace builder (v1/v2) and new helper methods such as ghost-weight injection for RooDataSet/TH1, member lookup by attribute value, and equality operators for the Sample and Systematic classes. (!65, !75, !82, !83)
- ExtendedModel gains more robust snapshot loading/saving (consolidated here from AnalysisObject), presets the POIs before a likelihood fit, and can fix or profile chosen parameters. (!80, !83, !85)
- Likelihood fit results now record the fit status in nominal mode, and FlexibleInterpVarII was dropped from the default workspace-extension list (CI reference outputs updated accordingly). (!77)
- The variable distribution plot was reworked with histogram comparison modes, redesigned analysis labels, and numerous rendering and performance improvements. (!78, !79, !84)
- Assorted plotting improvements: the correlation plot became more flexible with a custom-range option, the likelihood 2D scan plot now exposes its colorbar for external customization, the 2D upper-limit plot gained a draw-expected option, and general plot styling was refreshed. (!66, !78, !80, !82, !83, !85)
- Event categorization and ntuple processing now include rejected and non-valid category yields in the yield summaries, support external cutflow information, and apply per-process scale factors during data loading. (!67, !68, !71)
- Notebook-aware figure handling: more robust notebook-environment detection, figures shown only when running in a notebook, and a helper to close all Matplotlib figures. (!67, !70)
- Data conversion improvements including int8 dtype support, automatic expansion of input directories, and more flexible number/string handling. (!67, !78)
- (internal) Statistics computations consolidated into shared helpers, including a numba-jitted statistics module, histogram utilities, safe array division, and bin-center-to-bin-edge conversion. (!75, !76, !78, !84)
- (internal) Replaced ad-hoc str.split and .format usage with shared string utilities across the CLIs. (!70)

### Deprecated

- The legacy XMLWSBuilder class is deprecated in favor of the new v2 builder. (!65)

### Removed

- Removed the deprecated processor actions module (actions_deprecated.py). (!70)

### Fixed

- Systematics whose magnitude is given as a formula are now handled correctly during workspace building. (!73)
- Fixed the XML workspace builder CLI. (!69)
- RooFit correctness fixes: constraint pairing now uses a RooArgSet, aliases combined with global variables work, POIs that are not first in the POI list are handled, and asimov type inputs are no longer required to be integers. (!72, !74, !83)
- Fixed snapshot loading/saving and a TH2 interface bug in ExtendedModel. (!85)
- Corrected the correlation-matrix calculation in the CLI. (!85)
- Distribution-plot fixes: the underlying data is no longer modified when scaling is applied, and zero-value points and duplicate parameter points are removed from the pdf distribution plot. (!76, !81)
- Histogram computation fixes covering np.histogram dtype handling and corrected bin data. (!84)
- Fixed selection of the best-fit index from pandas results. (!75)
- Non-adaptive datasets no longer apply the dataset condition to the data during loading. (!71)

## [0.6.6] — 2022-11-28

*Versions 0.6.6.1 … 0.6.6.4.*

Model-inspection and systematics tooling, workspace-building enhancements, and likelihood-fit output improvements

### Added

- A --rebuild option for the likelihood_fit CLI that regenerates the workspace before fitting. (!54)
- Combined conditional and unconditional results obtained from a single likelihood fit. (!57)
- Extraction of nuisance-parameter systematic variations from a workspace, covering Gaussian, lognormal, asymmetric, and ProcessNormalization constraints. (!59)
- Model-inspection tools on ExtendedModel: decomposition of the negative log-likelihood into components, comparison of datasets and snapshots, and extraction of Gaussian and Poisson constraint attributes. (!62)
- Expanded ROOT interface layer with a TF1 wrapper for random-array generation, a TH1 wrapper supporting construction from NumPy data or histograms, rebinning to a variable's binning and blind-range masking, and RooDataSet helpers to fill a dataset from a TH1 histogram or from another dataset. (!62, !63)

### Changed

- Enhanced the XML workspace-building tools, including workspace-combination finalization, modified-workspace creation, and copying and renaming of variables and generic objects across workspaces. (!53, !58)
- The likelihood fit now records and saves its latest fit status. (!56)
- PdfDistributionPlot accepts a collection of dataframes as input. (!60)
- Improved parameter filtering in the ParamParser module with configurable match modes and filter expressions. (!63, !64)

### Fixed

- Boundary scan now excludes non-relevant regions when applying the minimum sample-yield requirement. (!61)

## [0.6.5] — 2022-11-03

*Versions 0.6.5.1 … 0.6.5.9.*

Workspace tooling — compiled-macro management, workspace rebuild/YAML modifier config, custom minimizers — plus plotting refinements and NLL-fit reproducibility fixes

### Added

- Commands to add and remove compiled C++ macros, including a force option and a --remove-files/--do-not-remove-files switch that controls whether the macro source files are deleted or only unregistered from the workspace extensions. (!44, !45, !49)
- A custom minimizer class can be supplied to ExtendedModel and to the nuisance-parameter pulls, threaded through the shared analysis objects instead of being hard-wired to ExtendedMinimizer. (!45, !46)
- --rebuild option for the Asimov-generation commands, which rewrites the entire workspace on save while carrying over its snapshots (snapshot preservation requires ROOT 6.26+). (!52)
- --cachedir option to configure the cache directory (relative to the output directory) for the likelihood-scan and CLs limit-scan commands. (!40)
- The workspace modifier can now be driven from a YAML configuration file in addition to the existing formats. (!40)
- Likelihood/contour plots retain their contour objects after drawing, so the numeric contour values can be read back. (!36)
- Toggle switches to hide the colorbar and legend in the 2D likelihood scan plot. (!42)
- numpy2dataframe / array2dataframe helpers for building a pandas DataFrame from a dict of NumPy arrays, reused by the ROOT-to-DataFrame conversion path. (!35)

### Changed

- remove_negative_bins on histograms returns the negative bin indices directly instead of wrapping them in a tuple. (!34)
- Fit mode can be given as a string in addition to the enum value. (!47)
- Parameter fixing and floating now also applies to non-variable workspace objects (e.g. functions), not just RooRealVars. (!45)

### Fixed

- Negative-log-likelihood fit results are now reproducible run to run. (!50, !51)
- Corrected a regression in regex-based name matching when selecting RooFit objects. (!37)
- Labels containing LaTeX expressions are no longer split across lines. (!39)
- Fixed the configuration system: default-value detection now handles the MISSING sentinel correctly, and the text shown when explaining a configuration was corrected. (!41, !43)
- Corrected conversion of fixed-size vector-valued columns when reading ROOT data into arrays. (!35)
- Workspace loading skips macros that fail to load instead of aborting the whole build. (!52)

## [0.6.4] — 2022-10-18

*Versions 0.6.4.1 … 0.6.4.2.*

Analysis/ntuple module expansion and an enum refactor, with a CLs upper-limit plot legend overhaul

### Added

- Kinematic-region support in the analysis configuration, letting analyses split input datasets by kinematic region and map each channel to its region. (!31)
- Memory-saving downcasting of converted ntuple data frames: float and integer columns are narrowed to smaller dtypes, controllable via a downcast option on the ntuple conversion tool and on root2dataframe. (!31)
- Data-processing helpers for building ML inputs: negative-weight handling (leave unchanged, set to zero, or take absolute value), array shuffling, and class-label encoding. (!33)

### Changed

- Renamed the sample-configuration keys sample_name to samples and merge_sample to merge_samples, with samples now also accepting a list of input paths per sample type. (!31)
- Rebuilt the CLs upper-limit (Brazil-band) plot legend on a named-handle system with a configurable entry order, replacing the previous brittle positional index logic. (!33)
- (internal) Reworked GeneralEnum/DescriptiveEnum and their subclasses to construct members via __new__ so they carry proper enum values, and allowed parsing enums directly from integers. (!33)
- (internal) Extended the config parser with optional-component declarations and an explicit unspecified sentinel, so config values that are legitimately None are no longer confused with missing values when validating and auto-filling defaults. (!33)

### Removed

- Dropped Python 3.6 support; the minimum supported version is now Python 3.7. (!33)

### Fixed

- Corrected merged-sample resolution in the ntuple processor so samples belonging to no merge group are detected properly; the auto-fill previously scanned merge-group names instead of their member sample lists. (!32)

## [0.6.3] — 2022-05-13

*Versions 0.6.3.0 … 0.6.3.9.*

Limit/likelihood plotting refinements, a new ntuple-based analysis framework, and a CLs evaluation helper

### Added

- A new analysis subpackage providing an ntuple-based analysis framework, with ntuple conversion and processing tools, analysis-path management, and config templates, built on a new core module of configurable objects and centralized config handling. (!30)
- An evaluate_cls routine for computing CLs values directly. (!11)
- The 1D upper-limit plot can overlay reference curves such as a theory prediction with horizontal error bands via add_curve. (!25)
- 1D upper-limit plots can display a third data column alongside the observed and expected limits. (!19)

### Changed

- Refinements across the limit and likelihood plots: an updated 3D limit plot, a configurable line width for 2D limit plots, and assorted improvements to the 1D/2D upper-limit and 2D likelihood plots. (!17, !18, !21, !24, !27)
- Improved the distribution plots (plot_distributions). (!29)

### Fixed

- Fixed the XML workspace builder when the input dataset is supplied as a histogram (Data=HistoName mode), with a follow-up correction. (!22, !23)

## [0.6.2] — 2022-02-13

*Versions 0.6.2.0.1 … 0.6.2.9.0.*

2D plotting support for score distributions and likelihood/limit plots, plus new annotation and axis-range controls

### Added

- 2D score distribution plot for visualizing classifier output across two variables. (!10)
- 2D likelihood plot and 2D limit plot, with optional colormesh rendering for the 2D likelihood plot. (!12, !14)

### Changed

- Score distribution plot accepts an explicit x range, so it can be reused for variables other than the classifier score. (!9)
- Likelihood scan plot accepts a configurable y-axis minimum. (!13)
- Vertical-line annotations can rotate their text label to run along the line. (!7)

## [0.6.1] — 2022-01-16

*Versions 0.6.0.1 … 0.6.1.9.*

Early plotting refinements, centered on the CLs upper-limit (Brazil band) plot

### Changed

- Refined the plotting utilities, most notably the CLs upper-limit (Brazil band) plot and configurable positioning of its sigma-band (±1σ/±2σ) text labels. (!3, !4, !5)

## [Early development] — 2021

*Versions 0.1.1 … 0.5.9.9.*

Initial development: core RooFit/RooStats analysis classes, the quickstats CLI, plotting, workspace tooling, and asymptotic/toy limit methods

### Added

- The `quickstats` command-line interface exposing the package's core workflows — nuisance-parameter pulls and ranking (`run_pulls`), CLs limit setting, likelihood fits and scans, and workspace inspection (`inspect_ws`).
- Core analysis classes built on RooFit/RooStats — `ExtendedModel` for loading workspaces with automatic workspace and model-config name detection, an analysis base class, and a `Likelihood` API for building NLLs, retrieving the best-fit POI, and running likelihood scans.
- Asymptotic CLs limit calculation, including Asimov dataset generation, asymptotic limit evaluation, snapshot saving, and a predictive-fit option.
- Toy-based limit studies with configurable test-statistic classes for computing limits from pseudo-experiments and merging hypothesis-test results.
- Plotting suite — nuisance-parameter pulls and ranking plots, 1D and 2D upper-limit plots, and likelihood-scan plots, with sigma-band text annotations. (!2)
- Workspace manipulation tools — nuisance-parameter renaming, nuisance-parameter harmonization across workspaces, constraint-term pairing, workspace combination, and human-readable workspace summaries.
- `RooProcessor` for processing ROOT files (variable sums, summary reports) alongside a ROOT-file inspector supporting pattern matching across multiple files.
- `RooTwoSidedCBShape` C++ macro providing a two-sided Crystal Ball shape.

### Changed

- Made the package compatible with ROOT 6.22.
- Sped up NLL creation with a batch mode and a configurable integration bin-precision option.
- (internal) Reworked the C++ macro loading scheme and upgraded the analysis class hierarchy.

### Fixed

- Improved consistency between Asimov-data generation and the asymptotic CLs calculation, and made detection of constrained nuisance parameters more robust.
