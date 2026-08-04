# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project's history predates formal changelog-keeping; entries for releases up to 0.8.5.6 were reconstructed retroactively from the merge-request and commit history and grouped by minor-version line. Every released version is tagged in the repository, and entries link the merge requests they came from.

## [Unreleased]

### Added

- A load_data_file utility in quickstats.utils.serialization_utils parsing a serialized data file by its extension (JSON, YAML and TOML, the latter via the standard tomllib), with an fmt argument overriding the detection for files whose extension does not reflect their format. The extension-dispatched loaders across the package now route through it: common_utils' parse_config and the pydantic field-import helpers (both thereby accepting YAML and TOML paths, and raising on a path whose format cannot be detected instead of assuming a format), ConfigFile.read (analysis configuration files, gaining TOML), and the XML workspace combiner/modifier JSON and YAML config parsers, with the modifier now also accepting the .yml extension. (!497)
- A group_label_ypos option on ForestPlot.draw placing each group label vertically within its block: a fraction of the block's vertical extent (0 the top edge, 1 the bottom edge, the extent running half a row gap beyond the terminal rows as the row-band slots do), one of the strategy strings 'top', 'center'/'middle' and 'bottom', or a per-label sequence mixing the two; the default keeps the label at the midpoint of the block's terminal rows. (!489)
- config and config_map now mirror styles and styles_map: a dotted config['<domain>.<option>'] key is config_map shorthand (nested into the config store rather than left a dead root literal), and a class CONFIG_MAP now merges with a caller's config_map per domain rather than being replaced. (!484)
- A DOMAIN_SCOPED_CONFIG class attribute on AbstractPlot declaring which config options a config_map may scope, each mapped to the atom role its innermost scope must name; with an is_domain_scoped_config() helper and validation that rejects scoping a global option when config_map is supplied and (via _validate_config_scope_names, run once a plot's names are bound) a scope naming the wrong role. Empty by default, so classes that have not adopted it are unaffected; ForestPlot adopts it. (!484) (an upper-limit plot's observed, expected, 1sigma, 2sigma): the default legend lists them first, dropping any not drawn, then any further labelled artist in registration order. HypoTestInverterPlot and UpperLimit3DPlot declare it, and a legend_order option on UpperLimit3DPlot.draw overrides it verbatim. (!478)
- A legend_order option on HypoTestInverterPlot.draw controlling the legend entry order. (!476)
- A column_map option for UpperLimit3DPlot, naming the data column each standard key is read from — a band as its (lower, upper) pair, feeding the plot's separate upper/lower expectation surfaces — so a limit table whose columns are named differently can be plotted without renaming it. (!474)
- A column_map option for UpperLimit2DPlot, naming the data column each standard key is read from, so a limit table whose columns are named differently can be plotted without renaming it. (!473)
- A benchmarks option on UpperLimitBenchmarkPlot.draw selecting and ordering the benchmark points by name, and a shaded_benchmarks option shading them by name; a requested benchmark present in no drawn dataset raises. (!472)
- Per-benchmark x-axis tick labels on UpperLimitBenchmarkPlot: a bare '<benchmark>' key in label_map sets that benchmark's tick label, resolved by name (as ForestPlot's row labels are) and following the point wherever it lands on a reordered axis. A benchmark may not be named after a standard limit object (expected, observed, 1sigma, 2sigma, theory), which shares that key slot; the clash is refused rather than silently mislabelling. (!472)
- A datasets option on UpperLimitBenchmarkPlot.draw selecting which datasets to draw by name (the primary is 'primary'), like benchmarks; a name that is not a registered dataset raises. (!472)
- A legend_order option on UpperLimitBenchmarkPlot.draw, naming the legend entries verbatim by their handle domain — a key, a dataset's key, or a single benchmark's ('primary.SM1.expected'); wildcards are refused. (!471)
- Per-benchmark styling of UpperLimitBenchmarkPlot: a '<dataset>.<benchmark>.<key>' key in styles_map, color_map or label_map styles, colours or labels a single benchmark row, broad to narrow, the dataset outermost. (!471)
- A theory_columns option for UpperLimitBenchmarkPlot, naming the data columns its theory function's parameters are read from, so the benchmark index is free to be a name. (!464)
- A column_map option for UpperLimitBenchmarkPlot, naming the data column each standard key is read from, so a limit table whose columns are named differently can be plotted without renaming it. (!463)
- A lifetime on each plot naming atom: one a draw binds from the data is transient and is dropped by reset_metadata, so a redraw does not clash with the names the last draw bound. (!456)
- Wildcard scopes in the plot domain cascade: a styles, colour, label or config key may use '*' for any run of characters, so 'primary.*' addresses everything under a target and 'primary.*sigma' addresses the objects whose names end in sigma. (!447)
- Figure-sizing helpers in quickstats.plots.template, shared by every plot class: measure rendered text in inches, resize an axes to a given size, and set its left margin, all preserving margins so repeated calls compose. (!436)
- This changelog, backfilled across the project's release history.
- An 'all' optional-dependency extra bundling the full feature stack, installable with pip install quickstats[all]. (!368)
- Lazy, reusable range views on MultiRange via ranges(), intervals() and astuples(), a name-preserving items() view on NamedRanges, and Range.astuple(). (!380)
- A comp_bump legend handle in BumpHunt1DPlot for the comparison-panel bump-edge lines, available to custom legend orders. (!403)
- Styles entries xticklabel and yticklabel controlling tick-label options such as rotation and fontsize, and domain-qualified styles keys of the form '<domain>.<artist>' that fall back to the base artist entry. (!406)
- A label_map option for HypoTestInverterPlot, making every legend label user-overridable through the class LABEL_MAP. (!406)
- Domain-qualified styles resolution for lazy plot artists, so a registered artist reads its own '<domain>.<artist>' styles entry, optionally self-contained via merge_base=False. (!408)
- A label_map option for TestStatisticDistributionPlot, making the distribution, asymptotic-curve, quantile-line and comparison-header labels user-overridable as templates with {teststat} and {annotate} placeholders. (!411)
- A draw_annotation option on TestStatisticDistributionPlot.draw (default True) toggling the fit-statistics annotation. (!411)
- A merge_quantile_legend option on TestStatisticDistributionPlot.draw (default True) collapsing a comparison plot's shared quantile lines into one set plus a linestyle key, auto-disabled when custom styles make the quantile lines differ in more than linestyle. (!411)
- A legend_order argument on TwoAxis1DPlot.draw controlling the combined-legend entry order, and the two y-axes' tick and label sides exposed as the primary_axis / secondary_axis styles_map domains. (!412)
- CorrelationPlot styles entries matshow, values, gridline and xticklabel / yticklabel exposing every heatmap artist option, plus a draw_gridlines config toggle and a 'colorbar' label_map key that sets the colorbar label. (!413)
- A styles_map argument on UpperLimitBenchmarkPlot, so every per-element style option is overridable through the standard styles / styles_map surface, and filled legend handles are boxed through the shared fill_polygon_border config. (!417)
- Registry-artist mutation on AbstractPlot: remove_artist and has_artist, plus an overwrite argument on add_artist that replaces a duplicate name instead of raising. (!418)
- Central plot artists gain a base_domain naming what their own styles merge onto: the un-domained entry by default, another domain's entry in its place, or nothing. ErrorBand gains line_takes_fill_color so a band-less line takes the band's fill colour. (!418, !455)
- Plotting design notes under docs/plotting: styles-resolution.md on the artist styles resolution layer, and domains-and-maps.md on the domain vocabulary and the map stores behind plot styling. (!418)
- UpperLimit2DPlot.add_curve and add_highlight accept a name and support any number of curves and markers, replacing the single fixed slots; each name carries its own styles and label, resolved at draw time, and a name colliding with a built-in legend entry raises. (!419)
- A legend_order argument on UpperLimit2DPlot.draw setting the legend entry order verbatim; without it the legend follows the order handles are registered. (!420)
- A design note under docs/plotting on colour resolution: how color_map reaches the right matplotlib colour attribute for each artist, and how a composite artist such as ErrorBand colours its sub-parts. (!424)
- AbstractPlot.update_legend_handles accepts a labels argument of per-name label overrides, so one artist can serve several legend entries with different labels without being mutated; the overrides are validated before anything is registered. (!432)
- Resolution of %(name)s placeholders in label templates by AbstractPlot.get_target_label, filled from per-draw values or the label map, leaving LaTeX braces and str.format fields untouched. (!426, !427)

### Changed

- The XML workspace combiner and modifier accept any supported serialized config format: a non-XML source file is read through load_data_file by a new parse_config_file method, so TOML works alongside JSON and YAML (the combiner previously accepted only .json, the modifier .json and .yaml) and an unsupported format raises a ValueError naming the supported ones. (!498)
- Order UpperLimit1DPlot's default legend by the canonical LEGEND_ORDER (observed, expected, 1sigma, 2sigma), with reference-limit entries trailing. The draw's `columns` argument now only selects which objects to draw, not their legend order — reordering `columns` no longer reorders the legend; pass `legend_order` to set the order. Drawing the default columns (or any subset) is unchanged. (!480)
- Rename UpperLimitBenchmarkPlot's DATA_KEYS class attribute to LEGEND_ORDER, unifying it with the framework's canonical key-order attribute (the standard limit objects observed, expected, 1sigma, 2sigma). It drives the same paint order, data columns, key validation and per-dataset legend composition as before; rendering is unchanged. (!479)
- Match UpperLimitBenchmarkPlot datasets by benchmark name rather than by position: the axis is the first-seen union of their indices, datasets need no longer share a length, and one covering none of the selected benchmarks warns instead of failing the plot. (!472)
- Default UpperLimitBenchmarkPlot x-axis tick labels to the benchmark names rather than to their positions (0, 1, 2, …); label_map or an explicit xticklabels= still overrides. (!472)
- Accept a per-dataset dict for UpperLimitBenchmarkPlot.draw's data_keys and scale_theory, keyed by dataset name (a dataset it does not name taking the default), so per-dataset behaviour is set through the named option itself. (!472)
- Scope an UpperLimitBenchmarkPlot's primary dataset as 'primary' once an alternative dataset is drawn (as UpperLimit2DPlot does), so its legend handles read 'primary.<key>'; alone it stays bare. Rendering is unchanged. (!471)
- Key an UpperLimitBenchmarkPlot alternative dataset's style, colour and label overrides by '<dataset>.*.<key>', a wildcard benchmark, rather than '<dataset>.<key>', so a dataset-wide default and a per-benchmark override share one grammar. (!471)
- Draw an UpperLimitBenchmarkPlot's expected and observed limits as plain markers, one per benchmark, so each carries a benchmark component and the legend shows a marker rather than a line. They were one errorbar spanning every benchmark. (!470)
- Read an UpperLimitBenchmarkPlot's theory parameters from data columns named by theory_columns, rather than from the levels of a MultiIndex. A theory function now requires them. (!464)
- Declare the limit-table column layout once, in quickstats.plots.limit_schema, and read it from both UpperLimit1DPlot and UpperLimitBenchmarkPlot rather than restating it per class. (!463)
- Choose an UpperLimitBenchmarkPlot's limit objects with one data_keys option naming the standard keys to draw, in any order and per dataset, defaulting to all of them. Each sigma band is now its own key. (!461)
- Derive an artist's registry name from its label by replacing the characters the plot domain grammar owns, so an artist added with only a dotted label is keyed on the sanitised name; the label itself is unchanged. (!449)
- Order the plot domain cascade by how much of the domain a scope spells out, counted in non-wildcard characters, so an exact scope beats a wildcard matching the same domain and a longer suffix beats a shorter one. Wildcard-free keys resolve as before. (!447)
- Reject the characters the plot domain grammar owns in a naming atom, now the separator and the wildcard, declared on AbstractPlot where a subclass reserving its own role words cannot drop them. (!447)
- Scope UpperLimit2DPlot's two datasets as 'primary' and 'secondary', replacing the 'overlaid' and 'extra_data_<N>' domains. A band resolves from one target, so '1sigma.fill_between' styles a lone dataset's band and 'secondary.1sigma.fill_between' styles one of two. Rendering is unchanged. (!446)
- Key UpperLimit1DPlot's colour and label maps by the target itself, retiring the 'artist.' and 'legend.' prefixes; the value-column headers move to 'header.<column>'. The sigma bands now take a facecolor rather than a colour, so they no longer draw a matching 1px edge. (!445)
- Unify the legend polygon options on two config keys: polygon_legend_border borders a filled handle, replacing fill_polygon_border and UpperLimit1DPlot's duplicate box_legend_border; polygon_legend_handle ('box' or 'line') replaces box_legend_handle. Both apply centrally when AbstractPlot draws the legend. Rendering is unchanged. (!438)
- Rework ForestPlot's zero-configuration defaults so a plot is legible without customization: the figure height follows the row count, the y-limits pad in row units, and multi-series plots gain a legend and per-series band colours. Existing plots render differently; ypad and the new config options restore the previous behaviour. (!436)
- Rebuild ForestPlot on a series grammar supporting multiple values per row, with columns bound through the new series_map option, and dotted per-row/series/uncertainty keys usable across label_map, color_map, styles, legend_order and config_map, replacing draw(nominal_column=, error_columns=). (!434)
- Allow get_target_styles to take a values argument, forwarded to label resolution so a %(name)s label template resolves with per-draw numbers instead of warning about unresolved placeholders. (!433)
- Validate the names that become dotted-domain components through a new AbstractPlot naming-atom ledger, rejecting empty, dotted, reserved or double-role names so every dotted key stays unambiguous; ForestPlot's rows, series and uncertainties are the first adopter. (!433)
- Cascade AbstractPlot.get_target_config through the dotted suffixes of its target before the global config, matching the label, colour and styles resolution rule, so an intermediate scope can hold a config default. Flat and exact-key lookups resolve as before. (!433)
- Cascade plot label, colour and styles lookups through every dotted suffix of the target, so intermediate-level keys become addressable and a prefix-only entry no longer shadows the fallback. Existing flat and two-level domains resolve unchanged. (!431)
- Migrate packaging from setup.py to pyproject.toml (PEP 621) on the setuptools backend; the quickstats CLI now installs via a console entry point. (!358)
- Derive the version from git tags via setuptools_scm instead of a hand-maintained quickstats/_version.py. Installed distributions report the tag-derived version; an uninstalled source checkout reports '0.0.0+unknown'. (!363)
- Iterate NamedRanges as bare Range objects, consistent with its MultiRange base; use items() for name-carrying iteration. NamedRanges.to_dict() no longer accepts an orient argument and always returns {name: Range}. (!380)
- Compute PValueToys' p-value and significance through the quickstats.maths.statistics helpers instead of direct ROOT calls, numerically identical and using scipy when available. (!403)
- Resolve colors in the limit and hypothesis-test plots through the canonical color_map, replacing the color_pallete options on UpperLimit3DPlot and UpperLimit2DPlot.add_data, and key secondary-overlay and additional-dataset colors by domain with fallback to the standard colors. (!407)
- Draw every HypoTestInverterPlot line target, including the expected median, as an errorbar so they share the base errorbar styles with per-target overrides, on a refreshed palette; in the legend only the filled sigma bands are boxed. (!410)
- Rework the TestStatisticDistributionPlot legend: entries pair each minus/plus quantile, a comparison plot's shared quantile lines merge into one set with a linestyle key by default, and both legends sit inside the axes at the top right. (!411)
- Move the TestStatisticDistributionPlot fit-statistics annotation into the right margin outside the axes, with the two datasets' blocks stacked vertically in a single column, positioned through the xy option of each annotate styles domain. (!411)
- Adopt a refreshed color palette in TestStatisticDistributionPlot: blue f(q|mu) and red f(q|0) distributions with lighter tints for the secondary overlay, and purple expected, green 1sigma and gold 2sigma quantile lines. (!411)
- Conform CorrelationPlot to the styles-first design: draw() builds its figure through the shared draw_frame() and resolves every artist option from the class styles, and the default heatmap is refreshed to an RdBu_r colormap with rotated tick labels, dotted separators and auto-contrast value text. (!413)
- Replace the np_correlation CLI command's --plot_style preset option with a --cmap colormap option that defaults to the CorrelationPlot default colormap. (!413)
- Express all UpperLimitBenchmarkPlot per-element styling through the canonical styles system: the CUSTOM_STYLES class dictionaries become class-level STYLES_MAP entries, and add_alternative_data takes color_map / label_map / styles_map overrides. Default rendering is unchanged. (!417)
- Register each UpperLimitBenchmarkPlot benchmark row's sigma bands under a per-row legend domain, with the first drawn row also providing the default unscoped 1sigma / 2sigma entry, so multi-benchmark plots register without a shared-key clash. (!417)
- Reset the legend registry at the start of every draw, and raise on a duplicate legend key in update_legend_handles unless overwrite=True, so name collisions fail loudly and legend entries no longer accumulate across redraws. (!418)
- Central plot artists take their styles domain from the name they are registered under, and resolve their label at draw time, replacing the per-artist styles_domain field. (!418)
- Rename the first parameter of AbstractPlot.get_target_config from key to name, matching get_target_color and get_target_label; callers pass it positionally, so behaviour is unchanged. (!418)
- Resolve every UpperLimit2DPlot artist through the styles system, so limit lines, theory curves, highlighted markers and sigma-band fills are all customizable via styles, with color_map and label_map layered on top. (!419)
- Move UpperLimit2DPlot's theory-curve label from the label_map key 'theory' to 'curve' and add a 'highlight' key for the highlighted marker, and rename draw_single_data's styles_domain argument to fill_domain. (!419)
- Order UpperLimit2DPlot legend entries by insertion instead of a fixed list, so extra curves, markers and additional datasets appear automatically. (!420)
- Resolve a General1DPlot error band's styles, colour and label from its own '<target>.error' sub-domain, so styles_map, color_map and label_map now reach it independently of the data series. Rendering with no error-specific overrides is unchanged. (!425)
- Resolve TestStatisticDistributionPlot's distribution errorbar, asymptotic curves and quantile lines through the styles system, so styles_map and domain-qualified keys now reach them; draw_distribution's color argument is replaced by a target. Rendering is unchanged. (!428)
- Drop TestStatisticDistributionPlot's teststat_str, sec_teststat_str, annotate_str and sec_annotate_str arguments: the test-statistic string and distribution-source tag are now label_map entries, customisable like any other label. Rendering is unchanged. (!428)
- Assemble TestStatisticDistributionPlot's legends by target name through the shared handle registry instead of positional handle lists, and hide a '_'-prefixed label_map value from the legend. Default rendering is otherwise unchanged. (!428)

### Removed

- The format-specific parse_config_json and parse_config_yaml methods of the XML workspace combiner and modifier, superseded by the generic parse_config_file. (!498)
- The json_load and load_json_or_yaml_file helpers in quickstats.utils.common_utils: the former only rewrapped json.load errors as an opaque RuntimeError, the latter guessed the format of extension-less files by content; call json.load or load_data_file directly, which resolve the format explicitly. (!497)
- The positional iloc and shade_index options on UpperLimitBenchmarkPlot.draw, superseded by the name-based benchmarks and shaded_benchmarks now that datasets are matched by benchmark name. (!472)
- The alt_draw_options argument on UpperLimitBenchmarkPlot.draw, whose arbitrary inner keys were undiscoverable; select datasets with datasets and set per-dataset data_keys / scale_theory by passing a dict keyed by dataset name. (!472)
- UpperLimitBenchmarkPlot's bespoke add_hline override and draw_hlines method; reference lines are now added through the shared framework registry (AbstractPlot.add_hline, taking name / xmin / xmax / axis_index), rendered by draw_artists, and listed in the legend under their name. (!472)
- The error-bar artist and its unused elinestyle horizontal-cap option for an UpperLimitBenchmarkPlot's expected, observed and theory limits; they are plain ax.plot markers, as the other upper-limit plots draw them. (!470)
- Reading an UpperLimitBenchmarkPlot's theory parameters from the index, which required a MultiIndex and left the benchmark names unaddressable. Move the parameters into columns and name them in theory_columns. (!464)
- The draw_expected, draw_observed and draw_errorband arguments of UpperLimitBenchmarkPlot.draw and draw_single_data, superseded by data_keys. (!461)
- The draw_hatch argument of UpperLimit2DPlot.draw; the band hatching is a styles default of the dataset-scoped fill_between entries and is dropped by overriding them. (!446)
- Support for more than two UpperLimit2DPlot datasets; a third set of sigma bands is unreadable, so a second add_data now raises. (!446)
- ForestPlot's pre-series interface: the draw arguments nominal_column, error_columns, show_values, value_fmt, value_xpos and legend_combinations, the legend.* / default.* map-key conventions, the label_text styles key, the value_fmt and box_legend_border config options, and the positional unc_N legend aliases. (!434)
- Support for Python 3.9; the minimum supported version is now Python 3.10, with support advertised through Python 3.14. (!364)
- MultiRange.to_list(), in both of its forms; use intervals(), astuples(), or ranges() instead. (!380)
- The draw_legend argument of General2DPlot.draw; legend drawing is toggled by the draw_legend config option instead. (!406)
- The leg_loc / sec_leg_loc arguments of TestStatisticDistributionPlot.draw; legend locations now live in the primary.legend / secondary.legend styles entries. (!406)
- The xticklabel_rotation config option of BidirectionalBarChart and the primary/secondary hatch and alpha config options of UpperLimit3DPlot; these now live in the xticklabel and fill styles entries. (!406)
- The color_pallete-based color interface: UpperLimit3DPlot's color_pallete / color_pallete_sec options, UpperLimit2DPlot.add_data's color_pallete argument, the COLOR_PALLETE class attributes, and UpperLimit3DPlot's dead observed_marker draw argument. (!407)
- CorrelationPlot's draw_style / parse_style methods and STYLE_PRESETS, along with its draw() tick-label and grid-line arguments; these are now set through the matshow, values, xticklabel, yticklabel and gridline styles entries. (!413)
- UpperLimitBenchmarkPlot's custom_styles constructor argument and its CUSTOM_STYLES / CUSTOM_STYLES_EXTRA class attributes; main-dataset per-element styling is now customised through styles / styles_map. (!417)
- The styles_domain field of quickstats.plots.artists.LazyArtist; an artist's styles domain is now the name it is registered under. (!418)
- UpperLimit2DPlot's hatch, alpha and per-artist style CONFIG keys, and their per-dataset add_data(config=...) overrides; these artist options are now configured through the styles surface. (!419)

### Fixed

- UpperLimit3DPlot.draw no longer crashes on its declared defaults: theory_grid and num_grid_points are both required (the exclusion contours are built from the theory grid), so a missing one now raises a clear ValueError naming what is needed and the expected grid shape, instead of a bare "'NoneType' object has no attribute 'shape'". (!495)
- ErrorBand (add_errorband, UpperLimit2DPlot.add_curve, the theory-function 4-tuple) no longer crashes when its xerr x-grid is given: draw resolved it with `self.xerr or self.x`, evaluating an ndarray's truth value — its only sensible type — and raising "The truth value of an array with more than one element is ambiguous". (!492)
- Building a plot no longer clears the caller's current matplotlib figure: multirow_frame dropped the plt.clf() it ran on the default path before plt.subplots() (which creates a fresh figure regardless), so assembling several plots before saving no longer blanks all but the last, and no stray cleared figure is opened per plot. (!491)
- ForestPlot's default legend now includes a labelled framework artist (a user add_vline / add_artist): it trails the series and uncertainty entries, matching UpperLimitBenchmarkPlot, where before the default order listed only the series entries and the artist — though registered and nameable in an explicit legend_order — was silently dropped. An unlabelled artist carries no legend label and is still omitted. (!490)
- ForestPlot now accepts an integer-indexed DataFrame (mass points as rows, say): the frame's index is coerced to str on a copy so row registration, the rows property and the frame.loc lookups all agree, where before construction raised "row name must be a non-empty string". (!487)
- ForestPlot.add_series is now atomic: a failed add_series (an uncertainty named 'unc<N>', say, rejected only after the series name is registered) no longer leaves the series name as a phantom in the atom ledger, which had denied that name to every other role for the life of the plot; this call's newly-added names are rolled back on any failure. (!486)
- ForestPlot validates a group_labels entry's text as a naming atom: a text containing '.', a reserved role word, or one colliding with a series / row / uncertainty name is now refused (as those names are), where before it entered the colour/label grammar unchecked and a dotted text could steal another group's colour. (!485)
- ForestPlot's config_map now honours a per-marker row scope: a config_map['<row>.<series>'] or ['<row>.*'] key toggles show_values (and band_color_follows_series) for that row's marker(s), where before only a bare <series> was consulted and a row scope was silently dropped. A bare <row> scope (a row where a series is required) and any scoping of a global option are now refused rather than ignored. (!484)
- ToyLimitCalculator.save() now writes its JSON output instead of crashing: the coarse-scan and single-point result attributes it reads are initialised (they were never set — an AttributeError), the output files are opened for writing (they were opened read-only), and the composed coarse / single-point filenames no longer carry a doubled extension. (!483)
- ToyLimitCalculator's -2σ expected limit was read from the -1σ quantile (a copy-paste), giving a wrong -2σ band in every serialised result and in display_limits; it now reads the -2 quantile. (!483)
- Embedding2DPlot no longer crashes with a duplicate-kwarg TypeError when a non-empty label_map is supplied: the per-class label and z-order are assigned on the resolved scatter styles and splatted once, and the density-contour levels are set on the styles copy the same way. (!482)
- BumpHunt1DPlot's significance panel no longer crashes with KeyError: 'comp.hist'. The domain-qualified 'comp.hist' styles key is resolved through get_target_styles instead of a flat self.styles read, and the significance-line axhline copies its resolved styles before setting the span so a user 'line' styles entry with xmin/xmax cannot raise a duplicate-kwarg TypeError. (!481)
- Render framework-registered artists (add_hline, add_point, add_vline, add_ellipse, …) in the twelve plot classes whose draw() reimplementation never called finalize(), where they were silently dropped; each draw() now finalizes the artist registry before its legend. (!477)
- Stop UpperLimit3DPlot crashing with IndexError when a theory surface does not cross every sigma-band edge: a contour level with no path is now skipped and its band is left undrawn, rather than indexing into the empty level. (!475)
- Order matching domain scopes by structure rather than character count, so an exact scope beats a same-depth wildcard, a partial wildcard ('obs_*') beats a bare one ('*'), and the winner no longer flips on how long a name is. Wildcard-free scopes keep the plain suffix cascade. (!468)
- Let a caller's styles override a plot class's per-object defaults. STYLES_MAP entries resolved in a separate always-last tier, so a class default there outranked the caller; they are now domains in the one styles store, cascading by specificity, with styles beating styles_map and the caller beating the class at the same key. (!466)
- Declare an UpperLimitBenchmarkPlot's datasets and benchmarks as names, so a benchmark named after a dataset is refused rather than crashing inside the legend, and a name carrying the scope separator is refused rather than silently addressing another's scope. (!465)
- Merge UpperLimit1DPlot's COLUMN_MAP up the class hierarchy, as its colour and label maps already are, so a subclass renaming one column keeps the rest instead of replacing the map. (!462)
- Label every UpperLimitBenchmarkPlot dataset: an alternative dataset registers its handles under its own domain, which the legend order never named, so it drew unlabelled. The order now follows what a draw draws, and drops a key, dataset or theory curve it leaves out. (!460)
- Refuse an UpperLimit1DPlot row named after a column: both are looked up whole in the label map, so a row called 'expected' took the expected limit's legend label as its tick label. (!457)
- Drop a plot naming atom when the thing it names goes: an artist's name survived remove_artist and reset_artists, and a target's survived the data being replaced, refusing that name to any other role for the life of the plot. (!456)
- Reject an UpperLimit2DPlot curve or highlight named after a limit line or a dataset scope: the name becomes the artist's own styles domain, so a curve named 'observed' drew as the observed limit. (!454)
- Reject a DataModelingPlot target named after one of its role words: the class scopes its entries by the role a target plays, so a model target named 'DATA' drew with the data's markers. (!453)
- Reject a Likelihood2DPlot target named after a contour artist: the class keys a level's colour by the artist drawing it, so a target named 'contour' took the line's colour for its fill. (!452)
- AbstractPlot.add_errorband raising on its own default call: it built the artist's style map with an entry per absent style rather than none, which does not validate. (!451)
- The misspelt colour-type annotation on AbstractPlot.get_colors and get_next_color, which resolved to nothing and raised for any caller reading the signature. (!451)
- Resolve a dotted name the same way through every plot resolver: get_target_styles already split one into a domain while get_target_label and get_target_color looked it up whole, so the same name reached different entries depending on the path. (!450)
- Reject an explicit plot artist name carrying the domain separator or the wildcard, and sanitise a label-derived one: an artist named 'my.point' silently took the styles, colour and label keyed on 'point'. (!449)
- Reject a plot target name carrying the domain separator or the wildcard, instead of silently resolving it as a multi-part domain: a dataset named 'x.a' inherited every style, colour, label and config scoped to 'a'. (!448)
- Let user styles reach UpperLimit1DPlot: markevery, the value-text transform and the separator line's colour were passed beside the styles splat, so setting any of them raised a TypeError through both the styles and styles_map channels. add_reference_limit's plot_styles and fill_styles are now independently optional. (!444)
- Give each NamedTreeNode its own configuration, defaulting to a shared frozen NodeConfig, so setting an option on one node no longer reconfigures every node in the process. Nodes created under another, and copies, now inherit its config and separator; a custom separator was previously lost. (!441)
- Correct the inverted type hierarchy in the plot template so the title outranks the axis labels, and drop CorrelationPlot's duplicate title styles entry that would have shadowed the fix. (!435)
- Reject an empty label in AbstractPlot.get_target_label with a PlottingError instead of silently producing a hidden legend entry; use a _-prefixed label to hide an entry. (!429)
- Correct the misspelled fallback sentinel for an unlabelled legend handle to matplotlib's '_nolegend_'; rendering is unchanged. (!429)
- Resolve the colour of registry artists added via AbstractPlot.add_artist from color_map, keyed by the registry name, mirroring how their label already resolves from label_map. (!421)
- Correct the label precedence in General1DPlot to label_map, then the styles label, then the target name, so a user-supplied styles label is no longer overridden by the raw target name. (!422)
- Colour each artist through its correct attribute — facecolor for a fill, c for a scatter, color otherwise — so a colour-mapped fill no longer gains a same-colour edge and keeps the default hatch colour. (!423)
- Colour a composite ErrorBand artist's band through facecolor and its line through color, so a colour-mapped band no longer draws a faint same-colour edge over its translucent face. (!424)
- Restore RooFit object-map imports of datasets, data hists and PDFs under ROOT 6.40, fixing workspace building and the CLs-limit Asimov path; the map is now populated by index assignment. (!366)
- Correct a duplicated green key in the built-in series color scheme so the palette's green renders as designed. (!369)
- Treat PEP 585 builtin generics and their typing aliases identically in runtime type validation: get_type_hint_str renders list[int] and List[int] alike, and check_type validates the element type of set and frozenset annotations. (!372)
- Let KeyboardInterrupt and SystemExit propagate through the ROOT and data-processing interfaces, so Ctrl-C is no longer silently swallowed by a bare except clause. (!375)
- Accept PEP 604 unions such as X | Y and X | None in runtime type validation: check_type validates them and get_type_hint_str renders them, matching the typing spelling. (!377)
- Correct workspace category decomposition (ws_decomposer) so string integer-index and range expressions such as '3' and '3-5' parse correctly instead of comparing unequal or crashing. (!381)
- Indexing a MultiRange or NamedRanges with a list, tuple, or array of positions no longer raises NameError, and str / bytes indices now raise a clear TypeError. (!383)
- Restore the dump() method generated for enhanced dataclasses, which raised NameError when serializing a field that has no custom encoder. (!384)
- Use a weighted histogram's bin errors as the per-bin variance in the Neyman chi-squared, where Histogram1D.compute_chi2 silently fell back to the default Poisson variance. Masked bins are excluded from the variance. (!385)
- RooProcessor.display(frame) now displays the requested frame; it previously ignored the frame argument and always showed the frame from the last processing step. (!386)
- AnalysisObject.set_parameters, and its fix_parameters / profile_parameters delegates, now return the list of modified parameters as annotated instead of None. (!387)
- Restore viewing workspace PDFs or functions as a dataframe through ExtendedModel.as_dataframe, which crashed on the RooPrintable flags under modern PyROOT. (!388)
- Apply the resolved per-target styles in General2DPlot.draw, so the shared colour normalization, colormap, contour levels and contour-label options take effect; previously each target drew with its own auto-scaled norm and the default colormap. (!389)
- Apply the configured primary_alpha and secondary_alpha to UpperLimit2DPlot's sigma bands when hatching is enabled. (!390)
- Return the (outer, inner) contour pair from UpperLimit3DPlot.return_points for two open paths, instead of always falling back to concatenating the contours. (!391)
- Combine PdfDistributionPlot's error band and data points into a single legend entry under the fill error-display format, where the legend previously showed the points only. (!392)
- Restore constructibility of UpperLimit2DPlot and UpperLimit3DPlot, broken since 0.8.0, and rebuild their label handling on label_map: the standard keys live in LABEL_MAP and are remapped through the label_map option, replacing labels and labels_sec. (!393)
- Fix a NameError raised by the per-category debug print of the XML workspace builders when generating a workspace at DEBUG verbosity. (!394)
- Restore constructibility of CollectiveDataPlot, HypoTestInverterPlot and TestStatisticDistributionPlot, which still forwarded the color_pallete option removed in 0.8.0 (now color_map), and drop HypoTestInverterPlot's dead nsig constructor parameter. (!396)
- Restore UpperLimitBenchmarkPlot.draw(), which read never-initialised palette attributes after the 0.8.0 refactor; colours and labels now resolve from color_map and label_map, and add_alternative_data regains per-dataset overrides. (!397)
- Restore UpperLimit3DPlot.draw() on matplotlib 3.10 and above, where the removed ContourSet.collections broke the band-filling step; contour paths are now obtained version-awarely. (!398)
- Restore importability of quickstats.concurrent.runners, which raised NameError from a run_task annotation naming an undefined task class. (!399)
- Fix a NameError raised on exit from the freeze_var context manager, which masked in-context exceptions and left variables frozen. (!400)
- Restore test-suite collection: tests/test_NamedTreeNode.py imported a module that never existed, and tests/test_abstract_plot.py is updated to the current AbstractPlot API. LegendEntry and PlottingError are now importable from quickstats.plots. (!401)
- Restore importability of quickstats.analysis.systematics, which raised ImportError from a stale import of a helper no longer present in statistics_jitted. (!403)
- Correct ExtendedModel.get_category_pdf_distributions, which raised NameError on every call from a leftover guard reading a renamed parameter, breaking the PDF-distribution plotting path. (!403)
- Restore PDF distribution and histogram extraction via RooAbsPdf.get_distribution_1d and get_histogram, which raised NameError from leftovers of the removed weight_scale parameter and forwarded a None scale_factor into PdfBinner. (!404)
- Apply the requested target_items filter in WSComparer.save_excel, which previously exported every comparison item, and finalize the Excel writer with close() for pandas 2.0. (!404)
- Validate in workspace combination that each declared constraint PDF depends on its declared nuisance parameter and global observable, warning or erroring in strict mode, and migrate the validation loop to the servers() API so channel validation works on modern ROOT. (!404)
- Return the run results from BaseRunner.run_task as annotated instead of discarding them. (!404)
- Restore constructibility of BidirectionalBarChart, whose constructor raised NameError on every instantiation by forwarding a label_map option it never accepted. (!405)
- Fix two Likelihood2DPlot crashes: shading NaN regions read undefined names, and draw(zmax=...) used Normalize without importing it. (!405)
- Raise the intended PlottingError instead of NameError in HistogramPlot.resolve_ylabel's error path, where the exception class was never imported. (!405)
- Restore UpperLimit3DPlot.draw(draw_sm_line=True), which raised KeyError for want of SM-line defaults; the defaults are overridable through the config option. (!405)
- Draw TestStatisticDistributionPlot's secondary legend at its own sec_leg_loc instead of stacking it on the primary legend's location. (!405)
- Stop TwoPanel1DPlot from duplicating the figure title onto the lower panel. (!405)
- Forward the title argument of Likelihood1DPlot.draw, which was accepted and documented but silently dropped. (!405)
- Stop NPRankingPlot.plot from rewriting the module-level style presets and the caller's style dict in place when label_fontsize is given. (!405)
- Stop UpperLimit2DPlot.draw_curve from mutating the shared curve-style configuration and the caller's add_curve styles dict in place, and draw the legend-border rectangle from the legend_border styles entry. (!406)
- Apply UpperLimit3DPlot's band alpha and hatching when a secondary dataset is drawn, now styled through the fill styles family, and follow the legend_border styles entry for the legend border. (!406)
- Draw HypoTestInverterPlot's sigma bands, expected-limit line and legend border from the fill_between, plot and legend_border styles entries, and move the observed-curve linestyles into the styles system. (!406)
- Source TestStatisticDistributionPlot's legend placement and columns and its annotation alignment and box from the class styles instead of hardcoded call-site values that overrode user styles. (!406)
- Merge the hist and errorbar styles into ScoreDistributionPlot's draw calls and move its tick locators into the class styles, so user styles apply instead of raising against hardcoded values. (!406)
- Honour a user markersize in the errorbar styles of PdfDistributionPlot instead of overriding it with the automatic suggestion, which now derives from the true bin count. (!406)
- Restore SamplePurityPlot: fix the palette call that passed a keyword no longer accepted by get_cmap_rgba, restore the category legend, and make the in-bar percentage labels stylable via a new purity_text styles entry. (!406)
- Make General2DPlot.draw(cmap=...) take effect, previously ignored whenever the styles carried a colormap, move the contour colormap default 'GnBu' into the class styles, and let a colors entry in the contour styles drop the colormap instead of crashing. (!406)
- HistogramPlot consults the color_map option for target colors before falling back to the color cycle. (!406)
- BidirectionalBarChart.draw(xticklabel_rotation=...) takes effect, overriding the new xticklabel styles entry (class default 90 degrees). (!406)
- Allow the color_map bestfit entry in Likelihood2DPlot to take effect, and honour the documented 'GnBu' colormesh default and user pcolormesh styles, which a dead signature default previously overrode on every draw. (!406)
- Honour user and per-domain annotate styles in Likelihood1DPlot's confidence-interval annotations without raising on an xycoords entry. (!406)
- Draw UpperLimit3DPlot's secondary dataset with its own colors instead of distinguishing overlaid datasets by hatching alone, and make the expected/observed lines stylable through the plot, expected.plot and observed.plot styles entries. (!407)
- Take the colors of TestStatisticDistributionPlot's quantile marker lines from the color map instead of hardcoded values. (!407)
- Draw the line over the band in error-band legend swatches (the ErrorBand artist used by the upper-limit plots), so the curve stays visible when the band fill is opaque. (!408)
- Restore the configured line width of the expected-median curve in HypoTestInverterPlot when the 1 sigma and 2 sigma bands are drawn; the legend step previously thinned the drawn median artist. (!410)
- Draw each legend of TestStatisticDistributionPlot exactly once instead of twice, so a semi-transparent legend frame no longer composites on itself; both legends stay visible in comparison mode. (!411)
- Restore TwoAxis1DPlot.draw, broken by the 0.8.0 plotting refactor: both y-axes now draw from the shared styles, color_map and label_map, the secondary axis continues the primary axis' color cycle, and a single combined legend spans both axes. (!412)
- Fix a crash in PdfDistributionPlot.draw when a blinded distribution is drawn for a target without error data; blinded and unblinded targets now resolve their handles, colour and legend entries through one path. (!414)
- Unify the duplicate PlottingError in the plotting module onto the single definition in template.py, so catching PlottingError no longer misses errors raised there, including its TransformError and StyleError subclasses. (!414)
- Restore PdfDistributionPlot.draw with plot_type 'hist': it now draws bars through ax.bar instead of raising a ValueError, and records the bar facecolor as the target color. (!415)
- Render degenerate inputs in PdfDistributionPlot.draw without an IndexError: an empty sideband from a blind range at the data edge, an all-zero or symmetric yerr under the fill error format, and single-point or empty data. The fill band also honors a full symmetric yerr array. (!415)
- Restore AbstractPlot.reset_color_cycle, which raised an AttributeError by assigning the read-only color_cycle property and crashed BumpHunt1DPlot.draw; it now rebuilds the cycle and resets the color index. (!416)
- Accept a continuous colormap such as 'jet' or 'coolwarm' as color_cycle without raising on construction. (!416)
- Resolve UpperLimitBenchmarkPlot artist options by copy-and-override, so user styles carrying facecolor, label, marker or ecolor options no longer raise a duplicate-keyword TypeError. (!417)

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
