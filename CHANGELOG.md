# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project's history predates formal changelog-keeping; entries for releases up to 0.8.5.6 were reconstructed retroactively from the merge-request and commit history and grouped by minor-version line. Every released version is tagged in the repository, and entries link the merge requests they came from.

## [Unreleased]

### Added

- `quickstats.utils.hash_utils` provides SHA-256 digests for files and JSON values. Batch requests read each distinct file once. (!838)
- `RooArgSet.add_snapshot(target, source)` adds independent copies to a Python-owned set that borrows its members. Existing names keep their original arguments. (!827)
- `RooArgSet.get_single(args)` returns the sole argument without changing its ownership and raises `ValueError` if the set is empty or has multiple members. (!825)
- RooAbsPdf.get_bin_values, RooAbsPdf.to_histogram1d, RooAbsPdf.get_gof_stats, TF1.to_histogram and DataModelling.create_histogram accept a number of bins, which divides the observable's or function's range. (!785)
- RooAbsPdf.get_bin_values and to_histogram1d accept a Binning, and RooAbsPdf.get_gof_stats accepts the name of a binning registered on the observable. (!785)
- Binning.create and Binning.create_many in quickstats.concepts build one binning, or one per axis, from a Binning, bin edges or a number of bins. (!784)
- RooDataSet.to_RooDataHist and to_histogram1d in quickstats.interface.root accept a number of bins, which divides each observable's range. (!784)
- RealVariableSet.from_dict in quickstats.concepts builds a set from the dictionary its data property returns. (!777)
- is_array_1d in quickstats.core.typing tells whether a value is a one-dimensional array-like. (!756)
- AbstractPlot.resolve_axis_range resolves an axis range from the caller's limits and the range the class computes, widened to show the registered artists. (!734)
- ScopeMap.is_domain_specific tells whether the value of a key under a domain comes from an entry specific to that domain rather than one that applies to the key alone. (!726)
- set_analysis_label and unset_analysis_label methods on AbstractPlot that set, update and remove the plot's one analysis label, drawn as a registered artist with options presets and per-domain text styling. (!553, !718)
- Every plot's draw takes a title option, drawn on the main axes with the title styles entry. (!717)
- StatPlotConfig takes a measured_axis argument, so an ad-hoc vertical measure can compute its statistics along x. (!689)
- BenchmarkComparisonOptions and BenchmarkComparisonComponent in quickstats.plots hold the comparison panel options of UpperLimitBenchmarkPlot.draw, which takes them as the object or as the dict. (!687)
- ComparisonOptions and ComparisonComponent in quickstats.plots hold what every comparison panel shares, for a plot class to extend with its own options. (!687)
- VariableDistributionPlot takes the comparison panel as a DistributionComparisonOptions object as well as the dict, honors the top-level plot_format and error_format, and a component's show_error False draws it without errors. (!685)
- HistogramPlot and DataModelingPlot take the comparison panel as a DistributionComparisonOptions object as well as the dict, and a component's show_error False draws it without errors. (!684)
- PdfDistributionPlot.draw takes its comparison panel as a DistributionComparisonOptions object as well as the dict, and the panel takes the top-level error_format, ylim and ypad options. (!683)
- DistributionComparisonOptions and DistributionComparisonComponent in quickstats.plots hold the options of a distribution plot's comparison panel: its components, the modes and formats they default to, and the panel's label, range and padding. (!682)
- MaskedSeries draws the error band of its points as boxes, one bin wide, through the error_box artist. (!679)
- Graph1D.from_bounds builds a graph from the positions of the bounds around each point instead of the distances from it. (!675)
- bounds_to_errors in quickstats.maths.errors turns a pair of bounds around values into error offsets. (!675)
- The VerticalBand artist draws a vertical line over a height with an optional band between two x positions. (!675)
- regularize_errors and select_errors in quickstats.maths.errors bring an error input to a (low, high) pair and pick its entries. (!668, !672)
- get_runs and select_entries in quickstats.maths.masking give the contiguous runs of a boolean mask and an independent selection of an array. (!672)
- MaskedSeries is a Graph1D drawn region by region, builds from a Histogram1D and draws a fill_between band, a line or band changing over at the bin edge between a visible and a masked point. (!670)
- MaskedSeries.from_histogram keeps a masked histogram's mask and masked content, and a mask condition overrides them with a warning. (!670)
- inherit_style_colors in plots.artists fills the colors a styles dict does not name from another styles dict for the same artist. (!669)
- Graph1D.take and Graph1D.band return the points and the error band over a selection, the mask respected or not, and Graph1D.fully_masked tells whether every point is masked. (!668)
- inherit_artist_colors in plots.template fills the colors a styles dict does not name from a drawn artist. (!667)
- Graph1D in quickstats.concepts holds a function sampled at points with optional errors, sorted and validated, with masking, selection and interpolation. (!666)
- interpolate_1d in quickstats.maths.interpolation evaluates sampled points at new parameters by an InterpolationMethod (linear, nearest, previous, next, cubic) or a callable. (!666)
- get_artist_colors takes skip_transparent to leave out the properties that carry no visible color. (!665)
- select_visible_colors in plots.colors returns the entries of a color mapping whose color shows. (!665)
- StylesType and ArtistHandle in plots.core name the styles dict and the drawn handle the plot classes share. (!664)
- Histogram1D.bin_content_raw and bin_errors_raw return the content and errors before any mask was applied. (!663)
- Histogram1D.comparison_reference_value gives the constant a comparison mode yields for the histogram compared with itself, or None. (!661)
- MaskedSeries draws a series of points split by a mask condition into its visible and masked runs, as a curve, bars or error bars. (!658)
- An offset_error option on TwoAxis1DPlot.draw, reading the error columns as offsets from the drawn values. (!651)
- construct_categorized_pdf_dataset takes pdf_name and data_name for the categorized pdf and dataset it builds. (!642)
- ScopeMap.resolve returns the first value for a domain, or retrieves the value of a stored scope directly when no domain is given, with a caller-defined default for missing values. (!635)
- construct_categorized_pdf_dataset takes a binned dataset (RooDataHist), combined without a weight variable. (!632)
- get_color_cycle accepts an optional size, and get_color_iterator returns its colors as a repeating iterator. (!625)
- ScopeMap adds atomic nested updates and merge operations with a configurable strategy that defaults to replacing existing values. (!622)
- ScopeMap provides separator-aware path composition and decomposition through join, split, and split_domain, and its resolution methods accept a domain_suffix path fragment. (!621)
- ScopeMap provides an insertion-ordered mutable mapping from scopes to values, with atomic batch updates, live prefix views, and deterministic resolution that prioritizes addressed depth. (!620)
- NamedTreeNode supports the mapping protocol over its first-level entries: keys/items/values, casting with dict(), and deletion by domain path. (!619)
- NamedTreeNode.view creates a live, filtered mapping view of a node's entries. (!619)
- NamedTreeNode.to_flat_dict flattens a subtree into a mapping of dotted domain paths to data, optionally relative to the filtered domain and bounded in depth. (!618)
- get_target_styles takes overrides and draw_axis_components takes styles_overrides, applying a draw argument onto the resolved styles with None meaning not given. (!615)
- The xticklabel and yticklabel styles entries carry pad (tick-label padding) and position (the axis side) wherever draw_axis_components applies explicit tick labels. (!614)
- AbstractPlot.fit_axis_labels takes a through axes to fit the labels of an axes that cannot own the layout, such as a colorbar's, with AxesLayout.grow keeping anchored axes in place. (!611)
- AbstractPlot.fit_axis_labels grows the margins until an axes' tick labels, axis labels and title sit inside the figure, behind the shared autofit_labels and margin_pad config options. (!610)
- A HypoTestInverterData container in quickstats.concepts holding a hypothesis test inversion's CLs scan, read from the RooStats result by from_result or get_hypotest_inverter_data. (!608)
- A globalize option on update_legend_handles registers the first drawn dataset's handles under their bare names, giving a comparison's default legend one entry per name. (!600)
- A resolve_artist_color utility reading the color a drawn matplotlib handle visibly reads as, with the attribute order defaulting per artist type. (!598)
- NamedTreeNode.iter_target_items(), yielding matching stored scopes and values in resolution order. (!592)
- Wildcard scopes in the plot domain cascade: '*' in a styles, color, label or config key matches characters within one domain component. (!447, !591)
- NamedTreeNode resolves which of its domains address a target, from one domain or from candidate domains given in priority order. (!590)
- MultiPanel1DPlot's datasets selection takes a per-panel form, one entry (a name or a list of names) per panel. (!584)
- AxesLayout gains fit_ticklabels and set_row_height, fitting tick labels into a bounded margin and sizing the axes by rows. (!576)
- An AxesLayout helper that measures rendered artists and adjusts a figure's margins and axes size in inches. (!575)
- The comparison panel's styles and config scope under the 'comparison' domain, e.g. styles={'comparison.ylabel': {'fontsize': 12}} or config_map={'comparison': {'draw_reference_line': False}}. (!574)
- A comparison-options guide in the documentation, covering the shared syntax of every comparison panel. (!574)
- The stacked legend and annotation blocks of overlaid test-statistic records place through the record_offsets config and per-block legend styles entries. (!571)
- A HypoTestData container for hypothesis-test results in quickstats.concepts, returned by get_hypotest_data. (!569)
- A PartialPercentFormatter string utility formatting printf-style %(name)s templates with partial values. (!565)
- A normalize option on ScoreDistributionPlot.draw, with the default y-axis label following the normalization state. (!558)
- Panel-scoped styling in the panel plot classes: a '<panel>.<dataset>' entry in color_map, label_map, styles or config_map overrides the bare entry for that panel alone. (!557)
- A Sphinx documentation site skeleton building the plotting design notes and a generated quickstats.plots API reference, installable via the docs optional-dependency extra. (!541)
- Custom axis domain names on the multirow frame: draw_frame(frametype='multirow', domains=...) keys each axis's styles and color cycle by name. (!519)
- An offset_error option on ErrorBand, add_errorband and UpperLimit2DPlot's curve inputs, reading band values as offsets from the curve. (!508)
- A wrap_text utility word-wrapping text to a maximum width. (!505)
- Template configurations on AbstractPlot: a template constructor option and a use_template method applying named class templates (TEMPLATES), configuration files (JSON/YAML/TOML), or override-fragment dicts. (!500)
- A load_data_file utility in quickstats.utils.serialization_utils loading JSON, YAML and TOML files by extension; the package's config loaders now route through it. (!497)
- A group_label_ypos option on ForestPlot.draw setting the vertical placement of each group label within its block. (!489)
- Dotted config keys as config_map shorthand, and per-domain merging of a class CONFIG_MAP with a caller's config_map, mirroring styles. (!484)
- A DOMAIN_SCOPED_CONFIG class attribute on AbstractPlot declaring which config options may be scoped per domain, with scope validation. (!484)
- A LEGEND_ORDER class attribute giving the canonical default legend order of a plot's standard objects; HypoTestInverterPlot and UpperLimit3DPlot declare it, and UpperLimit3DPlot.draw gains a legend_order option. (!478)
- A legend_order option on HypoTestInverterPlot.draw. (!476)
- A column_map option for UpperLimit3DPlot naming the data column behind each standard key. (!474)
- A column_map option for UpperLimit2DPlot naming the data column behind each standard key. (!473)
- benchmarks and shaded_benchmarks options on UpperLimitBenchmarkPlot.draw selecting, ordering and shading benchmark points by name. (!472)
- Per-benchmark x-axis tick labels on UpperLimitBenchmarkPlot through bare label_map keys. (!472)
- A datasets option on UpperLimitBenchmarkPlot.draw selecting datasets by name (the primary is 'primary'). (!472)
- A legend_order option on UpperLimitBenchmarkPlot.draw naming the legend entries verbatim. (!471)
- Per-benchmark styling on UpperLimitBenchmarkPlot through '<dataset>.<benchmark>.<key>' keys in styles_map, color_map and label_map. (!471)
- A theory_columns option for UpperLimitBenchmarkPlot naming the columns holding its theory-function parameters. (!464)
- A column_map option for UpperLimitBenchmarkPlot naming the data column behind each standard key. (!463)
- Transient naming atoms: names a draw binds from the data are dropped on the next draw, so redraws do not clash. (!456)
- A base_domain on central plot artists naming what their styles merge onto, and line_takes_fill_color on ErrorBand. (!418, !455)
- A labels argument of per-name label overrides on AbstractPlot.update_legend_handles. (!432)
- Resolution of %(name)s placeholders in label templates, filled from per-draw values or the label map. (!426, !427)
- A design note under docs/plotting on color resolution. (!424)
- A legend_order argument on UpperLimit2DPlot.draw. (!420)
- Named, unlimited curves and highlight markers on UpperLimit2DPlot.add_curve / add_highlight, replacing the single fixed slots. (!419)
- remove_artist, has_artist and an overwrite argument on add_artist for registry artists. (!418)
- Plotting design notes under docs/plotting on styles resolution and the domain and map stores. (!418)
- A styles_map argument on UpperLimitBenchmarkPlot. (!417)
- CorrelationPlot styles entries for every heatmap artist option, a draw_gridlines config toggle, and a 'colorbar' label key. (!413)
- A legend_order argument on TwoAxis1DPlot.draw, and primary_axis / secondary_axis styles domains for the two y-axes. (!412)
- A label_map option for TestStatisticDistributionPlot, with {teststat} and {annotate} placeholders. (!411)
- A draw_annotation option on TestStatisticDistributionPlot.draw toggling the fit-statistics annotation. (!411)
- A merge_quantile_legend option on TestStatisticDistributionPlot.draw collapsing a comparison plot's shared quantile lines into one legend set. (!411)
- Domain-qualified styles resolution for registered plot artists. (!408)
- xticklabel and yticklabel styles entries, and domain-qualified styles keys of the form '<domain>.<artist>'. (!406)
- A label_map option for HypoTestInverterPlot. (!406)
- A comp_bump legend handle in BumpHunt1DPlot for the comparison-panel bump-edge lines. (!403)
- Range views ranges(), intervals() and astuples() on MultiRange, items() on NamedRanges, and Range.astuple(). (!380)
- An 'all' optional-dependency extra: pip install quickstats[all]. (!368)
- This changelog, backfilled across the project's release history. (!360)

### Changed

- `likelihood_scan` skips unused `RooFitResult` copies with the built-in minimizer and saves post-fit snapshots only for `--cache-ws`. `Likelihood.nll_fit` now controls snapshots and results independently with `save_snapshot` and `save_result`. Both default to true. (!837)
- array2root in quickstats.utils.data_conversion raises ModuleVersionError instead of RuntimeError when the installed uproot is older than 4.2.0. (!812)
- Version in quickstats.core.versions reads, prints and orders versions as PEP 440 defines them, so require_module_version accepts installed versions such as 0.8.5.6 or 2.5.0rc1. (!810)
- split_str in quickstats.utils.string_utils takes use_parentheses in place of the misspelled use_paranthesis keyword. (!805)
- WSComparer and ComparisonData.get_df name the one-to-many mapping category "split" instead of "splitted". (!805)
- The XML workspace builders name the placeholder pdf of a sample built from a histFactory function <model>_dummy_pdf instead of <model>_dummpy_pdf. (!805)
- SystPartitionMethod.JACKNIFE in the deprecated systematics evaluation tool is renamed to JACKKNIFE. (!805)
- TFile.get in quickstats.interface.root returns the open ROOT file when called without a key, as TObject.get does. (!794)
- RooFitResult.correlation and RooFitResult.covariance in quickstats.interface.root return a Python float instead of a NumPy scalar. (!794)
- RooAbsPdf.get_bin_values applies one set of bin edges to every observable instead of raising ValueError. (!785)
- BinningError in quickstats.concepts derives from ValueError. (!784)
- RooRealVar.range and RooRealVar.named_ranges in quickstats.interface.root hold (min, max) tuples instead of NumPy arrays. (!782)
- get_rmin_rmax in quickstats.maths.numerics raises ValueError, instead of RuntimeError, for a range that does not hold two values. (!776)
- NOTSET in quickstats.core.typing is a one-member enum, so type checkers narrow a comparison with it, and its repr reads NOTSET. (!758)
- ArrayLike in quickstats.core.typing is a union of array-like types that type checkers accept, and isinstance no longer counts Fraction, Decimal, UserString or a user-defined immutable sequence as array-like. (!756)
- quickstats requires ROOT 6.34 or later, recorded as `quickstats.ROOT_MIN_VERSION`, and importing `quickstats.components` raises `ModuleVersionError` on older versions. (!751)
- NamedTreeNode's | and |= operators read a mapping entry by entry, as NamedTreeNode.update does, so a dictionary in the to_dict form now goes through NamedTreeNode.from_dict. (!743)
- quickstats.plots.template.draw_text takes an offset in points and returns the line's extent in points from its anchor, instead of in axes coordinates. (!742)
- HistogramPlot.draw and VariableDistributionPlot.draw draw no error decoration, and no error bars on points, unless show_error=True is passed. (!741)
- HistogramPlot and DataModelingPlot draw the legend handle of an outline-only histogram as a line, with its error band behind it, instead of a box that the band filled. (!741)
- The analysis label draws the collaboration name and status at 28 pt, their size in published ATLAS figures of the default figure's shape, instead of 25 pt. (!740)
- The text markup constants of quickstats.plots.template, SPECIAL_TEXT_PATTERNS and SPECIAL_TEXT_REGEX, are replaced by TEXT_MARKUP_FONTS, which maps a markup name to its font, and TEXT_MARKUP_REGEX. (!737)
- HistogramPlot.resolve_plot_options, the method DataModelingPlot overrides, is renamed resolve_draw_options, and VariableDistributionPlot.resolve_plot_options is renamed resolve_group_options. (!736)
- set_analysis_label applies its styles, horizontal_align, transform_x and transform_y to every line of the label, where the styles reached only the energy, luminosity and extra lines and the other three only the main lines. (!733)
- HistogramPlot.get_histogram_data, get_comparison_data and draw_comparison_data raise TypeError for a keyword argument they do not take, which they ignored. (!732)
- Likelihood1DPlot's level lines take their zorder from the level_line styles entry, so a zorder in the base line entry no longer reaches them. (!731)
- UpperLimit3DPlot styles all the fills of one dataset through '<dataset>.*.fill', and a '<dataset>.fill' entry no longer applies. (!727)
- UpperLimit3DPlot band colors come from color_map ahead of a facecolor in the fill styles, as in the other plot classes. (!727)
- Every plot class reserves the name masked, so a dataset or labeled artist named masked raises ValueError in the classes that accepted it. (!724)
- A RESERVED_NAMES declared on an AbstractPlot subclass adds to the names of its parents instead of replacing them. (!724)
- HistogramPlot.draw_histogram_data and draw_errorbar take the label of the masked part from masked_styles alone, so a dict without a label adds no legend entry. (!723)
- draw_analysis_label takes styles in place of text_options. (!718)
- set_unlimited_stacksize is imported from quickstats.utils.sys_utils instead of quickstats.utils.common_utils and returns a StackLimitStatus naming the outcome. (!714)
- VariableDistributionPlot numbers its stacks from 1, so the default stack is 'stacked_1' and every 'stacked_0' key in styles, styles_map, color_map, label_map, config_map, legend_order and a comparison component must become 'stacked_1'. (!710)
- The masked part of a histogram drawn as points is styled by the masked.errorbar entry, bare or scoped as '<name>.masked.errorbar', and labeled '<label> (masked)', on HistogramPlot, VariableDistributionPlot and DataModelingPlot as on PdfDistributionPlot; the masked_errorbar key is no longer read, silently. (!692)
- The histogram family and PdfDistributionPlot refuse a dataset named error, masked or comparison, the names of their legend suffixes and panel scope. (!692)
- A padding fraction on a log scale is the share of the padded span in decades, as it is in value on a linear scale, so a pad leaves the same share of the axis beyond the data on either scale and a pair summing to 1 or more is refused. (!690)
- UpperLimitBenchmarkPlot.draw refuses a comparison key it does not know with the known keys listed, and a component missing its reference or target with the key named. (!687)
- ComparisonOptions.ypad, the padding fraction the comparison panel is centered on its reference value with, defaults to 0.1 instead of unset. (!685)
- VariableDistributionPlot refuses a comparison component key it does not know instead of ignoring it, and a component missing its reference or target is refused with the key named. (!685)
- ComparisonOptions.parse takes the defaults of the panel options left unset, and ComparisonOptions.datasets lists the datasets the components name. (!684)
- HistogramPlot and DataModelingPlot refuse a comparison component key they do not know instead of ignoring it. (!684)
- DataModelingPlot sets its comparison defaults through get_comparison_defaults instead of overriding resolve_comparison_options. (!684)
- PdfDistributionPlot.draw refuses a comparison option it does not know, a component compared with itself, or a plot_format other than 'errorbar', instead of ignoring them. (!683)
- A PdfDistributionPlot comparison component draws no error decoration through show_error False; its error_format None now means unset. (!683)
- PdfDistributionPlot.draw_single_data resolves a dataset's styles, plot options, error options and labels from its name and registers its legend entries, and the masked part of a blinded dataset is the legend entry '<name>.masked'. (!681)
- PdfDistributionPlot draws the points and the error decoration of an error-bar dataset through MaskedSeries, so the error band of a blinded dataset stops at the blind window instead of bridging it. (!680)
- get_artist_colors returns no colors for a container without members instead of raising, and resolve_artist_color refuses a value that is not an artist instead of reading it as no color. (!679)
- PdfDistributionPlot holds each dataset as a Graph1D, validated when loaded, and its comparison panel leaves out a bin whose error is not finite. (!678)
- General1DPlot's error decoration and PdfDistributionPlot's stored dataset colors read the drawn artist's visible color through resolve_artist_color, and the error styles are checked for a color of their own per artist. (!677)
- BumpHunt1DPlot draws its data histogram through MaskedSeries, so a masked data histogram leaves its masked bins out. (!676)
- HypoTestInverterPlot and BidirectionalBarChart hold their curves and bars as Graph1D, refusing a repeated or non-finite parameter and a negative or non-finite error. (!676)
- The ErrorBand artist takes a Graph1D, which add_errorband and UpperLimit2DPlot.add_curve build from their arguments, refusing a band away from the curve. (!675)
- General1DPlot, TwoAxis1DPlot, MultiPanel1DPlot and TwoPanel1DPlot hold each dataset as a Graph1D, so a repeated x value or an error column that does not enclose the value is refused. (!674)
- Histogram1D refuses negative bin errors and keeps its bin errors as float arrays. (!672)
- HistogramPlot draws its masked error bars and error bands through MaskedSeries: a masked errorbar histogram draws as the unmasked one would, its line cut at the bin edges around the masked bins and its masked points drawn in the masked styles or left out. (!671)
- A fill error band on a histogram without errors warns and draws nothing instead of a colorless band. (!671)
- A PdfDistributionPlot mask leaving no masked run adds no masked legend entry, and a blinded run of its curve meets the sideband curve at the bin edges. (!670)
- Mask conditions accept the boolean mask itself besides a range and a predicate. (!666)
- has_color_specification moves from plots.histogram_plot to plots.artists and takes the artist name whose identity color keys it checks. (!665)
- The comparison mode of PdfDistributionPlot accepts HistComparisonMode values and names, and the enum parses diff as an alias of difference. (!661)
- The comparison panel of PdfDistributionPlot is computed by Histogram1D.compare, so its mode also takes a callable f(target, reference) of the two histograms, with the reference line drawn at the constant the mode gives for the reference compared with itself. (!661)
- PdfDistributionPlot.draw masks by mask_condition, a range or a predicate f(x, y) as on the histogram plots, in place of blind_range. (!659)
- The plotting design notes and the color and label lookup docstrings state the depth-first scope order and the current comparison-panel and forest-plot contracts. (!636)
- DataModelingPlot kind-wide styles and configuration use the `DATA`, `MODEL`, and `COMPARISON` scopes; `DATA.*` / `MODEL.*` style scopes and `BINNED.*` / `ANALYTIC.*` configuration scopes no longer apply. (!631)
- AbstractPlot exposes global and target-specific configuration through a flat PlotConfigMap, with base_config providing a live view of global options while config_map remains a nested input form. (!630)
- AbstractPlot exposes all artist options through its flat styles ScopeMap instead of the styles_map tree property; base_styles provides a live view of target-independent entries, while styles_map remains a nested input form. (!628)
- AbstractPlot target lookup methods accept alternative domains through an explicit aliases keyword instead of a sequence-valued target. (!627)
- AbstractPlot exposes color, label, colormap, and color-cycle overrides as flat ScopeMap mappings, while its base colormap and cycle remain direct properties. (!626)
- concat and concatenate recursively combine mappings without mutating their inputs, preserving non-mapping values by reference unless copy=True. (!624)
- ScopeMap.join accepts an absent parent returned by ScopeMap.split, so every valid scope can be split and joined without special handling. (!623)
- NamedTreeNode.update with a plain mapping updates entries by their domain paths, while merging another tree keeps the structured behavior. (!620)
- General2DPlot and Likelihood2DPlot draw each colorbar in its own margin strip, so the plot keeps its size, stacked colorbars clear one another's labels, and colorbar draws fit their labels like any axes. (!616)
- The np_correlation command saves its figure as drawn, without the bounding-box crop. (!616)
- Every plot class drawing through draw_axis_components grows its margins until the axis labels sit inside the figure, so a long mathtext label no longer runs off the canvas. (!613)
- CorrelationPlot sizes each matrix cell to the cell_size config option in inches and grows its margins to fit the labels, so long parameter names no longer clip. (!610)
- NPRankingPlot lays out each page from its row count and label widths instead of cropping at save time, so pages share one row pitch and the live figure is no longer clipped. (!609)
- AxesLayout.set_row_height accepts a fractional row count. (!609)
- HypoTestInverterPlot takes a HypoTestInverterData container or the native RooStats result, through the data constructor parameter, previously result. (!608)
- General2DPlot.draw selects its per-dataset elements through an elements option — a name, a sequence, or a per-dataset dictionary such as {'B': ('contour',)}. (!607)
- UpperLimit3DPlot draws overlaid datasets in the colors of their drawing position, gives the sigma bands to the first dataset alone, and its comparison legend shows each entry once. (!605)
- UpperLimitBenchmarkPlot fans the datasets of a comparison out horizontally within each benchmark slot, sized automatically or by the dataset_offset config option, so overlaid bands no longer paint over one another. (!604)
- Likelihood2DPlot draws overlaid scans in the colors and dashes of their drawing position, and its comparison legend shows each entry once, from the first drawn scan. (!603)
- The shaded no-value regions of Likelihood2DPlot take their label from the nan_region label_map key, previously polygon. (!603)
- Candidate style domains that are whole, undotted names — a dataset and its drawing position, ('run2', 'dataset_2') — resolve as aliases of one another; only dotted candidates must share the object they address. (!601)
- UpperLimit2DPlot's comparison legend shows each standard entry once, from the first drawn dataset. The per-dataset entries appear through an explicit legend_order such as ['expected', 'run2.expected']. (!600)
- Histogram comparison components inherit the color of their target's drawn artist unless explicitly colored. (!599)
- UpperLimit2DPlot draws overlaid datasets in the colors, markers and dashes of their drawing position, which an entry naming the dataset overrides. (!597)
- UpperLimit2DPlot gives the uncertainty bands of a comparison to its first dataset alone, the rest being drawn as lines unless draw_errorband asks for their bands too. (!597)
- ForestPlot looks for a series' columns when the series is drawn rather than when it is declared, so only the series being drawn are checked. (!596)
- A plot class reading a DataFrame refuses a pandas Series, which it previously read as a single-column frame. (!596)
- Every plot class documents what it draws, its constructor options and worked examples that run as written. (!595)
- A plot class's RESERVED_NAMES entries are matched as regular expressions, so a class can reserve a name shape as well as a fixed word. (!589)
- TestStatisticDistributionPlot colors overlaid records by their drawing position through color_map entries such as 'dataset_2.null', which an entry naming the record overrides. (!588)
- ScoreDistributionPlot is the score specialization of VariableDistributionPlot, drawing through the family histogram pipeline. (!586)
- ScoreDistributionPlot.draw takes score_attrib (required) and weight_attrib in place of the defaulted column_name and weight_name, with the family's bins and bin_range arguments. (!586)
- ScoreDistributionPlot's plot_options groups configure their samples without hiding the rest, which a datasets selection restricts instead. (!586)
- TwoPanel1DPlot is the two-panel specialization of MultiPanel1DPlot, keeping its upper/lower vocabulary and rendering. (!585)
- MultiPanel1DPlot pads each panel's y-axis by a 0.3 fraction by default, matching the other 1D classes. (!584)
- MultiPanel1DPlot draws one panel per yattribs column with the datasets overlaid within each panel, replacing the per-panel dataset assignment. (!583)
- TwoAxis1DPlot takes one DataFrame and draws per-axis column lists (yattribs_first / yattribs_second), replacing the dataset assignment of a shared column. (!582)
- A single unnamed frame in BidirectionalBarChart draws under the bare up/down domains instead of a literal 'data' dataset name. (!579)
- ForestPlot's color-cycle tail (slots 4-8) is replaced with colors meeting WCAG non-text contrast on white. (!576)
- PdfDistributionPlot's comparison panel takes component-level plot and error options defaulting from the target's, no longer reading the reference's error options. (!574)
- The comparison panel's reference line is toggled by the draw_reference_line config option, replacing the per-component draw_ratio_line key. (!574)
- PdfDistributionPlot's comparison_options takes the shared 'components' envelope with top-level defaults and an ylabel key, replacing the flat dict-or-list form with its label and labelsize keys. (!574)
- UpperLimit3DPlot takes a frame or a mapping of named frames, with the user's dataset names replacing data_sec and the fixed secondary styling domains. (!572)
- UpperLimit1DPlot and BumpHunt1DPlot read their data through the standard dataset surface. (!572)
- TestStatisticDistributionPlot takes a HypoTestData record or a mapping of named records, a second record styling under its own dataset name. (!571)
- DataModelingPlot requires a mapping of at least two named datasets and both draw target roles. (!568)
- VariableDistributionPlot's sample-group names register as naming atoms, so an invalid or sample-conflicting group key is refused at construction. (!567)
- NPRankingPlot loads a pulls directory or a standard frame, draws one page at a time, and keeps its paginating and PDF-combining plot surface. (!566)
- NPRankingPlot's x-axis labels are the pull_xlabel and impact_xlabel draw options, defaulting from the label map. (!566)
- Error components in the histogram family inherit the realized color of their drawn artist (gated by the per-target inherit_color config), with an explicit component color taking priority. (!564)
- DataModelingPlot resolves each artist's styles in one domain cascade; role-wide style overrides take the wildcard spelling (styles_map={'MODEL.*': ...}). (!563)
- UpperLimitBenchmarkPlot's comparison panel selects its curves through compare_keys, replacing the compare_expected/compare_observed/compare_errorband flags and allowing per-band selection. (!562)
- PdfDistributionPlot's artists resolve per-dataset styles through the framework, so '<dataset>.<artist>' styles entries, styles_map scopes and color_map now apply to them. (!561)
- AbstractPlot's get_labelled_legend_domains is renamed get_labeled_legend_domains. (!560)
- The plotting docstrings and design notes are corrected against the code (resolution-order examples, parameter defaults and exception classes, dead references, stale annotations) and use American spelling throughout. (!559)
- PdfDistributionPlot and BidirectionalBarChart select datasets by name through draw(datasets=...), with the standard up-front validation. (!556)
- The MultiData plot family selects datasets through datasets-named options (General1DPlot and HistogramPlot draw(datasets=...), TwoPanel datasets_upper/lower, configure_stats(datasets=...)), with unknown names rejected up front. (!555)
- The plotting docstrings cross-reference the design notes as documentation links and render cleanly in the Sphinx build. (!554)
- UpperLimit2DPlot, UpperLimit3DPlot and TestStatisticDistributionPlot no longer draw an analysis label by default. (!553)
- draw_analysis_label takes collab in place of colab and no longer assumes a default collaboration or status. (!553)
- The plotting docstrings are trimmed to user-facing reference prose, with missing docstrings added on the major public draw surfaces. (!552)
- PdfDistributionPlot's blind-segment and comparison reference lines are styled through the styles surface, its draw gains a legend_order option, and the blind_linestyle and ratio_line_styles config entries are removed. (!551)
- Axis limits and legend borders route through the shared framework mechanisms in the limit and distribution plots. (!547)
- UpperLimit2DPlot's data takes a single DataFrame or a mapping of named datasets, selected and styled by name through draw(datasets=...). (!546)
- UpperLimit2DPlot's constraint_options config entry is renamed interval_options, and draw_constraint to draw_intervals, matching the interval vocabulary of the annotation surface. (!546)
- UpperLimit2DPlot reads the scan-parameter values from a data column named per draw — draw(column, ...) — replacing the index-based default. (!546)
- Named datasets resolve through one shared framework surface: validated name atoms, a get_dataset accessor, and the datasets= selection; UpperLimitBenchmarkPlot's get_target_df is renamed get_dataset. (!545)
- Plot config options merge deeply at construction, so overriding one key of a dict-valued option keeps the class defaults for the rest. (!542)
- Likelihood1DPlot's level-interval placement is the level_interval config entry and its text templates are label-map entries, with the decimal precision part of the template. (!542)
- UpperLimit2DPlot's allowed-range annotations bake the decimal precision into the interval and length label templates; the constraint_options decimal_place option is removed. (!542)
- CorrelationPlot's colorbar-axes geometry is an axis_divider styles entry rather than the cax_kwargs config option. (!542)
- MultiPanel1DPlot validates the length of every per-panel argument including logys, and TwoAxis1DPlot rejects duplicated or both-axes target assignments before drawing. (!542)
- The remaining hard-coded labels and artist options are declared on their proper surfaces, with the label templates in the standard placeholder grammar. (!540)
- Every plot class accepts the standard constructor options exactly where it consumes them. (!539)
- UpperLimitBenchmarkPlot's data takes a mapping of named datasets, styled by their keys and selected with draw's datasets option. (!537)
- UpperLimitBenchmarkPlot honors the draw_legend config option instead of always drawing the legend. (!537)
- ScoreDistributionPlot's constructor takes the standard color_map, color_cycle, label_map, styles_map, config_map, template and verbosity options. (!530)
- ScoreDistributionPlot's plot_options is optional (each sample forms its own group without it), with every group's options validated up front. (!530)
- ScoreDistributionPlot's group format key is plot_format (was type), parsed against the standard hist and errorbar formats with its default in config['plot_format']. (!530)
- ScoreDistributionPlot resolves group colors, labels and artist styles through the framework maps and draws a legend for every group by name, where unlabeled groups previously rendered none. (!530)
- ScoreDistributionPlot's score-boundary styling moves from the boundary_style config entry to the boundary styles entry, and a step-filled histogram's legend swatch is its filled box instead of a line in the patch edge color. (!530)
- UpperLimit3DPlot's constructor takes the standard styles_map, config_map, template and verbosity options. (!529)
- UpperLimit3DPlot's SM-line and highlight appearance is styled through the sm_line and highlight.plot styles entries, and a secondary dataset's lines are styleable through its domain. (!529)
- UpperLimit3DPlot.add_highlight registers named point artists matching UpperLimit2DPlot's. (!529)
- UpperLimit3DPlot.draw requires the x and y column names and draws no axis label when xlabel or ylabel is omitted. (!529)
- PdfDistributionPlot's constructor takes the standard color_map, styles_map, config_map, template and verbosity options. (!528)
- VariableDistributionPlot resolves each target's artist styles through the styles system, so a styles_map scope and the color and label maps reach them, and its constructor takes the standard config_map and figure_index options. (!527)
- The plotting color-resolution design note states which surface owns a color (color_map for designated objects, styles for an artist's own default) and covers how a colormap resolves for a field artist. (!526)
- General2DPlot's constructor takes the standard color_cycle_map, config_map, figure_index and verbosity options, and a color_cycle_map entry replaces the colormap of the fields it addresses, keyed by artist, by target, or by both. (!524)
- General2DPlot.draw takes contour label positions as clabel_loc and the label format in the clabel styles entry; the ax argument is removed. (!524)
- Colormaps resolve by object and domain as colors do, with color_cycle_map entries keyed '<domain>.<object>' and color_cycle as the plot default. (!523)
- A panel's color cycle is keyed '<panel>.axis' in color_cycle_map, the axis being the object the colormap belongs to, where a bare '<panel>' key was read before. (!523)
- Every plot class takes its data as data, replacing the data_map, collective_data, data_source, result and sec_result constructor arguments. (!522)
- Plots load their data through a shared load_data method, replacing the per-class load and set_data methods; data may be omitted and loaded later. (!522)
- TwoPanel1DPlot rebuilds on the standard constructor and styles surfaces, its panels drawing on the multirow frame under the upper and lower domains. (!519)
- TomographyPlot resolves its colors, styles and legend through the framework surfaces and validates its input; the inert color_cycle option is removed. (!518)
- SamplePurityPlot is renamed StackedBarChart and rebuilt on the styles and map surfaces under a category/sample grammar; degenerate rows are refused with a clear error. (!517)
- Embedding2DPlot renders its legend from the registry keyed by validated class names, and its constructor gains the template option. (!516)
- DataModelingPlot exposes color_map and color_cycle_map and resolves per-target plot and error formats through the config-map scope cascade. (!515)
- BidirectionalBarChart rebuilds on the framework maps under a <dataset>.<direction> grammar with a merge_legend config option and validated input; its color_cycle option and CONFIG style dicts are retired. (!514)
- BumpHunt1DPlot rebuilds on the modern resolution surfaces with a refreshed palette and one panel-role grammar. (!511)
- Rename BumpHunt1DPlot's sigline config option to significance_ref, the sig label key to significance, and draw's show_sig, ylim_sig and ypad_sig options to show_significance, ylim_significance and ypad_significance. (!511)
- Retire BumpHunt1DPlot's comp.hist styles key in favor of significance.data.hist. (!511)
- NPRankingPlot.plot returns the per-page (pull, impact) axes and detaches saved pages from the pyplot registry, so batch output no longer accumulates open figures. (!510)
- format_aligned_dict wraps values through wrap_text; wrapped lines no longer carry trailing spaces. (!505)
- The lxplus setup script defaults to the LCG 107 release (ROOT 6.34), from LCG 105c. (!502)
- NPRankingPlot rebuilds on the AbstractPlot framework with the standard options and 'default'/'trex' template configurations (!500); plot() saves the formats named by its formats option, one combined PDF by default. (!501)
- The XML workspace combiner and modifier accept any supported serialized config format through a generic parse_config_file. (!498)
- Order UpperLimit1DPlot's default legend by the canonical LEGEND_ORDER; the draw's columns argument now only selects what to draw, with legend_order setting the order. (!480)
- Rename UpperLimitBenchmarkPlot's DATA_KEYS class attribute to LEGEND_ORDER; rendering is unchanged. (!479)
- Match UpperLimitBenchmarkPlot datasets by benchmark name rather than by position. (!472)
- Default UpperLimitBenchmarkPlot x-axis tick labels to the benchmark names. (!472)
- Accept per-dataset dicts for UpperLimitBenchmarkPlot.draw's data_keys and scale_theory. (!472)
- Scope an UpperLimitBenchmarkPlot's primary dataset as 'primary' once an alternative dataset is drawn; rendering is unchanged. (!471)
- Key UpperLimitBenchmarkPlot dataset-wide overrides by '<dataset>.*.<key>', sharing one grammar with per-benchmark overrides. (!471)
- Draw UpperLimitBenchmarkPlot's expected and observed limits as per-benchmark markers instead of one spanning errorbar. (!470)
- Read UpperLimitBenchmarkPlot theory parameters from data columns named by theory_columns instead of a MultiIndex. (!464)
- Declare the limit-table column layout once, in quickstats.plots.limit_schema. (!463)
- Choose UpperLimitBenchmarkPlot limit objects with one data_keys option; each sigma band is its own key. (!461)
- Derive an artist's registry name from its label by sanitising the domain-grammar characters. (!449)
- Order the plot domain cascade by scope specificity, so an exact scope beats a wildcard. (!447)
- Reject the domain separator and wildcard characters in naming atoms. (!447)
- Scope UpperLimit2DPlot's two datasets as 'primary' and 'secondary', replacing 'overlaid' / 'extra_data_<N>'; rendering is unchanged. (!446)
- Key UpperLimit1DPlot's color and label maps by the target itself, retiring the 'artist.' and 'legend.' prefixes; the value-column headers move to 'header.<column>' keys and the sigma bands take a facecolor. (!445)
- Unify the legend polygon options on polygon_legend_border (replacing fill_polygon_border and box_legend_border) and polygon_legend_handle (replacing box_legend_handle), applied centrally; rendering is unchanged. (!438)
- Rework ForestPlot's zero-configuration defaults (figure height, y-padding, legend, per-series band colors); ypad and the new config options restore the previous look. (!436)
- Rebuild ForestPlot on a series grammar with multiple values per row and a series_map option, replacing draw(nominal_column=, error_columns=). (!434)
- Allow get_target_styles to forward per-draw values to label resolution. (!433)
- Validate dotted-domain component names through a naming-atom ledger. (!433)
- Cascade get_target_config through the dotted suffixes of its target. (!433)
- Cascade label, color and styles lookups through every dotted suffix of the target. (!431)
- Resolve TestStatisticDistributionPlot's artists through the styles system; draw_distribution's color argument becomes a target. (!428)
- Replace TestStatisticDistributionPlot's teststat_str, sec_teststat_str, annotate_str and sec_annotate_str arguments with label_map entries. (!428)
- Assemble TestStatisticDistributionPlot's legends by target name through the shared handle registry. (!428)
- Resolve a General1DPlot error band from its own '<target>.error' sub-domain. (!425)
- Order UpperLimit2DPlot legend entries by insertion. (!420)
- Resolve every UpperLimit2DPlot artist through the styles system. (!419)
- Move UpperLimit2DPlot's theory-curve label to the 'curve' key, add a 'highlight' key, and rename draw_single_data's styles_domain to fill_domain. (!419)
- Reset the legend registry at the start of every draw, and raise on a duplicate legend key unless overwrite=True. (!418)
- Central plot artists take their styles domain from their registered name and resolve labels at draw time. (!418)
- Rename the first parameter of AbstractPlot.get_target_config from key to name. (!418)
- Express UpperLimitBenchmarkPlot per-element styling through the canonical styles system; default rendering is unchanged. (!417)
- Register each UpperLimitBenchmarkPlot benchmark row's sigma bands under a per-row legend domain. (!417)
- Conform CorrelationPlot to the styles-first design, with a refreshed default heatmap. (!413)
- Replace the np_correlation CLI's --plot_style preset option with --cmap. (!413)
- Rework the TestStatisticDistributionPlot legend: paired quantile entries, merged comparison quantile lines, legends inside the axes. (!411)
- Move the TestStatisticDistributionPlot fit-statistics annotation into the right margin. (!411)
- Adopt a refreshed TestStatisticDistributionPlot color palette. (!411)
- Draw every HypoTestInverterPlot line target as an errorbar on a refreshed palette; only the filled sigma bands are boxed in the legend. (!410)
- Resolve limit- and hypothesis-test-plot colors through the canonical color_map, replacing the color_pallete options. (!407)
- Compute PValueToys' p-value and significance through the quickstats.maths.statistics helpers, numerically identical. (!403)
- Iterate NamedRanges as bare Range objects; to_dict() drops its orient argument and always returns {name: Range}. (!380)
- Derive the version from git tags via setuptools_scm. (!363)
- Migrate packaging from setup.py to pyproject.toml (PEP 621); the quickstats CLI installs via a console entry point. (!358)

### Removed

- `get_tree_names` moved from `quickstats.utils.root_utils` to `TFile.get_tree_names` in `quickstats.interface.root`. (!816)
- VersionInfo and BaseVersion are removed from quickstats.core.versions, and Version drops to_tuple, cast, prerelease and build in favor of release, pre, post, dev and local. (!810)
- The quickstats.concurrent.runners module is removed; no release could import it, and its BaseRunner could not run a task. (!804)
- get_histogram_bins from quickstats.maths.histograms and quickstats.maths.statistics, replaced by get_histogram_bin_edges in quickstats.maths.histograms. (!772)
- set_verbosity from quickstats.core.methods, a duplicate of quickstats.set_verbosity. (!764)
- Parameter from quickstats.core, which raised AttributeError on construction. (!759)
- The quickstats.core.objects module, which nothing in the package imported. (!759)
- create_registry_metaclass from quickstats.core.registries, replaced by subclassing RegistryMeta. (!759)
- Array1D from quickstats.core.typing, replaced by is_array_1d. (!756)
- The subscripted form ArrayLike[...], which type checkers did not read. (!756)
- UpperLimit3DPlot.resolve_fill_styles, replaced by get_target_styles('fill', '<dataset>.<band>'). (!727)
- VariableDistributionPlot.resolve_legend_order, which had no caller. (!725)
- HistogramPlot.resolve_comparison_options and VariableDistributionPlot.resolve_comparison_options; draw reads the panel through ComparisonOptions.parse with the class's get_comparison_defaults. (!684, !685)
- The colors attribute of PdfDistributionPlot, replaced by get_drawn_color, which reads a dataset's drawn color off its legend handle. (!681)
- The dedicated x grid (xerr) of ErrorBand and AbstractPlot.add_errorband, which had no caller. (!675)
- select_binned_data from quickstats.maths.histograms and quickstats.maths.statistics, unused; Graph1D.take selects points with their errors. (!673)
- get_histogram_mask and HistoMaskType from quickstats.maths.histograms and quickstats.maths.statistics, replaced by get_mask and MaskCondition in quickstats.maths.masking. (!666)
- The blind.plot and blind.bar styles entries and the <dataset>.blind label of PdfDistributionPlot, replaced by masked.plot, masked.bar and <dataset>.masked. (!659)
- The workspace argument of construct_categorized_pdf_dataset is removed; the weight variable comes from the dataset. (!641)
- The unused top_margin config option of UpperLimit1DPlot. (!617)
- The figscale argument of CorrelationPlot.draw; the cell_size config option sizes the matrix instead. (!610)
- The get_expected_CLs_data and get_observed_CL_data methods of HypoTestInverterPlot; HypoTestInverterData's expected_CLs_by_poi and observed_pvalues_by_poi provide the scan views. (!608)
- The draw_colormesh, draw_contour, draw_contourf and draw_scatter options of General2DPlot.draw, replaced by the elements option. (!607)
- The draw_colormesh, draw_contour, draw_contourf, draw_scatter and draw_bestfit options of Likelihood2DPlot.draw, replaced by an elements option taking a name, a sequence, or a per-dataset dictionary. (!603)
- The color, unc_color and label arguments of UpperLimitBenchmarkPlot.draw_theory_points; the styles and unc_styles dicts carry these settings. (!599)
- ForestPlot's per-series mapping of DataFrames; one DataFrame holds every series, each naming its own columns. (!594)
- ScoreDistributionPlot.draw's nbins argument and the resolve_plot_options method. (!586)
- TwoPanel1DPlot's legend_order_upper and legend_order_lower draw options; the legend_order option orders both panels. (!585)
- The sec_data option of TestStatisticDistributionPlot. (!571)
- DataModelingPlot's un-named single-histogram input and the [None] target spelling. (!568)
- NPRankingPlot's extract_pull_results and get_processed_data methods and draw's data and rank_start parameters. (!566)
- The analysis_label_options constructor option of the plot classes and the analysis-label parameter of the frame builders; the label is set through set_analysis_label. (!553)
- General2DPlot's config_map constructor option, which nothing in its chain consumed. (!551)
- UpperLimit2DPlot's add_data method, the additional_data constructor option, and the built-in primary/secondary dataset vocabulary with its hatch and color defaults. (!546)
- The unused per-dataset config parameter of UpperLimit2DPlot.add_data and draw_single_data. (!542)
- UpperLimit2DPlot's constraint *_fmt config templates; the annotation texts are label-map entries. (!540)
- The config_map option of the twelve classes where nothing reads per-target configuration; passing it there raises. (!539)
- UpperLimitBenchmarkPlot's add_alternative_data method, its per-dataset map arguments and the built-in primary/alt vocabulary; a second dataset is a mapping entry. (!537)
- UpperLimit1DPlot's unread curve_line_styles and curve_fill_styles config entries. (!531)
- UpperLimit3DPlot's unused curve_line_styles and curve_fill_styles config entries. (!529)
- The CollectiveDataPlot class, superseded by MultiDataPlot. (!521)
- BumpHunt1DPlot's color_cycle constructor option and its line_collection and line styles entries, superseded by the color map and the dedicated line domains. (!511)
- The make_multiline_text and insert_breaks_preserving_words utilities, unified into wrap_text. (!505)
- NPRankingPlot's module-level style surface and per-call analysis-label arguments, superseded by the framework template and set_analysis_label. (!501)
- NPRankingPlot's version option and the version-1 pull-result format, including the run_pulls plot_pulls --version flag. (!501)
- The format-specific parse_config_json and parse_config_yaml methods of the XML workspace combiner and modifier, superseded by parse_config_file. (!498)
- The json_load and load_json_or_yaml_file helpers in quickstats.utils.common_utils; use json.load or load_data_file. (!497)
- The positional iloc and shade_index options on UpperLimitBenchmarkPlot.draw, superseded by benchmarks and shaded_benchmarks. (!472)
- The alt_draw_options argument on UpperLimitBenchmarkPlot.draw; use datasets and per-dataset option dicts. (!472)
- UpperLimitBenchmarkPlot's bespoke add_hline override and draw_hlines; reference lines go through the framework artist registry. (!472)
- The error-bar artist and its elinestyle option for UpperLimitBenchmarkPlot limits, now plain markers. (!470)
- Reading UpperLimitBenchmarkPlot theory parameters from the index; move them into columns named in theory_columns. (!464)
- The draw_expected, draw_observed and draw_errorband arguments of UpperLimitBenchmarkPlot.draw, superseded by data_keys. (!461)
- The draw_hatch argument of UpperLimit2DPlot.draw; band hatching is a styles default. (!446)
- Support for more than two UpperLimit2DPlot datasets; a second add_data now raises. (!446)
- ForestPlot's pre-series interface, superseded by the series grammar. (!434)
- UpperLimit2DPlot's hatch, alpha and per-artist style CONFIG keys and their add_data(config=...) overrides; use the styles surface. (!419)
- The styles_domain field of quickstats.plots.artists.LazyArtist; the registered name is the domain. (!418)
- UpperLimitBenchmarkPlot's custom_styles argument and CUSTOM_STYLES class attributes; use styles / styles_map. (!417)
- CorrelationPlot's draw_style / parse_style methods and STYLE_PRESETS, and its draw() tick-label and grid-line arguments; use the matshow, values, xticklabel, yticklabel and gridline styles entries. (!413)
- The color_pallete-based color interface (options and class attributes) and UpperLimit3DPlot's dead observed_marker draw argument; use color_map. (!407)
- The draw_legend argument of General2DPlot.draw; use the draw_legend config option. (!406)
- The leg_loc / sec_leg_loc arguments of TestStatisticDistributionPlot.draw; use the legend styles entries. (!406)
- The xticklabel_rotation config of BidirectionalBarChart and UpperLimit3DPlot's band hatch and alpha config options; use the styles entries. (!406)
- MultiRange.to_list(); use intervals(), astuples() or ranges(). (!380)
- Support for Python 3.9; the minimum supported version is Python 3.10. (!364)

### Fixed

- `likelihood_scan` writes unconditional results to `*_uncond.json` again. Scans regenerate older extensionless records on first use. `--cache-ws` writes separate ROOT files and reruns points whose requested workspace is missing. (!836)
- On native Windows, `likelihood_scan` finds PyROOT and loads the workspace DLLs before starting parallel fits. (!835)
- `logy=True` with a comparison panel puts the main panel alone on a log scale instead of failing to draw. (!833)
- Likelihood fits and scans avoid growing Cling buffers when reading parameters and checking for optional CMS classes. (!832)
- `likelihood_scan` and other logged fits restore ROOT output without compiling a new function after every log. (!831)
- `variable_collection_to_dataframe` no longer retains temporary `RooArgSet` and `RooArgList` inputs, including the parameter sets used by `likelihood_fit`. (!830)
- `RooAbsPdf.get_bin_values` and `RooDataSet.to_RooDataHist` no longer register a new named binning on the input observables for each call with explicit edges or bin counts. (!828)
- `XMLWSCombiner` keeps snapshot members alive during workspace combination and releases temporary sets and variables after use, including when reloading cached workspaces. (!826)
- `RooAbsPdf` and the chi-squared estimators release temporary observable sets, integrals and plot frames after evaluation. (!824)
- `RooDataSet.from_RooDataHist` and `RooDataSet.to_RooDataHist` release temporary objects and discarded results after conversion. (!823)
- `ExtendedModel.generate_asimov` releases temporary observable sets, and `generate_toys` releases discarded datasets while keeping imported copies available. (!821)
- `WSBuilder` releases temporary variable sets and dataset copies and preserves bin weights when `GenHistData` is enabled. (!820)
- `ExtendedModel.pair_constraints` and `NuisanceParameterRankingRunner` release temporary constraint and nuisance selections. (!819)
- `ExtendedMinimizer` and `likelihood_scan --cache-ws` release temporary parameter sets and fit snapshots. (!818)
- `ExtendedMinimizer` releases parameter range snapshots and discrete fit selections after use. (!817)
- `ExtendedModel.load_ws`, workspace combination and external XML model reads release loaded workspaces when their last user is gone. (!816)
- Tree discovery and `root_to_dict` skip unrelated objects in ROOT files, including large workspaces. (!816)
- `likelihood_scan --cache-ws`, workspace builders and snapshot operations release their temporary workspaces on ROOT 6.34. (!815)
- `modify_ws` keeps renamed variables alive while copying snapshot values and importing argument sets. (!815)
- `toy_limit` keeps the toy distributions alive through each merge and releases the temporary result afterward, preventing a crash on ROOT 6.40. (!814)
- Repeated fits in one process release each file-backed workspace after its last use. ExtendedModel filters components by class in C++ to speed up PDF tagging. (!811)
- TH2.GetBinContentArray and TH3.GetBinContentArray in quickstats.interface.root return the bin contents in the requested dtype instead of the histogram's storage type. (!808)
- The TH1, TH2 and TH3 wrappers read bin centers, widths and low edges as double, so the axis values of an integer histogram are no longer truncated. (!808)
- The NLL returned by ExtendedMinimizer.create_nll keeps the PDF's workspace alive so evaluating it after releasing the minimizer no longer crashes ROOT. (!813)
- BumpHunt1D scans with use_sideband=True run and scale the reference to the data outside each scan window, as pyBumpHunter does. (!807)
- BumpHunt1D no longer reports a shifted bump location when scan_step is greater than 1 or the reference histogram starts with empty bins. (!807)
- ResponseFunction exports to HS3 JSON under the type "response" and reads its exported parameter lists back, so a workspace exported with it imports again. (!806)
- WSComparer.from_json and from_excel restore the right-hand side of each comparison, so a loaded comparison can be processed again. (!805)
- is_null_ptr in quickstats.interface.cppyy detects null pointers returned by ROOT, so ExtendedModel loads a model config without nuisance-parameter or global-observable sets as empty sets. (!803)
- Functions that raised NameError from a misspelled or unimported name now run, among them ExtendedModel.generate_toys, RooDataSet.bin_dataset on unweighted datasets and pre-release Version comparisons. (!802)
- ConfigScheme.create in quickstats.core.configuration returns the loaded configuration instead of raising NameError. (!801)
- Misspelled words in CLI help, log and error messages, and docstrings across the package are corrected. (!800)
- ModelConfig.sanity_check in quickstats.interface.root spells "nuisance parameter" correctly in its error messages. (!799)
- switch_verbosity in quickstats.core lets an exception raised in its block propagate instead of printing it and continuing, so ExtendedModel.generate_asimov raises the error of a failed Asimov generation. (!798)
- RooAbsPdf.get_asimov_dataset in quickstats.interface.root, and ExtendedModel.generate_asimov which calls it, generate an Asimov dataset for a pdf that is not a RooSimultaneous instead of raising UnboundLocalError. (!797)
- RooDataSet.to_pandas in quickstats.interface.root returns the category labels of a dataset with categories instead of raising ValueError, and a RooDataSet keeps its category labels after the ROOT dataset it was built from is freed. (!796)
- RooDataSet.get_category_distributions in quickstats.interface.root and ExtendedModel.get_category_pdf_distributions raise ValueError when asked to merge an empty list of categories, where they returned None for every array. (!795)
- TH1.create_model in quickstats.interface.root, and the get_histo1d methods that use it, raise ValueError for a reversed or infinite bin range instead of building a histogram on that axis. (!794)
- Assigning the verbosity of a DefaultModel, such as BumpHunt1D, sets the logger to the new level instead of raising NameError. (!792)
- RDataFrame.from_files with several file groups no longer repeats every column of the first group under its tree name. (!791)
- TTree.parse_tree_filename, and the TChain and RDataFrame file specifications that use it, accept a file name ending in a `?#key=value` anchor instead of raising TypeError. (!790)
- TFile.get_tree_compression_summary without a tree name summarizes the file's main tree instead of raising AttributeError. (!789)
- TChain.add adds files to the chain, reading their trees under the chain's default_treename, instead of raising UnboundLocalError. (!788)
- The TTree wrapper accepts a ROOT.TTree instead of raising NameError, so DataModelling.fit and create_data_source take a ROOT tree. (!787)
- RooAbsData.create_histogram returns a TH2 or TH3 wrapper with the filled bin contents for two or three observables, instead of a TH1 wrapper of zeros. (!786)
- RooDataSet.to_RooDataHist and to_histogram1d in quickstats.interface.root accept bin edges as a tuple or a range, where they raised ValueError. (!784)
- The np_correlation command writes its correlation plot and JSON output again, where it raised AttributeError after the fit. (!783)
- RooAbsPdf.get_bin_values and to_histogram1d in quickstats.interface.root accept integer bin edges, where they raised TypeError. (!781)
- RooRealVar in quickstats.interface.root keeps each named range with its own name, where ranges not given in ascending order were swapped between names. (!780)
- RooFitResult.get_summary_text lists no statistics for a result whose statistics were never set, where it raised TypeError. (!779)
- RooFitResult.get_correlation_matrix_dataframe and get_covariance_matrix_dataframe return the matrix labeled with the floating parameter names, where they raised TypeError. (!778)
- RooFitResult in quickstats.interface.root accepts the dictionary its to_dict returns, and AnalyticModel in quickstats.concepts and its subclasses accept parameters as a dictionary, where both raised AttributeError. (!777)
- histogram and histogram2d in quickstats.maths.histograms and quickstats.maths.statistics raise an error for a bin_range that is not a (min, max) pair with the minimum at most the maximum, where with explicit bin edges they clipped the data to it. (!776)
- Histogram1D subtraction, and with it compare(mode='difference') and the difference panels of HistogramPlot and PdfDistributionPlot, adds the variances of the two histograms as ROOT's TH1::Add does, instead of taking Poisson errors of the difference. (!774)
- Adding two Histogram1D objects of which one has no errors no longer zeroes the other's errors in the masked bins. (!774)
- histogram in quickstats.maths.histograms, and Histogram1D.create, give each bin of a binned dataset its own sumw2 error when the bin centers are unsorted or some bins are missing. (!773)
- get_histogram_bin_edges in quickstats.maths.histograms works on NumPy 2, where get_histogram_bins raised BinError, and reads one-dimensional samples and sequences of coordinate arrays as np.histogramdd does. (!772)
- get_hist_comparison_data in quickstats.maths.statistics returns the difference for mode='difference', where it raised NameError. (!771)
- get_stacked_hist_data in quickstats.maths.statistics accepts unweighted samples with merge=False and None entries in weights, where it raised, and raises ValueError for a weights list whose length differs from x. (!770)
- Graph1D.take and Graph1D.band read a tuple selection as point indices, where they raised IndexError. (!769)
- is_integer in quickstats.maths.numerics returns False for NaN and infinities, where it raised ValueError or OverflowError. (!768)
- reorder_arrays in quickstats.maths.numerics sorts in descending order on NumPy 2, where it raised AttributeError, and orders integer, boolean and date keys correctly. (!767)
- enhanced_dataclass builds a class that has a decoder field and its own __post_init__, where construction raised RecursionError. (!763)
- Logger.context can be assigned, and calling the logger of a LoggingMixin logs under its context, where both raised AttributeError. (!762)
- ROOTVersion accepts a NumPy integer, where it raised ValueError. (!761)
- A rejected ManagedList.insert leaves the list unchanged at any index, where a negative or out-of-range index removed a neighbor or kept the rejected item. (!760)
- ManagedList releases the items of a deleted slice, where it raised AttributeError and kept them owned, and slice assignment raises a TypeError that names it as unsupported. (!760)
- ChoiceConstraint raises ValueError for a rejected value when its choices cannot be sorted together, where it raised TypeError. (!759)
- A RooProcessor config that opens with an include line keeps the actions of the included file, which TVirtualTree.merge dropped. (!758)
- NamedTreeNode with a union data type raises ValidationError for data of another type, where it raised AttributeError. (!758)
- TFile.list_files and resolve_paths expand a local wildcard, where they raised UnboundLocalError. (!757)
- merge_root_files with ignore_missing_columns=False merges every column, where it raised UnboundLocalError. (!757)
- get_gaus_response_variations reads a Gaussian response, where it raised ValueError. (!757)
- ExtendedModel.get_systematics_variations reports the variations of a Gaussian response, which came back empty. (!757)
- root2rdataset builds the dataset from the tree, where it raised TypeError. (!757)
- dataset_to_histogram with evaluate_error=False returns a histogram without errors, which it computed anyway. (!757)
- ParameterisedSignificance, run by quickstats significance_scan, completes its fits, where every point failed and the scan raised TypeError. (!755)
- ParameterisedAsymptoticCLs runs without a config, where it raised AttributeError. (!755)
- The parameterised scan runners leave gROOT as ROOT's current directory after a sequential run, where gDirectory was a null pointer. (!755)
- BumpHunt1D.bump_scan applies the reference weights of a single-channel scan, where it raised ValueError. (!754)
- BumpHunt1D.bump_scan with binned=True takes the bin edges from bins and scan_range, where it raised AttributeError. (!754)
- ExtendedModel attaches a model config that has no workspace to the loaded workspace and raises when the model config belongs to another workspace. (!753)
- XMLWSModifier and XMLWSCombiner run on ROOT 6.34 and later, where a formula reading a RooAddition or a channel with SimplifiedImport raised AttributeError. (!752)
- ExtensionDataFrame.select_values and reject_values select on the columns with axis='columns' or axis=1, where they raised AttributeError. (!746)
- NamedTreeNode.merge keeps a node's data where the other tree's data is unset, which it replaced with None under the default strategy. (!744)
- NamedTreeNode.update and the | operators with another tree keep the node's name, where they renamed it away from its key in the parent, and keep data that the other tree leaves unset. (!743)
- Text that add_text or the analysis label places at a data position stays there, its later parts and lines included, where it landed far off when the plot class set its axis range after drawing it. (!742)
- StackedHistogram.remove_errors removes the errors of the stack and its members, where it raised AttributeError, so HistogramPlot.draw(show_error=False) draws a stacked histogram. (!741)
- add_text and set_analysis_label accept an alias such as ha, va or size for a text property, which raised TypeError. (!739)
- Plot text draws in TeX Gyre Heros, the Helvetica clone that ROOT installs, so bold and italic text such as the ATLAS wordmark of the analysis label no longer draws in a regular face where Helvetica has only one, as on macOS. (!738)
- HypoTestInverterPlot, TestStatisticDistributionPlot, UpperLimit3DPlot and BidirectionalBarChart show an artist added with add_hline, add_point and the like in an x range taken from the data or a range left automatic by a None limit, where it fell outside the axes. (!734)
- Text from add_text and the analysis label keeps the bold, italic and plain parts of a line in order when right- or center-aligned or placed in data coordinates, where the parts overlapped. (!733)
- A per-dataset isolate_error_legend in the config_map of HistogramPlot and its subclasses gives that dataset's error its own legend entry or keeps it in the dataset's, where the legend dropped the error entry or repeated the dataset label. (!728)
- HistogramPlot and its subclasses apply a per-dataset error_on_top or combine_stacked_error from config_map, which they ignored. (!728)
- UpperLimit3DPlot.draw raises ValueError before opening a figure for a theory_grid of the wrong shape or data holding NaN values, checks that python -O skipped. (!727)
- A separate error entry of DataModelingPlot reads the same label_map keys as in HistogramPlot, '<dataset>.<member>.error' for a stack member, instead of the dataset's label. (!725)
- DataModelingPlot applies 'DATA.<member>' and 'MODEL.<member>' label_map and color_map entries to the members of a stacked dataset, and a 'DATA' or 'MODEL' inherit_color entry to the error decoration. (!725)
- The comparison panel of VariableDistributionPlot takes the color of a stack member drawn in an RGB color instead of the default color. (!725)
- DataModelingPlot applies a 'DATA.masked' or 'MODEL.masked' label_map entry to the masked part of every data or model target instead of ignoring it. (!723)
- HistogramPlot and VariableDistributionPlot leave the masked part out of the legend when its label is None instead of repeating the target's label. (!723)
- BumpHunt1DPlot leaves the masked part out of the legend when the data label is None instead of naming it after the target. (!723)
- A text key in the title, xlabel, ylabel, xticklabel or yticklabel styles entry no longer raises TypeError, and the text given to the draw applies. (!722)
- StackedBarChart fits its labels at its final y limits, which removes the strip of empty space below the bars. (!721)
- UpperLimitBenchmarkPlot keeps rotated tick labels inside the figure and applies the xticklabel styles to the labels of the comparison panel. (!721)
- Artists added through add_point, add_hline and similar methods enter the automatic axis range of General1DPlot, HistogramPlot and seven other plot classes, so one outside the data stays in view. (!720)
- StackedBarChart and UpperLimit1DPlot refuse an artist named after a drawn sample, category or row when it is added instead of at the next draw. (!719)
- NPRankingPlot no longer repeats the rank line of its analysis label on the page drawn after a failed draw. (!718)
- NPRankingPlot honors the xlabellinebreak and draw_grid config options and formats both of its axes by the xtick styles entry and its pull_axis and impact_axis scopes, which its direct label calls ignored. (!716)
- TestStatisticDistributionPlot wraps its axis labels under the xlabellinebreak and ylabellinebreak config options instead of ignoring them. (!716)
- The workspace builders no longer fail on macOS when raising the stack size limit, and log the stack size they obtained and why. (!714)
- Building workspaces, the XML workspace builders and combiner, and RooDataSet.from_RooDataHist work with ROOT 6.38 and later, where RooAbsData.split returns a vector of datasets instead of a TList. (!713)
- VariableDistributionPlot draws a stack with the inherit_color config option off instead of failing with a missing color. (!709)
- A member of a stacked dataset reads the inherit_color config option from its own entry, '<dataset>.<member>' or its bare name, before the dataset's, on HistogramPlot, DataModelingPlot and VariableDistributionPlot. (!709)
- HistogramPlot and DataModelingPlot draw each member's error decoration of a stacked dataset in that member's color and above it under the error_on_top config option, instead of in the color of the bar or fill_between styles entry, underneath. (!708)
- HistogramPlot with isolate_error_legend labels the error entry of each member of a stacked dataset by its '<dataset>.<member>.error' label_map entry, or by that key, instead of repeating the dataset's '<dataset>.error' label on every member. (!707)
- VariableDistributionPlot with the error_on_top config option off labels each dataset's legend entry by the dataset's label instead of its '<name>.error' label, which now appears only under isolate_error_legend. (!706)
- VariableDistributionPlot draws a stack under a color_map entry for the stack itself ('stacked_0'), coloring its combined error band and its masked parts by the entry while the members keep their own colors, instead of failing with matplotlib's one-color-per-dataset error. (!705)
- DataModelingPlot draws a StackedHistogram dataset, as data or as a model, one color and one legend entry per member instead of failing on the dataset's single color, and both it and HistogramPlot color a member by its '<dataset>.<member>' color_map entry before falling back to the cycle. (!704)
- HistogramPlot and VariableDistributionPlot label the members of a stacked dataset by their own names, or by a '<dataset>.<member>' label_map entry, instead of repeating the dataset label, and label a stack's masked part after the stack rather than after a list of its members' labels. (!703)
- Histogram1D.mask on an already masked histogram replaces the previous mask, where it zeroed the new bins in the raw content and left the visible content on the old mask. (!702)
- StackedHistogram.mask masks the stacked content and every member with the same mask instead of raising AttributeError, so HistogramPlot.draw(mask_condition=...) draws a stacked dataset. (!699)
- HistogramPlot and VariableDistributionPlot resolve masked styles for an errorbar draw only, so a masked.hist entry, which a histogram draw never uses, is no longer read. (!699)
- BumpHunt1DPlot draws the masked bins of a data histogram masked before it is passed in the masked.errorbar styles entry, with their own legend entry, instead of leaving them out with no entry able to reach them. (!698)
- The comparison panel of HistogramPlot, VariableDistributionPlot and DataModelingPlot draws a callable mode's reference line and centring at the value the mode gives for the reference compared with itself, and a panel mode left unset follows the mode its components share. (!697)
- Likelihood2DPlot draws the contour lines and fills of every scan of a comparison at the sigma levels, where the scans after the first took matplotlib's automatic levels. (!696)
- A colors styles entry on a scan after the first of a Likelihood2DPlot comparison draws its contours in those colors instead of crashing against the class colormap. (!696)
- ForestPlot honors a row-scoped error_artist config entry instead of drawing the band with the series-level setting. (!695)
- A label template that refers back to its own entry stops at the first cycle, so label_map={'a': 'self%(a)s'} resolves to 'self' instead of 'selfself'. (!694)
- Likelihood2DPlot applies a color_cycle_map entry naming a dataset, or its drawing position, to every dataset of a comparison rather than only the first. (!693)
- TH1.rebin no longer deletes the histograms it builds, which freed the temporary twice and crashed the interpreter on ROOT 6.40. (!688)
- enhanced_dataclass runs the field validation once per instance, after the whole __post_init__ chain, so a subclass hook can normalize its fields after super().__post_init__(). (!686)
- super() works in the methods of a slots=True enhanced_dataclass. (!686)
- A statistic line on a General1DPlot dataset that carries an error decoration no longer fails on the paired legend handle. (!677)
- PdfDistributionPlot no longer warns about an unresolved label placeholder when drawing a masked dataset. (!662)
- Histogram1D division propagates the ratio error with the square of the denominator, not its fourth power; the error bars of every ratio comparison panel were too small by the square of the reference content. (!660)
- HistogramPlot.draw(divide_bin_width=True) labels the y axis per unit of the observable, such as Events / GeV, instead of failing to format the default label. (!657)
- Dividing a histogram by bin width no longer fails on the per-bin norm factor, in histogram, histogram2d and VariableDistributionPlot.draw(divide_bin_width=True). (!657)
- PdfDistributionPlot.draw(plot_type='hist') honors blind_range, drawing the blinded bins as their own bars and legend entry like the line path. (!657)
- PdfDistributionPlot.draw accepts the documented list form of comparison_options, read as the panel's components. (!657)
- RooAbsData.create_histogram no longer segfaults on ROOT 6.40, which crashed PdfDistributionPlot.from_roofit_data. (!657)
- A subclass drawing through the inherited AbstractPlot.draw honors the draw_legend config option. (!656)
- ForestPlot refuses a negative row_pad instead of drawing an inverted y axis. (!654)
- ForestPlot and NPRankingPlot refuse a row_label_max_width outside 0 to 1 and a min_axes_width that is not positive when they autosize the row labels. (!654)
- TomographyPlot refuses a non-finite value in a column it draws, naming the column and the row, instead of failing inside matplotlib. (!654)
- HypoTestData.from_result refuses a result that stores no null or no alternative test-statistic distribution instead of dereferencing a null pointer. (!654)
- HypoTestInverterData refuses a repeated scanned parameter value, which its per-value views silently dropped. (!654)
- UpperLimit1DPlot.reset_reference_limits releases the names it registered, so a later draw can give one to a row of that name. (!653)
- UpperLimit2DPlot names the scan-parameter column and its non-numeric values when the scan values cannot be read as numbers. (!653)
- UpperLimitBenchmarkPlot warns about the comparison rows its reference dataset does not carry and leaves them out of the panel. (!653)
- A pair of padding fractions summing to 1 or more in set_axis_range is refused with a message naming the argument instead of inverting the axis limits. (!652)
- The vertical statistical annotations of General1DPlot (AverageLineV, StdBandV) are computed from the x column they measure instead of the y column. (!651)
- TwoAxis1DPlot registers each column's statistical annotations under that column, so annotating more than one column no longer fails with a duplicate legend entry. (!651)
- TwoAxis1DPlot draws the shared x-axis label once, on the axes owning the x axis, instead of a second copy off the canvas. (!651)
- RooAbsPdf.get_distribution_1d bins through RooRealVar.parse_binning, which now returns the variable's own default binning when no range or bin count is given and keeps the nominal bin width over a sub-range. (!639)
- Named records in TestStatisticDistributionPlot have distinct default legend labels. (!634)
- Formatting scientific-notation offset labels no longer changes label padding or applies tight layout to whichever pyplot figure happens to be current. (!633)
- The RooSimultaneous returned by construct_categorized_pdf_dataset no longer references a garbage-collected category, which crashed any use of the pdf after return. (!632)
- The parameter summary of ExtendedModel works under numpy 2.0+, which removed np.in1d. (!629)
- Deleting a NamedTreeNode entry clears only that value, preserving data-bearing descendants under the same path. (!620)
- HypoTestInverterPlot no longer legends expected bands whose quantiles are all NaN, as a result without stored toys produces; it draws the observed curves and warns instead. (!608)
- A styles color no longer overrides the mapped bestfit color in Likelihood2DPlot; recoloring goes through color_map. (!599)
- ForestPlot draws the data replaced through load_data, instead of the frame the plot was built with. (!596)
- BumpHunt1DPlot's draw honors the draw_legend config option, which it previously ignored. (!593)
- BumpHunt1DPlot can label its significance panel with a legend of its own, off by default and turned on with the significance.draw_legend config option. (!593)
- Wildcard color_map entries apply to Likelihood2DPlot contour levels. (!592)
- MultiPanel1DPlot writes the x-axis label under the last panel instead of every panel. (!584)
- A one-sided error-column specification in BidirectionalBarChart raises an error naming the missing column instead of silently drawing no errors. (!579)
- Rotated x-axis labels on BidirectionalBarChart no longer run off the bottom of the figure. (!579)
- Plot artist numeric options accept any real number where a float was required, so numpy integer and float32 scalar values no longer fail validation. (!578)
- The axis-label line-break config wraps at word boundaries and preserves authored line breaks instead of splitting mid-word. (!577)
- Long row labels and value texts on ForestPlot no longer run off the figure. (!576)
- A combined stacked error band without an explicit color inherits the stack's color instead of falling to the base gray. (!564)
- ScoreDistributionPlot normalizes unweighted histograms to unit area as documented. (!558)
- An unknown name in VariableDistributionPlot's explicit dataset selection or in PdfDistributionPlot's comparison options is rejected up front with the standard diagnostic instead of failing mid-draw. (!556)
- Statistical annotations configured with the default selection now draw for dict-form data; each dataset gets its own configuration copy. (!555)
- Two shared-state mutations: HistogramPlot.draw_errorbar no longer writes per-call overrides into the live styles store, and ratio_frame no longer mutates the caller's gridspec styles. (!551)
- Legend labels for error bands, masked regions, blind segments and correlation-plot labels resolve through the framework label cascade, so templates fill, wildcard entries match, and isolated entries are reachable. (!550)
- A user styles entry sharing a key with a draw site's derived value merges instead of raising a duplicate-keyword TypeError. (!548)
- Axis labels default to None (draw none) across the remaining plot classes, and ScoreDistributionPlot no longer crashes on ylabel=None. (!547)
- Dict-form plot data must hold at least one dataset: an empty mapping is refused at intake across the plot classes instead of constructing a plot that can never draw. (!544)
- Likelihood2DPlot: the bestfit search ignores NaN grid points instead of reporting one as the minimum, and NaN-region shading works for named targets. (!542)
- UpperLimit2DPlot: a partial constraint_options config override keeps the remaining defaults instead of crashing on the missing keys. (!542)
- ForestPlot: a series without uncertainties annotates the bare value instead of a dangling plus-minus. (!542)
- Legend entries that never rendered in General1DPlot, MultiPanel1DPlot and TwoAxis1DPlot. (!538)
- Draw paths that mutated caller or instance state in General1DPlot, Likelihood1DPlot, UpperLimitBenchmarkPlot and ForestPlot. (!535)
- Crashes on degenerate inputs in the likelihood, limit and multi-panel classes. (!534)
- User style overrides silently ignored at six classes' draw sites. (!533)
- Duplicate-kwarg TypeErrors on user style entries at five draw sites. (!532)
- ScoreDistributionPlot's errorbar groups honor weight_name, taking central values from the weighted histogram with sum-of-weights-squared errors, where weights were silently ignored. (!530)
- UpperLimit3DPlot draws with a user zorder in the SM-line styles or a user label in the highlight styles, both of which raised, and the excluded region no longer replaces the 2-sigma band's legend handle. (!529)
- PdfDistributionPlot draws the shade error format and a bar whose width or alignment comes from the styles, both of which raised, and refuses an unknown plot_type with a clear error. (!528)
- A VariableDistributionPlot target that takes its color from color_map or its own styles no longer consumes a color from the cycle, which shifted the colors of the targets drawn after it. (!527)
- A VariableDistributionPlot comparison component keeps its own mode instead of being overwritten by the top-level default, and a component missing its target or reference raises a clear error. (!527)
- General2DPlot applies the color_map, label_map and styles_map it accepts, and lets the contour_levels, clabel_loc and logz draw arguments override the styles values they duplicate. (!524)
- General2DPlot raises a clear error for a lone zmin/zmax, an unknown colorbar target, or collinear interpolation input. (!524)
- BidirectionalBarChart raises a clear error when two datasets share no categories, instead of crashing with an IndexError; partial style overrides merge instead of crashing or stripping the remaining options. (!514)
- HistogramPlot draws a single unnamed histogram and stacked histograms without user-supplied colors, instead of crashing. (!513)
- Comparison panels accept the plot formats the draw path supports, so DataModelingPlot's binned comparison (declared as a histogram) draws instead of being rejected by the errorbar-only validation. (!513)
- TwoPanel1DPlot draws the same target in both panels with panel-scoped legend entries, defaults omitted targets to all, and accepts a single-DataFrame input. (!513)
- UpperLimit3DPlot's documented fill style channels (band, dataset and dataset-band) land on the drawn bands, and an overlay draw distinguishes its two datasets with the declared hatches. (!513)
- Type validation follows the PEP 484 numeric tower, so the add_point / add_vline / add_hline plot conveniences (and every float-typed artist field) accept Python ints. (!512)
- ratio_frame no longer crashes on its default styles. (!512)
- Building a plot frame no longer mutates the instance styles, so a two-panel draw followed by a single-panel draw on one instance works. (!512)
- The figure_index plot option draws into the requested figure slot instead of being ignored and leaking an empty figure per draw. (!512)
- An invalid axis or tick style value raises instead of being downgraded to a warning with the whole tick formatting silently skipped. (!512)
- BumpHunt1DPlot draws the title and honors the show_error and show_bump options, which were accepted and ignored. (!511)
- BumpHunt1DPlot's logy option applies to the main panel only, so drawing the significance panel with a logarithmic main axis no longer crashes or clips the negative bins. (!511)
- NPRankingPlot rejects a spacing at or above the row height with a clear error, instead of silently drawing inverted impact bars. (!509)
- NPRankingPlot draws correctly with a non-unit row height: the row grid, padding region, sigma bands and row shading all scale with the height option instead of crashing. (!507)
- NPRankingPlot's relative impact mode raises a clear error when the fitted POI value is zero or missing, instead of drawing infinite bar widths. (!507)
- An empty NPRankingPlot ranking no longer logs a saved-file message for a file that is never written. (!507)
- Exact (non-wildcard) parameter filters on string-valued attributes select by string equality instead of crashing on the numeric conversion. (!506)
- ParamParser.get_filename_regex raises a clear error for an unknown filename signature instead of building a regex containing the literal 'None'. (!506)
- Filename signatures are case-insensitive in both the filename regex and the attribute parser; a lowercase signature no longer crashes the parser construction. (!506)
- remove_neg_zero matches only literal negative zeros: the minus in subtractions like 'x-0.000' is kept, and the decimal point no longer matches any character. (!505)
- parse_format_str_with_regex honors the mode argument for single-string input. (!505)
- split_str with use_paranthesis no longer returns the string unsplit under the default maxsplit, which crashed comma-separated CLI parameter scans. (!503)
- ParamParser filename signatures match negative floating-point values, so a workspace named with a negative parameter is no longer silently skipped. (!503)
- UpperLimit3DPlot.draw raises a clear error when theory_grid or num_grid_points is missing, instead of crashing on NoneType. (!495)
- ErrorBand no longer crashes on an ambiguous-truth-value error when its xerr x-grid is given. (!492)
- Building a plot no longer clears the caller's current matplotlib figure. (!491)
- ForestPlot's default legend includes labeled framework artists, trailing the series entries. (!490)
- ForestPlot accepts an integer-indexed DataFrame. (!487)
- A failed ForestPlot.add_series no longer leaves a phantom name in the atom ledger. (!486)
- ForestPlot validates a group_labels text as a naming atom, so a dotted text cannot steal another group's color. (!485)
- ForestPlot's config_map honors per-marker row scopes for show_values and band_color_follows_series. (!484)
- ToyLimitCalculator.save() writes its JSON output instead of crashing. (!483)
- ToyLimitCalculator's -2 sigma expected limit reads the -2 quantile instead of the -1 sigma one. (!483)
- Embedding2DPlot no longer crashes with a duplicate-kwarg TypeError when a label_map is supplied. (!482)
- BumpHunt1DPlot's significance panel no longer crashes on the 'comp.hist' styles key or a user 'line' styles entry. (!481)
- Framework-registered artists render in the twelve plot classes whose draw() never called finalize(). (!477)
- UpperLimit3DPlot skips a contour level with no path instead of crashing when a theory surface misses a band edge. (!475)
- Scope matching orders by structure rather than character count, so an exact scope beats a same-depth wildcard. (!468)
- A caller's styles override a plot class's STYLES_MAP defaults. (!466)
- UpperLimitBenchmarkPlot refuses a benchmark named after a dataset or carrying the scope separator. (!465)
- UpperLimit1DPlot's COLUMN_MAP merges up the class hierarchy. (!462)
- Every UpperLimitBenchmarkPlot dataset is labeled in the legend. (!460)
- UpperLimit1DPlot refuses a row named after a column instead of mislabelling it. (!457)
- A naming atom is dropped when the thing it names is removed. (!456)
- UpperLimit2DPlot rejects a curve or highlight named after a limit line or a dataset scope. (!454)
- DataModelingPlot rejects a target named after one of its role words. (!453)
- Likelihood2DPlot rejects a target named after a contour artist. (!452)
- AbstractPlot.add_errorband no longer raises on its own default call. (!451)
- The misspelled color-type annotation on get_colors and get_next_color no longer raises for signature readers. (!451)
- Every plot resolver splits a dotted name the same way. (!450)
- An explicit artist name carrying the separator or wildcard is rejected; a label-derived one is sanitised. (!449)
- A target name carrying the separator or wildcard is rejected instead of resolving as a multi-part domain. (!448)
- User styles reach UpperLimit1DPlot without duplicate-kwarg TypeErrors; add_reference_limit's style arguments are independently optional. (!444)
- Configuring one NamedTreeNode no longer reconfigures every node in the process; copies inherit config and separator. (!441)
- The plot template's title styles outrank the axis labels. (!435)
- get_target_label rejects an empty label instead of silently hiding the entry; hide an entry with a '_'-prefixed label. (!429)
- The unlabelled-handle sentinel is matplotlib's '_nolegend_'. (!429)
- A color-mapped ErrorBand colors its band and line independently. (!424)
- Colors reach each artist's correct attribute: facecolor for a fill, c for a scatter, color otherwise. (!423)
- General1DPlot label precedence is label_map, then the styles label, then the target name. (!422)
- Registry artists resolve their color from color_map by registered name. (!421)
- UpperLimitBenchmarkPlot artist options resolve by copy-and-override, so user styles no longer raise duplicate-kwarg TypeErrors. (!417)
- AbstractPlot.reset_color_cycle works again. (!416)
- A continuous colormap such as 'jet' is accepted as color_cycle. (!416)
- PdfDistributionPlot.draw with plot_type 'hist' draws bars instead of raising. (!415)
- PdfDistributionPlot.draw renders degenerate inputs (empty sidebands, all-zero or symmetric yerr, single-point data) without IndexError. (!415)
- PdfDistributionPlot.draw no longer crashes on a blinded target without error data. (!414)
- One PlottingError definition across the plotting module, so catching it misses nothing. (!414)
- TwoAxis1DPlot.draw works again: shared styles and maps, a continued color cycle, one combined legend. (!412)
- Each TestStatisticDistributionPlot legend draws exactly once, so a semi-transparent frame no longer composites on itself. (!411)
- HypoTestInverterPlot keeps the configured median line width when the sigma bands are drawn. (!410)
- Error-band legend swatches draw the line over the band, keeping the curve visible on an opaque fill. (!408)
- UpperLimit3DPlot draws a secondary dataset with its own colors, and its expected/observed lines are stylable. (!407)
- TestStatisticDistributionPlot's quantile-line colors come from the color map. (!407)
- UpperLimit2DPlot.draw_curve no longer mutates the shared curve-style configuration or the caller's styles dict. (!406)
- UpperLimit3DPlot applies its band alpha and hatching when a secondary dataset is drawn. (!406)
- HypoTestInverterPlot draws its bands, expected line and legend border from the styles entries. (!406)
- TestStatisticDistributionPlot's legend placement and annotation alignment come from the class styles. (!406)
- ScoreDistributionPlot merges user styles into its draw calls instead of raising against hardcoded values. (!406)
- PdfDistributionPlot honors a user markersize in its errorbar styles. (!406)
- SamplePurityPlot works again, with the in-bar labels stylable via a purity_text styles entry. (!406)
- General2DPlot.draw(cmap=...) takes effect, and a colors entry in the contour styles drops the colormap instead of crashing. (!406)
- HistogramPlot consults color_map for target colors before the color cycle. (!406)
- BidirectionalBarChart.draw(xticklabel_rotation=...) takes effect. (!406)
- Likelihood2DPlot honors the bestfit color-map entry, the documented colormesh default, and user pcolormesh styles. (!406)
- Likelihood1DPlot's confidence-interval annotations honor user and per-domain annotate styles. (!406)
- BidirectionalBarChart is constructible again. (!405)
- Two Likelihood2DPlot crashes: NaN-region shading and draw(zmax=...). (!405)
- HistogramPlot.resolve_ylabel raises the intended PlottingError. (!405)
- UpperLimit3DPlot.draw(draw_sm_line=True) works, with overridable SM-line defaults. (!405)
- TestStatisticDistributionPlot's secondary legend draws at its own location. (!405)
- TwoPanel1DPlot no longer duplicates the figure title onto the lower panel. (!405)
- Likelihood1DPlot.draw forwards its title argument. (!405)
- NPRankingPlot.plot no longer rewrites the module style presets or the caller's style dict in place. (!405)
- PDF distribution and histogram extraction via RooAbsPdf.get_distribution_1d and get_histogram works again. (!404)
- WSComparer.save_excel applies the target_items filter and closes the Excel writer for pandas 2.0. (!404)
- Workspace combination validates constraint-PDF dependencies, and does so on modern ROOT. (!404)
- quickstats.analysis.systematics is importable again. (!403)
- ExtendedModel.get_category_pdf_distributions no longer raises NameError. (!403)
- Test-suite collection is restored; LegendEntry and PlottingError are importable from quickstats.plots. (!401)
- Exiting the freeze_var context manager no longer raises NameError or masks in-context exceptions. (!400)
- UpperLimit3DPlot.draw() works on matplotlib 3.10 and above. (!398)
- UpperLimitBenchmarkPlot.draw() works again, with colors and labels resolved from the maps. (!397)
- CollectiveDataPlot, HypoTestInverterPlot and TestStatisticDistributionPlot are constructible again; HypoTestInverterPlot's dead nsig constructor parameter is dropped. (!396)
- The XML workspace builders' DEBUG-verbosity print no longer raises NameError. (!394)
- UpperLimit2DPlot and UpperLimit3DPlot are constructible again, with labels rebuilt on label_map, replacing labels and labels_sec. (!393)
- PdfDistributionPlot combines the error band and data points into one legend entry under the fill format. (!392)
- UpperLimit3DPlot.return_points returns the contour pair for two open paths. (!391)
- UpperLimit2DPlot applies the configured band alphas when hatching is enabled. (!390)
- General2DPlot.draw applies the resolved per-target styles (shared normalization, colormap, contour options). (!389)
- ExtendedModel.as_dataframe works under modern PyROOT. (!388)
- AnalysisObject.set_parameters returns the modified parameters as annotated. (!387)
- RooProcessor.display(frame) displays the requested frame. (!386)
- The Neyman chi-squared uses a weighted histogram's bin errors as the per-bin variance. (!385)
- The enhanced-dataclass dump() no longer raises NameError for fields without a custom encoder. (!384)
- Indexing MultiRange or NamedRanges with arrays of positions works; str and bytes indices raise a clear TypeError. (!383)
- Workspace category decomposition parses string integer-index and range expressions. (!381)
- Runtime type validation accepts PEP 604 unions such as X | Y. (!377)
- Ctrl-C propagates through the ROOT and data-processing interfaces. (!375)
- Runtime type validation treats PEP 585 builtin generics and their typing aliases identically. (!372)
- A duplicated green key in the built-in series color scheme. (!369)
- RooFit object-map imports work under ROOT 6.40, fixing workspace building and the CLs-limit Asimov path. (!366)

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
- Tutorial notebooks for the 1D upper-limit plot and the piecewise-interpolation / data-modeling workflows. (!191, !193)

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
