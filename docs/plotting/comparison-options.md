# Comparison options

The distribution-plotting classes draw an optional comparison panel below
the main axes: `HistogramPlot`, `VariableDistributionPlot` (and its
`ScoreDistributionPlot` subclass), `DataModelingPlot`, `PdfDistributionPlot`
and `UpperLimitBenchmarkPlot` all take a `comparison_options` argument in
`draw` built from the same `'components'` grammar. Which keys each class
honours differs; the [option matrix](#option-matrix) below is the reference.

```python
comparison_options = {
    'components': [
        {'reference': 'mc', 'target': 'data'},
        {'reference': 'mc', 'target': 'fit', 'mode': 'difference'},
    ],
    'ylabel': 'Data / MC',
}
```

## Components

The `'components'` key holds the comparisons to draw on the shared panel:
one dict per component, or a single dict when there is only one. Each
component names what is compared and how it looks:

| key | meaning |
| --- | --- |
| `reference`, `target` | (required) the datasets compared; the panel shows the target against the reference |
| `mode` | `'ratio'` (target / reference, the default) or `'difference'` (target - reference), or, on every class but `UpperLimitBenchmarkPlot`, a callable `f(target, reference)` of the two `Histogram1D` objects returning the comparison histogram; the panel's reference line and default label follow the [top-level mode](#top-level-keys) |
| `plot_format`, `error_format` | how the component and its errors are drawn |
| `styles`, `error_styles` | artist options of the component and its error decoration |
| `show_error` | `False` draws the component without errors |
| `compare_keys`, `ignore_index` | `UpperLimitBenchmarkPlot` only, see the per-class notes |

A component takes its target's drawn color by default, so a panel is
readable without any configuration (`HistogramPlot`,
`VariableDistributionPlot` and `DataModelingPlot` expose this as the
`inherit_color` config option). Its formats come from the class's
comparison defaults (`config_map['comparison']`, or `'COMPARISON'` for
`DataModelingPlot`) and its styles from the base `errorbar` entry plus the
component's own; `PdfDistributionPlot` alone also inherits the target's plot
and error options.

## The options object

The panel is a dataclass of `quickstats.plots`: for the distribution
plots `DistributionComparisonOptions`, its components
`DistributionComparisonComponent` ones, whose fields are the keys above,
every one but `reference` and `target` unset by default:

```python
from quickstats.plots import DistributionComparisonComponent, DistributionComparisonOptions

options = DistributionComparisonOptions(
    components=[DistributionComparisonComponent(reference='data', target='fit'),
                DistributionComparisonComponent(reference='data', target='alt', mode='difference')],
    ylabel='Fit / Data')
```

`parse` reads the dict, the list or the object, turns mode and format
names into their enum members, and refuses a key that is not a field.
`UpperLimitBenchmarkPlot` reads `BenchmarkComparisonOptions` and
`BenchmarkComparisonComponent` the same way; their fields are the
benchmark keys of the [option matrix](#option-matrix). Both pairs build
on `ComparisonOptions` and `ComparisonComponent`, which hold what every
panel shares. Every class takes the object in `draw` as readily as the
dict.

## Top-level keys

Keys next to `'components'` apply to the whole panel: `mode` sets the
default mode for every component (`plot_format` and `error_format` do so
where the matrix allows), and the remaining keys decorate the panel —
`ylabel` (default `'Ratio'` or `'Difference'` by mode, none for a
callable), `ylim` and `ypad`, the padding fraction the panel is centred
on its reference value with (default 0.1). The panel's reference line and
default label follow its `mode`. Left unset, `mode` is the one every
component sets when they all set the same, else the class default
(`comparison_mode` on the distribution plots, `'ratio'` on
`UpperLimitBenchmarkPlot`): a lone `'difference'` component gets a
difference panel, components of different modes the default decoration.
The panel's axis labels and ticks style through
`comparison`-scoped styles entries, e.g.
`styles={'comparison.ylabel': {'fontsize': 12, 'color': 'gray'}}`.

## Option matrix

*yes* — the key takes effect;
*raises* — the draw fails with a `ValueError`; *not an option* — the key
is not a field of the class's options and is refused as unknown.

| key | `HistogramPlot` | `VariableDistributionPlot` | `DataModelingPlot` | `PdfDistributionPlot` | `UpperLimitBenchmarkPlot` |
| --- | --- | --- | --- | --- | --- |
| component `mode` | yes | yes | yes | yes | yes |
| callable `mode` (component or top-level) | yes | yes | yes | yes | raises |
| component `plot_format` | yes | `'errorbar'` only | yes | `'errorbar'` only | not an option |
| component `error_format` | yes | yes | yes | yes | not an option |
| component `styles`, `error_styles` | yes | yes | yes | yes | not an option |
| component `compare_keys`, `ignore_index` | not an option | not an option | not an option | not an option | yes |
| component `show_error` | yes | yes | yes | yes | not an option |
| unknown component key | raises | raises | raises | raises | raises |
| top-level `mode` | yes | yes | yes | yes | yes |
| top-level `plot_format`, `error_format` | yes | yes (`plot_format` `'errorbar'` only) | yes | yes (`plot_format` `'errorbar'` only) | not an option |
| top-level `ylabel` | yes | yes | yes | yes | yes |
| top-level `ylim`, `ypad` | yes | yes | yes | yes | yes |
| unknown top-level key | raises | raises | raises | raises | raises |
| `inherit_color`, `comparison_mode` config | yes | yes | yes | — | — |
| options object | `DistributionComparisonOptions` | `DistributionComparisonOptions` | `DistributionComparisonOptions` | `DistributionComparisonOptions` | `BenchmarkComparisonOptions` |
| `draw_reference_line` config, `reference_line` styles | yes | yes | yes | yes | yes |

## The reference line

Every panel draws a horizontal reference line at 1 (ratio) or 0
(difference) and centres its axis on it. Under a callable mode the line
sits at the value the mode gives for the reference compared with itself
when that is one constant (`lambda t, r: (t - r) / r` puts it at 0,
`lambda t, r: 100 * t / r` at 100), and is not drawn otherwise. The
`draw_reference_line` config option toggles it and the
`'reference_line'` styles entry styles it:

```python
plot = HistogramPlot(data, config={'draw_reference_line': False})
plot = HistogramPlot(data, config_map={'comparison': {'draw_reference_line': False}})
plot = HistogramPlot(data, config={'comparison.draw_reference_line': False})  # the flat spelling
plot = HistogramPlot(data, styles={'reference_line': {'color': 'red'}})
```

## Per-class notes

- `HistogramPlot` / `DataModelingPlot`: the names are dataset names. A
  data-modeling component is drawn like the plot itself by default - a
  histogram with shaded errors for a binned model, error bars for an
  analytic one. The `'COMPARISON'` `config_map` entry changes these
  mode-selected defaults.
- `VariableDistributionPlot`: the names are samples or sample groups; the
  component is always drawn as error bars, so a `plot_format` other than
  `'errorbar'` raises. A component takes its target's resolved plot and
  error colors, a stack member's included, where it names none.
- `PdfDistributionPlot`: the component is always drawn as error bars, so
  a `plot_format` other than `'errorbar'` raises; its `error_format` /
  `error_styles` default from the top-level `error_format`, then from
  `set_error_options` on the target, and a component `show_error` of
  `False` draws it without errors. The default `ylabel` is `'Fit / Data'`
  or `'Fit - Data'`. The panel is read through `DistributionComparisonOptions`, so a
  key that is not one of its fields raises.
  The comparison is `Histogram1D.compare`, so a callable `mode` receives
  the target and reference as `Histogram1D` objects and returns the
  comparison histogram, whose errors are drawn.
- `UpperLimitBenchmarkPlot`: a component compares the limit values of two
  datasets per benchmark, over the draw's `benchmarks=` selection, drawn
  with the target's styles; its keys are `reference`, `target`, `mode`,
  `compare_keys` (which limit curves, from `LEGEND_ORDER`, default expected
  and observed, `None` for all; the error bands only in difference mode)
  and `ignore_index` (compare row by row rather than by benchmark name).
  Its panel takes `mode`, `ylabel`, `ylim` and `ypad`. The panel is a
  `BenchmarkComparisonOptions` of `BenchmarkComparisonComponent` entries,
  both in `quickstats.plots`.

## Examples

A ratio panel with a styled error band, as a dict and as the
`PdfDistributionPlot` options object:

```python
from quickstats.plots import DistributionComparisonComponent, DistributionComparisonOptions

plot = PdfDistributionPlot(data)
plot.set_error_options('fit', display_format='fill')
ax, ax_ratio = plot.draw(comparison_options={
    'components': {'reference': 'data', 'target': 'fit',
                   'error_styles': {'alpha': 0.3}},
    'ylabel': 'Fit / Data',
})
ax, ax_ratio = plot.draw(comparison_options=DistributionComparisonOptions(
    components=[DistributionComparisonComponent(reference='data', target='fit',
                                    error_styles={'alpha': 0.3})],
    ylabel='Fit / Data',
))
```

Two components sharing one difference panel on a `HistogramPlot`:

```python
ax, ax_ratio = plot.draw(comparison_options={
    'components': [
        {'reference': 'data', 'target': 'fit1'},
        {'reference': 'data', 'target': 'fit2'},
    ],
    'mode': 'difference',
    'ylim': (-5, 5),
})
```
