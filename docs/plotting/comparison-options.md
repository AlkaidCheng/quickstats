# Comparison options

The distribution-plotting classes draw an optional comparison panel below
the main axes: `HistogramPlot`, `VariableDistributionPlot`,
`DataModelingPlot`, `PdfDistributionPlot` and `UpperLimitBenchmarkPlot`
all take a `comparison_options` argument in `draw` with the same shape.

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
| `mode` | `'ratio'` (target / reference, the default) or `'difference'` (target - reference) |
| `plot_format`, `error_format` | how the component and its errors are drawn, like a dataset's plot options |
| `styles`, `error_styles` | artist options of the component and its error decoration |

A component is styled like its target by default: its options fall back to
the target dataset's plot and error options, and its color to the target's
drawn color, so a panel is readable without any configuration.

## Top-level keys

Keys next to `'components'` apply to the whole panel. `mode`,
`plot_format` and `error_format` set the default for every component, and
the remaining keys decorate the panel: `ylabel` (default `'Ratio'` or
`'Difference'` by mode), `ylim` and `ypad`. The panel's axis labels and
ticks style through `comparison`-scoped styles entries, e.g.
`styles={'comparison.ylabel': {'fontsize': 12, 'color': 'gray'}}`.

## The reference line

Every panel draws a horizontal reference line at 1 (ratio) or 0
(difference). The `draw_reference_line` config option toggles it and the
`'reference_line'` styles entry styles it:

```python
plot = HistogramPlot(data, config={'draw_reference_line': False})
plot = HistogramPlot(data, config_map={'comparison': {'draw_reference_line': False}})
plot = HistogramPlot(data, styles={'reference_line': {'color': 'red'}})
```

## Per-class notes

- `HistogramPlot` / `DataModelingPlot`: the names are dataset names. A
  data-modeling component is drawn like the plot itself by default - a
  histogram with shaded errors for a binned model, error bars for an
  analytic one - through the `'BINNED.COMPARISON'` /
  `'ANALYTIC.COMPARISON'` `config_map` entries.
- `VariableDistributionPlot`: the names are samples or sample groups; the
  component `plot_format` is always errorbar.
- `PdfDistributionPlot`: a component's `error_format` / `error_styles`
  default from `set_error_options` on the target; an explicit
  `'error_format': None` draws the component without error decoration.
- `UpperLimitBenchmarkPlot`: a component compares the limit values of two
  datasets per benchmark; its extra keys are `benchmarks` (the rows
  compared), `compare_keys` (which limit curves, from `LEGEND_ORDER`;
  the error bands only in difference mode) and `ignore_index` (compare
  row by row rather than by benchmark name).

## Examples

A ratio panel with a styled error band:

```python
plot = PdfDistributionPlot(data)
plot.set_error_options('fit', display_format='fill')
ax, ax_ratio = plot.draw(comparison_options={
    'components': {'reference': 'data', 'target': 'fit',
                   'error_styles': {'alpha': 0.3}},
    'ylabel': 'Fit / Data',
})
```

Two components sharing one difference panel:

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
