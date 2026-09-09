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
one dict per component, or a single dict when there is only one
(`UpperLimitBenchmarkPlot` takes the list form). Each component names what
is compared and how it looks:

| key | meaning |
| --- | --- |
| `reference`, `target` | (required) the datasets compared; the panel shows the target against the reference |
| `mode` | `'ratio'` (target / reference, the default) or `'difference'` (target - reference), or on `PdfDistributionPlot` a callable `f(target, reference)` of the two `Histogram1D` objects; the panel's reference line and default label follow the top-level mode |
| `plot_format`, `error_format` | how the component and its errors are drawn |
| `styles`, `error_styles` | artist options of the component and its error decoration |
| `compare_keys`, `ignore_index` | `UpperLimitBenchmarkPlot` only, see the per-class notes |

A component takes its target's drawn color by default, so a panel is
readable without any configuration (`HistogramPlot`,
`VariableDistributionPlot` and `DataModelingPlot` expose this as the
`inherit_color` config option). Its formats come from the class's
comparison defaults (`config_map['comparison']`, or `'COMPARISON'` for
`DataModelingPlot`) and its styles from the base `errorbar` entry plus the
component's own; `PdfDistributionPlot` alone also inherits the target's plot
and error options.

## Top-level keys

Keys next to `'components'` apply to the whole panel: `mode` sets the
default mode for every component (`plot_format` and `error_format` do so
where the matrix allows), and the remaining keys decorate the panel —
`ylabel` (default `'Ratio'` or `'Difference'` by mode), `ylim` and `ypad`.
The panel's axis labels and ticks style through `comparison`-scoped styles
entries, e.g. `styles={'comparison.ylabel': {'fontsize': 12, 'color':
'gray'}}`.

## Option matrix

*yes* — the key takes effect;
*raises* — the draw fails with a `TypeError` or `ValueError`; *ignored* —
the key is accepted and has no effect.

| key | `HistogramPlot` | `VariableDistributionPlot` | `DataModelingPlot` | `PdfDistributionPlot` | `UpperLimitBenchmarkPlot` |
| --- | --- | --- | --- | --- | --- |
| component `mode` | yes | yes | yes | yes | yes |
| component `plot_format` | yes | `'errorbar'` only | yes | ignored (always error bars) | raises |
| component `error_format` | yes | yes | yes | yes; `None` draws no error decoration | raises |
| component `styles`, `error_styles` | yes | yes | yes | yes | raises |
| component `compare_keys`, `ignore_index` | ignored | ignored | ignored | ignored | yes |
| unknown component key | ignored | ignored | ignored | ignored | raises |
| top-level `mode` | yes | yes | yes | yes | yes |
| top-level `plot_format`, `error_format` | yes | raises | yes | ignored | raises |
| top-level `ylabel` | yes | yes | yes | yes | yes |
| top-level `ylim`, `ypad` | yes | yes | yes | ignored | yes |
| unknown top-level key | raises | raises | raises | ignored | raises |
| `inherit_color`, `comparison_mode` config | yes | yes | yes | — | — |
| `draw_reference_line` config, `reference_line` styles | yes | yes | yes | yes | yes |

## The reference line

Every panel draws a horizontal reference line at 1 (ratio) or 0
(difference). The `draw_reference_line` config option toggles it and the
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
  component is always drawn as error bars, so a component `plot_format`
  other than `'errorbar'` raises and the top-level `plot_format` /
  `error_format` keys are not accepted.
- `PdfDistributionPlot`: the component is always drawn as error bars; its
  `error_format` / `error_styles` default from `set_error_options` on the
  target, and an explicit `'error_format': None` draws the component without
  error decoration. The default `ylabel` is `'Fit / Data'` or
  `'Fit - Data'`; of the top-level keys only `mode` and `ylabel` apply.
  The comparison is `Histogram1D.compare`, so a callable `mode` receives
  the target and reference as `Histogram1D` objects and returns the
  comparison histogram, whose errors are drawn; the reference line sits at
  the value the mode gives for the reference compared with itself when that
  is a constant (`lambda t, r: (t - r) / r` puts it at 0), and is not drawn
  otherwise, nor is a default `ylabel` set.
- `UpperLimitBenchmarkPlot`: a component compares the limit values of two
  datasets per benchmark, over the draw's `benchmarks=` selection; its keys
  are `reference`, `target`, `mode`, `compare_keys` (which limit curves,
  from `LEGEND_ORDER`, default expected and observed, `None` for all; the
  error bands only in difference mode) and `ignore_index` (compare row by
  row rather than by benchmark name). Its panel takes `mode`, `ylabel`,
  `ylim` and `ypad`.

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
