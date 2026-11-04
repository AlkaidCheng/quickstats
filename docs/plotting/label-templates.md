# Plotting module design — label templates

A companion to [domains and the map stores](domains-and-maps.md). Labels
resolved through `get_target_label` are **templates**: they may carry
placeholders that the resolver fills at draw time. This note defines the
placeholder syntax, where the filled values come from, and what the resolver
leaves alone — every plot class that formats values into a label uses this one
mechanism.

## The syntax

A placeholder is `printf`-style:

    %(name)conv

- **`name`** — what to fill in (a per-draw value, or another label map entry).
- **`conv`** — a `printf` conversion controlling the formatting: `%(x).2f`,
  `%(nevents)d`, `%(level).0g`, `%(teststat)s`.
- **`%%`** is a literal percent sign.

Everything else passes through verbatim. The resolver never inspects a brace,
so LaTeX groupings (`$q_{\mu}^{obs}$`, `\frac{a}{b}`) and `str.format` fields
(`{value:.2f}`) are left untouched.

## Where the values come from

Each placeholder is looked up in two places, in order:

1. **Per-draw `values`** — numbers the draw derives from the data and passes to
   `get_target_label(name, target, values={...})`. The `printf` conversion
   formats them:

   ```python
   # Likelihood2DPlot, LABEL_MAP entry 'bestfit': 'Best fit (%(x).2f, %(y).2f)'
   label = self.get_target_label('bestfit', domain,
                                 values={'x': bestfit_x, 'y': bestfit_y})
   # -> 'Best fit (1.02, 0.98)'
   ```

2. **The label map itself** — a placeholder naming another entry resolves that
   entry, with the same `<target>.` domain fallback, recursively (guarded
   against cycles):

   ```python
   # TestStatisticDistributionPlot LABEL_MAP:
   #   'teststat': r'\~{q}_{\mu}'
   #   'quantile.observed': r'$%(teststat)s^{obs}$'
   plot.get_target_label('quantile.observed')   # -> '$\~{q}_{\mu}^{obs}$'
   ```

   Because the lookup honors the domain fallback, a named record's
   `'<dataset>.teststat'` entry feeds the same templates automatically.

An unresolved placeholder — one naming neither a per-draw value nor a map
entry, or naming a map entry set to `None` — becomes an empty string, with a
warning. So does a placeholder that refers back to an entry already being
resolved, including the one passed to `get_target_label`: the cycle stops at
its first re-entry, so `label_map={'a': 'self%(a)s'}` resolves `'a'` to
`'self'` and `{'a': 'x%(b)s', 'b': 'y%(a)s'}` resolves `'a'` to `'xy'`, each
with a warning. A label map entry set to `None` suppresses the label (the
resolver returns `None`); a label that resolves to an empty string raises
`PlottingError`, so use a `'_'`-prefixed label to hide a legend entry instead.
The conversion accepts `printf` flags and widths (`%(x)+.1e`, `%(n)03d`); a
`%(x)` without a conversion, a bare `%` and a positional `%s` pass through
untouched.

## Examples across the module

- **Confidence / sigma levels** (`LikelihoodMixin.get_level_label`): the
  templates `'%(level_percent).0f%% CL'` and `r'%(level).0g $\sigma$'` are
  filled with `values={'level': level, 'level_percent': level * 100}` —
  `0.95 -> '95% CL'`, `1 -> '1 $\sigma$'`. The percentage arrives as its own
  value because `printf` has no percent conversion.
- **Interval annotations** (`Likelihood1DPlot`): `'interval_text'`
  (`r'%(level_label)s: %(xlabel)s$\in %(intervals)s$'`) fills the level label,
  the axis label and the formatted interval list per level.
- **Allowed-range annotations** (`UpperLimit2DPlot`): `'expected_interval'`
  and friends receive the raw floats
  (`values={'lower_interval': interval[0], ...}`); the decimal precision lives
  in the template's `printf` conversion (`%(lower_interval).2f`), so a
  `label_map` override changes the precision along with the wording.
- **Stats box** (`TestStatisticDistributionPlot`): the `'stats_box'` template
  mixes both sources — `%(source)s` from the label map, the toy counts and
  p-values from per-draw `values`.

## The masked template

The plots that draw a masked part label it (see
[the masked part](styles-resolution.md#the-masked-part)) through one default
shared by every plot class,

    'masked': '%(label)s (masked)'

whose `%(label)s` the draw fills with the dataset's own resolved label — its
`label_map` entry, else its name — and registers under the `'<name>.masked'`
legend entry. Data without a label, as in `BumpHunt1DPlot` under
`label_map={'data': None}`, gives the template nothing to fill, so its masked
part takes no legend entry unless a plain-text entry names it. The template is resolved as the `masked` key of the dataset's
target (`get_target_label('masked', name)`), so a `'<name>.masked'` entry in
`label_map` replaces it for that dataset alone, while a `'masked'` entry
rewrites it for every dataset. A dataset named `masked` in a class that
does not reserve the name needs a `label_map` entry of its own, or it takes
this default:

```python
import numpy as np
from quickstats.plots import PdfDistributionPlot

x = np.linspace(0.5, 9.5, 10)
plot = PdfDistributionPlot({'data': {'x': x, 'y': np.exp(-x / 3) * 100}},
                           label_map={'data': 'Sideband data'})
plot.get_target_label('masked', 'data', values={'label': 'Sideband data'})
# -> 'Sideband data (masked)'

plot = PdfDistributionPlot({'data': {'x': x, 'y': np.exp(-x / 3) * 100}},
                           label_map={'data': 'Sideband data',
                                      'data.masked': 'Blinded region'})
ax = plot.draw(mask_condition=[4, 6])
[t.get_text() for t in ax.get_legend().get_texts()]
# -> ['Sideband data', 'Blinded region']
```

## What is *not* a label template

- **Axis labels** (`xlabel` / `ylabel` / `zlabel`): user-surfaced draw
  parameters whose defaults live in the draw signature, documented in the
  docstring. A signature default may itself carry placeholders filled at draw
  time (`TestStatisticDistributionPlot`'s
  `ylabel='Normalized Entries / %(binwidth).3f'`), and a plain user label
  passes through untouched.
- **Naming templates** (`AXES_DOMAIN_FMT`, `stacked_object_id`,
  `comparison_object_id`, `level_key`): `str.format` strings that build
  *domain names*, not display text; they never pass through the label
  resolver.
