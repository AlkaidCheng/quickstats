# Plotting module design — domains and the map stores

A companion to [artist styles resolution](styles-resolution.md) and
[label templates](label-templates.md). That note
follows how one artist resolves its options; this one defines the **domain**
vocabulary the resolvers share and the set of **map stores** every plot class
reads from, so styles, colors, labels, colormaps, config and legend handles are
all keyed the same way.

## Domains

A **domain** is the concrete lookup context supplied to a scope-aware map:

    <target>.<key>

- **`target`** — the *input* dimension: which dataset/input produced the plotted
  objects. For a plot overlaying several datasets, the targets are the dataset
  names (`primary`, `secondary`, `alt`, …). A target may itself be dotted, so a
  domain runs as deep as the plot needs: `ForestPlot` addresses an uncertainty
  as `<row>.<series>.<uncertainty>`.
- **`key`** — the plotted *object*, or a predefined key: the columns of an
  upper-limit plot (`expected`, `observed`, `2sigma`, …), or the option names of
  the config store (`draw_legend`, `draw_grid`, …).

Stored keys are **scopes**, not domains. A scope describes which concrete
domains it applies to; it may therefore be broader than any one domain.

`key` is the neutral term for the object part; each resolver specialises the
*argument* name so a call reads naturally (see [Access](#access)) rather than
exposing `key`.

### Scopes

An entry addresses a domain through a **scope**. A scope matches an equal-length
suffix of the domain, and `*` stands for any run of characters within one
component. It never consumes the separator:

| scope | addresses |
|---|---|
| `primary.1sigma` | that one object of that one target |
| `primary.*sigma` | `1sigma` and `2sigma` of `primary`, not `primary.expected` |
| `primary.*` | every one-component key directly under `primary` |
| `primary.*.*` | every two-component key under `primary` |
| `1sigma` | that object of every target |

Resolution runs from most to least specific, and specificity is **structural**:
a scope wins by spelling out more whole components, then by having fewer
wildcards, then by pinning more characters *inside* a wildcard component:

    primary.1sigma  →  primary.*sigma  →  primary.*  →  1sigma

so deeper scopes rank before shallower ones, an exact component beats a
same-depth wildcard, and a partial wildcard beats a bare one
(`primary.*sigma` over `primary.*`). A wildcard-free suffix cascade therefore
orders longest first (`a.b.c` → `b.c` → `c`). The scope itself breaks ties, so
the order is total. Two consequences worth knowing:

- Nothing in a domain is atomic. Every `.` is a separator, so a key written
  with one is a domain: `'secondary.quantile.obs'` falls back through
  `'quantile.obs'` to `'obs'`. This is why a name that becomes a domain
  component must be a dot-free atom — see below.
- A class default is an ordinary scope, so a class pinning `primary.1sigma`
  outranks a user's `primary.*`. Declare a default at the level its fact
  actually holds: one hatch for every band of a dataset is a group fact and
  belongs on `primary.*`, where a user's group-level override still reaches
  it. Pinning the object level says the default is specific to that object,
  and that it is not one a group scope should reach.

Past the bare `<key>`, style resolution falls through to the first-level
``styles[artist]`` entry, config resolution to the corresponding global
``config`` option, and colormap resolution to the plot's base `cmap`. Color and
label maps return nothing when no stored scope applies.

The names that become domain components — datasets, targets, series,
elements — are *naming atoms*. A class that accepts user-supplied names
registers each with a role in the `AbstractPlot._register_name` ledger,
which enforces that atoms are non-empty, carry no character the grammar owns,
fall outside the class's `RESERVED_NAMES`, and never carry two roles — the
properties that keep a dotted key parsing unambiguous. `ForestPlot` (rows /
series / uncertainties) is the reference adopter.

Two tiers are reserved, and they are reserved differently:

- **`AbstractPlot._RESERVED_CHARS`** — the characters the grammar owns, `.`
  and `*`, each mapped to what it means. They are checked as *substrings*,
  because a name merely containing one is already ambiguous: a dataset named
  `run*` yields the key `run*.fill_between`, whose scope matches `run2` and
  `runX` too. Private, so a subclass cannot drop them.
- **`RESERVED_NAMES`** — the role words a class reserves for itself
  (`ForestPlot` reserves `value_text`, `uncertainty_text`, `target_label`,
  `group_label`, `row_band`). Each entry is matched as a regular expression
  against the whole name, so a plain word reserves itself and a class whose
  own keys are generated from a template reserves their shape — for example
  `TestStatisticDistributionPlot` reserves `dataset_\d+`, the domains naming
  a record by its drawing position. A subclass adds to the words of its
  parents, and `AbstractPlot` reserves `masked` for every class.

The suffixes and scopes appended to a dataset's name are reserved the same
way. Every class reserves `masked`, the fixed suffix of a target's masked part
(`'<name>.masked'`, the `'<name>.masked.<artist>'` styles domain). The
histogram plots (`HistogramPlot`, `VariableDistributionPlot`,
`DataModelingPlot`) add `error` and `comparison`, and `PdfDistributionPlot`
adds `comparison`: `error` is the fixed suffix of a dataset's separate error
entry (`'<name>.error'`), and `comparison` is the scope of the comparison
panel's styles and config (`'comparison.ylabel'`,
`'comparison.draw_reference_line'`).
A dataset so named would take their labels, styles and config, so the name is
refused (`DataModelingPlot` adds its kind names `DATA`, `MODEL` and
`COMPARISON`):

```python
HistogramPlot({'masked': hist})
# ValueError: dataset name 'masked' is reserved (['comparison', 'error', 'masked']).
```

## The map stores

The public lookup stores use `ScopeMap`: a flat mapping whose keys are complete
scopes and whose values are the facts those scopes select. Structural prefixes
are not entries. `styles_map=` and `config_map=` are nested constructor/update
input forms, not second runtime stores. Their entries are flattened into
`styles` and `config`, respectively. `base_styles` and `base_config` are live
views containing only the first-level entries of those stores. `legend_data`
retains its structured `NamedTreeNode` representation because it models an
artist hierarchy rather than scoped scalar lookup.

| store | value at a domain | what `key` names |
|-------|-------------------|------------------|
| `styles` | matplotlib artist options | the terminal component is an artist; preceding components select its target |
| `color_map` | a color | a plotted object |
| `label_map` | a label | a plotted object |
| `cmap_map` | a colormap / color cycle | an object taking one: an artist, a dataset, a frame's `axis` |
| `color_cycle_map` | a repeating color iterator | the same scope as the corresponding `cmap_map` entry |
| `config` | a config value | a config option name |
| `legend_data` | an artist handle | a plotted object |

### Style scopes end with the artist

Every value in `styles` is one matplotlib artist's options. A base artist uses
its name as a first-level scope. A target-specific entry appends that same
artist name to the target scope:

```python
styles['errorbar']                       # base artist
styles['expected.errorbar']              # object + artist
styles['alt.expected.errorbar']          # input + object + artist
base_styles['errorbar']                  # live view of the first entry above
```

`get_target_styles('errorbar', 'alt.expected')` composes the concrete
`'alt.expected.errorbar'` lookup domain. `ScopeMap` then resolves all matching
style scopes, including the base `'errorbar'` fallback.

### Config scopes end with the option name

Global configuration uses first-level keys. A target-specific entry appends the
same option name to the target scope:

```python
config['draw_reference_line']                 # global option
config['comparison.draw_reference_line']      # target-specific option
base_config['draw_reference_line']            # live view of the global option
```

The nested input
`config_map={'comparison': {'draw_reference_line': False}}` creates the same
target-specific entry as
`config={'comparison.draw_reference_line': False}`.

## Access

The neutral vocabulary is `target` / `key` / `artist`. Each resolver specialises
the *argument* names so a bare `key` is never passed:

- **`styles` and `legend_data`** — the object folds into the domain, so a
  single `target` carries the whole domain:

  ```python
  get_target_styles(artist, target)     # target is 'expected' or 'alt.expected'
  ```

- **`color_map`, `label_map`, `config`**: object and input stay separate,
  and the object argument is `name`:

  ```python
  get_target_color(name, target)        # name = the object (the key), target = the input
  get_target_label(name, target)
  get_target_config(name, target)
  ```

`target` is always one primary domain. When the same object also has another
domain identity, pass it through the keyword-only `aliases` argument:

```python
get_target_styles(
    'plot',
    'run2.observed',
    aliases=('dataset_2.observed',),
)
get_target_color(
    'observed',
    'run2',
    aliases=('dataset_2',),
)
```

The primary domain has priority over its aliases when equally specific scopes
match. Every alias has the same component depth as `target`; when the domain
has more than one component, its aliases also have the same final component.

`DataModelingPlot` uses aliases to distinguish a dataset's name from how it is
drawn. A dataset named `obs` and passed through `data_targets` is looked up
first as `obs`, then as `DATA`. Therefore `styles['obs.errorbar']` takes
priority over `styles['DATA.errorbar']`; the same ordering applies to its
color, label and configuration entries. `MODEL` supplies defaults for
`model_targets`, and `COMPARISON` supplies the comparison-panel configuration.
The `analytic_model` constructor option selects the initial values under these
kind names; `ANALYTIC` and `BINNED` are not scope names.

`key` appears in the domain notation and in prose, but the argument you pass is
either `name` (color / label / config) or folded into `target` (styles / legend
handles). For styles, the separate `artist` argument is appended after that
target when the lookup domain is composed.

## Named datasets

When a plot draws several datasets, `data` takes a mapping and each key
becomes its dataset's `target` — the domain its overrides are keyed under:

```python
plot = UpperLimitBenchmarkPlot(
    {'nominal': df, 'run2': df_run2},        # two datasets, named by the keys
    color_map={'run2.*.expected': 'red'},    # run2's expected limit in red, every benchmark
    styles_map={'run2.*.expected': {'plot': {'marker': 's'}}},
)
plot.draw(datasets=['nominal', 'run2'])
```

The bare keys (`'expected'`, …) stay the shared object defaults that every
dataset resolves through the suffix cascade, and the same
domain-qualified key (`'run2.expected'`) addresses the dataset's legend entry.
A single-frame `data` is the one-dataset case: everything resolves through the
bare keys.
