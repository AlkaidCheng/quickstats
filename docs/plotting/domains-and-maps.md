# Plotting module design — domains and the map stores

A companion to [artist styles resolution](styles-resolution.md). That note
follows how one artist resolves its options; this one defines the **domain**
vocabulary the resolvers share and the set of **map stores** every plot class
reads from, so styles, colors, labels, colormaps, config and legend handles are
all keyed the same way.

## Domains

A **domain** is the key into a map. It has at most two parts:

    <target>.<key>

- **`target`** — the *input* dimension: which dataset/input produced the plotted
  objects. For a plot overlaying several datasets, the targets are the dataset
  names (`primary`, `secondary`, `alt`, …).
- **`key`** — the plotted *object*, or a predefined key: the columns of an
  upper-limit plot (`expected`, `observed`, `2sigma`, …), or the option names of
  the config store (`draw_legend`, `draw_grid`, …).
- The **null domain** (the empty domain) holds the global defaults.

`key` is the neutral term for the object part; each resolver specialises the
*argument* name so a call reads naturally (see [Access](#access)) rather than
exposing `key`.

Resolution falls back from most to least specific, cascading through every
dotted suffix of the target:

    <target>.<key>   →   (each dotted suffix of <target>).<key>   →   <key>

so a flat target `'alt'` tries `'alt.<key>'` then `'<key>'`, and a nested
target `'row.series'` tries `'row.series.<key>'`, `'series.<key>'`, then
`'<key>'`. An override on a bare `<key>` reaches every target; each deeper
prefix refines it for a narrower scope. The `<key>` itself never splits — a
dotted key (`'quantile.obs'`) is looked up whole. Past the bare `<key>`, the
styles/config/cmap stores fall through to their null-domain global defaults;
the colour and label maps return nothing. (`styles_map` is the exception to
the cascade: it is an exact-key per-object override slot.)

The names that become domain components — datasets, targets, series,
elements — are *naming atoms*. A class that accepts user-supplied names
registers each with a role in the `AbstractPlot._register_atom` ledger,
which enforces that atoms are non-empty, dot-free, outside the class's
`RESERVED_NAMES`, and never carry two roles — the properties that keep a
dotted key parsing unambiguous. `ForestPlot` (rows / series / uncertainties)
is the reference adopter.

## The map stores

Each store is a `NamedTreeNode` keyed by domain.

| store | value at a domain | what `key` names |
|-------|-------------------|------------------|
| `styles_map` | `{<artist>: options}` | a plotted object |
| `color_map` | a color | a plotted object |
| `label_map` | a label | a plotted object |
| `cmap_map` | a colormap / color cycle | *(keyed by `target` only)* |
| `config_map` | a config value | a config option name |
| `legend_data` | an artist handle | a plotted object |

### `artist` is not a domain part

For `styles_map`, a domain's **value** maps each matplotlib artist to its
options — `{'errorbar': {...}, 'fill_between': {...}}`. The artist is a key
*inside* the value, not a level of the domain; the **null domain's value** is the
global-default `{<artist>: options}`:

```python
styles                        # null domain     -> {'errorbar': {...}, ...}  global defaults
styles_map['expected']        # <key>           -> {'errorbar': {...}}       object-specific
styles_map['alt.expected']    # <target>.<key>  -> {'errorbar': {...}}       input + object
```

## Access

The neutral vocabulary is `target` / `key` / `artist`. Each resolver specialises
the *argument* names so a bare `key` is never passed:

- **`styles_map` and `legend_data`** — the object folds into the domain, so a
  single `target` carries the whole domain:

  ```python
  get_target_styles(artist, target)     # target is 'expected' or 'alt.expected'
  ```

- **`color_map`, `label_map`, `config_map`** — object and input stay separate,
  and the object argument is `name`:

  ```python
  get_target_color(name, target)        # name = the object (the key), target = the input
  get_target_label(name, target)
  get_target_config(name, target)
  ```

`key` appears in the domain notation and in prose, but the argument you pass is
either `name` (color / label / config) or folded into `target` (styles / legend
handles).

## Adding a dataset

When a plot overlays an extra dataset, the method names it with `name` — the
concrete "dataset name", which becomes that dataset's `target`:

```python
plot.add_alternative_data(
    df,
    name='run2',                                        # the dataset's name (= its target)
    color_map={'expected': 'red'},                      # keyed by the object key
    styles_map={'expected': {'errorbar': {'marker': 's'}}},
)
```

`name` (`'run2'`) is prepended to each override key, so the entries are stored
under the domain-qualified keys `run2.expected`, … — the same keys you would
pass to the constructor directly (`color_map={'run2.expected': 'red'}`) and the
same key that addresses the dataset's legend entry.

## Why `name` here but `target` elsewhere

`target` is the *generic* name for the input dimension of a domain. In a concrete
"add a dataset" call the argument is the dataset's **name**, which reads better
than the abstract `target` and becomes that dataset's `target` once stored. The
four terms never collide: `name` is the user-facing dataset argument, `target`
is the input dimension, `key` is the object, and `artist` is the value key.
