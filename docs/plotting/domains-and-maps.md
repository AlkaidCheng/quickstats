# Plotting module design — domains and the map stores

A companion to [artist styles resolution](styles-resolution.md). That note
follows how one artist resolves its options; this one defines the **domain**
vocabulary the resolvers share and the set of **map stores** every plot class
reads from, so styles, colors, labels, colormaps, config and legend handles are
all keyed the same way.

## Domains

A **domain** is the key into a map:

    <target>.<key>

- **`target`** — the *input* dimension: which dataset/input produced the plotted
  objects. For a plot overlaying several datasets, the targets are the dataset
  names (`primary`, `secondary`, `alt`, …). A target may itself be dotted, so a
  domain runs as deep as the plot needs: `ForestPlot` addresses an uncertainty
  as `<row>.<series>.<uncertainty>`.
- **`key`** — the plotted *object*, or a predefined key: the columns of an
  upper-limit plot (`expected`, `observed`, `2sigma`, …), or the option names of
  the config store (`draw_legend`, `draw_grid`, …).
- The **null domain** (the empty domain) holds the global defaults.

`key` is the neutral term for the object part; each resolver specialises the
*argument* name so a call reads naturally (see [Access](#access)) rather than
exposing `key`.

### Scopes

An entry addresses a domain through a **scope**. A scope matches when it matches
any *suffix* of the domain, and it may use `*` to stand for any run of
characters:

| scope | addresses |
|---|---|
| `primary.1sigma` | that one object of that one target |
| `primary.*sigma` | `1sigma` and `2sigma` of `primary`, not `primary.expected` |
| `primary.*` | everything under `primary` |
| `1sigma` | that object of every target |

Resolution runs from most to least specific, and specificity is **structural**:
a scope wins by spelling out more whole components, then by having fewer
wildcards, then by pinning more characters *inside* a wildcard component:

    primary.1sigma  →  1sigma  →  primary.*sigma  →  primary.*

so an exact component beats a same-depth wildcard (`1sigma` over `primary.*sigma`),
a partial wildcard beats a bare one (`primary.*sigma` over `primary.*`), and a
wildcard-free suffix cascade orders longest first (`a.b.c` → `b.c` → `c`). The
scope itself breaks ties, so the order is total. Two consequences worth knowing:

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

Past the bare `<key>`, the styles/config/cmap stores fall through to their
null-domain global defaults; the colour and label maps return nothing.
(`styles_map` is no exception — it is the same tree as `styles`, and any scope
written into it cascades by specificity like every other.)

The names that become domain components — datasets, targets, series,
elements — are *naming atoms*. A class that accepts user-supplied names
registers each with a role in the `AbstractPlot._register_atom` ledger,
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
- **`RESERVED_NAMES`** — the exact role words a class reserves for itself
  (`ForestPlot` reserves `value_text`, `target_label`, `group_label`,
  `row_band`). Per-class, and a subclass replaces it wholesale.

## The map stores

Each store is a `NamedTreeNode` keyed by domain. `styles` and `styles_map` are
the **same** node: `self.styles` is its null-domain `.data` (the base artists),
and every scoped `<domain>` style lives under that domain in the one tree —
`styles_map` is not a parallel store. At *equal* specificity, provenance breaks
the tie: user beats class, and `styles` beats `styles_map` (see
[styles resolution](styles-resolution.md#priority-specificity-first-then-provenance)).

| store | value at a domain | what `key` names |
|-------|-------------------|------------------|
| `styles_map` | `{<artist>: options}` | a plotted object |
| `color_map` | a color | a plotted object |
| `label_map` | a label | a plotted object |
| `cmap_map` | a colormap / color cycle | an object taking one: an artist, a dataset, a frame's `axis` |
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
