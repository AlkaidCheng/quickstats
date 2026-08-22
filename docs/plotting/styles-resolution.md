# Plotting module design — artist styles resolution

This is the first of a set of notes on the design of `quickstats.plots`. It
covers the **artist styles resolution layer**: how a drawn artist (a curve, a
marker, a band, an annotation) obtains the options it is drawn with, and how a
single *name* drives its styles, its label and its color.

Later notes will cover the legend registry, the color/label maps and the figure
frame. The naming used here (*domain* vs *target*) is described in
[Domain and target](#domain-and-target) — the two words currently name the same
concept in different corners of the API and will be harmonized later.

## Overview

Every plot class derives from `AbstractPlot`. Appearance is never hard-coded at
a draw site: it is *declared* and *resolved*. Three stores back the resolution,
each keyed the same way (a plain key, or a domain-qualified `<domain>.<key>`):

| store | built from | resolved with | holds |
|-------|-----------|---------------|-------|
| `styles` | `template_styles` → class `STYLES_MAP` → class `STYLES` → user `styles_map=` → user `styles=` (one store) | `get_target_styles` | matplotlib artist options |
| `label_map` | class `LABEL_MAP` → user `label_map=` | `get_target_label` | legend label strings |
| `color_map` | class `COLOR_MAP` → user `color_map=` | `get_target_color` | data/object colors |

This note follows the `styles` column; `label_map` and `color_map` resolve by
the same dotted-key-with-fallback rule.

## The artist styles resolution layer

Plots register drawable pieces on a central **artist registry** rather than
drawing them eagerly. `add_artist(artist, name=...)` stores a lazy artist under
a `name`; the typed helpers (`add_point`, `add_errorband`, `add_vline`,
`add_annotation`, …) construct the artist for you. At draw time
`draw_artists(ax)` walks the registry, draws each artist, and registers its
legend handle under the same `name`.

The key idea: **the registry `name` is the artist's identity, and that identity
is its resolution domain.** `draw_artists` passes it down at draw time, together
with the resolved label —

```python
domain = None if name.startswith('_') else name    # anonymous artists carry no domain
label  = artist.label if artist.label is not None else self.get_target_label(domain)
color  = None if domain is None else self.get_target_color(domain)
handle = artist.draw(ax, self.styles_map, domain=domain, label=label, color=color)
```

— and the artist resolves its styles from `self.styles_map` (the one style tree;
the un-domained base still comes from its null domain, `self.styles`) through two
domains: its **kind** (`base_domain`, shared by all artists of that type) and its
**name**:

```text
# resolve_styles(styles_map, keys, domain, label) -> select_base_styles + own styles
base = styles_map.data['plot']              # base_domain=GLOBAL_BASE (the default)
  or   styles_map['<base_domain>']['plot']  # base_domain='<domain>': that entry instead
  or   nothing                              # base_domain=None
     ⊕ styles_map['<domain>']['plot']       # the per-instance (registry name) override
     ⊕ artist per-call styles
    setdefault {'label': label}       # explicit, else label_map[name]
```

`⊕` is a shallow merge in which later operands win; the label is a `setdefault`,
filling in only when no styles tier set one. Two points matter:

- **Nothing is baked when the artist is added.** Styles, the kind defaults and
  the label are all resolved *at draw time* from the current maps, so editing
  `styles` / `label_map` before `draw()` takes effect.
- **`base_domain` selects the base entry — one of three states, never
  stacked.** The default, `GLOBAL_BASE`, merges onto the un-domained `'<key>'`
  entry. A string names the **kind**, whose entry stands *in its place*: all
  curves share `base_domain='curve'`, so a curve registered under any name
  inherits the `'curve.*'` defaults, then its own `'<name>.*'` entries
  override. `None` drops the base entirely, giving a *self-contained* artist
  that draws only from its name (and per-call) styles.

![Artist styles resolution](img/styles-resolution.svg)

Because the same `name` also keys `label_map` and `color_map`, a plot resolves
all three from one identity:

```python
styles = self.get_target_styles('plot', name)      # styles_map['<name>']['plot'] over styles['plot']
label  = self.get_target_label(name)               # label_map['<name>'] (fallback: base key)
color  = self.get_target_color(name)               # color_map['<name>'] (fallback: base key)
```

How that `color` then reaches the right matplotlib attribute — `'facecolor'`
for a fill rather than `'color'`, and one color split across the sub-parts of a
composite artist — is covered in [color resolution](color-resolution.md).

Adding several artists under different names therefore yields several
independently-styled, independently-labeled, independently-colored pieces —
there is no fixed slot. A name with no matching entry in a store falls
back (styles → the base key or nothing; label/color → the base key), so an
unconfigured name is harmless rather than an error.

### Worked example — `UpperLimit2DPlot.add_curve`

```python
def add_curve(self, x, y, yerrlo=None, yerrhi=None, offset_error=False,
              label=None, name='curve', line_styles=None, fill_styles=None):
    ...                                              # only per-call overrides are collected here
    artist = ErrorBand(x=x, y=y, yerrlo=yerrlo, yerrhi=yerrhi,
                       offset_error=offset_error, label=label,
                       base_domain='curve',                        # kind = 'curve'
                       line_takes_fill_color=True, styles_map=styles_map or None)
    self.add_artist(artist, name=name, overwrite=True)             # name is the domain
```

The method resolves nothing — no maps are read here. At draw time the curve
resolves the `styles_map['curve']` domain (its kind) then the `styles_map['<name>']`
domain (its name), and its label from `label_map[name]`. So
`add_curve(name='alt', label=..., ...)` adds a *second* curve that inherits the
`'curve'` look, overridable through `styles_map['alt']` (equivalently the shorthand
`styles={'alt.<artist>': ...}`) / `label_map['alt']`, with no interference between the two.

## Registration and identity

The registry name is also the artist's **legend handle key**, shared with the
built-in handles (limit lines, sigma bands). One rule keeps that namespace
honest: `update_legend_handles` refuses to overwrite an already-registered entry
unless `overwrite=True`, so a registry artist whose name collides with a built-in
handle raises when drawn instead of silently clobbering it — no hand-maintained
list of reserved names. Each `draw()` resets the registry (via `draw_frame`), so
redraws start clean. Registered artists can be replaced (`add_artist(...,
overwrite=True)`) or dropped (`remove_artist(name)`).

An entry's label is snapshotted at registration — by default read off the
artist (`resolve_handle_label`), or supplied per name through
`update_legend_handles(labels=...)`. The override channel lets one artist
serve several entries with different labels (a generic entry and a
domain-scoped one) without mutating the artist; a `None` override falls back
to the artist's label, and an empty string raises (`'_'`-prefixed labels hide
the entry, matplotlib's convention).

## Domain and target

A lookup is scoped to a **domain** — at most `<target>.<key>`, where `target` is
the input/dataset dimension and `key` is the plotted object. The styles/legend
layer threads this through the `domain=` argument and the `<domain>.<key>` keys;
the resolver API splits it into `get_target_styles(artist, target)` (the object
folds into `target`) and `get_target_color(name, target)` /
`get_target_label(name, target)` / `get_target_config(name, target)` (object
`name` and input `target` kept apart). The full vocabulary, the map stores and
the access rules are in [Domains and the map stores](domains-and-maps.md).

## Priority: specificity first, then provenance

All styles live in one store (`self._styles_map`). A scoped style can be written
two equivalent ways — `STYLES={'expected.errorbar': …}` or
`STYLES_MAP={'expected': {'errorbar': …}}` — and both land in the same place.
When two entries set the **same key**, priority is settled in two steps:
**specificity first** (a more specific scope wins, whoever wrote it), then, only
for a same-specificity tie, **provenance**, lowest to highest:

```mermaid
flowchart BT
    E["template defaults"]
    D["class STYLES_MAP"]
    C["class STYLES"]
    B["user styles_map="]
    A["user styles= (wins)"]
    E --> D --> C --> B --> A
```

*This ladder only settles a tie at equal specificity — a more specific scope
beats a broader one regardless of who wrote it or which form it took.*

### The specificity cascade

To resolve an artist for a target, the store layers every scope that addresses
the target **least specific first**, so the most specific scope wins on each key
it sets and the rest fall through. Specificity is structural — more whole
components spelled out, then fewer wildcards, then more characters pinned inside
a wildcard. Resolving `fill_between` for target `primary.1sigma`:

```mermaid
flowchart LR
    A["styles['fill_between']<br/>base (null domain)"] --> B["styles_map['1sigma']<br/>['fill_between']"] --> C["styles_map['primary.1sigma']<br/>['fill_between'] — wins"]
```

*`primary.1sigma` wins each key it sets; keys it omits fall through to `1sigma`,
then to the base.*

## Resolution rules (reference)

- `get_target_styles(artist, target=None, merge=True)` → a merged **copy**
  (never a reference into a class dict). Precedence, low → high:
  `styles[artist]` (when `merge`) → one `styles_map[<scope>][artist]` layer per
  scope of the store that addresses the target, least specific first — a target
  `'a.b.c'` layers the `c`, `b.c`, then `a.b.c` domains (wildcard scopes
  included). There is no separate final `styles_map[target][artist]` tier: a
  caller's `styles_map=` is folded into the one store at construction and
  cascades as one of those scopes, same-key ties settled at build time by
  provenance (user > class, `styles` > `styles_map`). Draw sites
  **copy, override, splat once** — take the copy, assign derived values on it,
  then splat exactly once; never `ax.call(literal=..., **styles[...])`, which
  raises a duplicate-keyword `TypeError` if the user set the same key.
- `get_target_label(name, target=None)` / `get_target_color(name, target=None)`
  → `map['<target>.<name>']`, cascading through every scope of the domain
  down to the bare `map['<name>']`: a target `'a.b'` tries `'a.b.<name>'`,
  `'b.<name>'`, `'a.b.*'`, `'<name>'`, then `'*'`. The target and the name
  join into one domain, so every `.` in either cascades and each wildcard
  component matches exactly one component.
- Never mutate `self.styles`, class-level dicts, or a caller's dict; copy first.
