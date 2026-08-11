# Plotting module design — colour resolution

A companion to [artist styles resolution](styles-resolution.md). That note
covers how an artist obtains its **styles**; this one covers how `color_map`
resolves to an actual matplotlib colour kwarg, how `color_cycle_map` does the
same for an artist coloured by a **colormap**, and how a **composite artist**
(a line + a fill band) colours each of its parts through the *right* attribute.

## Two independent questions

Colouring an artist is two lookups that combine:

| question | method | reads |
|----------|--------|-------|
| **what colour?** | `get_target_color(name, target)` | `color_map` |
| **onto which style key(s)?** | `get_artist_color_keys(name)` | the artist registry |

The write is always the same shape — for each resolved key, `styles[key] = colour`:

```python
color = self.get_target_color(key, domain)              # what colour   (color_map)
if color is not None:
    for color_key in get_artist_color_keys(artist):     # which key(s)  (artist registry)
        styles[color_key] = color
```

- **`get_target_color(name, target)`** builds the dotted domain
  `color_map.format(target, name)` → `'<target>.<name>'` and cascades through
  every scope of the domain down to the bare `'<name>'` — a target `'a.b'`
  tries `'a.b.<name>'`, `'a.b.*'`, `'b.<name>'`, `'a.*'`, then `'<name>'` —
  returning the first colour found or `None`. (`label_map` /
  `get_target_label` resolve by the identical rule — see
  [domains and the map stores](domains-and-maps.md).)
- **`get_artist_color_keys(name)`** returns the style keys `color_map` should
  fill for an artist, defaulting to `('color',)`.

## The artist registry — artists declare their colour keys

The plot artists (`quickstats.plots.artists`) **auto-register** in a name-keyed
registry (via `quickstats.core.registries`). Each `LazyArtist` registers under
its `__registry_key__` — the matplotlib artist name, or a descriptive name for a
composite with no matplotlib counterpart — and declares the `color_keys` a
`color_map` value fills:

| registry name | artist | `color_keys` |
|---------------|--------|--------------|
| `fill_between` | `FillBetween` | `('facecolor',)` |
| `fill` | `Fill` | `('facecolor',)` |
| `scatter` | `Scatter` | `('c',)` |
| `point` / `vline` / `hline` / `ellipse` / `annotate` / `text` | — | `('color',)` |
| `error_band` | `ErrorBand` (composite) | `('color',)` |
| *(any unregistered name)* | — | `('color',)` |

`'color'` works for every line/marker, but it is the wrong attribute for a
**fill**: matplotlib's `set_color` drives `facecolor`, `edgecolor` *and* the
hatch colour together, so colouring a band through `'color'` gives it a
same-colour edge and, when hatched, replaces the hatch colour with the fill
colour. A fill therefore declares `('facecolor',)` — its face only; the edge and
hatch remain fine-grained styles. (`color_map` only ever sets these *major*
keys; fine-grained `edgecolor` / `markerfacecolor` / `ecolor` stay in `styles`.)

`get_artist_color_keys(name)` is `registry[name].color_keys`, or `('color',)`
for an unregistered name. Because both resolution paths below read the same
registry, they can never disagree on which attribute a `fill_between` colours.

## Two entry points

### Path A — plot-class objects (`get_target_styles`)

A draw site inside a plot class resolves a styles copy and splats it:

```python
styles = self.get_target_styles('fill_between', '2sigma')   # artist='fill_between', target='2sigma'
ax.fill_between(x, lo, hi, **styles)
```

`get_target_styles(artist, target)` merges the STYLES layers, then — when
`artist` is given — overlays the colour and label last, via
`_resolve_target_color_label(styles, target, artist)`:

```
_resolve_target_color_label(styles, target='2sigma', artist='fill_between'):
    domain, _, key = target.rpartition('.')          # '2sigma'      -> ('', '2sigma')
                                                      # 'alt.expected'-> ('alt', 'expected')
    if is_field_artist(artist):                       # a colormapped artist
        cmap = (get_target_cmap(artist, target, default=None)     # 'A.contour'
                or get_target_cmap(key, domain, default=None))    # then 'A'
        if cmap is not None:                          # unmapped keeps the
            styles['cmap'] = cmap                     # artist's own cmap;
        return                                        # no colour, no label
    color = get_target_color(key, domain)             # color_map['2sigma']  = '#FDC536'
    for ck in get_artist_color_keys(artist):          # ('facecolor',)
        styles[ck] = color                            # styles['facecolor'] = '#FDC536'
    ... label via get_target_label(key, domain) ...
```

So the colour lands on top of the STYLES layers — precedence **resolved styles
cascade (base + every matching scope, most specific last) → `color_map` on top**.

### Which surface owns a colour

That precedence is the design, not an accident of ordering, and it holds
because each surface owns a different kind of fact:

| surface | owns | example |
|---------|------|---------|
| `COLOR_MAP` / `color_map` | the colour of a **designated object** — a drawable piece with a standard name whose colour follows a convention | the gold `2sigma` and cyan `1sigma` bands, `expected`, `observed` |
| `STYLES` / `styles` | an **artist option**, the artist's own default colour among them | a scatter's default `c`, a field artist's `cmap`, `edgecolor`, `linewidth` |

A caller recolours a designated object through `color_map` — never by writing
a colour into `styles`, which the overlay would beat. A colour that *is* in
`styles` is the artist's own default, and it stands only while no map entry
addresses that object. Class defaults follow the same split: a colour that
belongs to a standard object goes in `COLOR_MAP`, an artist's own default
colour stays in `STYLES`, where a caller's map entry still overrides it. Put an
artist default in the map instead and a bare object key outranks a caller's
group scope (`'A.*'`) by specificity, so their override silently does nothing —
see [declaring a default at the level its fact holds](domains-and-maps.md#scopes).

### Colormaps resolve the same way

An artist whose colour is a colormap over a scalar field — a mesh, an image, a
contour set, listed in `quickstats.plots.artists.FIELD_ARTISTS` — takes no
discrete colour: `get_artist_color_keys` has no key to fill on one, and its
legend entry comes from the handle registry rather than a `label` kwarg. What
it takes is a colormap, resolved by `get_target_cmap(name, target)` from
`cmap_map` by the identical dotted-domain cascade, with `color_cycle` as the
plot's default:

| entry | reaches |
|-------|---------|
| `color_cycle_map={'contour': ...}` | the contours of every target |
| `color_cycle_map={'A': ...}` | every field of target `A` |
| `color_cycle_map={'A.contour': ...}` | the contours of target `A` |
| `color_cycle_map={'upper.axis': ...}` | the prop cycle of the `upper` axis |

The objects are the plot's own. A frame's `'axis'` takes a colormap as its prop
cycle; a dataset drawn as a field takes one for that field, resolved by the
artist that draws it first and by the dataset second, so `'contour'` can carry
a class-wide default while `'A'` recolours one target's fields.

### Path B — registry artists (`draw_artists`)

Anything added with `add_artist` / `add_polygon` / `add_error_band` /
`add_curve` is coloured by its **registry name**, not a styles key.
`draw_artists` looks the colour up by name and threads it into `draw`:

```python
domain = None if name.startswith('_') else name       # anonymous artists carry no domain
color  = None if domain is None else self.get_target_color(domain)   # color_map[name]
handle = artist.draw(ax, self.styles_map, domain=domain, label=label, color=color)
```

`draw` resolves its styles through `resolve_styles`, which applies the threaded
colour to the resolved keys via `merge_styles`:

```python
# resolve_styles(base_styles_map, keys, domain, label, color)
return self.merge_styles(*base_components, self.styles,
                         label=label, color=color,
                         color_keys=self._color_keys_for(keys))
```

`_color_keys_for(keys)` is the piece that makes composites work:

```python
def _color_keys_for(self, keys):
    # a single registered artist key drives its own colour keys;
    # a tuple of styling layers falls back to this artist's declared color_keys
    return get_artist_color_keys(keys) if isinstance(keys, str) else self.color_keys
```

## Composite artists

A composite artist has no single matplotlib counterpart — it draws **several
sub-artists**, each a different kind with its own colour key. `ErrorBand` is a
line (`ax.plot`) plus a fill band (`ax.fill_between`). One threaded colour must
reach the line's `'color'` **and** the band's `'facecolor'`.

It resolves each sub-part by that part's styles key, and `_color_keys_for`
returns each part's registered colour keys automatically — no per-call
hard-coding:

```python
# ErrorBand.draw(color=<threaded>)
plot_styles = self.resolve_styles(base, keys='plot',         color=color)  # _color_keys_for('plot')        -> ('color',)
fill_styles = self.resolve_styles(base, keys='fill_between', color=color)  # _color_keys_for('fill_between') -> ('facecolor',)
# => line coloured on 'color', band on 'facecolor' (no same-colour rim)
```

Two points make this fall out cleanly:

- **A single string key resolves the *sub-artist's* keys, not the composite's.**
  `resolve_styles('fill_between')` looks `'fill_between'` up in the registry
  (`('facecolor',)`) regardless of which artist is doing the resolving. So the
  band inside an `ErrorBand` colours its face, exactly as a standalone
  `FillBetween` would.
- **A tuple of styling layers falls back to `self.color_keys`.** A single artist
  like `Point` resolves `keys=('plot', 'point')` — a *styling* tuple, not a
  sub-artist identity — so it uses its own declared `color_keys`. This keeps
  every single artist unchanged; only a composite, resolving one string sub-key
  at a time, splits.

`ErrorBand`'s own registered `color_keys` (`('color',)`) is therefore only the
tuple-key fallback; its draw composes its sub-artists' keys instead. When it
draws a line but no band (`line_takes_fill_color`, e.g. a theory curve with no
uncertainty), it reads the band's face colour from `fill_styles.get('facecolor')`
(falling back to a styles-supplied `'color'`).

## Where the two paths meet

```
                 what colour                       which key(s)
Path A:   get_target_color(key, domain)   +   get_artist_color_keys(artist)   in _resolve_target_color_label
Path B:   get_target_color(name)          +   get_artist_color_keys(keys)     in merge_styles (via _color_keys_for)
                       └──────────────► styles[key] = colour ◄──────────────┘

Field artists take the other branch of Path A:
          get_target_cmap(artist, target)  ────────────────►  styles['cmap']
```

The only difference between the paths is where the domain comes from: Path A
takes `target` from the draw-site argument (`'2sigma'`, `'alt.expected'`), Path B
from the artist's registry `name`. Both read the same `color_map` for the colour
and the same artist registry for the key(s).
