# quickstats documentation

Design notes and reference material for `quickstats`.

## Plotting (`quickstats.plots`)

- [Artist styles resolution](plotting/styles-resolution.md) — how a drawn
  artist obtains its options, and how a single *name* (its domain/target)
  drives its styles, label and colour.
- [Domains and the map stores](plotting/domains-and-maps.md) — the
  `<target>.<key>` domain vocabulary and the six mapping stores (styles, color,
  label, cmap, config, legend handles) every plot resolves through.
