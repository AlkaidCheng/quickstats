# quickstats

A tool for quick statistical analysis in high-energy physics: CLs limits,
likelihood fits and scans, NP pulls and ranking, workspace building and
manipulation — built on pyROOT, with a styles-first plotting module.

## Installation

Requires pyROOT 6.34+ (simplest via conda: `conda install -c conda-forge root`),
then:

```
pip install quickstats
quickstats compile   # one-time compilation of the bundled C++ macros
```

Source is hosted at
[gitlab.cern.ch/clcheng/quickstats](https://gitlab.cern.ch/clcheng/quickstats);
releases are on [PyPI](https://pypi.org/project/quickstats/).

```{toctree}
:caption: RooFit
:maxdepth: 1

roofit/memory-management
```

```{toctree}
:caption: Plotting design
:maxdepth: 1

plotting/domains-and-maps
plotting/styles-resolution
plotting/color-resolution
plotting/label-templates
plotting/comparison-options
plotting/forest-series-grammar
```

```{toctree}
:caption: API reference
:maxdepth: 1

api
```
