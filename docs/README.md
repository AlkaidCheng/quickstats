# quickstats documentation

Design notes and reference material for `quickstats`. The [site index](index.md)
organizes the following guides and reference pages.

- [Memory management in PyROOT and RooFit](roofit/memory-management.md) covers
  collection copies, borrowed objects, C++ ownership and leak checks.
- [Plotting design notes](plotting/) describe the plotting module.
- [API reference](api.md) lists the modules documented by Sphinx.

## Building the site

The toolchain installs with the `docs` extra and does not require ROOT (the
binary dependencies are mocked for the API pages):

```
pip install -e .[docs]
python -m sphinx -b html docs docs/_build
```

The site entry point is `docs/_build/index.html`. The editable install
materializes `quickstats/_version.py`, which supplies the version shown on the
site; a plain `pip install .[docs]` works too, with the version read from the
installed distribution's metadata.
