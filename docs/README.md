# quickstats documentation

Design notes and reference material for `quickstats`. The sources build into
the documentation site: [index.md](index.md) holds the curated toctree — the
plotting design notes under [plotting/](plotting/) plus the generated API
reference.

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
