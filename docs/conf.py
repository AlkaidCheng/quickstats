"""Sphinx configuration for the quickstats documentation."""
import os
import sys

# the package is importable from the repository root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

project = 'quickstats'
author = 'Alkaid Cheng'
copyright = '%Y, Alkaid Cheng'
language = 'en'

# the package's own version cascade: setuptools_scm's _version.py when present,
# else the installed distribution's metadata — git tags stay the version source
import quickstats  # noqa: E402  # must follow the sys.path insert above
release = quickstats.__version__
version = release.split('+')[0]

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',       # NumPy-style docstrings
    'sphinx.ext.viewcode',
    'sphinx.ext.mathjax',
    'sphinx.ext.intersphinx',
    'myst_parser',               # the markdown design docs
    'sphinxcontrib.mermaid',     # the design docs' diagrams
]

# ROOT is a heavy binary dependency; the API pages must build without it
autodoc_mock_imports = ['ROOT', 'cppyy']
autodoc_member_order = 'bysource'
autodoc_default_options = {
    'members': True,
    'show-inheritance': True,
}
# the NumPy docstrings state every parameter type; rendering the annotations
# as well would duplicate them and bloat the signatures
autodoc_typehints = 'none'
autosummary_generate = True

napoleon_numpy_docstring = True
napoleon_google_docstring = False
# render Attributes sections as :ivar: fields; attribute directives would
# register an index entry per class and collide on shared field names
napoleon_use_ivar = True

myst_enable_extensions = ['dollarmath']
# auto-generate anchors for h1-h3 so the design docs' #section links resolve
myst_heading_anchors = 3
# render the design docs' ```mermaid fences through the mermaid directive
myst_fence_as_directive = ['mermaid']

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'pandas': ('https://pandas.pydata.org/docs/', None),
    'matplotlib': ('https://matplotlib.org/stable/', None),
}

html_theme = 'furo'
html_title = f'quickstats {version}' if version != '0.0.0' else 'quickstats'

# README.md is the GitLab-facing index of docs/; the site uses index.md
exclude_patterns = ['_build', 'README.md']
