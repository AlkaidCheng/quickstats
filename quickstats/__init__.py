try:
    # Written by setuptools_scm at build time; present in an installed package.
    from ._version import __version__
except ImportError:
    try:
        from importlib.metadata import PackageNotFoundError, version as _version

        try:
            __version__ = _version("quickstats")
        except PackageNotFoundError:
            # Running from a source checkout that was never built or installed.
            __version__ = "0.0.0+unknown"
    except ImportError:
        __version__ = "0.0.0+unknown"

from .core import *

# ROOT.gInterpreter.AddIncludePath(os.path.join(macro_path, "macros"))
