import quickstats

quickstats.core.methods._require_module("XRootD")

from .core import get_cachedir, set_cachedir, switch_cachedir