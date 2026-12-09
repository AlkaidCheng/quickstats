import os
import pathlib

from .logger import _LOGGER_
from .modules import get_root_version

__all__ = ["module_path", "macro_path",
           "resource_path", "stylesheet_path",
           "MAX_WORKERS", "stdout", "corelib_loaded",
           "ROOT_MIN_VERSION", "root_version"]

# silence cppyy warning
os.environ['CLING_STANDARD_PCH'] = "none"
os.environ['CPPYY_API_PATH'] = "none"

module_path = pathlib.Path(__file__).parent.parent.absolute()
macro_path = os.path.join(module_path, 'macros')
resource_path = os.path.join(module_path, 'resources')
stylesheet_path = os.path.join(resource_path, 'mpl_stylesheets')

MAX_WORKERS = 8

corelib_loaded = False

stdout = _LOGGER_

# Oldest supported ROOT. 6.34 is the ROOT series of LCG_107, the default LCG
# release of the top-level setup.sh (LCG_AA_project(ROOT 6.34.02)):
# https://gitlab.cern.ch/sft/stacks/lcgcmake/-/blob/46d74db737b1bec73b793be9da50f07aa690a0e5/cmake/toolchain/heptools-107.cmake
ROOT_MIN_VERSION = (6, 34, 0)

root_version = get_root_version()
