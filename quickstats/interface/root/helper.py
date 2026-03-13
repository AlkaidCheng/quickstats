import os
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, List

from quickstats import cached_import

def set_multithread(multithread:bool):
    ROOT = cached_import("ROOT")
    if (not ROOT.IsImplicitMTEnabled()) and (multithread):
        ROOT.EnableImplicitMT()
    elif (ROOT.IsImplicitMTEnabled()) and (not multithread):
        ROOT.DisableImplicitMT()

class RMultithreadEnv(object):
    def __init__(self, enable_multithread:bool):
        ROOT = cached_import("ROOT")
        self.original_multithread_state = ROOT.IsImplicitMTEnabled()
        self.new_multithread_state = enable_multithread
      
    def __enter__(self):
        ROOT = cached_import("ROOT")
        if (not self.original_multithread_state) and self.new_multithread_state:
            ROOT.EnableImplicitMT()
        elif (self.original_multithread_state) and (not self.new_multithread_state):
            ROOT.DisableImplicitMT()
        return self
  
    def __exit__(self, *args):
        ROOT = cached_import("ROOT")
        if (not self.original_multithread_state) and self.new_multithread_state:
            ROOT.DisableImplicitMT()
        elif (self.original_multithread_state) and (not self.new_multithread_state):
            ROOT.EnableImplicitMT()

def redirect_print_stream(streamer):
    ROOT = cached_import("ROOT")
    old_streamer = ROOT.RooPrintable.defaultPrintStream(streamer)
    return old_streamer

def get_default_stream():
    ROOT = cached_import("ROOT")
    return ROOT.RooPrintable.defaultPrintStream()

def get_default_print_content(obj: "ROOT.RooPrintable", indent: str = '') -> str:
    cppyy = cached_import('cppyy')
    s = cppyy.gbl.std.stringstream()
    default_content = obj.defaultPrintContents('')
    default_style = obj.defaultPrintStyle('')
    style_option = cppyy.gbl.RooPrintable.StyleOption(default_style)
    obj.printStream(s, default_content, style_option, indent)
    return s.str()

@contextmanager
def switch_error_ignore_level(level: int = 6000):
    ROOT = cached_import("ROOT")
    temp = ROOT.gErrorIgnoreLevel
    try:
        ROOT.gErrorIgnoreLevel = level
        yield
    finally:
        ROOT.gErrorIgnoreLevel = temp

def _get_available_macros(macros_dir: Path) -> List[str]:
    return [h.stem for h in macros_dir.glob("*.h")]

def load_macro(macro_name: str, macros_dir: Path) -> bool:
    """
    Load a C++ macro header into cppyy.

    Attempts to load via ``cppyy.include()`` first. If the corresponding
    namespace is not visible in ``cppyy.gbl`` afterwards (which can happen
    with older cppyy versions that do not automatically expose included
    content), falls back to ``cppyy.cppdef()`` with the full header text.

    Parameters
    ----------
    macro_name : str
        Name of the macro (without ``.h``). Also used as the expected
        top-level namespace name to verify successful loading.
    macros_dir : Path
        Directory containing the macro header files.

    Returns
    -------
    bool
        ``True`` if the macro was loaded successfully, ``False`` otherwise.

    Raises
    ------
    ValueError
        If the requested macro header does not exist in ``macros_dir``.
    """
    header_path = macros_dir / f"{macro_name}.h"
    if not header_path.exists():
        available = ", ".join(_get_available_macros(macros_dir))
        raise ValueError(
            f"`{macro_name}` is not a built-in quickstats macro."
            f" Available macros are: {available}"
        )
    cppyy = cached_import('cppyy')
    cppyy.add_include_path(str(macros_dir))
    cppyy.include(str(header_path))
    print("LOADED MACRO:", header_path)
    if hasattr(cppyy.gbl, macro_name):
        return True

    try:
        from quickstats.interface.cppyy import cpp_define
        cpp_define(header_path.read_text(), macro_name)
        return hasattr(cppyy.gbl, macro_name)
    except Exception:
        return False

def load_macros(macros_dir: Path, macro_names: Optional[List[str]] = None):
    print("LOADING MACROS")
    if macro_names is None:
        macro_names = _get_available_macros(macros_dir)
    print("ALL MACROS:", macro_names)
    for macro_name in macro_names:
        load_macro(macro_name, macros_dir)