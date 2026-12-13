from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, TypeVar

from quickstats import cached_import

_T = TypeVar("_T")


def take_ownership(obj: _T) -> _T:
    """Give Python responsibility for deleting a newly allocated ROOT result.

    Parameters
    ----------
    obj : ROOT.TObject
        A result the caller must delete. Borrowed objects, such as variables
        held by a workspace, must retain their original owner.

    Returns
    -------
    ROOT.TObject
        The same proxy with Python ownership enabled.
    """
    ROOT = cached_import("ROOT")
    ROOT.SetOwnership(obj, True)
    return obj


@contextmanager
def preserve_ownership(obj: "ROOT.TObject") -> Iterator[None]:
    """Restore the original ownership flag after a borrowing call.

    Parameters
    ----------
    obj : ROOT.TObject
        An object passed to a C++ function that borrows a mutable pointer.
        The function may modify the object but must not take ownership.

    Yields
    ------
    None
        The original flag is restored on exit, including when the call raises.
    """
    ROOT = cached_import("ROOT")
    owned = obj.__python_owns__
    try:
        yield
    finally:
        ROOT.SetOwnership(obj, owned)


def set_multithread(multithread:bool):
    ROOT = cached_import("ROOT")
    if (not ROOT.IsImplicitMTEnabled()) and (multithread):
        ROOT.EnableImplicitMT()
    elif (ROOT.IsImplicitMTEnabled()) and (not multithread):
        ROOT.DisableImplicitMT()

class RMultithreadEnv:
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

def _get_available_macros(macros_dir: Path) -> list[str]:
    return [h.stem for h in macros_dir.glob("*.h")]

def load_macro(macro_name: str, macros_dir: Path):
    """
    Load a C++ macro header into cppyy.


    Parameters
    ----------
    macro_name : str
        Name of the macro (without ``.h``). Also used as the expected
        top-level namespace name to verify successful loading.
    macros_dir : Path
        Directory containing the macro header files.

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

def load_macros(macros_dir: Path, macro_names: Optional[list[str]] = None):
    if macro_names is None:
        macro_names = _get_available_macros(macros_dir)
    for macro_name in macro_names:
        load_macro(macro_name, macros_dir)
