import sys
import traceback
from typing import Optional
from contextlib import contextmanager

from quickstats import module_exists
from quickstats.utils.root_utils import get_output_redirector


@contextmanager
def redirect_log(log_path: Optional[str] = None):
    """Context manager to redirect stdout to a log file and handle ROOT output redirection."""
    redirect = get_output_redirector() if log_path and module_exists("ROOT") else None
    log_file = None
    _stdout = sys.stdout
    try:
        if log_path:
            log_file = open(log_path, 'w')
            sys.stdout = log_file
            if redirect is not None:
                redirect(log_path)
        yield sys.stdout
    except Exception:
        # Capture and print full traceback to the redirected stdout (or default stdout)
        traceback.print_exc(file=sys.stdout)
    finally:
        sys.stdout = _stdout
        if log_file is not None:
            log_file.close()
            if redirect is not None:
                redirect()
