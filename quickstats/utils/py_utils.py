import gc
import sys
import inspect

def get_argnames(obj, required_only:bool=False):
    sig = inspect.signature(obj)
    if required_only:
        argnames = [
            name for name, param in sig.parameters.items()
            if param.default is param.empty and
            param.kind in [param.POSITIONAL_OR_KEYWORD, param.POSITIONAL_ONLY]
        ]
    else:  
        argnames = [
            name for name, param in sig.parameters.items()
            if param.kind in [param.POSITIONAL_OR_KEYWORD, param.POSITIONAL_ONLY]
        ]

    # remove self in case of a class object
    if isinstance(obj, type):
        argnames = argnames[1:]

    return argnames

def get_reference_count(obj):
    return sys.getrefcount(obj)

def get_referrers(obj):
    return gc.get_referrers(obj)