import numbers
from typing import Union, final, Any
from numpy.typing import ArrayLike

__all__ = ["Numeric", "Scalar", "Real", "ArrayLike", "NOTSET", "NOTSETTYPE"]

Numeric = Union[int, float]

Scalar = Numeric

Real = numbers.Real

@final
class NOTSETTYPE:
    """A type used as a sentinel for unspecified values."""
    
    def __copy__(self):
        return self
        
    def __deepcopy__(self, memo: Any):
        return self

NOTSET = NOTSETTYPE()