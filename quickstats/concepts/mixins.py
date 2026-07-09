from typing import Any

class ROOTObjectMixin:
    """
    Mixin class that adds ROOT conversion capabilities.
    """
    def to_root(self, *args: Any, **kwargs: Any) -> Any:
        """
        Convert the object to its corresponding ROOT representation.
        """
        raise NotImplementedError("Subclasses must implement `to_root`.")
