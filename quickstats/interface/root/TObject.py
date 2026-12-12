from typing import Any, Optional, Union

from quickstats import AbstractObject

class TObject(AbstractObject):

    obj: Any

    def __init__(self,
                 verbosity:Optional[Union[int, str]]="INFO",
                 **kwargs):
        super().__init__(verbosity=verbosity)
        self.obj = None
        self.initialize(**kwargs)

    def initialize(self, *args: Any, **kwargs: Any) -> None:
        pass

    def get(self) -> Any:
        return self.obj
