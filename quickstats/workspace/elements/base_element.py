from typing import Any, List

from pydantic import BaseModel, ConfigDict

from quickstats import check_type, FlexibleDumper
from quickstats.interface.pydantic.alias_generators import to_pascal

class BaseElement(BaseModel):
    
    model_config = ConfigDict(populate_by_name=True, use_enum_values=True, validate_default=True,
                              alias_generator=to_pascal)

    _dumper = FlexibleDumper(max_depth=2, max_iteration=3, max_line=100, max_len=100)
    
    def __repr__(self) -> str:
        return self._dumper.dump(self.model_dump())