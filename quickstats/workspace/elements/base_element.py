from typing import Any, List

from pydantic import BaseModel, ConfigDict

from quickstats import check_type
from quickstats.interface.pydantic.alias_generators import to_pascal

class BaseElement(BaseModel):
    
    model_config = ConfigDict(populate_by_name=True, use_enum_values=True, validate_default=True,
                              alias_generator=to_pascal)