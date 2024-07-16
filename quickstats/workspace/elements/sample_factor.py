from pydantic import Field

from .base_element import BaseElement

DESCRIPTIONS = {
    'name': 'Workspace declaration (usually in the form Name[Value]) of the factor.',
    'correlate': 'Whether to correlate this factor across categories.'
}

class NormFactor(BaseElement):
    name : str = Field(alias='Name', deescription=DESCRIPTIONS['name'])
    correlate : bool = Field(default=False, alias='Correlate', description=DESCRIPTIONS['correlate'])

class ShapeFactor(BaseElement):
    name : str = Field(alias='Name', deescription=DESCRIPTIONS['name'])
    correlate : bool = Field(default=False, alias='Correlate', description=DESCRIPTIONS['correlate'])