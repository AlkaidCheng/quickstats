from __future__ import annotations
from typing import TYPE_CHECKING

from pydantic import Field

from quickstats.core.datatypes import Owned
from .base_element import BaseElement

if TYPE_CHECKING:
    from .sample import Sample

DESCRIPTIONS = {
    'name': 'Workspace declaration (usually in the form Name[Value]) of the factor.',
    'correlate': 'Whether to correlate this factor across categories.'
}


class SampleFactor(BaseElement, Owned['Sample']):
    """
    Base class for factors modifying a sample (e.g., NormFactor, ShapeFactor).
    """
    name: str = Field(alias='Name', description=DESCRIPTIONS['name'])
    correlate: bool = Field(default=False, alias='Correlate', description=DESCRIPTIONS['correlate'])


class NormFactor(SampleFactor):
    """Normalization factor multiplied to the sample yield."""
    pass


class ShapeFactor(SampleFactor):
    """Shape factor modifying the sample pdf."""
    pass
