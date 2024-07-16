from typing import Optional, Literal, Tuple

from pydantic import BaseModel, Field, ConfigDict

from quickstats.core.typing import Scalar
from quickstats.workspace.settings import (
    DATA_SOURCE_COUNTING, DATA_SOURCE_ASCII, DATA_SOURCE_HISTOGRAM, DATA_SOURCE_NTUPLE
)

from .base_element import BaseElement

# (python 3.10+) could use annotated with Field(discriminator='...')

DESCRIPTIONS = {
    'type': 'Type of data source. Choice from "counting", "ascii", "histogram" or "root".',
    'observable': 'Observable definition (in workspace factory syntax).',
    'binning': 'Number of bins to be applied on the observable (uniform spacing defined as (range of observable)/(# of bins)). It defines the granularity of the Asimov and also the pseudo-binned dataset.',
    'inject_ghost': 'Whether to inject ghost data.',
    'scale_data': 'Scale the data by this factory.',
    'blind_range': 'Blind the data in the given range.',
    'counting': {
        'num_data': 'Number of data.'
    },
    'ascii': {
        'filename': 'Path to the input text file.',
        'has_weight': 'Whether the data is weighted.',
    },
    'histogram': {
        'filename': 'Path to the input root file containing the histogram.',
        'histname': 'Name of the histogram in the file.'
    },
    'ntuple': {
        'filename': 'Path to the input root file containing the ntuple.',
        'treename': 'Name of the tree in the ntuple.',
        'varname': 'Name of the observable variable in the tree.',
        'weightname': 'Name of the weight variable in the tree.',
        'selection': 'Selection applied to the ntuple'
    }
}

class CountingData(BaseElement):
    type: Literal[DATA_SOURCE_COUNTING] = Field(alias='Type', description=DESCRIPTIONS['type'])
    observable: str = Field(alias='Observable', description=DESCRIPTIONS['observable'])
    num_data: int = Field(alias='NumData', gt=0, description=DESCRIPTIONS['counting']['num_data'])
    inject_ghost: bool = Field(default=False, alias='InjectGhost', description=DESCRIPTIONS['inject_ghost'])
    scale_data: Scalar = Field(default=1., alias='ScaleData', description=DESCRIPTIONS['scale_data'])
    blind_range: Optional[Tuple[float, float]] = Field(default=None, alias='BlindRange', description=DESCRIPTIONS['blind_range'])

class ASCIIData(BaseElement):
    type: Literal[DATA_SOURCE_ASCII] = Field(alias='Type', description=DESCRIPTIONS['type'])
    observable: str = Field(alias='Observable', description=DESCRIPTIONS['observable'])
    binning: int = Field(alias='Binning', description=DESCRIPTIONS['binning'])
    filename: str = Field(alias='FileName', description=DESCRIPTIONS['ascii']['filename'])
    has_weight: bool = Field(default=False, alias='HasWeight', description=DESCRIPTIONS['ascii']['has_weight'])
    inject_ghost: bool = Field(default=False, alias='InjectGhost', description=DESCRIPTIONS['inject_ghost'])
    scale_data: Scalar = Field(default=1., alias='ScaleData', description=DESCRIPTIONS['scale_data'])
    blind_range: Optional[Tuple[float, float]] = Field(default=None, alias='BlindRange', description=DESCRIPTIONS['blind_range'])

class HistogramData(BaseElement):
    type: Literal[DATA_SOURCE_HISTOGRAM] = Field(alias='Type', description=DESCRIPTIONS['type'])
    observable: str = Field(alias='Observable', description=DESCRIPTIONS['observable'])
    binning: int = Field(alias='Binning', description=DESCRIPTIONS['binning'])
    filename: str = Field(alias='FileName', description=DESCRIPTIONS['histogram']['filename'])
    histname: str = Field(alias='HistName', description=DESCRIPTIONS['histogram']['histname'])
    inject_ghost: bool = Field(default=False, alias='InjectGhost', description=DESCRIPTIONS['inject_ghost'])
    scale_data: Scalar = Field(default=1., alias='ScaleData', description=DESCRIPTIONS['scale_data'])
    blind_range: Optional[str] = Field(default=None, alias='BlindRange', description=DESCRIPTIONS['blind_range'])

class NTupleData(BaseElement):
    type: Literal[DATA_SOURCE_NTUPLE] = Field(alias='Type', description=DESCRIPTIONS['type'])
    observable: str = Field(alias='Observable', description=DESCRIPTIONS['observable'])
    binning: int = Field(alias='Binning', description=DESCRIPTIONS['binning'])
    filename: str = Field(alias='FileName', description=DESCRIPTIONS['ntuple']['filename'])
    treename: str = Field(alias='TreeName', description=DESCRIPTIONS['ntuple']['treename'])
    varname: str = Field(alias='VarName', description=DESCRIPTIONS['ntuple']['varname'])
    weightname: Optional[str] = Field(default=None, alias='WeightName', description=DESCRIPTIONS['ntuple']['weightname'])
    selection: Optional[str] = Field(default=None, alias='Selection', description=DESCRIPTIONS['ntuple']['selection'])
    inject_ghost: bool = Field(default=False, alias='InjectGhost', description=DESCRIPTIONS['inject_ghost'])
    scale_data: Scalar = Field(default=1., alias='ScaleData', description=DESCRIPTIONS['scale_data'])
    blind_range: Optional[Tuple[float, float]] = Field(default=None, alias='BlindRange', description=DESCRIPTIONS['blind_range'])
