
from .registry import Registry

REGISTRY = Registry()

REGISTRY['default'] = {
    'status': 'int',
    'loc': (0.05, 0.95),
    # the size of the collaboration name and status: ATLASLabel (AtlasLabels.C)
    # draws both at the ATLAS style text size, 0.05 of the pad's shorter side
    # (tsize in AtlasStyle.C,
    # https://gitlab.cern.ch/atlas-publications-committee/atlasrootstyle/-/blob/aed963a89317ead8c68401d4bd264dfd89baf48e/AtlasStyle.C#L51),
    # which ROOT draws at 0.047 of a 4:3 canvas's height: 28 pt on the default
    # 600 pt figure
    'fontsize': 28
}

REGISTRY.use('default')

REGISTRY['atlas'] = REGISTRY.data & {
    'collab': 'ATLAS'
}

REGISTRY['atlas_run2'] = REGISTRY.data & {
    'collab': 'ATLAS',
    'energy' : '13 TeV',
    'lumi' : "140 fb$^{-1}$",
}

REGISTRY['atlas_run3'] = REGISTRY.data & {
    'collab': 'ATLAS',
    'energy' : '13.6 TeV'
}

REGISTRY['cms'] = REGISTRY.data & {
    'collab': 'CMS'
}

get = REGISTRY.get
use = REGISTRY.use
parse = REGISTRY.parse
chain = REGISTRY.chain
