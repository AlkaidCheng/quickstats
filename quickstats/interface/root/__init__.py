import sys
from pathlib import Path

from quickstats import load_corelib
from quickstats.core.modules import require_module

require_module("ROOT")

from .helper import load_macros
from .TObject import TObject
from .TArrayData import TArrayData
from .TMatrixSym import TMatrixSym
from .TH1 import TH1
from .TH2 import TH2
from .TF1 import TF1
from .TFile import TFile
from .TTree import TTree
from .TChain import TChain
from .RooAbsBinning import RooAbsBinning
from .RooAbsArg import RooAbsArg
from .RooRealVar import RooRealVar
from .RooAbsData import RooAbsData, DataErrorType
from .RooDataSet import RooDataSet
from .RooDataHist import RooDataHist
from .RooCategory import RooCategory
from .RooAbsPdf import RooAbsPdf, ExtendedMode, AsimovGenMethod
from .RooArgSet import RooArgSet
from .RooWorkspace import RooWorkspace
from .RooMsgService import RooMsgService
from .ModelConfig import ModelConfig
from .RDataFrame import RDataFrame, RDataFrameBackend
from .RooFitResult import RooFitResult

_MACROS_DIR = Path(__file__).parent / "macros"
if sys.platform == "win32":
    # Cling needs the workspace dictionaries before it parses the RooFit headers.
    # Load them in the parent so spawned workers find the compiled DLLs.
    from quickstats import get_workspace_extensions
    from quickstats.utils.root_utils import load_macro as _load_extension

    load_corelib()
    for _extension in get_workspace_extensions():
        _load_extension(_extension)
    load_macros(_MACROS_DIR)
else:
    load_macros(_MACROS_DIR)
    load_corelib()
