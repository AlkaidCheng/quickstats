"""
Schema definitions for the workspace builder.
Contains constants, enums, and configuration keys used throughout the workspace construction process.
"""
from quickstats import CaseInsensitiveStrEnum, DescriptiveEnum

# ==============================================================================
# Math & Logic Constants
# ==============================================================================
EPSILON = 1e-8

# Logic Operations (Internal Tokens)
LT_OP = ":lt:"
LE_OP = ":le:"
GT_OP = ":gt:"
GE_OP = ":ge:"
AND_OP = ":and:"
OR_OP = ":or:"

# ==============================================================================
# Keywords & Configuration Tags
# ==============================================================================
# Domain Keywords
SELF_SYST_DOMAIN_KEYWORD = ":self:"
COMMON_SYST_DOMAIN_KEYWORD = ":common:"
PROCESS_KEYWORD = ":process:"
RESPONSE_KEYWORD = "response::"
OBSERVABLE_KEYWORD = ":observable:"
CATEGORY_KEYWORD = ":category:"

# Systematic Locations
NORM_SYST_KEYWORD = "yield"
SHAPE_SYST_KEYWORD = "shape"

# Other
OTHER = "other"

# ==============================================================================
# Naming Prefixes & Conventions
# ==============================================================================
RESPONSE_PREFIX = "expected__"
CONSTRTERM_PREFIX = "constr__"
GLOBALOBS_PREFIX = "RNDM__"
VARIATIONHI_PREFIX = "varHi__"
VARIATIONLO_PREFIX = "varLo__"
YIELD_PREFIX = "yield__"
PDF_PREFIX = "pdf__"
EXPECTATION_PREFIX = "expectation__"
UNCERT_HI_PREFIX = "uncertHi__"
UNCERT_LO_PREFIX = "uncertLo__"
UNCERT_SYM_PREFIX = "uncertSymm__"

# Standard Object Names
SUM_PDF_NAME = "_modelSB"
FINAL_PDF_NAME = "_model"
COMBINED_PDF_NAME = "CombinedPdf"
CATEGORY_STORE_NAME = "channellist"
OBS_DATASET_NAME = "obsdata"
LUMI_NAME = "_luminosity"
COMMON_SYST_DOMAIN_NAME = "_allproc_"
DEFAULT_COUNTING_MODEL_NAME = "UniformModel"
GLOBALNOMZERO = 'globalNom0'
GLOBALNOMONE = 'globalNom1'

# Factor Prefixes
NORM_PREFIX = "_norm"
XS_PREFIX = "_xs"
BR_PREFIX = "_br"
EFFICIENCY_PREFIX = "_eff"
ACCEPTANCE_PREFIX = "_A"
CORRECTION_PREFIX = "_C"

# Range Names
RANGE_NAME_SB_LO = "SBLo"
RANGE_NAME_SB_HI = "SBHi"
RANGE_NAME_BLIND = "Blind"

# Workspace Set Names
OBS_SET = "Observables"
POI_SET = "POI"
NUIS_SET = "nuisanceParameters"
GLOB_SET = "globalObservables"
CONSTR_SET = "constraintPdfs"

# Internal Tags
PRODTAG = "__prod"
BETATAG = "__beta"

# ==============================================================================
# Asimov Actions
# ==============================================================================
GEN_ASIMOV_ACTION = "genasimov"
FLOAT_ASIMOV_ACTION = "float"
RAW_ASIMOV_ACTION = "raw"
FIT_ASIMOV_ACTION = "fit"
RESET_ASIMOV_ACTION = "reset"
FIX_SYST_ASIMOV_ACTION = "fixsyst"
FIX_ALL_ASIMOV_ACTION = "fixall"
MATCH_GLOB_ASIMOV_ACTION = "matchglob"
SAVE_SNAPSHOT_ASIMOV_ACTION = "savesnapshot"

class AsimovAlgorithmType(CaseInsensitiveStrEnum):
    ROOSTATS = "roostats"
    QUICKSTATS = "quickstats"

ASIMOV_ALGO_ROOSTATS = AsimovAlgorithmType.ROOSTATS.value
ASIMOV_ALGO_QUICKSTATS = AsimovAlgorithmType.QUICKSTATS.value

# ==============================================================================
# Analysis & Data Types
# ==============================================================================
class AnalysisType(CaseInsensitiveStrEnum):
    Shape = 'shape'
    Counting = 'counting'

SHAPE_ANALYSIS = AnalysisType.Shape.value
COUNTING_ANALYSIS = AnalysisType.Counting.value

class DataSourceType(CaseInsensitiveStrEnum):
    DATA_SOURCE_COUNTING = "counting"
    DATA_SOURCE_ASCII = "ascii"
    DATA_SOURCE_HISTOGRAM = "histogram"
    DATA_SOURCE_NTUPLE = "root"
    DATA_SOURCE_ARRAY = "array"

DATA_SOURCE_COUNTING = DataSourceType.DATA_SOURCE_COUNTING.value
DATA_SOURCE_ASCII = DataSourceType.DATA_SOURCE_ASCII.value
DATA_SOURCE_HISTOGRAM = DataSourceType.DATA_SOURCE_HISTOGRAM.value
DATA_SOURCE_NTUPLE = DataSourceType.DATA_SOURCE_NTUPLE.value
DATA_SOURCE_ARRAY = DataSourceType.DATA_SOURCE_ARRAY.value

class DataStorageType(CaseInsensitiveStrEnum):
    Tree      = 'tree'
    Vector    = 'vector'
    Composite = 'composite'

# ==============================================================================
# Model & PDF Types
# ==============================================================================
class ModelType(CaseInsensitiveStrEnum):
    USERDEF_MODEL = "userdef"
    EXTERNAL_MODEL = "external"
    HISTOGRAM_MODEL = "histogram"
    COUNTING_MODEL = "counting"

USERDEF_MODEL = ModelType.USERDEF_MODEL.value
EXTERNAL_MODEL = ModelType.EXTERNAL_MODEL.value
HISTOGRAM_MODEL = ModelType.HISTOGRAM_MODEL.value
COUNTING_MODEL = ModelType.COUNTING_MODEL.value

class PDFType(CaseInsensitiveStrEnum):
    PDF_USERDEF = "userdef"
    PDF_EXTERNAL = "external"

PDF_USERDEF = PDFType.PDF_USERDEF.value
PDF_EXTERNAL = PDFType.PDF_EXTERNAL.value

class ExternalModelActionType(CaseInsensitiveStrEnum):
    Item = 'item'
    Fix = 'fix'
    Rename = 'rename'
    ExtSyst = 'extsyst'

EXT_MODEL_ACTION_ITEM = ExternalModelActionType.Item.value
EXT_MODEL_ACTION_FIX = ExternalModelActionType.Fix.value
EXT_MODEL_ACTION_RENAME = ExternalModelActionType.Rename.value
EXT_MODEL_ACTION_EXTSYST = ExternalModelActionType.ExtSyst.value

class SampleFactorType(DescriptiveEnum):
    NormFactor  = (0, "Normalization factor")
    ShapeFactor = (1, "Shape factor")

# ==============================================================================
# Systematics & Constraints
# ==============================================================================
class ConstrType(CaseInsensitiveStrEnum):
    """String identifiers for constraint types."""
    CONSTR_GAUSSIAN = "gaus"
    CONSTR_LOGN = "logn"
    CONSTR_ASYM = "asym"
    CONSTR_DFD = "dfd"

CONSTR_GAUSSIAN = ConstrType.CONSTR_GAUSSIAN.value
CONSTR_LOGN = ConstrType.CONSTR_LOGN.value
CONSTR_ASYM = ConstrType.CONSTR_ASYM.value
CONSTR_DFD = ConstrType.CONSTR_DFD.value

class ConstraintType(DescriptiveEnum):
    """
    Complex constraint definitions mapping string keywords to interpolation codes.
    
    Attributes
    ----------
    value : int
        Enum integer ID.
    description : str
        Human readable description.
    keyword : str
        String identifier used in configuration files (e.g., 'logn').
    resp_func_interp_code : int
        Interpolation code for legacy ResponseFunction.
    piecewise_interp_code : int
        Interpolation code for PiecewiseInterpolation (ROOT 6).
    """
    LogN  = (0, "Lognormal constraint", CONSTR_LOGN, 1, 1)
    Asym  = (1, "Asymmetric constraint", CONSTR_ASYM, 4, 5)
    Gaus  = (2, "Gaussian constraint", CONSTR_GAUSSIAN, 0, 0)
    DFD   = (3, "Double Fermi-Dirac constraint", CONSTR_DFD, 0, 0)
    Other = (4, "Unclassified constraint type", OTHER, -1, -1)
    
    def __new__(
        cls, 
        value: int, 
        description: str, 
        keyword: str, 
        resp_func_interp_code: int, 
        piecewise_interp_code: int
    ):
        obj = object.__new__(cls)
        obj._value_ = value
        obj.description = description
        obj.keyword = keyword
        obj.resp_func_interp_code = resp_func_interp_code
        obj.piecewise_interp_code = piecewise_interp_code
        return obj

class SystematicType(DescriptiveEnum):
    """
    Classification of systematic uncertainties (Yield vs Shape).
    """
    Norm  = (0, "Normalization systematic", NORM_SYST_KEYWORD)
    Shape = (1, "Shape systematic", SHAPE_SYST_KEYWORD)
    Other = (2, "Unclassified systematic type", OTHER)
    
    def __new__(cls, value: int, description: str, keyword: str):
        obj = object.__new__(cls)
        obj._value_ = value
        obj.description = description
        obj.keyword = keyword
        return obj

class SystematicConvention(DescriptiveEnum):
    """
    Convention for specifying systematic variation signs.
    """
    DIRECT = (
        1, 
        "Variations directly represent +1sigma (upper) and -1sigma (lower) impacts "
        "without sign manipulation. Signs are preserved as specified."
    )
    ADAPTIVE = (
        2,
        "Variations are adjusted based on correlation. Anti-correlated "
        "variations (positive lower, negative upper) are swapped to ensure "
        "the upper variation is negative, enabling proper handling by response "
        "functions with multiplicative factors."
    )

class ErrorType(DescriptiveEnum):
    """
    Direction of systematic error variation.
    """
    Upper = (0, "Upper Error", UNCERT_HI_PREFIX)
    Lower = (1, "Lower Error", UNCERT_LO_PREFIX)
    
    def __new__(cls, value: int, description: str, prefix: str):
        obj = object.__new__(cls)
        obj._value_ = value
        obj.description = description
        obj.prefix = prefix
        return obj