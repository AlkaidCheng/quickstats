"""
Translation module for parsing XML configurations and translating 
workspace-specific syntax into RooFit-compatible expressions.
"""
from typing import Optional, Union, Dict, List, Any, Tuple, Pattern
import re

from quickstats import GeneralEnum
from quickstats.maths.numerics import to_bool
from quickstats.utils.regex_utils import varname_pattern
from quickstats.utils.string_utils import split_str, replace_with_mapping
from quickstats.workspace.schema import (
    RESPONSE_KEYWORD,
    RESPONSE_PREFIX,
    SHAPE_SYST_KEYWORD,
    OBSERVABLE_KEYWORD,
    CATEGORY_KEYWORD,
    COMMON_SYST_DOMAIN_KEYWORD,
    COMMON_SYST_DOMAIN_NAME,
    PROCESS_KEYWORD,
    LT_OP, LE_OP, GT_OP, GE_OP, AND_OP, OR_OP,
    GLOBALOBS_PREFIX,
    CONSTRTERM_PREFIX
)

# Pre-compiled Regex Patterns
VARNAME_REGEX: Pattern = re.compile(varname_pattern)
WHITESPACE_REGEX: Pattern = re.compile(r'\s+')

class WSObjectType(GeneralEnum):
    DEFINED    = 0
    FUNCTION   = 1
    VARIABLE   = 2
    CONSTRAINT = 3

class XMLAttribType(GeneralEnum):
    STR        = 0
    BOOL       = 1
    INT        = 2
    FLOAT      = 3
    STR_LIST   = 4
    INT_LIST   = 5
    FLOAT_LIST = 6

class BracketType(GeneralEnum):
    ROUND  = (1, re.compile(r"(.+)\((.+)\)"))
    SQUARE = (2, re.compile(r"(.+)\[(.+)\]"))
    CURLY  = (3, re.compile(r"(.+){(.+)}"))
    ANGLE  = (4, re.compile(r"(.+)<(.+)>"))
    
    def __new__(cls, value: int, regex: Pattern):
        obj = object.__new__(cls)
        obj._value_ = value
        obj.regex = regex
        return obj
    
CONVERSION_OPERATORS = {
    XMLAttribType.STR: str,
    XMLAttribType.BOOL: to_bool,
    XMLAttribType.INT: int,
    XMLAttribType.FLOAT: float,
    XMLAttribType.STR_LIST: lambda s: split_str(s, sep=',', remove_empty=True),
    XMLAttribType.INT_LIST: lambda s: split_str(s, sep=',', remove_empty=True, cast=int),
    XMLAttribType.FLOAT_LIST: lambda s: split_str(s, sep=',', remove_empty=True, cast=float)
}

ARITHMETIC_KEYWORDS_MAP = {
    LT_OP: "<",
    LE_OP: "<=",
    GT_OP: ">",
    GE_OP: ">=",
    AND_OP: "&&",
    OR_OP: "||"
}

def fetch_xml_node(
    nodes: List[Dict], 
    tag: str, 
    parent_tag: str, 
    filename: str,
    allow_missing: bool = False, 
    allow_multiple: bool = False
) -> Optional[Union[Dict, List[Dict]]]:
    """
    Retrieves specific XML nodes by tag from a list of children nodes.

    Parameters
    ----------
    nodes : List[Dict]
        List of XML child nodes (as dictionaries).
    tag : str
        Target tag to search for.
    parent_tag : str
        Name of the parent tag (for error reporting).
    filename : str
        Source filename (for error reporting).
    allow_missing : bool, optional
        If True, returns None instead of raising an error when no node is found.
    allow_multiple : bool, optional
        If True, returns a list of all matching nodes. 
        If False, ensures only one node exists and returns it.

    Returns
    -------
    Optional[Union[Dict, List[Dict]]]
        Found node(s) or None.
    """
    target_nodes = [node for node in nodes if node['tag'] == tag]
    num_nodes = len(target_nodes)

    if num_nodes == 0:
        if allow_missing:
            return None
        raise RuntimeError(f'Missing "{tag}" node under root "{parent_tag}" in file "{filename}".')
    
    if num_nodes > 1 and not allow_multiple:
        raise RuntimeError(f'Multiple "{tag}" nodes found under root "{parent_tag}" in file "{filename}".')

    if allow_multiple:
        return target_nodes
        
    return target_nodes[0]

def translate_arithmetic_keywords(expr: str) -> str:
    """Replaces internal arithmetic keywords with standard operators."""
    return replace_with_mapping(expr, ARITHMETIC_KEYWORDS_MAP)

def translate_special_keywords(
    expr: str, 
    category: Optional[str] = None, 
    process: Optional[str] = None, 
    observable: Optional[str] = None
) -> str:
    """
    Resolves domain-specific keywords in a string expression.

    Replaces:
        - response:: -> expected__shape_
        - :common:   -> _allproc_
        - :observable: -> observable name
        - :category:   -> category name
        - :process:    -> process name
    """
    expr = expr.replace(RESPONSE_KEYWORD, f"{RESPONSE_PREFIX}{SHAPE_SYST_KEYWORD}_")
    expr = expr.replace(COMMON_SYST_DOMAIN_KEYWORD, COMMON_SYST_DOMAIN_NAME)
    
    if OBSERVABLE_KEYWORD in expr:
        if not observable:
            raise ValueError(f'Cannot translate "{OBSERVABLE_KEYWORD}": observable not specified.')
        expr = expr.replace(OBSERVABLE_KEYWORD, observable)
        
    if CATEGORY_KEYWORD in expr:
        if not category:
            raise ValueError(f'Cannot translate "{CATEGORY_KEYWORD}": category not specified.')
        expr = expr.replace(CATEGORY_KEYWORD, category)
        
    if PROCESS_KEYWORD in expr:
        if not process:
            raise ValueError(f'Cannot translate "{PROCESS_KEYWORD}": process not specified.')
        expr = expr.replace(PROCESS_KEYWORD, process)
        
    return expr

def get_xml_node_attrib(
    node: Dict, 
    attrib_names: Union[str, List[str]],
    required: bool = True, 
    default: Optional[Any] = None,
    dtype: Union[XMLAttribType, str] = 'str'
) -> Any:
    """
    Extracts and converts an attribute from an XML node dictionary.

    Parameters
    ----------
    node : Dict
        XML node dictionary.
    attrib_names : Union[str, List[str]]
        Attribute key or list of alias keys to search for.
    required : bool, optional
        If True, raises error if attribute is missing.
    default : Any, optional
        Default value if attribute is missing (and not required).
    dtype : Union[XMLAttribType, str], optional
        Target data type for conversion.

    Returns
    -------
    Any
        The extracted and converted attribute value.
    """
    attributes = node.get('attrib', {})
    if isinstance(attrib_names, str):
        attrib_names = [attrib_names]

    # Find first matching attribute alias
    attrib_value = default
    attrib_found = False
    
    for name in attrib_names:
        if name in attributes:
            if attrib_found:
                raise RuntimeError(
                    f"Ambiguous attributes: multiple aliases defined for {attrib_names} "
                    f"in node '{node.get('tag')}'."
                )
            attrib_value = attributes[name]
            attrib_found = True

    if not attrib_found and required:
        aliases = "/".join(f'"{a}"' for a in attrib_names)
        raise RuntimeError(f'Attribute {aliases} not found in node "{node.get("tag")}".')

    if not isinstance(attrib_value, str):
        return attrib_value

    # Clean whitespace
    attrib_value = WHITESPACE_REGEX.sub('', attrib_value)

    # Type Conversion
    type_enum = XMLAttribType.parse(dtype)
    converter = CONVERSION_OPERATORS[type_enum]
    converted_value = converter(attrib_value)

    # Post-process strings for arithmetic keywords
    if isinstance(converted_value, str):
        return translate_arithmetic_keywords(converted_value)
        
    return converted_value

def translate_xml_node_attrib(
    node: Dict, 
    attrib_names: Union[str, List[str]],
    required: bool = True, 
    default: Optional[str] = None,
    category: Optional[str] = None, 
    process: Optional[str] = None, 
    observable: Optional[str] = None
) -> Optional[str]:
    """
    Extracts an XML attribute and resolves special keywords within it.
    """
    expr = get_xml_node_attrib(node, attrib_names, required=required, default=default, dtype='str')
    if expr is None:
        return None
    return translate_special_keywords(expr, category=category, process=process, observable=observable)

def extract_observable_name(expr: str) -> str:
    """Extracts the variable name from a factory expression."""
    varnames = VARNAME_REGEX.findall(expr)
    if len(varnames) != 1:
        raise ValueError(f'Failed to extract unique variable name from expression: "{expr}"')
    return varnames[0]

def decompose_function_expr(expr: str) -> List[str]:
    """
    Extracts dependency terms from a RooFit functional expression.
    Example: "sum::model(a, b)" -> ["a", "b"]
    """
    start = expr.find("(")
    end = expr.rfind(")")
    
    if start < 0 or end < 0 or end <= start:
        raise RuntimeError(f'Invalid function expression format: "{expr}"')
        
    inner_content = expr[start + 1 : end]
    tokens = split_str(inner_content, sep=',', remove_empty=True)
    
    # Handle EXPR::name(...) special case where first arg is formula string
    lower_expr = expr.lower()
    if lower_expr.startswith("expr::"):
        # Skip the first token (the formula string)
        return tokens[1:] if len(tokens) > 1 else []
        
    return tokens
    
def get_object_name_type(expr: str) -> Tuple[str, str]:
    """
    Parses a RooFit factory expression to determine object name and type.

    Returns
    -------
    Tuple[str, str]
        (Object Name, Object Type)
        Types: 'function', 'variable', 'defined'
    """
    # Function: Type::Name(...)
    if "::" in expr and "(" in expr:
        object_type = "function"
        # Extract name between :: and (
        try:
            object_name = expr.split("::", 1)[1].split("(", 1)[0]
        except IndexError:
             raise RuntimeError(f'Syntax error in function expression: "{expr}"')

    # Variable: Name[x,y] or Name[val]
    elif "[" in expr:
        object_type = "variable"
        object_name = expr.split("[", 1)[0]

    # Invalid Syntax Check (colon without double colon)
    elif ":" in expr and "::" not in expr:
        raise RuntimeError(f'Syntax error: missing double colon in expression "{expr}"')

    # Defined Object (Reference): Name
    else:
        object_type = "defined"
        object_name = expr

    # Validation
    if len(VARNAME_REGEX.findall(object_name)) != 1:
        raise RuntimeError(f'Invalid object name extracted: "{object_name}" from "{expr}"')
        
    return object_name, object_type

def item_has_dependent(expr: str, reference_list: List[str]) -> bool:
    """
    Checks if a RooFit expression depends on any object in the reference list.
    """
    _, item_type = get_object_name_type(expr)
    
    # Variables and simple definitions don't have dependents in this context
    if item_type in ['variable', 'defined']:
        return False
        
    dependencies = decompose_function_expr(expr)
    
    for dep_name in dependencies:
        for ref_expr in reference_list:
            ref_name, _ = get_object_name_type(ref_expr)
            if dep_name == ref_name:
                return True
                
    return False

def get_glob_name(nuis_name: str) -> str:
    """Generates global observable name from nuisance parameter name."""
    return f"{GLOBALOBS_PREFIX}{nuis_name}"

def get_constr_name(nuis_name: str) -> str:
    """Generates constraint term name from nuisance parameter name."""
    return f"{CONSTRTERM_PREFIX}{nuis_name}"

def get_nuis_name_from_constr_name(constr_name: str) -> str:
    """Extracts nuisance parameter name from constraint term name."""
    return constr_name.replace(CONSTRTERM_PREFIX, "")