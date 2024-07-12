from typing import Dict, List
import copy

from quickstats import check_type
from quickstats.utils.common_utils import load_json_or_yaml_file

def parse_import_items(data:Dict, keyword='%import%'):
    parsed_data = {}
    for key, value in data.items():
        value = copy.deepcopy(value)
        if (key != keyword):
            if key not in parsed_data:
                parsed_data[key] = value
            elif not isinstance(value, list):
                raise ValueError(f'Multiple values found for the "{key}".')
            else:
                parsed_data[key].extend(value)
        else:
            filenames = value
            if not check_type(filenames, List[str]):
                raise ValueError(f'Items to import must be specified by a list of filenames, but got: '
                                 f'{filenames}')
            for filename in filenames:
                imported_data = load_json_or_yaml_file(filename)
                if not isinstance(imported_data, dict):
                    raise ValueError(f'Data imported (from "{filename}") must be a dictionary, but got: '
                                     f'{type(filenames).__name__}')
                for key, value in imported_data.items():
                    if key not in parsed_data:
                        parsed_data[key] = value
                    elif isinstance(parsed_data[key], list) and isinstance(value, list):
                        parsed_data[key].extend(value)
                    else:
                        raise ValueError(f'Cannot override existing value for "{key}" with imported data')
    return parsed_data