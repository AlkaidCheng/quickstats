from typing import Dict
import cppyy

def get_std_object_map(source:Dict, typename:str):
    std = cppyy.gbl.std
    object_map = std.map(f"string, {typename}*")()
    object_map.keepalive = list()
    for key, obj in source.items():
        object_map.keepalive.append(obj)
        # Assign via map indexing rather than inserting an explicit
        # std::pair<const string, T*>: cppyy in ROOT 6.40 rejects constructing
        # that pair from Python (the T* second element is a non-const pointer
        # reference it cannot represent), which broke every map import. operator[]
        # is the portable form and works across the supported ROOT range.
        object_map[key] = obj
    return object_map
