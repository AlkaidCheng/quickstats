from typing import Optional

import numpy as np

from quickstats.maths.numerics import get_proper_ranges

def get_analysis_region_splitting_1D(value_range:Optional[list[float]], signal_range:Optional[list[float]]=None,
                                     nominal_value:Optional[float]=None):
    value_ranges = None
    if value_range is not None:
        value_ranges = get_proper_ranges(value_range, nominal_value)
        if value_ranges.shape != (1, 2):
            raise ValueError("value range must be list of size 2")
    if signal_range is not None:
        if value_ranges is None:
            raise RuntimeError("can not define signal range without defining value range")
        signal_ranges = get_proper_ranges(signal_range)
        if signal_ranges.shape != (1, 2):
            raise ValueError("signal range must be list of size 2")
        combined_range = np.array([[value_ranges[0][0], signal_ranges[0][0]],
                                   [signal_ranges[0][0], signal_ranges[0][1]],
                                   [signal_ranges[0][1], value_ranges[0][1]]])
        return get_proper_ranges(combined_range, no_overlap=True)
    return value_ranges
