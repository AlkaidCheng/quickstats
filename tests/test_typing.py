import numpy as np
import pandas as pd
import pytest

from quickstats.core.type_validation import check_type
from quickstats.core.typing import ArrayLike, is_array_1d


@pytest.mark.parametrize(
    "value, expected",
    [
        ([1.0, 2.0], True),
        ((1.0, 2.0), True),
        (range(3), True),
        (np.zeros((2, 2)), True),
        (pd.Series([1.0, 2.0]), True),
        (3.0, True),
        (True, True),
        (np.float64(3.0), True),
        (np.int64(3), True),
        ("ab", False),
        (b"ab", False),
        ({"a": 1}, False),
        ({1.0, 2.0}, False),
        (None, False),
    ],
)
def test_array_like_instances(value, expected):
    assert isinstance(value, ArrayLike) is expected
    assert check_type(value, ArrayLike) is expected


@pytest.mark.parametrize(
    "value, expected",
    [
        ([1.0, 2.0], True),
        ((1.0, 2.0), True),
        (np.zeros(3), True),
        (np.zeros((2, 2)), False),
        ([[1.0], [2.0]], False),
        ([[1.0], [2.0, 3.0]], False),
        (np.array(1.0), False),
        (3.0, False),
        ("ab", False),
    ],
)
def test_is_array_1d(value, expected):
    assert is_array_1d(value) is expected
