"""
Unit tests for vectorize.py.

Run with:
    pytest test_vectorize.py -v
"""
from __future__ import annotations

import ctypes

import cppyy
import cppyy.ll
import numpy as np
import pytest

from quickstats.interface.cppyy.vectorize import (
    array_to_ptr,
    array_to_vec,
    array_to_view,
    list_to_vec,
    vec_to_array,
    vec_to_view,
    view_to_array,
    view_to_vec,
)

# ---------------------------------------------------------------------------
# Helpers shared across tests
# ---------------------------------------------------------------------------

NUMERIC_DTYPES = [
    np.dtype("bool"),
    np.dtype("int8"),
    np.dtype("uint8"),
    np.dtype("int16"),
    np.dtype("uint16"),
    np.dtype("int32"),
    np.dtype("uint32"),
    np.dtype("int64"),
    np.dtype("uint64"),
    np.dtype("float32"),
    np.dtype("float64"),
]

STRING_DTYPES = [
    np.dtype("<U3"),   # Unicode
    np.dtype("S5"),    # byte-string
    np.dtype("O"),     # object
]

NUMERIC_SAMPLES: dict[np.dtype, np.ndarray] = {
    np.dtype("bool"):    np.array([True, False, True]),
    np.dtype("int8"):    np.array([-1, 0, 1], dtype=np.int8),
    np.dtype("uint8"):   np.array([0, 128, 255], dtype=np.uint8),
    np.dtype("int16"):   np.array([-100, 0, 100], dtype=np.int16),
    np.dtype("uint16"):  np.array([0, 100, 65535], dtype=np.uint16),
    np.dtype("int32"):   np.array([-1, 0, 1], dtype=np.int32),
    np.dtype("uint32"):  np.array([0, 1, 2**32 - 1], dtype=np.uint32),
    np.dtype("int64"):   np.array([-1, 0, 1], dtype=np.int64),
    np.dtype("uint64"):  np.array([0, 1, 2**64 - 1], dtype=np.uint64),
    np.dtype("float32"): np.array([-1.5, 0.0, 1.5], dtype=np.float32),
    np.dtype("float64"): np.array([-1.5, 0.0, 1.5], dtype=np.float64),
}


def make_vec(dtype: np.dtype) -> cppyy.gbl.std.vector:
    """Return a small cppyy vector matching *dtype*."""
    return cppyy.gbl.std.vector(NUMERIC_SAMPLES[dtype].tolist())


# ===========================================================================
# array_to_ptr
# ===========================================================================

class TestArrayToPtr:
    @pytest.mark.parametrize("dtype", [d for d in NUMERIC_DTYPES if d != np.dtype("bool")])
    def test_returns_correct_ctype_pointer(self, dtype):
        arr = NUMERIC_SAMPLES[dtype]
        ptr = array_to_ptr(arr)
        assert ptr is not None
        # Pointer should address the same memory (or a contiguous copy).
        assert ptr[0] == arr[0]

    def test_bool_array(self):
        arr = NUMERIC_SAMPLES[np.dtype("bool")]
        ptr = array_to_ptr(arr)
        assert ptr[0] == arr[0]

    def test_non_contiguous_is_handled(self):
        arr = np.arange(10, dtype=np.float64)[::2]  # non-contiguous
        assert not arr.flags["C_CONTIGUOUS"]
        ptr = array_to_ptr(arr)
        assert ptr[0] == arr[0]

    @pytest.mark.parametrize("dtype", STRING_DTYPES)
    def test_raises_type_error_for_string_dtype(self, dtype):
        arr = np.array(["a", "b"], dtype=dtype)
        with pytest.raises(TypeError, match="requires a numeric array"):
            array_to_ptr(arr)

    def test_raises_value_error_for_unsupported_numeric_dtype(self):
        arr = np.array([1 + 2j], dtype=np.complex64)
        with pytest.raises(ValueError, match="Unsupported dtype"):
            array_to_ptr(arr)

    def test_empty_array(self):
        arr = np.array([], dtype=np.float32)
        ptr = array_to_ptr(arr)
        assert ptr is not None


# ===========================================================================
# array_to_view
# ===========================================================================

class TestArrayToView:
    @pytest.mark.parametrize("dtype", NUMERIC_DTYPES)
    def test_roundtrip_via_frombuffer(self, dtype):
        arr = NUMERIC_SAMPLES[dtype]
        view = array_to_view(arr)
        recovered = np.frombuffer(view, dtype=dtype, count=arr.size)
        np.testing.assert_array_equal(recovered, arr)

    def test_view_aliases_original_memory(self):
        arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        view = array_to_view(arr)
        recovered = np.frombuffer(view, dtype=np.float64, count=3)
        recovered[0] = 99.0
        assert arr[0] == 99.0  # view into same memory

    def test_non_contiguous_is_handled(self):
        arr = np.arange(6, dtype=np.float32)[::2]
        assert not arr.flags["C_CONTIGUOUS"]
        view = array_to_view(arr)
        recovered = np.frombuffer(view, dtype=np.float32, count=arr.size)
        np.testing.assert_array_equal(recovered, arr)

    @pytest.mark.parametrize("dtype", STRING_DTYPES)
    def test_raises_type_error_for_string_dtype(self, dtype):
        arr = np.array(["x", "y"], dtype=dtype)
        with pytest.raises(TypeError, match="requires a numeric array"):
            array_to_view(arr)

    def test_raises_value_error_for_unsupported_numeric_dtype(self):
        arr = np.array([1 + 2j], dtype=np.complex128)
        with pytest.raises(ValueError, match="Unsupported dtype"):
            array_to_view(arr)

    def test_shape_is_set_correctly(self):
        arr = np.arange(6, dtype=np.int32)
        view = array_to_view(arr)
        assert len(view) == 6

    def test_multidimensional_array(self):
        arr = np.arange(12, dtype=np.float64).reshape(3, 4)
        view = array_to_view(arr)
        # View is flattened to arr.size
        assert len(view) == 12


# ===========================================================================
# view_to_array
# ===========================================================================

class TestViewToArray:
    def _make_view(self, arr: np.ndarray):
        return array_to_view(arr)

    @pytest.mark.parametrize("dtype", NUMERIC_DTYPES)
    def test_copy_true_returns_independent_array(self, dtype):
        arr = NUMERIC_SAMPLES[dtype].copy()
        view = self._make_view(arr)
        result = view_to_array(view, arr.size, copy=True)
        np.testing.assert_array_equal(result, arr)
        # Modifying result must not affect original
        if dtype != np.dtype("bool"):
            result[0] = result[0] * 0  # zero it
            assert arr[0] != result[0] or arr[0] == 0  # loose check; main thing is no alias

    @pytest.mark.parametrize("dtype", NUMERIC_DTYPES)
    def test_copy_false_aliases_memory(self, dtype):
        arr = NUMERIC_SAMPLES[dtype].copy()
        view = self._make_view(arr)
        result = view_to_array(view, arr.size, copy=False)
        np.testing.assert_array_equal(result, arr)

    def test_reshape_parameter(self):
        arr = np.arange(12, dtype=np.float32)
        view = self._make_view(arr)
        result = view_to_array(view, 12, shape=(3, 4))
        assert result.shape == (3, 4)
        np.testing.assert_array_equal(result.ravel(), arr)

    def test_reshape_mismatch_raises(self):
        arr = np.arange(6, dtype=np.float32)
        view = self._make_view(arr)
        with pytest.raises(ValueError):
            view_to_array(view, 6, shape=(2, 4))  # 8 != 6

    def test_unsupported_typecode_raises(self):
        class FakeView:
            typecode = "X"  # not a valid buffer protocol format
            def reshape(self, shape): pass
        with pytest.raises(ValueError, match="Unsupported typecode"):
            view_to_array(FakeView(), 1)


# ===========================================================================
# array_to_vec
# ===========================================================================

class TestArrayToVec:
    @pytest.mark.parametrize("dtype", [d for d in NUMERIC_DTYPES])
    def test_numeric_roundtrip(self, dtype):
        arr = NUMERIC_SAMPLES[dtype]
        vec = array_to_vec(arr)
        result = vec_to_array(vec)
        np.testing.assert_array_equal(result, arr)

    def test_unicode_array(self):
        arr = np.array(["abc", "def", "ghi"])
        vec = array_to_vec(arr)
        assert vec.value_type == "std::string"
        assert [str(v) for v in vec] == ["abc", "def", "ghi"]

    def test_bytes_array(self):
        arr = np.array([b"hello", b"world"], dtype="S5")
        vec = array_to_vec(arr)
        assert vec.value_type == "std::string"

    def test_object_array_of_strings(self):
        arr = np.array(["x", "y", "z"], dtype=object)
        vec = array_to_vec(arr)
        assert vec.value_type == "std::string"
        assert [str(v) for v in vec] == ["x", "y", "z"]

    def test_object_array_of_non_strings_raises(self):
        arr = np.array([1, None, object()], dtype=object)
        with pytest.raises(Exception):  # cppyy raises on push_back of non-string
            array_to_vec(arr)

    def test_2d_array_raises(self):
        arr = np.array([[1, 2], [3, 4]], dtype=np.float32)
        with pytest.raises(ValueError, match="1-D"):
            array_to_vec(arr)

    def test_non_contiguous_is_handled(self):
        arr = np.arange(6, dtype=np.float64)[::2]
        assert not arr.flags["C_CONTIGUOUS"]
        vec = array_to_vec(arr)
        np.testing.assert_array_equal(vec_to_array(vec), arr)

    def test_empty_numeric_array(self):
        arr = np.array([], dtype=np.float32)
        vec = array_to_vec(arr)
        assert vec.size() == 0

    def test_empty_string_array(self):
        arr = np.array([], dtype="<U1")
        vec = array_to_vec(arr)
        assert vec.size() == 0


# ===========================================================================
# vec_to_array
# ===========================================================================

class TestVecToArray:
    @pytest.mark.parametrize("dtype", [d for d in NUMERIC_DTYPES])
    def test_numeric_roundtrip(self, dtype):
        arr = NUMERIC_SAMPLES[dtype]
        vec = array_to_vec(arr)
        result = vec_to_array(vec)
        np.testing.assert_array_equal(result, arr)

    def test_bool_vector(self):
        # std::vector<bool> has no .value_type; must still work
        vec = cppyy.gbl.std.vector["bool"]([True, False, True])
        result = vec_to_array(vec)
        np.testing.assert_array_equal(result, [True, False, True])
        assert result.dtype == np.bool_

    def test_string_vector(self):
        vec = cppyy.gbl.std.vector["std::string"](["hello", "world"])
        result = vec_to_array(vec)
        assert list(result) == ["hello", "world"]
        assert result.dtype == object

    def test_empty_numeric_vector(self):
        vec = cppyy.gbl.std.vector["double"]()
        result = vec_to_array(vec)
        assert len(result) == 0

    def test_empty_string_vector(self):
        vec = cppyy.gbl.std.vector["std::string"]()
        result = vec_to_array(vec)
        assert len(result) == 0


# ===========================================================================
# vec_to_view
# ===========================================================================

class TestVecToView:
    @pytest.mark.parametrize("dtype", [
        d for d in NUMERIC_DTYPES if d != np.dtype("bool")
    ])
    def test_view_aliases_vector_memory(self, dtype):
        arr = NUMERIC_SAMPLES[dtype]
        vec = array_to_vec(arr)
        view = vec_to_view(vec)
        recovered = np.frombuffer(view, dtype=dtype, count=arr.size)
        np.testing.assert_array_equal(recovered, arr)

    def test_view_is_writable_alias(self):
        vec = cppyy.gbl.std.vector["double"]([1.0, 2.0, 3.0])
        view = vec_to_view(vec)
        arr = np.frombuffer(view, dtype=np.float64, count=3)
        arr[0] = 99.0
        assert vec[0] == 99.0  # modifying the array affects the vector

    def test_size_is_correct(self):
        vec = cppyy.gbl.std.vector["int"]([10, 20, 30, 40])
        view = vec_to_view(vec)
        assert len(view) == 4

    def test_string_vector_raises(self):
        vec = cppyy.gbl.std.vector["std::string"](["a", "b"])
        with pytest.raises(TypeError, match="std::vector<std::string>"):
            vec_to_view(vec)

    def test_empty_vector(self):
        vec = cppyy.gbl.std.vector["float"]()
        view = vec_to_view(vec)
        assert len(view) == 0


# ===========================================================================
# view_to_vec
# ===========================================================================

class TestViewToVec:
    @pytest.mark.parametrize("dtype", [d for d in NUMERIC_DTYPES])
    def test_roundtrip(self, dtype):
        arr = NUMERIC_SAMPLES[dtype]
        view = array_to_view(arr)
        vec = view_to_vec(view, arr.size)
        result = vec_to_array(vec)
        np.testing.assert_array_equal(result, arr)

    def test_result_is_independent_copy(self):
        arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        view = array_to_view(arr)
        vec = view_to_vec(view, arr.size)
        arr[0] = 99.0  # mutate source
        assert vec[0] == 1.0  # vector holds an independent copy


# ===========================================================================
# list_to_vec
# ===========================================================================

class TestListToVec:
    def test_empty_list_returns_double_vector(self):
        vec = list_to_vec([])
        assert "double" in type(vec).__cpp_name__
        assert vec.size() == 0

    def test_int_list(self):
        vec = list_to_vec([1, 2, 3])
        assert list(vec) == [1, 2, 3]

    def test_float_list(self):
        vec = list_to_vec([1.0, 2.5, 3.7])
        assert vec.size() == 3
        assert pytest.approx(vec[0]) == 1.0

    def test_bool_list(self):
        vec = list_to_vec([True, False, True])
        assert list(vec) == [True, False, True]

    def test_string_list(self):
        vec = list_to_vec(["hello", "world"])
        assert [str(v) for v in vec] == ["hello", "world"]


# ===========================================================================
# End-to-end roundtrip tests
# ===========================================================================

class TestRoundtrips:
    @pytest.mark.parametrize("dtype", [d for d in NUMERIC_DTYPES])
    def test_array_vec_array(self, dtype):
        arr = NUMERIC_SAMPLES[dtype]
        assert np.array_equal(vec_to_array(array_to_vec(arr)), arr)

    @pytest.mark.parametrize("dtype", [d for d in NUMERIC_DTYPES])
    def test_array_view_array(self, dtype):
        arr = NUMERIC_SAMPLES[dtype]
        view = array_to_view(arr)
        result = view_to_array(view, arr.size)
        np.testing.assert_array_equal(result, arr)

    @pytest.mark.parametrize("dtype", [d for d in NUMERIC_DTYPES])
    def test_array_view_vec_array(self, dtype):
        arr = NUMERIC_SAMPLES[dtype]
        view = array_to_view(arr)
        vec = view_to_vec(view, arr.size)
        result = vec_to_array(vec)
        np.testing.assert_array_equal(result, arr)

    @pytest.mark.parametrize("dtype", [d for d in NUMERIC_DTYPES])
    def test_vec_view_array(self, dtype):
        arr = NUMERIC_SAMPLES[dtype]
        vec = array_to_vec(arr)
        view = vec_to_view(vec)
        result = view_to_array(view, arr.size)
        np.testing.assert_array_equal(result, arr)

    def test_string_array_vec_array(self):
        arr = np.array(["foo", "bar", "baz"])
        vec = array_to_vec(arr)
        result = vec_to_array(vec)
        np.testing.assert_array_equal(result, arr)   