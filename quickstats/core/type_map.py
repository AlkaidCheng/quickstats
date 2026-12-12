import ctypes
import numpy as np

DTYPE_TO_CTYPES: dict[np.dtype, type[ctypes._SimpleCData]] = {
    np.dtype('bool'):    ctypes.c_bool,
    np.dtype('int8'):    ctypes.c_byte,
    np.dtype('uint8'):   ctypes.c_ubyte,
    np.dtype('int16'):   ctypes.c_short,
    np.dtype('uint16'):  ctypes.c_ushort,
    np.dtype('int32'):   ctypes.c_int32,
    np.dtype('uint32'):  ctypes.c_uint32,
    np.dtype('int64'):   ctypes.c_int64,
    np.dtype('uint64'):  ctypes.c_uint64,
    np.dtype('float32'): ctypes.c_float,
    np.dtype('float64'): ctypes.c_double,
}

DTYPE_TO_CPP = {
    np.dtype('bool'):    "bool",
    np.dtype('int8'):    "signed char",
    np.dtype('uint8'):   "unsigned char",
    np.dtype('int16'):   "short",
    np.dtype('uint16'):  "unsigned short",
    np.dtype('int32'):   "int",
    np.dtype('uint32'):  "unsigned int",
    np.dtype('int64'):   "long long",
    np.dtype('uint64'):  "unsigned long long",
    np.dtype('float32'): "float",
    np.dtype('float64'): "double",
}

CPP_TO_DTYPE = {v: k for k, v in DTYPE_TO_CPP.items()}

DTYPE_TO_FORMAT = {
    np.dtype('bool'):    '?',
    np.dtype('int8'):    'b',
    np.dtype('uint8'):   'B',
    np.dtype('int16'):   'h',
    np.dtype('uint16'):  'H',
    np.dtype('int32'):   'i',
    np.dtype('uint32'):  'I',
    np.dtype('int64'):   'q',
    np.dtype('uint64'):  'Q',
    np.dtype('float32'): 'f',
    np.dtype('float64'): 'd',
}

FORMAT_TO_DTYPE = {v: k for k, v in DTYPE_TO_FORMAT.items()}
FORMAT_TO_DTYPE["l"] = np.dtype("int64")
FORMAT_TO_DTYPE["L"] = np.dtype("uint64")

FORMAT_TO_CPP = {
    '?': "bool",
    'b': "signed char",
    'B': "unsigned char",
    'h': "short",
    'H': "unsigned short",
    'i': "int",
    'I': "unsigned int",
    'q': "long long",
    'Q': "unsigned long long",
    'f': "float",
    'd': "double",
}

SCALAR_TO_CPP = {
    str:   "string",
    int:   "int",
    float: "double",
    bool:  "bool"
}
