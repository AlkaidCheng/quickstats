import numpy as np

class TMatrixSym:

    @staticmethod
    def to_numpy(data: "ROOT.TMatrixTSym") -> np.ndarray:
        from quickstats.interface.cppyy.vectorize import view_to_array
        matrix = data.GetMatrixArray()
        nrows = data.GetNrows()
        ncols = data.GetNcols()
        return view_to_array(matrix, nrows * ncols, shape=(nrows, ncols))
