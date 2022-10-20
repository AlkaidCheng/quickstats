from typing import Optional, Union, List, Dict

import numpy as np

from quickstats import DescriptiveEnum

class NegativeWeightMode(DescriptiveEnum):
    DONOTHING = (0, "do not apply any correction to negative weight")
    SETZERO   = (1, "set negative weight to 0")
    SETABS    = (2, "set negative weight to its absolute value")


def fix_negative_weights(df, mode:int=0, weight_name:str="weight"):
    mode = NegativeWeightMode.parse(mode)
    if mode == NegativeWeightMode.DONOTHING:
        return None
    mask = df[weight_name] < 0
    if mode == NegativeWeightMode.SETZERO:
        df[weight_name][mask] = 0
    elif mode == NegativeWeightMode.SETABS:
        df[weight_name][mask] = abs(df[weight_name][mask])
        
def shuffle_arrays(*arrays, random_state:Optional[int]=None):
    if random_state == -1:
        return arrays
    from sklearn.utils import shuffle
    return shuffle(*arrays, random_state=random_state)

def get_class_label_encodings(class_labels:Union[List, np.ndarray]):
    encodings = {}
    labelencoder = preprocessing.LabelEncoder()
    labelencoder.fit_transform(class_labels)
    encodings = {
        "raw"     : labelencoder.classes_,
        "encoded" : np.arange(len(class_labels))
    }
    return encodings