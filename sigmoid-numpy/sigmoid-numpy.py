import numpy as np

def sigmoid(x):
    """
    Vectorized sigmoid function.
    """
    x = np.asarray(x, dtype=float) # used to convert the numbers into the float
    return 1 / (1 + np.exp(-x))
