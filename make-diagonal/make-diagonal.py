import numpy as np

def make_diagonal(v: list) -> np.ndarray:
    """
    Returns a NumPy array with shape (N, N).
    """
    n=len(v)
    mat=np.zeros((n,n),dtype=type(v))
    for i in range(n):
        mat[i][i]=v[i]

    return mat