import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """

    if axis==0:
        cols=list(zip(*X))

        col_sd=[np.std(col) for col in cols]
        col_mean=[np.mean(col) for col in cols]

        result=[]

        for row in X:
            temp=[]
            for i,val in enumerate(row):
                denom = col_sd[i] if col_sd[i] >= eps else eps
                temp.append(round((val-col_mean[i])/(denom),6))
            result.append(temp)

        return result

    else:
        result=[]
        for row in X:
            row_sd=np.std(row)
            row_mean=np.mean(row)
            denom = row_sd if row_sd >= eps else eps
            
            temp=[]
            for val in row:
                temp.append(round((val-row_mean)/(denom),6))

            result.append(temp)
        return result


    '''
    Optimized solution:
    arr = np.asarray(X, dtype=float)
    
    # keepdims=True preserves 2D shape so broadcasting works automatically for both axis=0 and axis=1
    mean = np.mean(arr, axis=axis, keepdims=True)
    sd = np.std(arr, axis=axis, keepdims=True)
    
    # Replace near-zero standard deviations with eps without touching normal values
    denom = np.where(sd >= eps, sd, eps)
    
    return (arr - mean) / denom
    '''