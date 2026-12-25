import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    import math

    '''
    For example [-3,4]

    (i) L1 measures total absolute magnitude.
    3+4= 7
    3+4=7, so the result is 
    [−3/7,4/7]

    (ii) L2 measures Euclidean length.
    sqrt(9+16)=5
    [-3/5,4/5]=>[−0.6,0.8]

    (iii) Maximum norm measures the largest absolute entry. The divisor is 4.
    [-3/4,4/4]=>[−0.75,1]
    '''
    if len(matrix) == 0:
        return np.array(matrix,dtype=float)

    # Handle axis=None: compute ONE global denominator across the entire matrix
    if axis is None:
        all_vals = []
        for row in matrix:
            for i in row:      
                all_vals.append(i)
                
        if norm_type == "l1":
            denom = sum(abs(i) for i in all_vals)
        elif norm_type == "l2":
            denom = math.sqrt(sum(i * i for i in all_vals))
        else:
            denom = max(abs(i) for i in all_vals) if all_vals else 0

        if denom == 0:
            return np.zeros((len(matrix), len(matrix[0])), dtype=float)
        return np.array([[i / denom for i in row] for row in matrix], dtype=float)
        
        
    if axis==0:
        matrix=list(zip(*matrix))

    result=[]
    if norm_type=='l1':
        for row in matrix:
            denom=0
            temp=[]
            for i in row:
                denom+=abs(i)
            if denom==0:
                result.append([0.0] * len(row))
                continue
            for i in row:
                temp.append(i/denom)
            result.append(temp)

    elif norm_type=='l2':
        for row in matrix:
            denom=0
            temp=[]
            for i in row:
                denom+=(i*i)
            if denom==0:
                result.append([0.0] * len(row))
                continue
            for i in row:
                temp.append(i/math.sqrt(denom))
            result.append(temp)
    else:
        for row in matrix:
            denom=max(abs(i) for i in row)
            temp=[]
            for i in row:
                temp.append(i/denom)
            result.append(temp)
    if axis==0:
        result=list(zip(*result))
    return np.array(result)
