import numpy as np

def minmax_scale(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns a floating-point NumPy array matching the shape of X.
    """
    '''
    let the input be x = [[1, 2], [3, 6], [5, 10]]
    '''
    if axis==0:
        #unpacking the list for simply to transpose x to group values by column: [(1, 3, 5),(2, 6, 10)]
        cols=list(zip(*X))
        col_min=[min(col) for col in cols]  #[1,2]
        col_max=[max(col) for col in cols]  #[5,10]

        result=[]
        for row in X:    #[1,2]
            temp=[]
            for i,val in enumerate(row):    # if i=0 , but val=1 , then i=1, val=2  
                temp.append(round((val-col_min[i])/(col_max[i]-col_min[i]+eps),6))      # 1-1/5-1, 2-2/10-2
            result.append(temp)
        return result
    else:
        result=[]

        for row in X:    #[1,2]
            row_min=min(row)   #1
            row_max=max(row)   #2

            temp=[]
            for val in row:   #1
                temp.append(round((val-row_min)/(row_max-row_min+eps),6))         #1-1/2-1
            result.append(temp)

        return result
        