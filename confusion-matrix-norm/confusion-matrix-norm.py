import numpy as np

def confusion_matrix_norm(y_true: list, y_pred: list, num_classes: int | None = None, normalize: str = "none") -> np.ndarray:
    """
    Returns the confusion matrix as a NumPy array.
    """
    """
    Confusion Matrix & Normalization Reference
    
    1. Grid Layout (K x K):
       - Row i = True class (y_true)
       - Col j = Predicted class (y_pred)
       - Diagonal (i == j)     -> Correct predictions
       - Off-diagonal (i != j) -> Mistakes / confusions
    
    2. Find K (number of classes):
       - If num_classes is given -> K = num_classes
       - If num_classes is None  -> K = max(all labels in y_true and y_pred) + 1
                                    (0 if both inputs are empty)
    
    3. Counting with NumPy (avoids loops and duplicate-index bugs):
       flat_idx = y_true * K + y_pred
       matrix   = np.bincount(flat_idx, minlength=K * K).reshape(K, K)
    
    4. Normalization Modes (Example raw matrix: [[1, 0], [1, 1]]):
    
       - "none" (Raw Counts)
           * Divide by : Nothing
           * Meaning   : Exact sample counts per cell
           * dtype     : int
           * Example   : [[1, 0], [1, 1]]
    
       - "true" (Row Normalization -> each non-zero row sums to 1.0)
           * Direction : Across each ROW (left to right)
           * Totals    : matrix.sum(axis=1, keepdims=True)   # shape (K, 1)
           * dtype     : float
           * Example   : Row 0 / 1, Row 1 / 2 -> [[1.0, 0.0], [0.5, 0.5]]
    
       - "pred" (Column Normalization -> each non-zero column sums to 1.0)
           * Direction : Down each COLUMN (top to bottom)
           * Totals    : matrix.sum(axis=0, keepdims=True)   # shape (1, K)
           * dtype     : float
           * Example   : Col 0 / 2, Col 1 / 1 -> [[0.5, 0.0], [0.5, 1.0]]
    
       - "all" (Global Normalization -> entire matrix sums to 1.0)
           * Direction : Across the ENTIRE grid
           * Totals    : matrix.sum()                        # scalar grand total
           * dtype     : float
           * Example   : All cells / 3 -> [[0.333, 0.0], [0.333, 0.333]]
    
    5. Safe Division (keeps zero rows/columns as 0.0 instead of NaN):
       out = np.zeros_like(matrix, dtype=float)
       np.divide(matrix, totals, out=out, where=totals != 0)
    """
    k_arr=np.unique(y_true)
    if num_classes is not None:
        k = num_classes
    else:
        k = max(max(y_true), max(y_pred)) + 1
    
    
    res=[[0]*k for _ in range(k)]

    for true_val, pred_val in zip(y_true, y_pred):
        res[true_val][pred_val] += 1
    
    if normalize=='none':
        return np.array(res)
    elif normalize=='true':
        count=0
        for row in res:
            res[count]=(np.array(row)/sum(row)).tolist()
            count+=1
        return np.array(res)
        
    elif normalize=='all':
        total=0
        for row in res:
            total+=sum(row)
        count=0
        for row in res:
            res[count]=(np.array(row)/total).tolist()
            count+=1
        return np.array(res)
        
    elif normalize=='pred':
        temp=[]
        for col in zip(*res):
            col_sum=sum(col)
            temp.append((np.array(col)/col_sum).tolist())
    
        #transponse it back
        res = [list(row) for row in zip(*temp)]
        return np.array(res)


"""
Optimized solution from AI
import numpy as np


def confusion_matrix_norm(
    y_true: list,
    y_pred: list,
    num_classes: int | None = None,
    normalize: str = "none",
) -> np.ndarray:

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    # 1. Determine K (handles empty inputs cleanly)
    if num_classes is not None:
        k = num_classes
    elif y_true.size == 0 and y_pred.size == 0:
        return np.zeros((0, 0), dtype=int if normalize == "none" else float)
    else:
        k = max(y_true.max(initial=0), y_pred.max(initial=0)) + 1

    # 2. Vectorized counting in C (replaces the Python zip loop)
    flat_idx = y_true * k + y_pred
    matrix = np.bincount(flat_idx, minlength=k * k).reshape(k, k)

    if normalize == "none":
        return matrix

    # 3. Choose divisor based on normalization mode
    if normalize == "true":
        totals = matrix.sum(axis=1, keepdims=True)
    elif normalize == "pred":
        totals = matrix.sum(axis=0, keepdims=True)
    elif normalize == "all":
        totals = matrix.sum()
    else:
        raise ValueError(
            f"Unknown normalize mode: {normalize!r}. Use 'none', 'true', 'pred', or 'all'."
        )

    # 4. Safe vectorized division (avoids ZeroDivisionError / NaNs)
    out = np.zeros_like(matrix, dtype=float)
    return np.divide(matrix, totals, out=out, where=totals != 0)


"""