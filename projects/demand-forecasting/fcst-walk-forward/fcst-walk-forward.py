def walk_forward_splits(n_rows: int, first_test: int, n_folds: int, horizon: int, max_train: int) -> list[list[int]]:
    """
    Returns one [train_start, train_end, test_start, test_end] list per fold, in time order.
    """
    """
    1. test block size:
       block_size = (n_rows - first_test) // n_folds
    
    2. for each fold i in range(n_folds):
       - test_start (s) = first_test + i * block_size
       - test_end       = n_rows if last fold (i == n_folds - 1) else test_start + block_size
                          (last fold absorbs any leftover rows)
    
    3. training end (prevents horizon leakage):
       train_end = s - h + 1
       - s = test_start, h = horizon
       - last allowed training row r satisfies: r + h - 1 < s  ->  r <= s - h
    
    4. training ttart (expanding vs. sliding window):
       - if max_train == 0 (expanding window):
           train_start = 0
       - if max_train > 0 (sliding window):
           train_start = max(0, train_end - max_train)
           (clamped at 0 so train_start never goes negative)
    """
    result=[]
    block_size = (n_rows - first_test) // n_folds
    for i in range(n_folds):
        test_start=first_test + i * block_size
        test_end=0
        if i==n_folds-1:
            test_end=n_rows
        else:
            test_end=test_start+block_size
    
        train_end=test_start-horizon+1 
    
        train_start=0
        if max_train==0:
            train_start=0
        elif max_train>0:
            train_start=max(0,train_end-max_train)
    
        result.append([train_start,train_end,test_start,test_end])
    
    return result
