import numpy as np

def time_based_split(timestamps: list, train_end: int, gap: int, val_end: int) -> dict:
    """
    Returns a dictionary with train_idx and val_idx as sorted integer NumPy arrays.
    """
    """
    Time-Based Split Buckets (where val_start = train_end + gap):
    
    1. Train      (t < train_end)
       - Strictly before train_end
       - Action: Save index in train_idx
    
    2. Gap        (train_end <= t < val_start)
       - From train_end up to (not including) val_start
       - Action: Drop it
    
    3. Validation (val_start <= t < val_end)
       - From val_start up to (not including) val_end
       - Action: Save index in val_idx
    
    4. Future     (t >= val_end)
       - At or after val_end
       - Action: Ignore it
    """
    train_idx=[]
    val_idx=[]
    
    val_start=train_end+gap
    
    for i in range(len(timestamps)):
        if timestamps[i]<train_end:
            train_idx.append(i)
        elif val_start<=timestamps[i] and timestamps[i]<val_end:
            val_idx.append(i)
    
    
    return {'train_idx':train_idx,'val_idx':val_idx}
