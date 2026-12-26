import numpy as np

def stratified_split(X: list, y: list, test_size: float = 0.2, seed: int = 42) -> dict:
    """
    Returns a dictionary with X_train, X_test, y_train, and y_test.
    """
    
    '''
    Given:
      X has 10 rows: [[1, 0], [2, 0], ..., [10, 0]] (indices 0 through 9)
      y = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]  (70% class 0: 7 samples, 30% class 1: 3 samples)
      test_size = 0.3, seed = 42

    Step-by-step per class:
      Class 0 (n = 7):
        - Original indices      : [0, 1, 2, 3, 4, 5, 6]
        - Raw test count        : round(7 * 0.3) = round(2.1) = 2
        - Apply cap (n - 1)     : min(2, 6) = 2
        - After rng.permutation : first 2 go to test (2, 3); other 5 go to train

      Class 1 (n = 3):
        - Original indices      : [7, 8, 9]
        - Raw test count        : round(3 * 0.3) = round(0.9) = 1
        - Apply cap (n - 1)     : min(1, 2) = 1
        - After rng.permutation : first 1 goes to test (9); other 2 go to train

    Combine and sort the indices:

      Test indices: [2, 3] + [9] -> sorted: [2, 3, 9]
        X_test = [[3, 0], [4, 0], [10, 0]]
        y_test = [0, 0, 1]  (2 of class 0, 1 of class 1 -> 67% / 33%)

      Train indices: [0, 1, 4, 5, 6] + [7, 8] -> sorted: [0, 1, 4, 5, 6, 7, 8]
        X_train = [[1, 0], [2, 0], [5, 0], [6, 0], [7, 0], [8, 0], [9, 0]]
        y_train = [0, 0, 0, 0, 0, 1, 1]  (5 of class 0, 2 of class 1 -> 71% / 29%)

    Result:
      Both splits closely preserve the original 70/30 class ratio,
      and every sample appears in its original order.
'''

    #storing the class wise indexes
    seen={}
    for i in range(len(y)):
        if y[i] not in seen:
            seen[y[i]]=[i]
        else:
            seen[y[i]].append(i)
    
    print(seen)
    
    rng = np.random.default_rng(seed)
    test_i=[]
    train_i=[]
    for i in seen:
        n_c=len(seen[i])
    
         #raw test count + cap at (n_c - 1) so at least 1 sample stays in train
        n_test = min(round(n_c * test_size), n_c - 1)
        
        #shuffle this class's indices
        shuffled = rng.permutation(seen[i])
    
        test_i.extend(shuffled[:n_test])
        train_i.extend(shuffled[n_test:])
    
        
    test_i=sorted(test_i)
    train_i=sorted(train_i)
    x_test=[]
    y_test=[]
    x_train=[]
    y_train=[]
    for i in test_i:
        x_test.append(X[i])
        y_test.append(y[i])
    
    for i in train_i:
        x_train.append(X[i])
        y_train.append(y[i])
    
    return {"X_train":np.array(x_train),"X_test":np.array(x_test),"y_train":np.array(y_train),"y_test":np.array(y_test)}