import numpy as np

def kfold_split(N: int, k: int, shuffle: bool = True, seed: int = 0) -> list:
    """
    Returns a list of dictionaries with train_idx and val_idx.
    """

    '''
    Worked Example
    Dataset: 10 samples with indices [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

    k=5 folds (fold_size = 10/5 = 2):

    Fold 0: samples [0, 1] Fold 1: samples [2, 3] Fold 2: samples [4, 5] 
    Fold 3: samples [6, 7] Fold 4: samples [8, 9]

    Iteration 1:
    Validation: Fold 0 → [0, 1]
    Training: Folds 1,2,3,4 → [2, 3, 4, 5, 6, 7, 8, 9]
    Score: 0.85
    
    Iteration 2:
    Validation: Fold 1 → [2, 3]
    Training: Folds 0,2,3,4 → [0, 1, 4, 5, 6, 7, 8, 9]
    Score: 0.82

    Iteration 3:
    Validation: Fold 2 → [4, 5]
    Training: Folds 0,1,3,4 → [0, 1, 2, 3, 6, 7, 8, 9]
    Score: 0.88

    Iteration 4:
    Validation: Fold 3 → [6, 7]
    Training: Folds 0,1,2,4 → [0, 1, 2, 3, 4, 5, 8, 9]
    Score: 0.79

    Iteration 5:
    Validation: Fold 4 → [8, 9]
    Training: Folds 0,1,2,3 → [0, 1, 2, 3, 4, 5, 6, 7]
    Score: 0.86

    Final CV Score:
    CV_score = (0.85 + 0.82 + 0.88 + 0.79 + 0.86) / 5 = 0.84

    Standard deviation of fold scores provides uncertainty estimate: std = 0.034

    Handling Uneven Splits
    When N is not divisible by  k, the remainder samples must be distributed:

    Example: N=23 samples, k=5

    base_size =⌊23/5⌋=4
    remainder=23mod5=3

    Distribution: First 3 folds get 5 samples, last 2 folds get 4 samples

    Fold 0: 5 samples
    Fold 1: 5 samples
    Fold 2: 5 samples
    Fold 3: 4 samples
    Fold 4: 4 samples
    Total: 5 + 5 + 5 + 4 + 4 = 23 samples


    hints: 

    Use np.array_split(indices, k) to create balanced validation folds.

    Concatenate every fold except the current validation fold for train_idx.
'''
    
    if shuffle:
        rng=np.random.default_rng(seed)
        arr=rng.permutation(N)
    else:
        arr=np.arange(N)
    splt=np.array_split(arr,k)

    result=[]
    for i in range(len(splt)):
        dictt=dict()
        temp=[]
        for j in  range(len(splt)):
            if i!=j:
                temp.extend(splt[j].tolist())
        dictt['train_idx']=temp
        dictt['val_idx']=splt[i]
        result.append(dictt)


    return result