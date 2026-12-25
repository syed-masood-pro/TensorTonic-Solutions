import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    total=0.0
    '''
    example: y_true = [1, 0, 1], y_pred = [[0.2, 0.8], [0.6, 0.4], [0.49, 0.51]]

    negative logs of 0.8, 0.6, 0.51 will be taken, and then avg it 
    '''

    
    # for tru_label,prob in zip(y_true,y_pred):
    #     total+=-np.log(prob[tru_label])

    # return round(total/len(y_true),6)

    #checkpoint solution
    for row,true in zip(y_pred,y_true):
        total-=np.log(row[true])
    return total/len(y_true)