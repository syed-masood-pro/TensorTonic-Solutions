import numpy as np

def roc_curve(y_true: list, y_score: list) -> dict:
    """
    Returns a dictionary with fpr, tpr, and thresholds.
    """
    '''
    X-axis: False Positive Rate (FPR) = FP / (FP + TN)
    
    Y-axis: True Positive Rate (TPR) = TP / (TP + FN)
    print(area)
    '''
    '''
    Given:
    
    y_true  = [1, 0, 1, 0] (so total positives P = 2, total negatives N = 2)
    y_score = [0.9, 0.7, 0.4, 0.2] (already sorted descending)
    Step	Threshold	Samples with score >= threshold
                                  |TP    |FP|TPR (TP/2)|FPR (FP/2)
    Start	 inf	(none)	        0	    0	     0.0	 0.0
    1	     0.9	[1]	            1	    0	     0.5	 0.0
    2	     0.7	[1, 0]	        1	    1	     0.5     0.5
    3	     0.4	[1, 0, 1]	    2	    1	     1.0	 0.5
    4	     0.2    [1, 0, 1, 0]	2	    2	     1.0	 1.0
    
    Output:
    {
        "fpr": array([0.0, 0.0, 0.5, 0.5, 1.0]),
        "tpr": array([0.0, 0.5, 0.5, 1.0, 1.0]),
        "thresholds": array([inf, 0.9, 0.7, 0.4, 0.2]),
    }
    
    '''
       
    y_true=np.array(y_true)
    y_score=np.array(y_score)
    p=np.sum(y_true==1)
    n=np.sum(y_true==0)
    
    desc_idx = np.argsort(y_score)[::-1]
    y_true = y_true[desc_idx]
    y_score = y_score[desc_idx]
    
    fpr=[0.0]
    tpr=[0.0]
    thresh=[np.inf]
    
    tp=0
    fp=0
    for i in range(len(y_true)):
        if y_true[i]==1:
            tp+=1
        elif y_true[i]==0:
            fp+=1
        #only appending at the final index of each tied-score group
        if i == len(y_true) - 1 or y_score[i] != y_score[i + 1]:
            tpr.append(tp / p)
            fpr.append(fp / n)
            thresh.append(y_score[i])
    
    return{"fpr":fpr,'tpr':tpr,'thresholds':thresh}