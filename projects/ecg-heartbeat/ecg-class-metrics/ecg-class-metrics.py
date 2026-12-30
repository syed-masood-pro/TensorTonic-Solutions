import torch


def per_class_metrics(predicted: torch.Tensor, truth: torch.Tensor, num_classes: int) -> dict:
    """
    Returns {"confusion", "sensitivity", "precision"} as Python lists.
    """
    """
Confusion Matrix, Sensitivity, and Precision Reference

1. Confusion Matrix C (num_classes x num_classes):
   - Row t = True class (truth)
   - Col p = Predicted class (predicted)
   - Update rule: C[truth][predicted] += 1
   - Hits for class c (diagonal): hits = C[c][c]

2. Sensitivity (Recall) for class c:
   row_sum        = sum(C[c][p] for all p)   # Total beats that TRULY are class c
   sensitivity[c] = C[c][c] / row_sum        # 0.0 if row_sum == 0
   - Meaning: Fraction of real class-c beats that the model found.

3. Precision (Positive Predictivity) for class c:
   col_sum      = sum(C[t][c] for all t)     # Total beats PREDICTED as class c
   precision[c] = C[c][c] / col_sum          # 0.0 if col_sum == 0
   - Meaning: Fraction of the model's class-c predictions that were right.

Quick Memory Trick:
   - Sensitivity -> divide diagonal by ROW sum    (True / Recall)
   - Precision   -> divide diagonal by COLUMN sum (Predicted)
   - Zero rule   -> if denominator is 0, result is 0.0 (not an error)
"""
    conf=[[0]*num_classes for _ in range(num_classes)]
    
    #conf matrix
    for row,col in zip(truth,predicted):
        conf[row][col]+=1
    
    
    #sensitivity=c[i][i]/sum(c[row][i])
    sensitivity=[]
    count=0
    for i in conf:
        denom=sum(i)
        if denom>0:
            sensitivity.append(i[count]/denom)
        else:
            sensitivity.append(0)
        count+=1
    
    #precision=c[i][i]/sum(c[i][col])
    precision=[]
    count=0
    for i in zip(*conf):
        denom=sum(i)
        if denom>0:
            precision.append(conf[count][count]/denom)
        else:
            precision.append(0)
        count+=1
    
    return {"confusion": conf, "sensitivity": sensitivity, "precision": precision}
