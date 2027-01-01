def f1_micro(y_true: list[int], y_pred: list[int]) -> float:
    """
    Returns the micro-averaged F1 score as a Python float. Rounding to four decimals is optional.
    """
    import numpy as np
    classes=np.union1d(y_pred,y_true)

    tp=[]
    fp=[]
    fn=[]
    for c in classes:
        tp_c=0
        fp_c=0
        fn_c=0    
        for t,p in zip(y_true,y_pred):
            if t==c and p==c:
                tp_c+=1
            elif t!=c and p==c:
                fp_c+=1
            elif t==c and p!=c:
                fn_c+=1
        tp.append(tp_c)
        fp.append(fp_c)
        fn.append(fn_c)
    
    total_tp = np.sum(tp)
    total_fp = np.sum(fp)
    total_fn = np.sum(fn)
    
    p=total_tp/(total_tp+total_fp) if (total_tp+total_fp)>0 else 0
    r=total_tp/(total_tp+total_fn) if (total_tp+total_fn)>0 else 0
    f1=(2*p*r)/(p+r) if (p+r)>0 else 0
    
    return f1

    """
    Optimized solution:
    
total_tp = 0
total_fp = 0
total_fn = 0

for t, p in zip(y_true, y_pred):
    if t == p:
        total_tp += 1
    else:
        total_fp += 1
        total_fn += 1

print(total_tp,total_fp,total_fn)
denom = 2 * total_tp + total_fp + total_fn
print(float((2 * total_tp) / denom) if denom > 0 else 0.0)
    """