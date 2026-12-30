import numpy as np

def classification_metrics(y_true: list[int], y_pred: list[int], average: str = "micro", pos_label: int = 1) -> dict:
    """
    Returns a dictionary containing accuracy, precision, recall, and f1. Rounding to six decimals is optional.
    """
    accuracy=0
    count=0
    n = len(y_true)
    for i,j in zip(y_pred,y_true):
        if i == j:
            count+=1
    accuracy=count/len(y_true)
    
    classes=np.union1d(y_true,y_pred)
    
    tp=[]
    fp=[]
    fn=[]
    for c in classes:
        tp_c=0
        fp_c=0
        fn_c=0
        for p,t in zip(y_pred,y_true):
            if c==p and c==t:
                tp_c+=1
            if t != c and p == c:
                fp_c+=1
            if t == c and p != c:
                fn_c+=1
        tp.append(tp_c)
        fp.append(fp_c)
        fn.append(fn_c)
    
    
    if average=='micro':
        tp_micro=sum(tp)
        fp_micro=sum(fp)
        fn_micro=sum(fn)
        

        p_denom=tp_micro+fp_micro
        if p_denom==0:
            p=0
        else:
            p=tp_micro/p_denom
        
        r_denom=tp_micro+fn_micro
        if r_denom==0:
            r=0
        else:
            r=tp_micro/r_denom

        if p==0 and r==0:
            f1=0
        else:
            f1=(2*p*r)/(p+r)
    
        return{"accuracy": accuracy, "precision": p, "recall": r, "f1": f1}
    elif average=='macro':
        p=[]
        r=[]
        f1=[]
        count=0
        for tp_mac,fp_mac,fn_mac in zip(tp,fp,fn):

            p_denom=tp_mac+fp_mac
            if p_denom==0:
                p.append(0)
            else:
                p.append(tp_mac/(tp_mac+fp_mac))
        
            r_denom=tp_mac+fn_mac
            if r_denom==0:
                r.append(0)
            else:
                r.append(tp_mac/(tp_mac+fn_mac))

            if p[count]==0 and r[count]==0:
                f1.append(0)
            else:
                f1.append((2*p[count]*r[count])/(p[count]+r[count]))

            count+=1
    
        p=sum(p)/len(p)
        r=sum(r)/len(r)
        f1=sum(f1)/len(f1)
    
        return{"accuracy": accuracy, "precision": p, "recall": r, "f1": f1}

    elif average == "binary":
        tp_b = fp_b = fn_b = 0
        for p, t in zip(y_pred, y_true):
            if t == pos_label and p == pos_label:
                tp_b += 1
            elif t != pos_label and p == pos_label:
                fp_b += 1
            elif t == pos_label and p != pos_label:
                fn_b += 1

        p = tp_b / (tp_b + fp_b) if (tp_b + fp_b) != 0 else 0.0
        r = tp_b / (tp_b + fn_b) if (tp_b + fn_b) != 0 else 0.0
        f1 = (2 * p * r) / (p + r) if (p + r) != 0 else 0.0
        return {"accuracy": accuracy, "precision": p, "recall": r, "f1": f1}

    elif average == "weighted":
        w_p = 0.0
        w_r = 0.0
        w_f1 = 0.0
        for tp_c, fp_c, fn_c in zip(tp, fp, fn):
            support = tp_c + fn_c  # True count of class c in y_true
            p_c = tp_c / (tp_c + fp_c) if (tp_c + fp_c) != 0 else 0.0
            r_c = tp_c / (tp_c + fn_c) if (tp_c + fn_c) != 0 else 0.0
            f1_c = (2 * p_c * r_c) / (p_c + r_c) if (p_c + r_c) != 0 else 0.0

            w_p += support * p_c
            w_r += support * r_c
            w_f1 += support * f1_c

        return {
            "accuracy": accuracy,
            "precision": w_p / n,
            "recall": w_r / n,
            "f1": w_f1 / n,
        }

    