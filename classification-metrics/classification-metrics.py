import numpy as np

def classification_metrics(y_true: list[int], y_pred: list[int], average: str = "micro", pos_label: int = 1) -> dict:
    """
    Returns a dictionary containing accuracy, precision, recall, and f1. Rounding to six decimals is optional.
    """
    """
Classification Metrics Reference (Accuracy, Precision, Recall, F1)

1. Accuracy (same across all averaging modes):
   accuracy = (number of samples where y_true == y_pred) / n

2. Per-Class Counts for each class c in union(y_true, y_pred):
   - TP_c : y_true == c and y_pred == c   (correct hit)
   - FP_c : y_true != c and y_pred == c   (false alarm)
   - FN_c : y_true == c and y_pred != c   (missed true sample)

   Shortcut identities (used in vectorized / O(N) versions):
   - pred_count[c] = TP_c + FP_c          (total predicted as c)
   - true_count[c] = TP_c + FN_c          (total truly c, also called "support")

3. Per-Class Metrics (safe division -> 0.0 whenever denominator is 0):
   - P_c  = TP_c / (TP_c + FP_c)          = TP_c / pred_count[c]
   - R_c  = TP_c / (TP_c + FN_c)          = TP_c / true_count[c]
   - F1_c = (2 * P_c * R_c) / (P_c + R_c)

4. Averaging Modes:
   - "micro"    : Sum TP, FP, FN across all classes FIRST, then compute P, R, F1.
                  (Every sample has equal weight; equals accuracy in single-label tasks.)
   - "macro"    : Compute P_c, R_c, F1_c per class, then take their simple mean (/ K).
                  (Every class has equal weight, even rare ones.)
   - "weighted" : Compute P_c, R_c, F1_c per class, then weight each by its support:
                  sum(support_c * metric_c) / n
   - "binary"   : No averaging; compute P, R, F1 only for c = pos_label.
                  (Accuracy is still computed across all samples.)

Important Trap:
   - In "macro" and "weighted", always compute F1_c per class FIRST, then average F1_c.
     Do NOT take the harmonic mean of the already-averaged Precision and Recall.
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

    """
    vectorized solution:
    import numpy as np


def _safe_div_scalar(num: float, den: float) -> float:

    return float(num / den) if den != 0 else 0.0


def _safe_div_array(num: np.ndarray, den: np.ndarray) -> np.ndarray:
  
    out = np.zeros_like(num, dtype=float)
    np.divide(num, den, out=out, where=den != 0)
    return out


def classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    average: str = "micro",
    pos_label: int = 1,
) -> dict:
    
    Vectorized O(N log N) NumPy implementation of accuracy, precision, recall, and F1.
    Supports 'micro', 'macro', 'weighted', and 'binary' averaging with zero-safe division.
    
    # Convert Python lists to NumPy arrays once so all comparisons run in C
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    n = len(y_t)

    # Accuracy: True counts as 1, False as 0 -> mean gives fraction of matches
    accuracy = float(np.mean(y_t == y_p))

    # --- Binary Mode (only inspects pos_label, skips multi-class work) ---
    if average == "binary":
        # Boolean masks find hits, predicted positives, and true positives in one pass
        tp_b = int(np.sum((y_t == pos_label) & (y_p == pos_label)))
        pred_b = int(np.sum(y_p == pos_label))  # Equals TP + FP
        true_b = int(np.sum(y_t == pos_label))  # Equals TP + FN

        p = _safe_div_scalar(tp_b, pred_b)
        r = _safe_div_scalar(tp_b, true_b)
        f1 = _safe_div_scalar(2.0 * p * r, p + r)
        return {"accuracy": accuracy, "precision": p, "recall": r, "f1": f1}

    # --- Multi-Class Counting via Label Remapping + np.bincount ---
    # 1. Combine y_t and y_p to find every observed class.
    #    return_inverse=True remaps arbitrary/negative/large labels (e.g. -5, 1000)
    #    into compact contiguous indices 0 .. K-1 so np.bincount works safely.
    classes, inv = np.unique(np.concatenate([y_t, y_p]), return_inverse=True)
    t_idx = inv[:n]   # Remapped y_true indices (length n)
    p_idx = inv[n:]   # Remapped y_pred indices (length n)
    k = len(classes)

    # 2. Count per-class totals in C without any Python loops:
    #    true_counts[i] = TP_i + FN_i (support for class i)
    #    pred_counts[i] = TP_i + FP_i
    #    tp[i]          = TP_i (count only positions where t_idx == p_idx)
    true_counts = np.bincount(t_idx, minlength=k)
    pred_counts = np.bincount(p_idx, minlength=k)
    tp = np.bincount(t_idx[t_idx == p_idx], minlength=k)

    # --- Micro Mode (aggregate counts globally first, then divide once) ---
    if average == "micro":
        tp_micro = float(np.sum(tp))
        pred_micro = float(np.sum(pred_counts))  # sum(TP + FP) == n
        true_micro = float(np.sum(true_counts))  # sum(TP + FN) == n

        p = _safe_div_scalar(tp_micro, pred_micro)
        r = _safe_div_scalar(tp_micro, true_micro)
        f1 = _safe_div_scalar(2.0 * p * r, p + r)
        return {"accuracy": accuracy, "precision": p, "recall": r, "f1": f1}

    # --- Per-Class Arrays (shared by 'macro' and 'weighted') ---
    # Computes all K class precisions, recalls, and F1s simultaneously
    p_per_class = _safe_div_array(tp, pred_counts)
    r_per_class = _safe_div_array(tp, true_counts)
    f1_per_class = _safe_div_array(2.0 * p_per_class * r_per_class, p_per_class + r_per_class)

    # --- Macro Mode (equal weight to every class) ---
    if average == "macro":
        return {
            "accuracy": accuracy,
            "precision": float(np.mean(p_per_class)),
            "recall": float(np.mean(r_per_class)),
            "f1": float(np.mean(f1_per_class)),
        }

    # --- Weighted Mode (weight each class by its true count / support) ---
    if average == "weighted":
        return {
            "accuracy": accuracy,
            "precision": float(np.sum(true_counts * p_per_class) / n),
            "recall": float(np.sum(true_counts * r_per_class) / n),
            "f1": float(np.sum(true_counts * f1_per_class) / n),
        }

    """