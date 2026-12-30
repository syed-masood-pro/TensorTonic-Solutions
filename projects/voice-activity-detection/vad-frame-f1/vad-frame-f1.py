import torch


def precision_recall_f1(predicted: torch.Tensor, truth: torch.Tensor) -> dict:
    """
    Returns {"precision", "recall", "f1"} for frame-by-frame speech decisions, as Python floats.
    """
    
    '''
    p=hits/pred_speech
    r=hits/truth_speech
    f1=2pr/p+r

    where pred_speech and truth_speech are simply count of the true in the respective predicted and truth array
    '''

    hits=0
    for i,j in zip(predicted,truth):
        if i and j:
            hits+=1

    #helper function
    def counts(arr):
        c=0
        for i in arr:
            if i:
                c+=1
        return c

    pred_speech=counts(predicted)
    truth_speech=counts(truth)
    
    p=0
    r=0
    f1=0
    if pred_speech>0:
        p=hits/pred_speech
    
    if truth_speech>0:
        r=hits/truth_speech
    
    if (p+r)>0:
        f1=(2*p*r)/(p+r)
    
    return {"precision": p, "recall": r, "f1": f1}
