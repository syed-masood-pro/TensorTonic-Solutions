import torch


def top_k_unseen(scores: torch.Tensor, seen_items: list[list[int]], k: int) -> list[list[int]]:
    scores=scores.tolist()
    temp=[]
    for score,seen in zip(scores,seen_items):
        row_copy = score.copy()
        for i in sorted(seen,reverse=True):
            row_copy.pop(i)
        
        temp.append(row_copy)

    

    temp=[ sorted(row, reverse=True) for row in temp]

    result=[]
    for org_score,seen,row in zip(scores,seen_items,temp):
        # Mark seen indices as None so .index() never picks them on ties
        for idx in seen:
            org_score[idx] = None
        x=[]
        for i in row:
            if len(x)<k:
                a = org_score.index(i)
                x.append(a)
                org_score[a] = None  # Mark as used so the next duplicate finds the next index
            else:
                break
        result.append(x)            
        
    return result
