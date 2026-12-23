import torch


def top_k_unseen(scores: torch.Tensor, seen_items: list[list[int]], k: int) -> list[list[int]]:
    '''
    Input: 
    scores = [[0.9, 0.1, 0.8, 0.3], [0.2, 0.7, 0.6, 0.5]] 
    seen_items = [[0], [1, 2]]
    k = 2

    Output: [[2, 3], [3, 0]]

    '''
    scores=scores.tolist()
    temp=[]

    #just removing the seen elements from the scores and aranging it in decreasing order
    #o/p of this step: [[0.8,0.3,0.1],[0.5,0.2]]
    for score,seen in zip(scores,seen_items):
        row_copy = score.copy()
        for i in sorted(seen,reverse=True):
            row_copy.pop(i)
        
        temp.append(row_copy)

    

    temp=[ sorted(row, reverse=True) for row in temp]

    #getting the index of the larger unseen numbers from the scores
    # let scores = [[0.9, 0.1, 0.8, 0.3], [0.2, 0.7, 0.6, 0.5]], finding the index of temp [[0.8,0.3,0.1],[0.5,0.2]], by top k .
    # o/p of this step: [[2,3],[3,0]]
    result=[]
    for org_score,seen,row in zip(scores,seen_items,temp):
        #mark seen indices as None so .index() never picks them on ties
        for idx in seen:
            org_score[idx] = None
        x=[]
        for i in row:
            if len(x)<k:
                a = org_score.index(i)
                x.append(a)
                org_score[a] = None  #mark as used so the next duplicate finds the next index
            else:
                break
        result.append(x)            
        
    return result
