import math


def retrieve_top_k(query_embedding, chunks, k):

    import numpy as np
    '''
    For A = [3, 2, 0, 5] and B = [1, 0, 0, 0]:
    1. Dot product: 3(1) + 2(0) + 0(0) + 5(0) = 3.

    2. Magnitudes: |A|= sqrt(9 + 4 + 0 + 25) = sqrt(38)= ~6.16, 
|B| = sqrt(1+0+0+0) = 1.

    3. Similarity: 3/(6.16 * 1) = ~0.487
    '''

    def Magnitude(x):
        res=0
        x=np.square(x)
        temp=np.sum(x)
        return np.sqrt(temp)
        # for i in x:
        #     res+=np.square(i)
        # return np.sqrt(res)


    mag_query=Magnitude(query_embedding)
    
    result=[]
    for chunk in chunks:
        ans_embed=np.array(chunk['embedding'])
        dot_prod=query_embedding @ ans_embed
        mag_ans=Magnitude(ans_embed)
        denom=mag_query*mag_ans

        if denom==0:
            score=0
        else:
            score=float(dot_prod/(mag_query*mag_ans))

        result.append({**chunk,'score':score})


    top_k=sorted(result,key=lambda item:item['score'],reverse=True)[:k]
    return top_k