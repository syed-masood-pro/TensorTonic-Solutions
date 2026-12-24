def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target.
    """
    '''
    #input
    categories = ["cat", "dog", "cat", "dog"]
    targets = [1, 2, 3, 4]
    
    #output: [2.0, 3.0, 2.0, 3.0]
    '''
    #schema:{'cat':{'sum':total_sum, 'count':total_count}} need to store data to get the output
    res=dict()
    for category,target in zip(categories,targets):
        if category not in res:
            temp=dict()
            temp['sum']=target
            temp['count']=1
            res[category]=temp
        else:
            temp=res[category]
            temp['sum']+=target
            temp['count']+=1
            res[category]=temp
        


    ans=[]
    for i in categories:
        ans.append(res[i]['sum']/res[i]['count'])

    return ans