def word_count_dict(sentences: list) -> dict:
    """
    Returns a dictionary of token counts.
    """
    # Write code here
    counts=dict()
    for i in sentences:
        for x in i:
            if x in counts:
                counts[x]+=1
            else:
                counts[x]=1
            '''better:
            counts[token] = counts.get(token, 0) + 1
            '''
    return counts