def edit_distance(s1: str, s2: str) -> int:
    """
    Returns the minimum number of edits between the strings.
    """
    # Write code here
    m=len(s1)
    n=len(s2)

    #creating 2d array of size m+1 x n+1
    dp=[[0]*(n+1) for _ in range (m+1)]

    #filling the empty cells (n+1)th and (m+1)th cell based on the len of the remaining character
    # filling empty-th row
    for i in range(n+1):
        dp[m][i]=n-i
    #filling empty-th column
    for j in range(m+1):
        dp[j][n]=m-j

    #now using the bottom-up dp approach
    for i in range(m-1,-1,-1):
        for j in range(n-1,-1,-1):
            if s1[i]==s2[j]:
                dp[i][j]=dp[i+1][j+1]
            else:
                dp[i][j]=1+min(dp[i+1][j],dp[i][j+1],dp[i+1][j+1])

    return dp[0][0]

    