import numpy as np

def auc(fpr: list, tpr: list) -> float:
    """
    Returns the area as a float.
    """
    """
    let 
    fpr=[0.0, 0.0, 0.5, 1.0]
    tpr =[0.0, 0.5, 1.0, 1.0]
    """
    area=0
    for i in range(1, len(fpr)):
        width=fpr[i]-fpr[i-1]
        height=(tpr[i]+tpr[i-1])/2
        area+=width*height

    return area

    '''
    or else
    auc_builtin = np.trapezoid(tpr, fpr)
    '''