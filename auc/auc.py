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
    tpr=np.array(tpr)
    dx=np.diff(fpr)     #width of each trapezoid: [0.0, 0.5, 0.5]
    avg_height=(tpr[:-1]+tpr[1:])/2 #average height: [0.25, 0.75, 1.0]
    auc=np.sum(dx*avg_height) # 0.0*0.25 + 0.5*0.75 + 0.5*1.0 = 0.875

    return auc

    '''
    or else
    auc_builtin = np.trapezoid(tpr, fpr)
    '''