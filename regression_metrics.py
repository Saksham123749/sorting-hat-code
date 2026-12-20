import numpy as np

def mean_absolute_error(y_actual,y_pred):
    c=0
    for i in range(len(y_actual)):
        c+=np.abs(y_actual[i]-y_pred[i])
    c/=len(y_pred)
    return c
def mean_squared_error(y_actual,y_pred):
    c=0
    for i in range(len(y_actual)):
        c+=(y_actual[i]-y_pred[i])**2
    c/=len(y_pred)
    return c
def r2_score(y_actual,y_pred):
    s1=np.sum((y_pred-y_actual)**2)
    ss_total = np.sum((y_actual - np.mean(y_actual)) ** 2)

    return 1 - (s1 / ss_total)
