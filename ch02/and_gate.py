import numpy as np

def AND(x1, x2):
    x = np.array([x1, x2])
    w = np.array([0.5, 0.5]) # 가중치(weight)
    b = -0.7 # 편향(bias)
    tmp = np.sum(w*x) + b
    if tmp <= 0:
        return 0
    else:
        return 1