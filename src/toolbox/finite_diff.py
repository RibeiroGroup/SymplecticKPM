import numpy as np

def d1(array, h):
    if len(array) == 3:
        coef = np.array([-0.5, 0, 0.5])
    elif len(array) == 5:
        coef = np.array([1/12, -2/3,  0, 2/3, -1/12])
    elif len(array) == 7:
        coef = np.array([-1/60, 3/20, -3/4,  0, 3/4, -3/20, 1/60])
    else:
        raise Exception('Array of len {} does not match any 1st differentiation scheme!'.format(len(array)))
    return np.sum(coef * array) / h

def fd1(array, h):
    if len(array) == 2:
        coef = np.array([-1, 1])
    elif len(array) == 3:
        coef = np.array([-3/2, 2, -1/2])
    elif len(array) == 4:
        coef = np.array([-11/6, 3, -3/2, 1/3])
    else:
        raise Exception('Array of len {} does not match any 1st forward differentiation scheme!'.format(len(array)))
    return np.sum(coef * array) / h

def d2(array, h):
    if len(array) == 3:
        coef = np.array([1, -2, 1])
    elif len(array) == 5:
        coef = np.array([-1/12, 4/3,  -5/2, 4/3, -1/12])
    elif len(array) == 7:
        coef = np.array([1/90, -3/20, 3/2,  -49/18, 3/2, -3/20, 1/90])
    else:
        raise Exception('Array of len {} does not match any 2nd differentiation scheme!'.format(len(array)))

    return np.sum(coef * array) / h**2
