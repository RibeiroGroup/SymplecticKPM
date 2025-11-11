import math
import numpy as np

import constant as CONST

##################################
### DENSITY OF STATES FUNCTION ###
##################################

def dos_free(w):
    assert isinstance(w, float) or isinstance(w, int)
    return w**2 / (137**3 * np.pi**2)

def dos_cavity(w, L):
    """
    Calculate the density of states of photon in a cavity
    Args:
        + w (float): frequency
        + L (float): length of the cavity
    Returns:
        + float: density of states
    """
    assert isinstance(w, float) or isinstance(w, int)

    a = (w / (np.pi * 137**2 * L)) * math.floor(w * L / (np.pi * 137))
    b = w / (2 * np.pi * 137**2 * L)
    return a + b

def cavity_freq2(w, wm, g):
    """
    return square of the cavity frequency that correspond to a certain 
    polariton frequency
    Args:
        + w (float): polariton frequency
        + wm (float): materials' frequency
        + g (float): coupling strength, Rabi frequency \Omega_R
    Return:
        + float: cavity frequency. 
        + Return None if w == wm or 
    """
    if w == wm: 
        return None
    elif w > wm and w < np.sqrt(wm**2 + g**2):
        return None
    else:
        return w ** 2 * (wm**2 + g**2 - w**2) / (wm**2 - w**2)

def photon_content(w, wk, wm, g):
    
    up = (w**2 - wm**2 - g**2)**2
    down = up + wk**2 * g**2

    return up/down

def pol_group_velocity(w, q, wk, wm, g):

    foo = q * 137**2 / (2 * w) 
    foo2 = (wk**2 - wm**2 + g**2) / np.sqrt((wk**2 + wm**2 + g**2)**2 - 4 * wk**2 * wm**2)

    # uppper polariton branch
    if w > wm:
        return foo * (1 + foo2)

    # lower polariton branch
    elif w <= wm:
        return foo * (1 - foo2)

def dos_polariton(w, wm, g, L, inv_m = 0, switch = 0):
    """
    Args:
        + w (float or np.ndarray): frequency
        + g (float): Rabbi oscillation
        + L (float): length of the cavity
    """
    assert isinstance(w, float) or isinstance(w, int)

    wk = cavity_freq2(w, wm, g)
    if wk is None:
        return 0
    else:
        wk = np.sqrt(wk)
        all_m = np.arange(0, math.ceil(wk * L / (137 * np.pi)))
    
    Dp = 0
    for m in all_m:
        kz = np.pi * m / (L)

        k = wk / 137
        q = np.sqrt( k**2 - kz**2 )

        Pc = photon_content(w, wk, wm, g)
        vc = pol_group_velocity(w, q, wk, wm, g)
        
        summand = q * Pc / (np.pi * vc * L)

        if m == 0: summand /= 2
        
        Dp += summand

    return Dp

def wm_disp(wm,q, inv_m):
    return np.sqrt(wm**2 + inv_m * q**2)

def wk_solve(w, wm, g, inv_m, branch = None):
    a = inv_m**2
    b = -(w**2 - wm**2 + inv_m**2 * w**2)
    c = w**4 - w**2 * wm**2 - g**2 * w**2

    if a == 0:
        return -c/b
    else:
        delta = b**2 - 4 * a * c
        if delta < 0:
            return None
        if branch == 1:
            return (-b + np.sqrt(delta)) / (2 * a)
        elif branch == -1:
            return (-b - np.sqrt(delta)) / (2 * a)
        else:
            raise Exception

def dos_polariton3(w, wm, g, L, inv_m = 0, branch = None, max_loop = 1000, qtol = 1e-10):

    assert isinstance(w, float) or isinstance(w, int)

    """
    wk_ = cavity_freq2(w, wm, g)
    if wk_ is None:
        return 0
    wk_ = np.sqrt(wk_)
    """

    Dp = 0
    c = 137

    if branch is None:
        branch = -1 if w > wm else + 1
    else:
        assert branch == 1 or branch == -1

    wk2 = wk_solve(w, wm, g, inv_m, branch)
    if wk2 > 0:
        wk = np.sqrt(wk2)
    else:
        return 0

    all_m = np.arange(0, math.ceil(wk * L / (137 * np.pi)))

    for m in all_m:
        k = wk / c
        kz = np.pi * m / L

        q = np.sqrt(k**2 - kz**2)
        #print(wk, wk_)

        wm_ = wm_disp(wm, wk, inv_m)

        Pc = photon_content(w, wk, wm_, g)
        vc = pol_group_velocity(w, q, wk, wm_, g)

        summand = q * Pc / (np.pi * vc * L)

        if m == 0: summand /= 2
        
        Dp += summand

    return Dp

def q2_solve(w, kz, wm, g, inv_m, branch = None):

    a = 137**2 * inv_m**2
    b = (w**2 * inv_m**2) - (137**2 * kz**2 * inv_m**2) + 137**2 * w**2 - 137**2 * wm**2
    b = -b
    c = w**4 - 137**2 * w**2 * kz**2 - wm**2 * w**2 + 137**2 * kz**2 * wm**2 - w**2 * g**2

    if a != 0:
        delta = b**2 - 4 * a * c
        if delta < 0:
            return None
        elif branch == 1:
            return (-b + np.sqrt(delta)) / (2 * a)
        elif branch == -1:
            return (-b - np.sqrt(delta)) / (2 * a)
        else:
            raise Exception('Invalid branch {} specify!'.format(branch))
    else:
        return -c/b

def dos_polariton2(w, wm, g, L, inv_m = 0, branch = None, max_loop = 1000, qtol = 1e-10):

    assert isinstance(w, float) or isinstance(w, int)

    """
    wk_ = cavity_freq2(w, wm, g)
    if wk_ is None:
        return 0
    wk_ = np.sqrt(wk_)
    """

    Dp = 0
    m = 0

    if branch is None:
        branch = -1 if w >= wm else + 1
    else:
        assert branch == 1 or branch == -1

    while m < max_loop:
        kz = np.pi * m / L
        q2 = q2_solve(w, kz, wm, g, inv_m, branch)

        if q2 < 0 or np.isclose(q2,0,atol = qtol) or q2 == None:
            # case where q^2 = (\omega_C / c)^2 - k_z^2 <= 0
            break
        else:
            q = np.sqrt(q2)

        wk = 137 * np.sqrt(q**2 + kz**2)
        #print(wk, wk_)

        wm_ = wm_disp(wm, q, inv_m)

        Pc = photon_content(w, wk, wm_, g)
        vc = pol_group_velocity(w, q, wk, wm_, g)

        summand = q * Pc / (np.pi * vc * L)

        if m == 0: summand /= 2
        
        Dp += summand
        m += 1

    return Dp
