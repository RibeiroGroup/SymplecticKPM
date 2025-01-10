import numpy as np

kb = 8.62 * 10 ** (-5) #in ev

def free_energy(a,b,x,t):
    '''
    x: x = H, is a matrix contains the squares of normal mode frequencies
    t: temperature
    '''
    beta = 1/(kb*t)
    #x = np.sqrt(x)
    #up = np.exp(-beta*1*(a*x+b)/2)
    bottom = 1-np.exp(-beta*1*(a*x+b))
    free_energy = -kb*t*(-beta*1*(a*x+b)/2-np.log(bottom))
    return free_energy

def zpe(a,x):

    #x = np.sqrt(x)
    zpe = a*x/2
    return zpe


def entropy(a,x,t):
    '''
    h: h = H, is a matrix contains the squares of normal mode frequencies
    t: temperature
    '''
    beta = 1/(kb*t)
    x = a*x
    #x = np.sqrt(h)
    up = np.exp(-beta*1*a*x/2)
    bottom = 1-np.exp(-beta*1*a*x)
    Q = up/bottom
    b = (-1/2 * 1 * a * x) * (1 + np.exp(-1 * beta * a * x))/((1 - np.exp(-1 * beta * a * x))**2) * np.exp(-1/2 * 1 * beta * a * x)
    left = -(1/t) * b/Q
    right = kb * np.log(Q)
    entropy = left + right
    return entropy
