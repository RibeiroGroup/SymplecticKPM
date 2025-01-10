import autograd.numpy as np #import autograd's numpy package
kb = 0.69 #define Botlzmann constants in wavenumbers
h = 2*np.pi #define Plank constant in atomic units
hbar = 1 #define the reduced Plank constant in atomic units
NA = 6.02 * 10**(23) #define Avogadro number

def qtrans(m,t):
    """
    This function gives the single translational partition of a molecule

    Parameters
    ----------
    m : float
        The mass of the particle
    t : float
        The temperature of the system
    """
    qtrans = (2*np.pi*m*kb*t)**(3/2)/(h**3) #gives the translational partition function of a single molecule
    return qtrans #return the translational partition function


def qrotNL(ia,ib,ic,sigma,t):
    """
    This function gives the single rotational partition function for nonlinear molecules

    Parameters
    ----------
    ia : float
        The moment of inertia in x direction of the particle
    ib : float
        The moment of inertia in y direction of the particle
    ic : float
        The moment of inertia in z direction of the particle
    sigma : integer
        The symmetry number of the molecule
    t : float
        The temperature of the system
    """
    qrotNL = (((np.pi)**(1/2)) * (8*(np.pi**(2)*kb*t)**(3/2))/(h**(3)*sigma)) * ((ia * ib * ic)**(1/2))
    #gives the single rotational partition function for nonlinear molecules
    return qrotNL #return the rotational partition function of linear molecule

def qrotL(i,sigma,t):
    """
    This function gives the single rotational partition function for linear molecules

    Parameters
    ----------
    i : float
        The moment of inertia of the particle
    sigma : integer
        The symmetry number of the molecule
    t : float
        The temperature of the system
    """
    qrotL = (8*(np.pi**(2))*i*kb*t)/(h**(2)*sigma)
    #gives the rotational partition function of the linear molecule
    return qrotL #return the rotational partitio function

#vibrational partition function for single vibrational mode
def qV(w,t):
    """
    This function gives the single vibrational partition function for a molecular vibrational mode

    Parameters
    ----------
    w : float
        The frequency of the mode
    t : float
        The temperature of the system
    """
    beta = 1/(kb*t) #gives beta as 1/(k_B T)
    qV = np.exp(- 1/2 * hbar * beta * w)/(1 - np.exp(- 1 * hbar * beta * w))
    #give the single vibrational partition function
    return qV #return the single vibrational partition function

def QV(lv,t):
    """
    This function gives the vibrational partition function for multiple vibrational mode
    Parameters
    ----------
    lv : list
        The list contains vibrational frequency of each mode
    t : float
        The temperature of the system
    """
    QV = 1 #define a inital value of the partition function as 1
    for i in range(len(lv)):
        w = lv[i]
        QV = QV * qV(w,t)
    #the for loop takes the frequency of each mode, constructs the single partition functions and multiply them together.
    return QV #return the partition function