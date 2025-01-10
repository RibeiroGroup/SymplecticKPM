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

def qe(energy,gj):

    beta = 1/(kb*t) #gives beta as 1/(k_B T)
    eg = energy
    qe = gj * np.exp(-beta*eg)

    return qe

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

#Computing the parition function of ethyl chloride
def qETH_Cl(t):
    """
    This function gives the vibrational partition function for single ethyl chloride molecule
    Parameter
    ----------
    t : float
        The temperature of the system
    """
    m = 75.02/NA 
    #mass of a single ethyl chloride molecule

    ia = 1.021
    ib = 0.171
    ic = 0.155
    #The moment of intertias of ethyl chloride molecule, computed using 6-31 functional and b3lyp basis

    lv = [2967,2946,2881,1463,1448,1385,1289,1081,974,677,336,3014,2986,1448,1251,974,786,251]
    #the vibrational modes frequencies, from NIST chemistry webbook

    sigma = 1
    #the symmetry number of the ethyl chloride molecule

    energy = -538.797 * 220000
    gj = 1

    qETH_Cl = qtrans(m,t) * qrotNL(ia,ib,ic,sigma,t) * QV(lv,t) * qe(energy,gj)
    #the partition function is given by multiplication of each piece of partition function
    return qETH_Cl
    #return the partition function

#Computing the parition function of ethyl bromide
def qETH_Br(t):
    """
    This function gives the vibrational partition function for single ethyl bromide molecule
    Parameter
    ----------
    t : float
        The temperature of the system
    """
    m = 108.97/NA
    #mass of a single ethyl chloride molecule

    ia = 0.973
    ib = 0.122
    ic = 0.113
    #The moment of intertias of ethyl chloride molecule, computed using 6-31 functional and b3lyp basis

    lv = [2988,2937,2880,1451,1451,1386,1252,1061,964,583,290,3018,2988,1451,1248,964,770,247]
    #the vibrational modes frequencies, from NIST chemistry webbook

    sigma = 1
    #the symmetry number of the ethyl chloride molecule

    energy = -2651.775712 * 220000
    gj = 1

    qETH_Br = qtrans(m,t) * qrotNL(ia,ib,ic,sigma,t) * QV(lv,t) * qe(energy,gj)
    #the partition function is given by multiplication of each piece of partition function

    return qETH_Br
    #return the partition function

#Computing the parition function of chlorine anion
def qCl(t):
    """
    This function gives the vibrational partition function for single chlorine anion, which doesn't have vibrational and rotational degrees of freedom
    Parameter
    ----------
    t : float
        The temperature of the system
    """
    m = 35.45/NA 
    #mass of the single chlorine anion

    energy = -459.795555 * 220000
    gj = 1

    qCl = qtrans(m,t) * qe(energy,gj)
    #the partition function

    return qCl
    #returns the partition function

#Computing the parition function of bromine anion
def qBr(t):
    """
    This function gives the vibrational partition function for single bromine anion, which doesn't have vibrational and rotational degrees of freedom
    Parameter
    ----------
    t : float
        The temperature of the system
    """
    m = 79.9/NA
    #mass of a bromine anion

    energy = -2572.853721 * 220000
    gj = 1

    qBr = qtrans(m,t) * qe(energy,gj)
    #the partition function

    return qBr
    #returns the partition function

#compute equilibirium constant
def eq(t):
    """
    This function gives the chemical equilibirum constant of the reaction:
      ethyl bromide + chlorine anion ----> ethyl chloride + bromine anion
    Parameter
    ----------
    t : float
        The temperature of the system
    """
    a = (qETH_Cl(t) * qBr(t))/(qETH_Br(t) * qCl(t))
    #gives the equilibrium constant

    if np.isnan(a) == True:
        eq = 0
        #if the equilbirum constant is too small, return it as 0
    else:
        eq = (qETH_Cl(t) * qBr(t))/(qETH_Br(t) * qCl(t))
    return eq
    #return the equilbrium constant
