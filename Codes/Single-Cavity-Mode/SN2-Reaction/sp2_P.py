import autograd.numpy as np
import matplotlib.pyplot as plt
from autograd import grad
import matplotlib.ticker as mtick
import mpmath as m

##########
# Solver #
##########

def fsolver(f,precision,boundary1,boundary2):
    """
    This function gives the approximate root of a monotonic function

    Parameters
    ----------
    f : function
        The monotonic function that needs its root to be calculated
    precision : float
        The precision of this calculatioin, defined as the gap between the two burndaries
    boundary1 : float
        The initial lower boundary
    boundary2 : float
        The initial upper boundary
    """
    while np.abs(boundary1 - boundary2) > precision:  #setup boubdaries and precision for bisection method
        if f(boundary1) * f(boundary2) <= 0:  #condition: if the product of two boundaries is negative, means there's a solution in between
            boundary0 = 1/2 * (boundary2 + boundary1) #decreasing the gap
            if f(boundary0) * f(boundary1) <= 0: #define new boundaries after gap been decreased
                boundary2 = boundary0 
            else:
                boundary1 = boundary0
        else:
            print("Redefine boundaries please.") #no solution found in the boundaries been defined
            break
    return boundary1


#############
# Variables #
#############

# g - single light-matter interaction strength, a constant
# n - number of molecules that are strongly interacting with cavity at equilibirum
# m - number of molecules that are strongly interacting with cavity before equilibrium
# wc - dark mode frequency
# wk - photon mode frequency, before renormalization
# t - temperature
# delta - detuning, defined as the difference between photon mode frequency (before renormalization) and dark mode frequency
# eq - equilibirum constant function with respect to temperature for the interested reaction in free space

###########################
# Bare photon Frequencies #
###########################

def wph(m,t,g,wc,eq):
    """
    This function gives the bare photon mode frequency

    Parameters
    ----------
    m : float
        The number of ethyl chloride plus the number of ethyl bromide
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    wc : float
        The molecular vibrational mode frequency
    eq : float
        The equilibrium constant in free space
    """
    for i in range(4):
        #this for loop gives the bare photon mode frequency
        n_trail = m - m/(np.sqrt(eq(t)) + 1) -2 + i
        #the initial guess for the number of reactants inside cavity is given by the outside number substracting 2, and update with each i
        omega_R1 = 2*g * np.sqrt(n_trail)
        #the Rabi frequency
        wk1 = round(np.sqrt(wc**2 - omega_R1**2),0)
        #the guessed bare photon mode frequency
        n_return_test = fd_np(t,g,wc,wk1,m,eq)
        #the number of reactants calculated based on the guess
        omega_R2 = 2*g * np.sqrt(n_return_test)
        #the Rabi frequency based on the calclated n
        wk2 = round(np.sqrt(wc**2 - omega_R2**2),0)
        #the bare photon mode frequency based on the new Rabi frequency
        if wk1 == wk2:
            #if the two bare photon mode frequency equaled, meaning we found it.
            return wk1
        #return the bare photon mode frequency
        


#########################
# UP and LP Frequencies #
#########################

def wlp(g,n,wc,wk):
    """
    This function gives the lower polariton mode frequency

    Parameters
    ----------
    g : float
        The single-molecule light-matter interaction strength
    n : float
        The number of molecules
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    """
    gk = g * np.sqrt(n) #define 1/2 Rabi frequency
    wkt = np.sqrt(wk**2 + 4*(gk**2)) #define the renormalized photon frequency
    a = wkt**2 + wc**2 #the part outside the second square root in the expression of LP frequency
    b = (wkt**2 - wc**2)**2 + 16*(gk**2)*(wc**2) #the part inside the second square root in the expression of LP frequency
    wlp = (1/np.sqrt(2)) * np.sqrt(a - np.sqrt(b)) #final expression of LP frequency
    return wlp
def wup(g,n,wc,wk):
    """
    This function gives the upper polariton mode frequency

    Parameters
    ----------
    g : float
        The single-molecule light-matter interaction strength
    n : float
        The number of molecules
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    """
    gk = g * np.sqrt(n) #define 1/2 Rabi frequency
    wkt = np.sqrt(wk**2 + 4*(gk**2)) #define the renormalized photon frequency
    a = wkt**2 + wc**2 #the part outside the second square root in the expression of UP frequency
    b = (wkt**2 - wc**2)**2 + 16*(gk**2)*(wc**2) #the part inside the second square root in the expression of UP frequency
    wup = (1/np.sqrt(2)) * np.sqrt(a + np.sqrt(b)) #final expression of UP frequency
    return wup

#################################
# UP and LP Partition Functions #
#################################

def qlp(t,g,n,wc,wk):
    """
    This function gives the partition function of lower polariton mode

    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    n : float
        The number of molecules
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    """
    hbar = 1 #hbar as 1, a.u. unit
    k = 0.69 #Boltzmann constant, in wavenumber/Kelvin, a.u. unit
    beta = 1/(k*t) #define beta in partition function, as the inverse of the product of Boltzmann constant and temperature
    qlp = np.exp(- 1/2 * hbar * beta * wlp(g,n,wc,wk))/(1 - np.exp(- 1 * hbar * beta * wlp(g,n,wc,wk)))
    #define qlp, the partition function of single LP mode, in the expression of partition function of simple harmonic oscillator
    return qlp
def qup(t,g,n,wc,wk):
    """
    This function gives the partition function of upper polariton mode

    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    n : float
        The number of molecules
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    """
    hbar = 1 #hbar as 1, a.u. unit
    k = 0.69 #Boltzmann constant, in wavenumber/Kelvin, a.u. unit
    beta = 1/(k*t) #define beta in partition function, as the inverse of the product of Boltzmann constant and temperature
    qup = np.exp(- 1/2 * hbar * beta * wup(g,n,wc,wk))/(1 - np.exp(- 1 * hbar * beta * wup(g,n,wc,wk)))
    #define qlp, the partition function of single UP mode, in the expression of partition function of simple harmonic oscillator
    return qup

#############################################################
# Derivative of UP and LP with Respect to Their Frequencies #
#############################################################

def flp(t,g,n,wc,wk):
    """
    This function gives the derivative of the partition function of lower polariton mode with respect to its frequency

    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    n : float
        The number of molecules
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    """
    hbar = 1 #hbar as 1, a.u. unit
    k = 0.69 #Boltzmann constant, in wavenumber/Kelvin, a.u. unit
    beta = 1/(k*t) #define beta in partition function, as the inverse of the product of Boltzmann constant and temperature
    flp = (1 + np.exp(- beta * hbar * wlp(g,n,wc,wk)))/((1 - np.exp(- beta * hbar * wlp(g,n,wc,wk)))**2) * (-1/2 * hbar * beta) * np.exp(-1/2 * beta * hbar * wlp(g,n,wc,wk))
    #the derivative of LP partition function with respect to LP frequency, this part is to simplify the calculation later.
    return flp
def fup(t,g,n,wc,wk):
    """
    This function gives the derivative of the partition function of upper polariton mode with respect to its frequency

    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    n : float
        The number of molecules
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    """
    hbar = 1 #hbar as 1, a.u. unit
    k = 0.69 #Boltzmann constant, in wavenumber/Kelvin, a.u. unit
    beta = 1/(k*t) #define beta in partition function, as the inverse of the product of Boltzmann constant and temperature
    fup = (1 + np.exp(- beta * hbar * wup(g,n,wc,wk)))/((1 - np.exp(- beta * hbar * wup(g,n,wc,wk)))**2) * (-1/2 * hbar * beta) * np.exp(-1/2 * beta * hbar * wup(g,n,wc,wk))
    #the derivative of LP partition function with respect to UP frequency, this part is to simplify the calculation later.
    return fup

#################################################################
# Derivative of WUP and WLP with Respect to Number of Reactants #
#################################################################

def dwlp(g,n,wc,wk):
    """
    This function gives the derivative of the frequency of lower polariton mode with respect to number of reactants

    Parameters
    ----------
    g : float
        The single-molecule light-matter interaction strength
    n : float
        The number of molecules
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    """
    f = lambda n: wlp(g,n,wc,wk) #use lambda function to make n as the only varibale in the expression of LP frequency
    gr = grad(f) #numerically compute the derivative of wlp with respect to number of molecules n
    return gr(n)
def dwup(g,n,wc,wk):
    """
    This function gives the derivative of the frequency of upper polariton mode with respect to number of reactants

    Parameters
    ----------
    g : float
        The single-molecule light-matter interaction strength
    n : float
        The number of molecules
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    """
    f = lambda n: wup(g,n,wc,wk) #use lambda function to make n as the only varibale in the expression of UP frequency
    gr = grad(f) #numerically compute the derivative of wup with respect to number of molecules n
    return gr(n)

###############################################################
# Derivative of UP and LP with Respect to Number of Reactants #
###############################################################

def dlp(t,g,n,wc,wk):
    """
    This function gives the derivative of the partition function of lower polariton mode with respect to number of reactants

    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    n : float
        The number of molecules
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    """
    dlp = flp(t,g,n,wc,wk) * dwlp(g,n,wc,wk) #the drivative of the partition function of LP with respect to number of molecules n, follows chain rule.
    return dlp
def dup(t,g,n,wc,wk):
    """
    This function gives the derivative of the partition function of upper polariton mode with respect to number of reactants

    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    n : float
        The number of molecules
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    """
    dup = fup(t,g,n,wc,wk) * dwup(g,n,wc,wk) #the drivative of the partition function of UP with respect to number of molecules n, follows chain rule.
    return dup

##################################
# Compute the Number of Reactans #
##################################

def fd_np(t,g,wc,wk,m,eq):
    """
    This function gives the number of products inside cavity

    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    m : float
        The number of ethyl chloride plus the number of ethyl bromide
    eq : float
        The equilbirum constant in free space
    """
    def fun(n):
        k = 0.69
        beta = 1/(k*t)
        hbar = 1
        fun = np.exp(( 1 / (qlp(t,g,n,wc,wk) * qup(t,g,n,wc,wk))) \
                * (qlp(t,g,n,wc,wk) * dup(t,g,n,wc,wk) + qup(t,g,n,wc,wk) * dlp(t,g,n,wc,wk))) * eq(t) \
                        - ((m-n)**(2))/(n**(2))
        #the ratio of number of products over reactants at equilibirum
        return fun
    n = m - fsolver(fun,2E-10,2E-11,m)
    fd_np = n
    #fd_np = round(n) + 0.0
    #use biscetion method to solve for number of reactants at equilibrium, then use substraction to compute the number of products
    return fd_np

#################
# Cavity Effect #
#################

def cavity_effect(t,g,wc,wk,nr,eq):
    """
    This function gives the cavity effect in the case that products are strongly coupled
    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    nr : float
        The number of products that are strongly coupled
    eq : float
        The equilbirum constant in free space
    """
    
    if nr == 0.0:
        cavity_effect = 1
    else:
        cavity_effect = np.exp(( 1 / (qlp(t,g,nr,wc,wk) * qup(t,g,nr,wc,wk))) * (qlp(t,g,nr,wc,wk) * dup(t,g,nr,wc,wk) + qup(t,g,nr,wc,wk) * dlp(t,g,nr,wc,wk)))
    #cavity effect at equilibirum, follows the expression in the case of products strongly interacting with cavity
    return cavity_effect


#########################
# Internal Energy of LP #
#########################

def entlp(t,g,wc,wk,nr,eq): #Internal energy
    """
    This function gives the internal energy of the lower polariton mode
    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    nr : float
        The number of products that are strongly coupled
    eq : float
        The equilbirum constant in free space
    """
    hbar = 1
    k = 0.69
    beta = 1/(k*t)
    

    entlp = (1/2 * hbar * wlp(g,nr,wc,wk)) * (1 + np.exp(-hbar * beta * wlp(g,nr,wc,wk)))/((1 - np.exp(-hbar * beta * wlp(g,nr,wc,wk)))**2) * np.exp(-1/2 * hbar * beta * wlp(g,nr,wc,wk))/qlp(t,g,nr,wc,wk)
    #internal energy of LP mode, by the definition of internal energy
    return entlp

#########################
# Internal Energy of UP #
#########################

def entup(t,g,wc,wk,nr,eq): #Internal energy
    """
    This function gives the internal energy of the upper polariton mode
    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    nr : float
        The number of products that are strongly coupled
    eq : float
        The equilbirum constant in free space
    """
    hbar = 1
    k = 0.69
    beta = 1/(k*t)
    
    
    entup = (1/2 * hbar * wup(g,nr,wc,wk)) * (1 + np.exp(-hbar * beta * wup(g,nr,wc,wk)))/((1 - np.exp(-hbar * beta * wup(g,nr,wc,wk)))**2) * np.exp(-1/2 * hbar * beta * wup(g,nr,wc,wk))/qup(t,g,nr,wc,wk)
    #internal energy of UP mode, by the definition of internal energy
    return entup

################################
# Internal Energy of Dark Mode #
################################

def entml(t,g,wc,wk,m,eq): #Internal energy
    """
    This function gives the internal energy of the molecular vibrational mode
    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    nr : float
        The number of products that are strongly coupled
    eq : float
        The equilbirum constant in free space
    """
    hbar = 1
    k = 0.69
    beta = 1/(k*t)
    qc = (np.exp(-1/2 * hbar * beta * wc))/(1 - np.exp(-hbar * beta * wc))
    #partition function of dark mode, as simple harmonic oscillators
    entml = (1/2 * hbar * wc) * (1 + np.exp(-hbar * beta * wc))/((1 - np.exp(-hbar * beta * wc))**2) * np.exp(-1/2 * hbar * beta * wc)/qc
    #internal energy of dark mode, by the definition of internal energy
    return entml

##################################
# Internal Energy of Photon Mode #
##################################

def entph(t,g,wc,wk,m,eq): #polariton distribution
    """
    This function gives the internal energy of the bare photon mode
    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    nr : float
        The number of products that are strongly coupled
    eq : float
        The equilbirum constant in free space
    """
    hbar = 1
    k = 0.69
    beta = 1/(k*t)
    qp = (np.exp(-1/2 * hbar * beta * wk))/(1 - np.exp(-hbar * beta * wk))
    #partition function of photon mode, as simple harmonic oscillators
    entph = (1/2 * hbar * wk) * (1 + np.exp(-hbar * beta * wk))/((1 - np.exp(-hbar * beta * wk))**2) * np.exp(-1/2 * hbar * beta * wk)/qp
    #internal energy photon mode, by the definition of internal energy
    return entph


#################
# Entropy of LP #
#################

def etplp(t,g,wc,wk,nr,eq): #entorpy
    """
    This function gives the entropy of the lower polariton mode
    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    nr : float
        The number of products that are strongly coupled
    eq : float
        The equilbirum constant in free space
    """
    hbar = 1
    k = 0.69
    beta = 1/(k*t)

    dlp = (-1/2 * hbar * wlp(g,nr,wc,wk)) * (1 + np.exp(-hbar * beta * wlp(g,nr,wc,wk)))/((1 - np.exp(-hbar * beta * wlp(g,nr,wc,wk)))**2) * np.exp(-1/2 * hbar * beta * wlp(g,nr,wc,wk))
    #derivative of the LP mode partition function with respect to temperature
    etplp = k * np.log(qlp(t,g,nr,wc,wk)) + (-1/t) * dlp/qlp(t,g,nr,wc,wk)
    #entropy of LP mode, by the definition of entropy
    return etplp

#################
# Entropy of UP #
#################

def etpup(t,g,wc,wk,nr,eq): #entorpy
    """
    This function gives the entropy of the upper polariton mode
    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    nr : float
        The number of products that are strongly coupled
    eq : float
        The equilbirum constant in free space
    """
    hbar = 1
    k = 0.69
    beta = 1/(k*t)

    dup = (-1/2 * hbar * wup(g,nr,wc,wk)) * (1 + np.exp(-hbar * beta * wup(g,nr,wc,wk)))/((1 - np.exp(-hbar * beta * wup(g,nr,wc,wk)))**2) * np.exp(-1/2 * hbar * beta * wup(g,nr,wc,wk))
    #derivative of the UP mode partition function with respect to temperature
    etpup = k * np.log(qup(t,g,nr,wc,wk)) + (-1/t) * dup/qup(t,g,nr,wc,wk)
    #entropy of UP mode, by the definition of entropy
    return etpup
  
########################
# Entropy of Dark Mode #
########################

def etpml(t,g,wc,wk,m,eq): #entorpy
    """
    This function gives the entropy of the molecular vibrational mode
    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    nr : float
        The number of products that are strongly coupled
    eq : float
        The equilbirum constant in free space
    """
    hbar = 1
    k = 0.69
    beta = 1/(k*t)
    qc = (np.exp(-1/2 * hbar * beta * wc))/(1 - np.exp(-hbar * beta * wc))
    #partition function of dark mode, as simple harmonic oscillators
    dml = (-1/2 * hbar * wc) * (1 + np.exp(-hbar * beta * wc))/((1 - np.exp(-hbar * beta * wc))**2) * np.exp(-1/2 * hbar * beta * wc)
    #derivative of the partition function with respect to temperature
    etpml = k * np.log(qc) + (-1/t) * dml/qc
    #entropy of dark mode, by the definition of entropy
    return etpml

##########################
# Entropy of Photon Mode #
##########################

def etpph(t,g,wc,wk,m,eq): #entorpy
    """
    This function gives the entropy of the bare photon mode
    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    nr : float
        The number of products that are strongly coupled
    eq : float
        The equilbirum constant in free space
    """
    hbar = 1
    k = 0.690
    beta = 1/(k*t)
    qp = (np.exp(-1/2 * hbar * beta * wk))/(1 - np.exp(-hbar * beta * wk))
    #partition function of photon mode, as simple harmonic oscillators
    dph = (-1/2 * hbar * wk) * (1 + np.exp(-hbar * beta * wk))/((1 - np.exp(-hbar * beta * wk))**2) * np.exp(-1/2 * hbar * beta * wk)
    #derivative of the partition function with respect to temperature
    etpph = k * np.log(qp) + (-1/t) * dph/qp
    #entropy of photon mode, by the definition of entropy
    return etpph

    
##############################################################################################
# Delta Delta A # Helmholtz energy difference between systems outside and inside the cavity. #
##############################################################################################

def delta_delta_A(t,g,wc,wk,m,eq): 
    """
    This function gives the difference of change of Helmholtz free energy difference between inside and outsie of the cavity
    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    m : float
        The number of products that are strongly coupled
    eq : float
        The equilbirum constant in free space
    """

    delta_delta_S = (etplp(t,g,wc,wk,m,eq)+etpup(t,g,wc,wk,m,eq)-etpml(t,g,wc,wk,m,eq)-etpph(t,g,wc,wk,m,eq)) 
    #entropy difference between the system inside cavity and free space
    delta_delta_E = entlp(t,g,wc,wk,m,eq) + entup(t,g,wc,wk,m,eq) - entml(t,g,wc,wk,m,eq) - entph(t,g,wc,wk,m,eq)
    #internal energy difference between the system inside cavity and free space
    delta_delta_A = delta_delta_E - t * delta_delta_S
    #change of Helmholtz free energy difference between the system inside cavity and free space

    return delta_delta_A


#####################################################################################
# Delta Delta S # Entropy difference between systems outside and inside the cavity. #
#####################################################################################


def delta_S(t,g,wc,wk,m,eq):
    """
    This function gives the difference of entropy between inside and outsie of the cavity
    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    m : float
        The number of products that are strongly coupled
    eq : float
        The equilbirum constant in free space
    """

    delta_S = (etplp(t,g,wc,wk,m,eq)+etpup(t,g,wc,wk,m,eq)-etpml(t,g,wc,wk,m,eq)-etpph(t,g,wc,wk,m,eq))
    #entropy difference between the system inside cavity and free space
    return delta_S

def delta_E(t,g,wc,wk,m,eq):
    """
    This function gives the difference of internal energy between inside and outsie of the cavity
    Parameters
    ----------
    t : float
        The temperature, in Kevlin
    g : float
        The single-molecule light-matter interaction strength
    wc : float
        The molecular vibrational mode frequency
    wk : float
        The bare photon mode frequency
    m : float
        The number of products that are strongly coupled
    eq : float
        The equilbirum constant in free space
    """

    delta_E = entlp(t,g,wc,wk,m,eq) + entup(t,g,wc,wk,m,eq) - entml(t,g,wc,wk,m,eq) - entph(t,g,wc,wk,m,eq)
    #internal energy difference between the system inside cavity and free space
    return delta_E


