import partition_function_elements as pfe

def single_partition_function(m,lv,li,sigma,t):
    """
    This function gives the single partition function of a molecule, but here we assume the electronic partition to be 1

    Parameters
    ----------
    m : float
        The mass of the particle
    lv : list
        The list contains vibrational frequency of each mode
    li : list
        The list contains the moment of inertia of the molecule
    sigma: integer
        The symmetry number of the molecule
    t : float
        The temperature of the system
    """
    #the following block gives the single partition function of a nonlinear molecule
    if len(li) == 3: #if the list contains the moment of inertias has three elements, the molecule is nonlinear
    
        ia = li(0) #get the first moment of inertia
        ib = li(1) #get the second moment of inertia
        ic = li(2) #get the third moment of inertia

        q = pfe.qtrans(m,t) * pfe.qrotNL(ia,ib,ic,sigma,t) * pfe.QV(lv,t) #get the total partition function by multiplying each single parition function

    #the following block gives the single partition function of a linear molecule
    elif len(li) == 1: #if the list contains the moment of inertias has only one element, the molecule is linear

        i = li(0) #get the moment of inertia of the molecule

        q = pfe.qtrans(m,t) * pfe.qrotL(i,sigma,t) * pfe.QV(lv,t) #get the total partition function by multiplying each single parition function

    #the following block gives the single partition function of a single atom
    elif len(li) == 0: #if the list contains the moment of inertias has no element, the molecule is a single atom, and only has translational degrees of freedom
        
        q = pfe.qtrans(m,t) #the single partition function is the single translational partition function

    return q #return the single partition function






