def equilibrium_constant(l_r_q,l_p_q):
    """
    This function gives the equilibrium constant of a reaction in free space, here we assume the electronic partition to be 1

    Parameters
    ----------
    l_r_q : list
        The list contains the single partition function of each reactant molecule, along with their stoichimetry constant 
        elements are in the form{single partition function, stoichimetry constant}
    l_p_q : list
        The list contains the single partition function of each product molecule, along with their stoichimetry constant
        elements are in the form{single partition function, stoichimetry constant}
    """

    #the following block gives the product of the single partition function of each reactants raised to the power of its stoichimetry constant
    a = 1 #define a to be 1 before putting it into the for loop
    for i in range(len(l_r_q)): #the length of the for loop is the number of reactants in the reaction
        a1 = l_r_q(i)(0) #get the single partition function of a reactant
        a2 = l_r_q(i)(1) #get the corresponding stoichimetry constant for the reactant
        a = a * a1**(a2) #multiply the single partition function with its power raised to the the corresponding stoichimetry constant

    #the following block gives the product of the single partition function of each product raised to the power of its stoichimetry constant
    b = 1 #define b to be 1 before putting it into the for loop
    for j in range(len(l_p_q)): #the length of the for loop is the number of products in the reaction
        b1 = l_p_q(j)(0) #get the single partition function of a product
        b2 = l_p_q(j)(1) #get the corresponding stoichimetry constant for the product
        b = b * b1**(b2) #multiply the single partition function with its power raised to the the corresponding stoichimetry constant

    equilibrium_constant = b/a #the equilibirum constant is b/a, according to analytical calculation

    return equilibrium_constant #return the equilibirum constant




