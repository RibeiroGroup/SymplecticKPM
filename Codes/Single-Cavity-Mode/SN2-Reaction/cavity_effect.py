import sp2_R as sr #import functions for the case that cavity strongly interacting with reactants
import sp2_P as sp #import functions for the case that cavity strongly interacting with products
import sn2_1 as r #import functions of free space's equilibrium constant's dependence on temperature
import matplotlib.pyplot as plt #import matplotlib
from tabulate import tabulate #import tabulate
import convert as cov #import the function that convert the single-molecule light-matter itneraction strength basedon IR peak intesity
import numpy as np #import numpy package

def temp_dependence(wm,g,m,t1,t2,interval,eq,check):
    """
    This function gives the temperature dependence of the cavity effect for a specific vibrational mode and cavity photon mode,
    the output will be an .npz file contains the data.

    Parameters
    ----------
    wm : float
        The molecular vibrational mode frequency
    g : float
        The single-molecule light-matter interaction strength
    m : float
        The number of ethyl chloride plus the number of ethyl bromide
    t1 : float
        The lowest temperature of the system
    t2 : float
        The highest temperature of the system
    interval : integer
        The step size
    eq : function
        The function of reaction's equilibirum constnt with in terms of temperature, in free space
    check : str
        This part is to check whether the reactants or the products are strongly coupled,
        input as "1" means the reactants are strongly coupled,
        input as "2" means the products are strongly coupled.
    """

    #creates empty lists to contain outputs
    Lt = [] #list for temperature
    L1 = [] #list for cavity effect for the vibrational mode

    if check == 1:
        #the case that reactants are strongly coupled

        for i in range(t1,t2,interval):
        #this for loop gives the cavity effect in the case that reactants are strongly coupled, at different temperatures.

            t = i #define temperature

            #the following block gives the bare poton mode frequencies in the cases of different vibrational modes are strongly coupled.
            wc = sr.np.round(sr.wph(m,t,g,wm,eq),1) 
            #the following block gives the number of reactants in the cases of different vibrational modes are strongly coupled.
            n = sr.fd_nr(t,g,wm,wc,m,eq) 

            #the follosing block appends temperature to the list Lt
            Lt.append(t)

            #the following block appends cavity effect for each temperture in the cases of different vibrational modes are strongly coupled.
            L1.append(sr.cavity_effect(t,g,wm,wc,n,eq)) 

    elif check == 2:
        #the case that products are strongly coupled
        
        for i in range(t1,t2,interval):
        #this for loop gives the cavity effect in the case that reactants are strongly coupled, at different temperatures.

            t = i #define temperature

            #the following block gives the bare poton mode frequencies in the cases of different vibrational modes are strongly coupled.
            wc = sp.np.round(sp.wph(m,t,g,wm,eq),1) 
            #the following block gives the number of reactants in the cases of different vibrational modes are strongly coupled.
            n = sp.fd_nr(t,g,wm,wc,m,eq) 

            #the follosing block appends temperature to the list Lt
            Lt.append(t)

            #the following block appends cavity effect for each temperture in the cases of different vibrational modes are strongly coupled.
            L1.append(sp.cavity_effect(t,g,wm,wc,n,eq)) 

    #the following block gives the variables for plot generation
    x1 = Lt #the x-aixs, temperature

    #the y-axis, cavity effect
    y1 = L1 

    #the following block gives the output .npz file
    outfile = 'temperature_dependence_test.npz'
    np.savez(outfile, x1=x1, y1=y1)

def g_dependence(wm,t,m,g1,g2,interval,eq,check):
    """
    This function gives the single-molecule light-matter interaction strength dependence of the cavity effect for a specific vibrational mode and cavity photon mode,
    the output will be an .npz file contains the data.

    Parameters
    ----------
    wm : float
        The molecular vibrational mode frequency
    t : float
        The temperature of the system
    m : float
        The number of ethyl chloride plus the number of ethyl bromide
    g1 : float
        The lowest single-molecule light-matter interaction strength of the system
    g2 : float
        The highest single-molecule light-matter interaction strength of the system
    interval : integer
        The number of steps to be run
    eq : function
        The function of reaction's equilibirum constnt with in terms of temperature, in free space
    check : str
        This part is to check whether the reactants or the products are strongly coupled,
        input as "1" means the reactants are strongly coupled,
        input as "2" means the products are strongly coupled.
    """
    #creates empty lists to contain outputs
    Lg = [] #list for single-molecule light-matter interaction strength
    L1 = [] #list for cavity effect for the vibrational mode

    if check == 1:
    #the case that reactants are strongly coupled

        for i in range(g1,g2,interval):
        #this for loop gives the cavity effect in the case that reactants are strongly coupled, at different temperatures.

            i = (g2-g1)/interval #obtain the step size
            g = g1 + i #get the single-molecule light-matter itneraction strength

            #the following block gives the bare poton mode frequencies in the cases of different vibrational modes are strongly coupled.
            wc = sr.np.round(sr.wph(m,t,g,wm,eq),1) 
            #the following block gives the number of reactants in the cases of different vibrational modes are strongly coupled.
            n = sr.fd_nr(t,g,wm,wc,m,eq) 

            #the follosing block appends g to the list Lt
            Lg.append(g)

            #the following block appends cavity effect for each temperture in the cases of different vibrational modes are strongly coupled.
            L1.append(sr.cavity_effect(t,g,wm,wc,n,eq)) 

    elif check == 2:
    #the case that products are strongly coupled
        
        for i in range(t1,t2,interval):
        #this for loop gives the cavity effect in the case that reactants are strongly coupled, at different temperatures.

            i = (g2-g1)/interval #obtain the step size
            g = g1 + i #get the single-molecule light-matter itneraction strength

            #the following block gives the bare poton mode frequencies in the cases of different vibrational modes are strongly coupled.
            wc = sp.np.round(sp.wph(m,t,g,wm,eq),1) 
            #the following block gives the number of reactants in the cases of different vibrational modes are strongly coupled.
            n = sp.fd_nr(t,g,wm,wc,m,eq) 

            #the follosing block appends g to the list Lt
            Lg.append(g)

            #the following block appends cavity effect for each temperture in the cases of different vibrational modes are strongly coupled.
            L1.append(sp.cavity_effect(t,g,wm,wc,n,eq)) 

    #the following block gives the variables for plot generation
    x1 = Lg #the x-aixs, temperature

    #the y-axis, cavity effect
    y1 = L1 

    #the following block gives the output .npz file
    outfile = 'g_dependence.npz'
    np.savez(outfile, x1=x1, y1=y1)

def size_dependence(wm,t,g,m1,m2,interval,eq,check):
    """
    This function gives the system size dependence of the cavity effect for a specific vibrational mode and cavity photon mode,
    the output will be an .npz file contains the data.

    Parameters
    ----------
    wm : float
        The molecular vibrational mode frequencys
    t : float
        The temperature of the system
    g : float
        The single-molecule light-matter interaction strength of the system
    m1 : float
        The lowest number of ethyl chloride plus the number of ethyl bromide of the system
    m2 : float
        The highest number of ethyl chloride plus the number of ethyl bromide of the system
    interval : integer
        The number of steps to be run
    eq : function
        The function of reaction's equilibirum constnt with in terms of temperature, in free space
    check : str
        This part is to check whether the reactants or the products are strongly coupled,
        input as "1" means the reactants are strongly coupled,
        input as "2" means the products are strongly coupled.
    """
    #creates empty lists to contain outputs
    Ls = [] #list for system size
    L1 = [] #list for cavity effect for the vibrational mode

    if check == 1:
    #the case that reactants are strongly coupled

        for i in range(m1,m2,interval):
        #this for loop gives the cavity effect in the case that reactants are strongly coupled, at different temperatures.

            i = (m2-m1)/interval #obtain the step size
            m = m1 + sp.np.round(i,0) #get the single-molecule light-matter itneraction strength, and we constrain i to be an integer

            #the following block gives the bare poton mode frequencies in the cases of different vibrational modes are strongly coupled.
            wc = sr.np.round(sr.wph(m,t,g,wm,eq),1) 
            #the following block gives the number of reactants in the cases of different vibrational modes are strongly coupled.
            n = sr.fd_nr(t,g,wm,wc,m,eq) 

            #the follosing block appends system size to the list Lt

            Ls.append(2*m) #size of the system is twice the number of ethyl chloride plus the number of ethyl bromide

            #the following block appends cavity effect for each temperture in the cases of different vibrational modes are strongly coupled.
            L1.append(sr.cavity_effect(t,g,wm,wc,n,eq)) 

    elif check == 2:
    #the case that products are strongly coupled
        
        for i in range(m1,m2,interval):
        #this for loop gives the cavity effect in the case that reactants are strongly coupled, at different temperatures.

            i = (m2-m1)/interval #obtain the step size
            m = m1 + sp.np.round(i,0) #get the single-molecule light-matter itneraction strength, and we constrain i to be an integer

            #the following block gives the bare poton mode frequencies in the cases of different vibrational modes are strongly coupled.
            wc = sp.np.round(sp.wph(m,t,g,wm,eq),1) 
            #the following block gives the number of reactants in the cases of different vibrational modes are strongly coupled.
            n = sp.fd_nr(t,g,wm,wc,m,eq) 

            #the follosing block appends system size to the list Lt
            Ls.append(2*m) #size of the system is twice the number of ethyl chloride plus the number of ethyl bromide

            #the following block appends cavity effect for each temperture in the cases of different vibrational modes are strongly coupled.
            L1.append(sp.cavity_effect(t,g,wm,wc,n,eq)) 

    #the following block gives the variables for plot generation
    x1 = Ls #the x-aixs, temperature

    #the y-axis, cavity effect
    y1 = L1 

    #the following block gives the output .npz file
    outfile = 'size_dependence.npz'
    np.savez(outfile, x1=x1, y1=y1)