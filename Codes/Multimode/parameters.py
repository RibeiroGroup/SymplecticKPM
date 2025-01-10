import numpy as np
import random
import get_mu as gm
hbar = 6.58 * 10 ** (-16) #in ev * s
c = 3 * 10**(17) #in nm/s

def get_g(R,Q,epsilon,lc,wm,mu,s):
    '''
    Get the single-molecule light-matter interaction strength for a specific Q and R
    R: position (Rx,Ry,Rz) of the molecule.
    Q: wavevector (qx,qy,qz) of the photon mode.
    epsilon: dielectric constant.
    lc: cavity length in z direction. 
    wm: molecular mode frequency.
    mu: molecular dipole moment. 
    s: area of cavity mirror.
    '''
    
    Rz = R[2]

    qx = Q[0]
    qy = Q[1]
    kz = Q[2]
    q = np.sqrt(qx**2 + qy**2)
    k = np.sqrt(qx**2 + qy**2 + kz**2)


    
    ez = np.array([0,0,1])
    if qx == 0 and qy == 0: 
        eq = np.array([0,1,0])
    else:
        eq = np.array([qx/q,qy/q,0])

    f_te = np.sqrt(2/lc)* np.sin(kz * Rz) * (np.multiply(eq,ez)) 
    f_tm = np.sqrt(2/lc) * (1/k**2) * (np.sin(kz * Rz) * eq - 1j * q * np.cos(kz * Rz) * ez)

    if np.linalg.norm(mu) != 0:
        g_te = np.sqrt(wm/(2*epsilon*s))*np.dot(mu, f_te) 
        g_tm = np.sqrt(wm/(2*epsilon*s))* np.dot(mu , f_tm)
    else:
        g_te = 0
        g_tm = 0

    return [g_te,g_tm]
    
    

def get_q(kx,ky,mz,lc):
    '''
    Get the wavevectors.
    kx: maximum quantum number in x direction. 
    ky: maximum quantum number in y direction.
    mz: maximum quantum number in z direction.
    lc: cavity length in z direction.
    '''
    Qx = []
    Qy = []
    Qz = []
    for i in range(2*kx+1):
        Qx.append(2 * (i - kx) * np.pi/lc)
    for i in range(2*ky+1):
        Qy.append(2 * (i - ky) * np.pi/lc)
    for i in range(mz+1):
        Qz.append((i-1) * np.pi/lc)
    
    Q = []
    for i in range(mz+1):
        #for mz = 0
        if mz == 0:
            for j in range(len(Qx)):
                for p in range(len(Qy)):
                        if abs(Qx[j]) + abs(Qy[p]) != 0:
                            Q.append(np.array([Qx[j],Qy[p],0]))
        #for mz >= 1
        if mz != 0:
            for j in range(len(Qx)):
                for p in range(len(Qy)):
                    Q.append(np.array([Qx[j],Qy[p],Qz[i]]))

    return Q


def get_R(nx, ny, ax, ay, z):
    '''
    Get the positions of molecules.
    nx: number of molecules in x direction for a single line parallel to y axis.
    ny: number of molecules in y direction for a single line parallel to x axis.
    ax: distance between molecules in x direction.
    ay: distance between molecules in y direction.
    z: position of molecules in z direction. Fixed.
    '''
    Rx = []
    Ry = []
    Rz = []
    for i in range(nx):
        Rx.append(i * ax)
    for i in range(ny):
        Ry.append(i * ay)
    R = []

    for i in range(len(Rx)):
        for j in range(len(Ry)):
            R.append([Rx[i],Ry[j],z])

    return R


########################################################


def get_wc_square(R,Q,epsilon,mz,lc, nm, s):
    '''
    Get the square of mode frequency of a photon mode with specific Q.
    R: position (Rx,Ry,Rz) of the molecule.
    Q: wavevector (qx,qy,qz) of the photon mode.
    epsilon: dielectric constant.
    mz: maximum quantum number of photon mode in z direction.
    lc: cavity length in z direction. 
    wm: molecular mode frequency.
    mu: molecular dipole moment. 
    s: area of cavity mirror. 
    '''
    q = np.sqrt(Q[0]**2 + Q[1]**2)
    if mz == 0:
        wc = hbar * c * q
        
        sum_tm = 0
        for i in range(len(R)):
            r = R[i]
            sum_tm = sum_tm + (get_g(r,Q,epsilon,lc,nm[i][0],nm[i][1],s)[1]) ** (2) * (2 + np.exp(1j * np.dot(Q,R[i])) + np.exp(-1j * np.dot(Q,R[i])))
        wc_square_te = 0
        wc_square_tm = wc ** (2) +  sum_tm
    if mz >= 1:
        wc_0 = hbar*c/np.sqrt(epsilon) * mz * np.pi/lc
        wc = wc_0 * np.sqrt(1+(q*lc)/(mz * np.pi))
        sum_te = 0
        sum_tm = 0
        for i in range(len(R)):
            r = R[i]
            sum_te = sum_te + (get_g(r,Q,epsilon,lc,nm[i][0],nm[i][1],s)[0]) ** (2) * (2 + np.exp(1j * np.dot(Q,R[i])) + np.exp(-1j * np.dot(Q,R[i])))
            sum_tm = sum_tm + (get_g(r,Q,epsilon,lc,nm[i][0],nm[i][1],s)[1]) ** (2) * (2 + np.exp(1j * np.dot(Q,R[i])) + np.exp(-1j * np.dot(Q,R[i])))
        
        wc_square_te = wc ** (2) +  sum_te
        wc_square_tm = wc ** (2) +  sum_tm

    return [wc_square_te, wc_square_tm]

def get_pc(R,Q,epsilon,mz,lc, nm, s):
    '''
    Get the coefficient associates with the momentum of a photon mode with specific Q.
    R: position (Rx,Ry,Rz) of the molecule.
    Q: wavevector (qx,qy,qz) of the photon mode.
    epsilon: dielectric constant.
    mz: maximum quantum number of photon mode in z direction.
    lc: cavity length in z direction. 
    wm: molecular mode frequency.
    mu: molecular dipole moment. 
    s: area of cavity mirror. 
    '''
    sum_te = 0
    sum_tm = 0
    wc_square_te = get_wc_square(R,Q,epsilon,mz,lc, nm, s)[0]
    wc_square_tm = get_wc_square(R,Q,epsilon,mz,lc, nm, s)[1]
    if wc_square_te == 0:
        for i in range(len(R)):
            r = R[i]
            sum_tm = sum_tm + ((get_g(r,Q,epsilon,lc,nm[i][0],nm[i][1],s)[1])/wc_square_tm) ** (2) * (2 - np.exp(1j * np.dot(Q,R[i])) - np.exp(-1j * np.dot(Q,R[i])))
        
        pc_te = 1
        pc_tm = 1 + sum_tm

    else:
        for i in range(len(R)):
            r = R[i]
            sum_te = sum_te + ((get_g(r,Q,epsilon,lc,nm[i][0],nm[i][1],s)[0])/wc_square_te) ** (2) * (2 - np.exp(1j * np.dot(Q,R[i])) - np.exp(-1j * np.dot(Q,R[i])))
            sum_tm = sum_tm + ((get_g(r,Q,epsilon,lc,nm[i][0],nm[i][1],s)[1])/wc_square_tm) ** (2) * (2 - np.exp(1j * np.dot(Q,R[i])) - np.exp(-1j * np.dot(Q,R[i])))
        
        pc_te = 1 + sum_te
        pc_tm = 1 + sum_tm

    return [pc_te, pc_tm]

###############################################################################



def get_parameters(epsilon,mz,lc,wm_r,wm_p,amp_r,amp_p,kx,ky,nx,ny,ax,ay,z, n_p):
    '''
    epsilon: dielectric constant.
    mz: maximum quantum number of photon mode in z direction.
    lc: cavity length in z direction. 
    wm_r: molecular mode frequency.
    wm_p:
    amp_r:
    amp_p: 
    kx: maximum quantum number in x direction. 
    ky: maximum quantum number in y direction.
    nx: number of molecules in x direction for a single line parallel to y axis.
    ny: number of molecules in y direction for a single line parallel to x axis.
    ax: distance between molecules in x direction.
    ay: distance between molecules in y direction.
    z: position of molecules in z direction. Fixed.
    n_p: number of final product molecules (for a specific species). 
    '''
    n_total = nx * ny
    s = (nx-1) * ax * (ny-1) * ay
    Q = get_q(kx,ky,mz,lc)
    R= get_R(nx,ny,ax,ay,z) #the position of all reactant molecules (only one type of species)
    G = [] # list of g, each g correspond to specific Q and R
    nm = [] # list of molecular mode frequency square
    nc = [] # list of photon mode frequency square
    pc = [] # list of photon momentum
    mu_r = gm.get_mu(amp_r) #get molecular dipole moment, reactant.
    mu_p = gm.get_mu(amp_p) #get molecular dipole moment, product.
    
    #initial condition, only has reactant molecules.
    for j in range(n_total):
        r = R[j]
        nm.append([wm_r, mu_r])
        g = []
        for i in range(len(Q)):
            q = Q[i]
            g.append(get_g(r,q,epsilon,lc,wm_r,mu_r,s)) #G[i][j] correspond to R_reactant[i]
        G.append(g)
 
        
        
    
    #reactants has been consumed up to np products formed.
    for j in range(n_p): 
        r = random.choice(R)       
        index_r = R.index(r)
        #get new composition of molecules
        nm[index_r] = [wm_p, mu_p]
        for i in range(len(Q)):
            q = Q[i]
            g.append(get_g(r,q,epsilon,lc,wm_p,mu_p,s)) #Remove the consumed reactants
        G[index_r] = g
            

    for i in range(len(Q)):
        q = Q[i]
        nc.append(get_wc_square(R,q,epsilon,mz,lc, nm, s))
        pc.append(get_pc(R,q,epsilon,mz,lc, nm, s))

            

    return [nm,nc,pc,G,R,Q]

