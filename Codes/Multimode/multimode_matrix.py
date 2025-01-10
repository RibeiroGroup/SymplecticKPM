import numpy as np




def create_matrix(Nm, Nc):
    '''
    Create a matrix
    '''
    size = Nm + Nc 
    mat = np.zeros((size,size))
    return mat



def get_LM_matrix(para):

    
    nm = para[0] #get the list containing square of molecular mode frequency
    nc = para[1] #get the list containing square of photon mode frequency
    pc = para[2] #get the list containing the coefficient of momentum associated with photon mode frequency
    G = para[3] #Get the single-molecule light-matter interaction strength associated to specific q and r.
    R = para[4] #Get the positions of molecular modes
    Q = para[5] #Get the wavevectors of photon modes.

    Nm = len(nm)
    Nc = len(nc)

    len_photon = 0
    for i in range(len(nc)):
        if nc[i][0] == 0:
            len_photon = len_photon + 2
        else:
            len_photon = len_photon + 4
    dim = 2 * Nm + len_photon
    mat = np.zeros([dim,dim])

    

    for i in range(Nm):
        #momentum
        mat[2*i,2*i] = 1
        #position
        mat[2*i+1,2*i+1] = nm[i][0] ** 2
        for j in range(Nc):
            #mz = 0
            if nc[j][0] == 0:
                #ith molecular position coupled to jth momentum of TM mode
                mat[2*i+1,2*Nm + 2*j] = G[i][j][1] * (nm[i][0]/np.sqrt(nc[j][1])) * (np.exp(1j*np.dot(Q[j],R[i])) + np.exp(-1j*np.dot(Q[j],R[i])))
                mat[2*Nm + 2*j,2*i+1] = G[i][j][1] * (nm[i][0]/np.sqrt(nc[j][1])) * (np.exp(1j*np.dot(Q[j],R[i])) + np.exp(-1j*np.dot(Q[j],R[i])))
                
                #ith molecular position coupled to jth position of TM mode
                mat[2*i+1,2*Nm + 2*j + 1] = G[i][j][1] * (nm[i][0]) * (np.exp(1j*np.dot(Q[j],R[i])) - np.exp(-1j*np.dot(Q[j],R[i])))
                mat[2*Nm + 2*j + 1, 2*i+1] = G[i][j][1] * (nm[i][0]) * (np.exp(1j*np.dot(Q[j],R[i])) - np.exp(-1j*np.dot(Q[j],R[i])))
            
            
            #mz >= 1
            if nc[j][0] != 0:
                #ith molecular position coupled to jth momentum of TE mode
                mat[2*i+1,2*Nm + 4*j] = G[i][j][0] * (nm[i][0]/np.sqrt(nc[j][0])) * (np.exp(1j*np.dot(Q[j],R[i])) + np.exp(-1j*np.dot(Q[j],R[i])))
                mat[2*Nm + 4*j,2*i+1] = G[i][j][0] * (nm[i][0]/np.sqrt(nc[j][0])) * (np.exp(1j*np.dot(Q[j],R[i])) + np.exp(-1j*np.dot(Q[j],R[i])))
                
                #ith molecular position coupled to jth momentum of TM mode
                mat[2*i+1,2*Nm + 4*j + 2] = G[i][j][1] * (nm[i][0]/np.sqrt(nc[j][1])) * (np.exp(1j*np.dot(Q[j],R[i])) + np.exp(-1j*np.dot(Q[j],R[i])))
                mat[2*Nm + 4*j + 2,2*i+1] = G[i][j][1] * (nm[i][0]/np.sqrt(nc[j][1])) * (np.exp(1j*np.dot(Q[j],R[i])) + np.exp(-1j*np.dot(Q[j],R[i])))
                
                #ith molecular position coupled to jth position of TE mode
                mat[2*i+1,2*Nm + 4*j + 1] = G[i][j][0] * (nm[i][0]) * (np.exp(1j*np.dot(Q[j],R[i])) - np.exp(-1j*np.dot(Q[j],R[i])))
                mat[2*Nm + 4*j + 1,2*i+1] = G[i][j][0] * (nm[i][0]) * (np.exp(1j*np.dot(Q[j],R[i])) - np.exp(-1j*np.dot(Q[j],R[i])))
                
                #ith molecular position coupled to jth position of TM mode
                mat[2*i+1,2*Nm + 4*j + 3] = G[i][j][1] * (nm[i][0]) * (np.exp(1j*np.dot(Q[j],R[i])) - np.exp(-1j*np.dot(Q[j],R[i])))
                mat[2*Nm + 4*j + 3,2*i+1] = G[i][j][1] * (nm[i][0]) * (np.exp(1j*np.dot(Q[j],R[i])) - np.exp(-1j*np.dot(Q[j],R[i])))


    for i in range(Nc):
        if nc[i][0] == 0:

            
            #ith position of TM mode
            mat[2*Nm + 2*i + 1,2*Nm + 2*i + 1] = nc[i][1]
            #ith momentum of TM mode
            mat[2*Nm + 2*i ,2*Nm + 2*i] = pc[i][1]

            #ith position coupled to momentum of ith TM mode
            sum_tm = 0
            for j in range(Nm):
                sum_tm = sum_tm + 1j * 4 * G[j][i][1] ** (2)/np.sqrt(nc[i][1]) * (np.exp(-2j * np.dot(Q[i],R[j])) - np.exp(2j * np.dot(Q[i],R[j])))
            mat[2 * Nm + 2 * i + 1, 2 * Nm + 2 * i] = sum_tm
            mat[2 * Nm + 2 * i, 2 * Nm + 2 * i + 1] = sum_tm
            
        else:
            #ith position of TE mode
            mat[2*Nm + 4*i + 1,2*Nm + 4*i + 1] = nc[i][0]
            #ith position of TM mode
            mat[2*Nm + 4*i + 3,2*Nm + 4*i + 3] = nc[i][1]
            #ith momentum of TE mode
            mat[2*Nm + 4*i ,2*Nm + 4*i ] = pc[i][0]
            #ith momentum of TM mode
            mat[2*Nm + 4*i + 2,2*Nm + 4*i + 2] = pc[i][1]


            #ith position coupled to momentum of ith TE mode
            sum_te = 0
            for j in range(Nm):
                sum_te = sum_te + 1j * 4 * G[j][i][0] ** (2)/np.sqrt(nc[i][0]) * (np.exp(-2j * np.dot(Q[i],R[j])) - np.exp(2j * np.dot(Q[i],R[j])))
            mat[2 * Nm + 4 * i + 1, 2 * Nm + 4 * i ] = sum_te
            mat[2 * Nm + 4 * i , 2 * Nm + 4 * i +1] = sum_te
            #ith position coupled to momentum of ith TM mode
            sum_tm = 0
            for j in range(Nm):
                sum_tm = sum_tm + 1j * 4 * G[j][i][1] ** (2)/np.sqrt(nc[i][1]) * (np.exp(-2j * np.dot(Q[i],R[j])) - np.exp(2j * np.dot(Q[i],R[j])))
            mat[2 * Nm + 4 * i + 3, 2 * Nm + 4 * i + 2] = sum_tm
            mat[2 * Nm + 4 * i + 2, 2 * Nm + 4 * i + 3] = sum_tm
            
    return mat



