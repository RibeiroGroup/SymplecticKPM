"""
This code aim to approximate f(A)b (function f:R -> R; matrix A in R^(NxN); vector b in R^N)
"""
from copy import deepcopy

import numpy as np
from numba import njit, float64, int32

from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import eigs

def geometric_progression():
    pass

def stieltjes_approx(func, t, k, A, b):
    t = np.array(t)

    m = b.shape[0]
    n = len(t) - 1

    xi      = np.zeros((n, 4))
    sigma   = np.zeros((n, k+1))
    eta     = np.zeros((n, k+1))
    mu      = np.zeros((n, k+2))
    mu1     = np.zeros((n, k+2))
    mu0     = np.zeros((n, k+2))

    h = ((t[1:] - t[:-1])/2)
    g = ((t[1:] + t[:-1])/2)

    pp = CubicSpline(t, func(t))
    d = pp.c[0,:]
    c = pp.c[1,:]
    e = pp.c[2,:]
    a = pp.c[3,:]
    dh3 = d * h**3
    ch2 = c * h**2
    eh1 = e * h**1

    xi[:,0] = ( 5/2) * dh3 + (3/2) * ch2 + eh1 + a
    xi[:,1] = (15/4) * dh3 + 2     * ch2 + eh1
    xi[:,2] = ( 3/2) * dh3 + (1/2) * ch2 
    xi[:,3] = ( 1/4) * dh3

    beta = np.sqrt(n * np.pi) 
    mu[:,0] = 1 / beta
    gamma = np.pi * np.sum(xi[:,0] * mu[:,0])

    v = b / beta 
    v0 = np.zeros(v.shape)
    z = gamma * v

    for j in range(1, k+1):
        sigma[:,0] = (h/2) * mu[:,1] + g * mu[:,0]
        for p in range(0, j):
            sigma[:,p + 1] = (h/2) * (mu[:,p] + mu[:,p + 2]) + g * mu[:,p + 1]

        alpha = np.sum(sigma[:,0] * mu[:,0] + (h/4) * mu[:,0] * mu[:,1])
        for p in range(0, j):
            alpha = alpha + np.sum(sigma[:, p + 1] * mu[:, p + 1]) / 2
        alpha *= np.pi

        #if j != 1:
        for p in range(0,j+1): #
            eta[:,p] = sigma[:,p] - alpha * mu[:,p] - beta * mu0[:,p]

        #else:
        #    for p in range(0,j+1): #
        #        eta[:,p] = sigma[:,p] - alpha * mu[:,p]

        beta1 = np.sum(eta[:,0]**2) + np.sum((eta[:,1] + (h/2) * mu[:,0]) ** 2)/2
        for p in range(2, j+1):
            beta1 = beta1 + np.sum(eta[:,p] ** 2)/2
        beta1 = np.sqrt(beta1 * np.pi)

        mu1[:,0] = eta[:,0] / beta1
        mu1[:,1] = (eta[:,1] + (h/2) * mu[:,0])/beta1
        for p in range(2,j+1):
            mu1[:,p] = eta[:, p] / beta1

        #if j != 1:
        v1 = (np.matmul(A, v) - alpha * v - beta * v0) / beta1
        #else:
        #    v1 = (np.matmul(A, v) - alpha * v) / beta1

        gamma = np.sum(xi[:,0] * mu1[:,0])
        for p in range(1,min(j,3)+1):
            gamma = gamma + np.sum(xi[:,p] * mu1[:,p]) / 2
        gamma = np.pi * gamma

        z1 = z + gamma * v1

        beta = beta1
        v0 = v
        v = v1
        mu0 = mu.copy()
        mu = mu1.copy()
        z = z1

    return z

def get_xi(func, t):
    n = len(t) - 1
    t = np.array(t)

    xi = np.zeros((n, 4))

    pp = CubicSpline(t, func(t))

    h = ((t[1:] - t[:-1])/2)

    pp = CubicSpline(t, func(t))
    d = pp.c[0,:]
    c = pp.c[1,:]
    e = pp.c[2,:]
    a = pp.c[3,:]
    dh3 = d * h**3
    ch2 = c * h**2
    eh1 = e * h**1

    xi[:,0] = ( 5/2) * dh3 + (3/2) * ch2 + eh1 + a
    xi[:,1] = (15/4) * dh3 + 2     * ch2 + eh1
    xi[:,2] = ( 3/2) * dh3 + (1/2) * ch2 
    xi[:,3] = ( 1/4) * dh3

    return xi

#@jit(nopython = True)
@njit(
        float64[:,:](
            float64[:,:], float64[:], int32, float64[:,:], float64[:,:])
        )
def stieltjes_approx_(xi, t, k, A, b):
    m = b.shape[0]
    n = len(t) - 1

    sigma   = np.zeros((n, k+1))
    eta     = np.zeros((n, k+1))
    mu      = np.zeros((n, k+2))
    mu1     = np.zeros((n, k+2))
    mu0     = np.zeros((n, k+2))

    h = ((t[1:] - t[:-1])/2)
    g = ((t[1:] + t[:-1])/2)

    beta = np.sqrt(n * np.pi) 
    mu[:,0] = 1 / beta
    gamma = np.pi * np.sum(xi[:,0] * mu[:,0])

    v = b / beta 
    v0 = np.zeros(v.shape)
    z = gamma * v

    for j in range(1, k+1):
        sigma[:,0] = (h/2) * mu[:,1] + g * mu[:,0]
        for p in range(0, j):
            sigma[:,p + 1] = (h/2) * (mu[:,p] + mu[:,p + 2]) + g * mu[:,p + 1]

        alpha = np.sum(sigma[:,0] * mu[:,0] + (h/4) * mu[:,0] * mu[:,1])
        for p in range(0, j):
            alpha = alpha + np.dot(sigma[:, p + 1].T, mu[:, p + 1]) / 2
        alpha *= np.pi

        #if j != 1:
        for p in range(0,j+1): #
            eta[:,p] = sigma[:,p] - alpha * mu[:,p] - beta * mu0[:,p]

        #else:
        #    for p in range(0,j+1): #
        #        eta[:,p] = sigma[:,p] - alpha * mu[:,p]

        beta1 = np.sum(eta[:,0]**2) + np.sum((eta[:,1] + (h/2) * mu[:,0]) ** 2)/2
        for p in range(2, j+1):
            beta1 = beta1 + np.sum(eta[:,p] ** 2)/2
        beta1 = np.sqrt(beta1 * np.pi)

        mu1[:,0] = eta[:,0] / beta1
        mu1[:,1] = (eta[:,1] + (h/2) * mu[:,0])/beta1
        for p in range(2,j+1):
            mu1[:,p] = eta[:, p] / beta1

        #if j != 1:
        v1 = (np.dot(A, v) - alpha * v - beta * v0) / beta1
        #else:
        #    v1 = (np.matmul(A, v) - alpha * v) / beta1

        gamma = np.dot(xi[:,0].T, mu1[:,0])
        for p in range(1,min(j,3)+1):
            gamma = gamma + np.dot(xi[:,p].T, mu1[:,p]) / 2
        gamma = np.pi * gamma

        z1 = z + gamma * v1

        beta = beta1
        v0 = v
        v = v1
        mu0 = mu.copy()
        mu = mu1.copy()
        z = z1

    return z

def stieltjes_fit(t, k ,xi):
    t = np.array(t)

    n = len(t) - 1

    sigma_arr   = np.zeros((k, n, k+1))
    mu_arr      = np.zeros((k+1, n, k+2))

    sigma   = np.zeros((n, k+1))
    eta     = np.zeros((n, k+1))
    mu      = np.zeros((n, k+2))
    mu1     = np.zeros((n, k+2))
    mu0     = np.zeros((n, k+2))

    h = ((t[1:] - t[:-1])/2)
    g = ((t[1:] + t[:-1])/2)

    beta = np.sqrt(n * np.pi) 
    mu[:,0] = 1 / beta
    mu_arr[0,:,:] = mu

    alpha_arr = []
    beta_arr  = [beta]

    for j in range(1, k+1):
        sigma[:,0] = (h/2) * mu[:,1] + g * mu[:,0]
        for p in range(0, j):
            sigma[:,p + 1] = (h/2) * (mu[:,p] + mu[:,p + 2]) + g * mu[:,p + 1]

        alpha = np.sum(sigma[:,0] * mu[:,0] + (h/4) * mu[:,0] * mu[:,1])
        for p in range(0, j):
            alpha = alpha + np.sum(sigma[:, p + 1] * mu[:, p + 1]) / 2
        alpha *= np.pi

        for p in range(0,j+1): #
            eta[:,p] = sigma[:,p] - alpha * mu[:,p] - beta * mu0[:,p]

        beta1 = np.sum(eta[:,0]**2) + np.sum((eta[:,1] + (h/2) * mu[:,0]) ** 2)/2
        for p in range(2, j+1):
            beta1 = beta1 + np.sum(eta[:,p] ** 2)/2
        beta1 = np.sqrt(beta1 * np.pi)

        mu1[:,0] = eta[:,0] / beta1
        mu1[:,1] = (eta[:,1] + (h/2) * mu[:,0])/beta1
        for p in range(2,j+1):
            mu1[:,p] = eta[:, p] / beta1

        # add all variable to the array before updating
        alpha_arr.append(alpha)
        beta_arr.append(beta1)

        mu_arr[j,:,:] = mu1

        # updating variables
        beta = beta1
        mu0 = mu.copy()
        mu = mu1.copy()

    return alpha_arr, beta_arr, mu_arr

def stieltjes_predict(alpha, beta, mu, xi, k, A, b):

    gamma = np.pi * np.dot(xi[:,0], mu[0,:,0])
            
    v = b / beta[0]
    v0 = np.zeros(v.shape)

    z = gamma * v

    for j in range(1, k+1):
        v1 = (np.dot(A, v) - alpha[j-1] * v - beta[j-1] * v0) / beta[j]

        gamma = np.dot(xi[:,0].T, mu[j,:,0])
        for p in range(1,min(j,3)+1):
            gamma = gamma + np.dot(xi[:,p], mu[j,:,p]) / 2
        gamma = np.pi * gamma

        z1 = z + gamma * v1

        v0 = v
        v = v1
        z = z1

    return z

