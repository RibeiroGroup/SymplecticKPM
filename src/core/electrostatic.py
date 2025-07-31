import numpy as np

def get_m(m, L):
    return m * L

def get_h(m, L, H):
    return np.concatenate([m[:-1] * L, np.array([m[-1] * H])])

def potential(mu1, mu2, r1, r2, m):
    R = np.linalg.norm(r1 - r2 + m)

def image_potential(mu, r, m):
    pass
