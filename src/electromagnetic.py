import numpy as np
import constant as CONST

class MultimodeOpticalCavity:
    """
    Note that the mirrors are assumed to placed along the z axis, the
    wavevector are computed from integers [nx, ny, nz] as :
        kx = 2 * pi * nx / Lx (same for kz)
        kz = kz = pi * nz / Lz
    Args:
        + k_vector_int (np.array): size K x 3 with K is the number of vectors.
            Each vector is the integer [nx, ny, nz] that is used to computed the
            k-vector, NOT the k-vectors
        + Lx, Ly, Lz (floats): dimensions of the box in x, y. and z directions
    """
    def __init__(
        self, k_vector_int, Lx, Ly, Lz
        ):

        self.box_dim = np.array([Lx, Ly, Lz])
        self.k_vector = np.zeros(k_vector_int.shape)

        self.k_vector[:,0] = k_vector_int[:,0] * 2 * np.pi / Lx
        self.k_vector[:,1] = k_vector_int[:,1] * 2 * np.pi / Ly
        self.k_vector[:,2] = k_vector_int[:,2] * 1 * np.pi / Lz

    def __len__(self):
        return self.k_vector.shape[0]

    def get_omega(self):
        omega = CONST.c * np.sqrt(
            np.einsum('ki,ki->k', self.k_vector, self.k_vector) )
        return omega

    def get_hessian_diag(self):
        dqdq = (self.get_omega())**2/2
        dpdp = np.ones(self.k_vector.shape[0]) / 2

        return dqdq, dpdp

if __name__ == '__main__':
    """
    Benzene active modes: [0.01413824 0.01414164]
    Complex active modes: [0.01417095 0.01418425]
    """
    print(
        CONST.convert_wavenumber(np.array([3103, 3111]))
        )

    Lz = np.pi * 1 / (0.01413824 / CONST.c)
    Lx = 3000000
    Ly = 3000000

    k_vector_int = np.array([
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
        [2, 0, 1], [0, 2, 1], [2, 1, 1], [1, 2, 1],
        [2, 2, 1],
        [3, 0, 1], [0, 3, 1], [3, 1, 1], [1, 3, 1],
        [3, 2, 1], [2, 3, 1], [3, 3, 1]
    ])

    field = MultimodeOpticalCavity(
        Lx=Lx, Ly=Ly, Lz=Lz, k_vector_int=k_vector_int
        )

    omega = field.get_omega()
    print(omega)

    hess = field.get_hessian_diag()
    print(hess)






