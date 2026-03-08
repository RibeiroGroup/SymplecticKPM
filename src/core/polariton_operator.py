"""
A script containing generic tool for constructing pseudo-Hessian for system of 
light and matter under strong coupling.

It has two types of Hessian constructor: a matrix-based and an operator-based.

Each of these constructor should takes two objects: one represent the OpticalCavity 
(e.g. src/core/electromagnetic.py), and the other represent the matter. While the former 
is expected to be a instance of OpticalCavity only, the latter can be instance of various class
as along as they have:
    + attributes sites: return the spatial coordinates of "sites"
    + method generate_hessian: take one boolean argument return_operator. This method
        return a matrix if the arg is True and return an Operator object if it is False.

Shape of the Pseudo-Hessian matrix:    

        Q_M & Q_F & P_M & P_F
Q_M     Hq_M  C_1   0     C_2
Q_F     C_1   Hq_F  0     0  
P_M     0     0     Hp_M  0
P_F     C_2   0     0     Hp_F

with Q_M, P_M are position and momentum of matter, while Q_F, P_F are position and momentum 
of the field.
H
"""

class PolaritonHessianBase:
    """
    Base class, please don't use this class
    """
    def __init__(self, matter, field, coupling_strength):

        self.matter_hessian = matter.generate_hessian(return_operator = True)
        self.field_hessian = field.generate_hessian(return_operator = True)

        self.matter_sites = 

        self.N1 = len(matter.sites)
        self.N2 = field.N_photon

    def _J(self, vec):
        """
        Apply the matrix J with form
        [  0   I ]
        [ -I   0 ]
        to vector. The input is assume to be an array of N vector with shape [N, self.K_dim]
        """
        half_dim = self.N1 + self.N2
        return np.hstack([vec[:, half_dim:], -vec[:, :half_dim]])

    def _vecdot_diagonal(self, vec1, vec2, vec3, vec4):
        """
        Helper method for calculating the matrix-vector product between
        the Hessian diagonal and the stochastic vector.
        """

        # Reuse the phonon operator implementation for the phonon
        # (q, p) blocks, which also preserves any phonon-side options
        # such as dispersive nearest-neighbor contributions.
        phonon_vec = np.hstack([vec1, vec3])
        phonon_w = self.phonon.vecdot(phonon_vec)

        w = np.zeros((vec1.shape[0], 2 * self.N), dtype=vec1.dtype)

        # Dipole self-energy is part of the polaritonic Hessian.
        w[:, :self.N1] = phonon_w[:, :self.N1] + (self.g ** 2 / 2) * vec1
        w[:, self.N : self.N + self.N1] = phonon_w[:, self.N1:]

        # Reuse cavity Hessian operator for photon (q, p) blocks.
        field_vec = np.hstack([vec2, vec4])
        field_w = self.field.vecdot(field_vec)
        w[:, self.N1 : self.N] = field_w[:, :self.N2]
        w[:, self.N + self.N1 : 2 * self.N] = field_w[:, self.N2:]

        return w

    def vecdot(self, vec):
        vec1 = vec[:,         : self.N1]

        vec2 = vec[:, self.N1 : self.N ]
        vec3 = vec[:, self.N  : self.N + self.N1]
        vec4 = vec[:, self.N + self.N1 : 2 * self.N]
        
        w = self._vecdot_diagonal(vec1, vec2, vec3, vec4)

        w2, w4 = self._vecdot_leftmost_column_blocks(vec1, nvec)

        w[: , self.N1 : self.N] += w2
        w[: , self.N + self.N1 : 2 * self.N] += w4

        w1 = self._vecdot_topmost_row_blocks(vec2, vec4, nvec)
        w[:, : self.N1] += w1

        return w

class PolaritonHessianHybrid(PolaritonHessianBase):
    """
    Use operator form for H_M and H_F, while the interation block
    C_1 and C_2 are constructed and 
    """
    def __init__(self, matter, field, coupling_strength):

        super().__init__(matter = matter, field = field, coupling_strength = coupling_strength)

    def _vecdot_leftmost_column_blocks(self, vec1, nvec):

    def _vecdot_topmost_row_blocks(self, vec2, vec4, nvec):
        
class PolaritonHessianOperator:

    def __init__(self, matter, field, coupling_strength):

    def _vecdot_leftmost_column_blocks(self, vec):
        
    def _vecdot_topmost_row_blocks(self, vec2, vec4, nvec):
