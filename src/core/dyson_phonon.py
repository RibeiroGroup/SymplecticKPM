import numpy as np

def random_vector_on_unit_sphere(N, seed = 1):

    rng = np.random.default_rng(seed = seed) 

    random_vec = []

    while len(random_vec) < N:

        test = rng.normal(size = 3)

        norm = np.linalg.norm(test)

        if np.isclose(norm, 1e-5):
            continue

        random_vec.append(test / norm)

    return np.vstack(random_vec)

class DysonLinearPhonon:
    def __init__(
        self, 
        dimension,
        N, a,
        freq_range,
        mass_range,
        random_seed
    ):
        assert isinstance(freq_range, list) and len(freq_range) == 2
        assert isinstance(mass_range, list) and len(mass_range) == 2
    
        Lx, Ly, Lz = dimension
        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz

        # center the phonon cube at the center of the space
        center = np.array([Lx, Ly, Lz]) / 2 
        # determine the initial grid point with indices (0, 0, 0)
        coord = center - np.array([N/2, 0, 0]) * a
        
        # enumerate all possible indices
        self.sites_idx = np.arange(N)

        self.N = N

        self.sites = np.array(
                copy.deepcopy(self.sites_idx), dtype = np.float64
                )

        self.sites = coord[0] + self.sites * a

        self.u = random_vector_on_unit_sphere(len(self.sites), seed = random_seed)
        
        rng = np.random.default_rng(seed = random_seed + 1)

        self.frequency = rng.uniform(*freq_range, size = len(self.sites))
        self.M = rng.uniform(*mass_range, size = len(self.sites))

    def __len__(self):
        return len(self.sites)

    def _J(self, vec):
        """
        Apply the matrix J with form
        [  0   I ]
        [ -I   0 ]
        to vector. The input is assume to be an array of N vector with shape [N, self.K_dim]
        """
        half_dim = len(self)
        return np.hstack([vec[:, half_dim:], -vec[:, :half_dim]])

    def generate_hessian(self, return_operator = False):

        return generate_hessian(self, return_operator = return_operator)

def generate_hessian(phonon, return_operator):
         




