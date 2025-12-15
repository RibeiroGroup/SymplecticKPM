import math
from tqdm import tqdm
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

class BaseKernelDOS:
    def __init__(self, discrete_points, scale = None):
        self.xref = discrete_points
        self.nref = len(self.xref)
        if scale is None:
            self.scale = np.ones(self.nref)
        else:
            assert scale.shape[0] == self.nref
            self.scale = scale

    def kernel(self, x, xref):
        pass

    def __call__(self, x, batch_size = 100):
    
        num_batch = math.ceil(len(self.xref) / batch_size)

        result = 0
        for i in tqdm(range(num_batch)):

            xref = np.tile(self.xref[np.newaxis , i * batch_size : (i+1) * batch_size], (len(x), 1))

            n = xref.shape[1]

            scale = np.tile(self.scale[np.newaxis, i * batch_size : (i+1) * batch_size], (len(x), 1))

            x_ = np.tile(x[:, np.newaxis], (1 , n))

            result += np.sum(self.kernel(x_, xref) * scale, axis = 1)

        return result

class GaussianKernelDOS(BaseKernelDOS):
    def __init__(self, discrete_points, scale = None, gamma = None):
        if isinstance(gamma, np.ndarray):
            assert len(gamma) == len(discrete_points)
            self.gamma = gamma
        if isinstance(gamma, float):
            self.gamma = gamma
        elif gamma is None:
            pass
        else:
            raise Exception

        super().__init__(discrete_points, scale)

    def kernel(self, x, xref):
        if isinstance(self.gamma, np.ndarray):
            gamma = np.tile(self.gamma[np.newaxis, :], (len(x), 1))

        else:
            gamma = self.gamma

        denom = np.sqrt(2 * np.pi) * gamma

        gauss = np.exp(-0.5 * (x - xref) ** 2 / gamma ** 2)

        return gauss / denom

    def fit(self, discrete_points, left_buffer = 0, right_buffer = 0, multiplier = 1):
        minval = np.min(discrete_points)
        maxval = np.max(discrete_points)
        
        x = (discrete_points[1:] + discrete_points[:-1]) / 2
        x = np.concatenate(
            [
                np.linspace(minval - left_buffer, minval, left_buffer), 
                x,
                np.linspace(maxval, maxval + right_buffer, right_buffer)
            ]
        )
        
        gap = (discrete_points[1:] - discrete_points[:-1]) * multiplier
        gap = np.concatenate(
            [np.repeat(gap[-1], left_buffer), gap, np.repeat(gap[-1], right_buffer)],
        )
        
        self.gamma_spline = CubicSpline(x, gap)
        
        self.gamma = self.gamma_spline(discrete_points)

    def update_discrete_points(self, points):
        self.gamma = self.gamma_spline(points)
        self.xref = points
        self.nref = len(points)

