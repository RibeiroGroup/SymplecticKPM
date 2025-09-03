import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
import scipy.integrate as INT

# speed of light in atomic unit is 137
speed_of_light = 137

class Integral:
    def __init__(self, x,y,spline = None):
        if spline == 'pchip' or spline is None:
            self.spline = PchipInterpolator(x, y)
        elif spline == 'cubic':
            self.spline = CubicSpline(x, y)
        else:
            raise Exception("{} is invalid or not implemented. Currently just 'pchip' and 'cubic'")

    def __call__(self,a,b, method = 'spline'):
        if method == 'spline':
            return self.spline.integrate(a,b)
        elif method == 'quad':
            return INT.quad(self.spline, a, b)
        else:
            raise Exception("Invalid integration method. Only 'spline', and 'quad' are implemented currently.")

def integrate_cavity_wdA(
    cavity, deltaA, cav_base_freq, cutoff_freq,
    method = 'spline', spline = None
    ):
    """
    Compute the double integral and sum of omega * dA(omega)
    Args:
    + omega_cav (): 
    """
    omega_cav = cavity.omega

    try:
        assert len(omega_cav) == len(deltaA)
    except AssertionError:
        raise Exception("Mismatch dimension between omega_cav and deltaA:", len(omega_cav), len(deltaA))
    assert np.max(omega_cav) >= cutoff_freq

    integral = Integral(omega_cav, omega_cav * deltaA,spline = spline)

    max_nz = int(np.floor(cutoff_freq / cav_base_freq))

    total_delta = integral(0, cutoff_freq, method = method)

    for n in range(1, max_nz + 1):
        total_delta += 2 * integral(n * cav_base_freq, cutoff_freq, method = method)

    total_delta *= (cavity.box_dim[0] * cavity.box_dim[1]) / (8 * np.pi * speed_of_light**2)

    return total_delta

def integrate_freespace_wwdA(
    cavity, deltaA, cutoff_freq,
    spline = None):

    omega_cav = cavity.omega

    assert len(omega_cav) == len(deltaA)
    assert np.max(omega_cav) >= cutoff_freq

    integral = Integral(omega_cav, omega_cav * omega_cav * deltaA, spline = spline)

    total_deltaA = integral(0, cutoff_freq)

    V = cavity.box_dim[0] * cavity.box_dim[1] * cavity.box_dim[2]
    total_deltaA *= (V / (4 * np.pi**2 * speed_of_light**3))
    
    return total_deltaA

