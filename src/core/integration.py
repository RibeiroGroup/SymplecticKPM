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
    cavity_omega, deltaA, cutoff_freq, cav_base_freq, Lz,
    method = 'spline', spline = None
    ):
    """
    Compute the double integral and sum of omega * dA(omega)
    Return the total polaritonic Helmholtz energy shift per unit volume 
        \Delta A / V 
    Args:
    + cavity_omega (): 
    """
    try:
        assert len(cavity_omega) == len(deltaA)
    except AssertionError:
        raise Exception("Mismatch dimension between cavity_omega and deltaA:", len(cavity_omega), len(deltaA))
    try:
        assert np.max(cavity_omega) >= cutoff_freq
    except AssertionError:
        raise Exception("The maximum frequency of cavity_omega ({}) lower than the cutoff frequency ({})!".format(
            np.max(cavity_omega), cutoff_freq))

    integral = Integral(cavity_omega, cavity_omega * deltaA,spline = spline)

    max_nz = int(np.floor(cutoff_freq / cav_base_freq))

    total_delta = integral(0, cutoff_freq, method = method)

    for n in range(1, max_nz + 1):
        total_delta += 2 * integral(n * cav_base_freq, cutoff_freq, method = method)

    total_delta *= (1 / (8 * np.pi * speed_of_light**2 * Lz))

    return total_delta

def integrate_freespace_wwdA(
    cavity_omega, deltaA, cutoff_freq,
    spline = None):

    assert len(cavity_omega) == len(deltaA)
    assert np.max(cavity_omega) >= cutoff_freq

    integral = Integral(cavity_omega, cavity_omega * cavity_omega * deltaA, spline = spline)

    total_deltaA = integral(0, cutoff_freq)

    total_deltaA *= (1 / (4 * np.pi**2 * speed_of_light**3))
    
    return total_deltaA

