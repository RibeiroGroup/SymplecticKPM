"""Shared support and averaging rules for the SI participation comparisons.

Density sums must be expressed per cm^-1, and squared-density sums per
(cm^-1)^2. The thresholds are signal gates, not accuracy or localization
criteria. Supplying a frequency grid enables the molecular dark-state
exclusions used in plot_results.ipynb; photon projections are exempt.
"""

import numpy as np


MATTER_DENSITY_THRESHOLD = 1e-4
PHOTON_DENSITY_THRESHOLD = 1e-4


def gpr_from_sums(rho_sum, rho2_sum, photon_density, *, num_groups,
                  num_wavevectors, matter_threshold=MATTER_DENSITY_THRESHOLD,
                  photon_threshold=PHOTON_DENSITY_THRESHOLD,
                  frequency_cm=None, disorder=None, projection='matter'):
    """Return signed raw ratios, accepted GPR, and separate rejection flags.

    ``num_groups`` is the molecular count for the matter/species projection;
    ``num_wavevectors`` counts photon wavevector groups, not polarizations.
    Negative and zero denominator estimates are rejected without taking abs.
    Raw input arrays are never modified. No denominator-precision threshold is
    inferred without independent probe-repeat uncertainty measurements.

    With ``frequency_cm``, molecular GPR is excluded in the half-open intervals
    [resonance - width, resonance + width) around 1938 and 1980 cm^-1, matching
    ``extract_heatmaps`` in plot_results.ipynb. Width is 5 + disorder cm^-1
    (None disorder means zero). ``projection='photon'`` skips these exclusions.
    Omitting the frequency grid retains density-only filtering.
    """
    arrays = [np.real_if_close(np.asarray(v)) for v in
              (rho_sum, rho2_sum, photon_density)]
    if any(np.iscomplexobj(v) for v in arrays):
        raise ValueError('Density sums must be real.')
    rho, rho2, photon = [np.asarray(v, dtype=np.longdouble) for v in arrays]
    if rho.shape != rho2.shape or rho.shape != photon.shape:
        raise ValueError('Density sums must share a frequency grid and shape.')
    if num_groups <= 0 or num_wavevectors <= 0:
        raise ValueError('Molecular and wavevector counts must be positive.')
    if matter_threshold < 0 or photon_threshold < 0:
        raise ValueError('Density thresholds must be nonnegative.')

    dark_state_excluded = np.zeros(rho.shape, dtype=bool)
    if frequency_cm is not None:
        frequency = np.asarray(frequency_cm, dtype=float)
        if frequency.shape != rho.shape or not np.all(np.isfinite(frequency)):
            raise ValueError('Frequencies must be finite and match the density shape.')
        sigma = 0 if disorder is None else float(disorder)
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError('Disorder must be finite and nonnegative.')
        if projection != 'photon':
            width = 5 + sigma
            for resonance in (1938, 1980):
                dark_state_excluded |= ((frequency >= resonance - width)
                                        & (frequency < resonance + width))

    finite = np.isfinite(rho) & np.isfinite(rho2) & np.isfinite(photon)
    density_support = ((rho > matter_threshold * num_groups)
                       & (photon > photon_threshold * num_wavevectors))
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        raw_gpr = np.divide(rho ** 2, rho2, out=np.full_like(rho, np.nan),
                            where=finite & (rho2 != 0))
    valid = (finite & density_support & (rho2 > 0) & np.isfinite(raw_gpr)
             & ~dark_state_excluded)
    return {
        'raw_gpr': raw_gpr,
        'gpr': np.where(valid, raw_gpr, np.nan),
        'valid': valid,
        'density_support': density_support,
        'dark_state_excluded': dark_state_excluded,
        'nonfinite_input': ~finite,
        'nonpositive_denominator': np.isfinite(rho2) & (rho2 <= 0),
        'nonfinite_ratio': finite & (rho2 != 0) & ~np.isfinite(raw_gpr),
    }


def interpolate_supported(frequency, values, target):
    """Interpolate within contiguous finite segments, preserving masked gaps."""
    frequency = np.asarray(frequency, dtype=float)
    values = np.asarray(values, dtype=np.longdouble)
    target = np.asarray(target, dtype=float)
    if (frequency.ndim != 1 or values.shape != frequency.shape
            or frequency.size == 0 or not np.all(np.isfinite(frequency))
            or np.any(np.diff(frequency) <= 0)):
        raise ValueError('Use a nonempty, finite, increasing frequency grid.')
    if np.array_equal(frequency, target):
        return np.where(np.isfinite(values), values, np.nan)
    output = np.full(target.shape, np.nan, dtype=np.longdouble)
    indices = np.flatnonzero(np.isfinite(values))
    segments = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    for segment in segments:
        if not segment.size:
            continue
        inside = ((target >= frequency[segment[0]])
                  & (target <= frequency[segment[-1]]))
        if segment.size == 1:
            output[target == frequency[segment[0]]] = values[segment[0]]
        elif np.any(inside):
            # NumPy interp requires double precision on some platforms.
            output[inside] = np.interp(
                target[inside], frequency[segment], values[segment].astype(float),
            )
    return output


def stack_supported_curves(curves, frequency=None):
    """Align per-realization curves without extrapolating or filling gaps."""
    if not curves:
        raise ValueError('At least one curve is required.')
    if frequency is None:
        frequency = np.asarray(curves[0][0], dtype=float)
    return frequency, np.stack([
        interpolate_supported(x, y, frequency) for x, y in curves
    ])


def supported_mean(values, support=None):
    """Average per-run values equally and return the contributor count.

Pass the same ``support`` mask to both methods for a paired comparison.
Each input ratio must already have been formed within its own realization.
    """
    values = np.asarray(values)
    valid = np.isfinite(values)
    if support is not None:
        if np.shape(support) != values.shape:
            raise ValueError('Support must match the per-run values.')
        valid &= support
    count = valid.sum(axis=0)
    total = np.where(valid, values, 0).sum(axis=0)
    mean = np.divide(total, count, out=np.full(total.shape, np.nan,
                                             dtype=np.result_type(values, float)),
                     where=count > 0)
    return mean, count
