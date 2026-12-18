import unittest

import numpy as np

from participation import (gpr_from_sums, interpolate_supported,
                           stack_supported_curves, supported_mean)


class ParticipationTests(unittest.TestCase):
    def test_dark_state_exclusions_match_plot_results(self):
        for disorder in (None, 0, 3, 5, 6):
            width = 5 + (disorder or 0)
            frequency = np.array([
                value for resonance in (1938, 1980)
                for value in (resonance - width - .01, resonance - width,
                              resonance, resonance + width - .01,
                              resonance + width)
            ])
            rho = np.full(frequency.shape, 2.)
            for projection in ('matter', 'WCO6', 'W13CO6', 'photon'):
                with self.subTest(disorder=disorder, projection=projection):
                    result = gpr_from_sums(
                        rho, rho, rho, num_groups=10, num_wavevectors=5,
                        frequency_cm=frequency, disorder=disorder,
                        projection=projection,
                    )
                    excluded = (np.tile([False, True, True, True, False], 2)
                                if projection != 'photon'
                                else np.zeros(frequency.shape, dtype=bool))
                    np.testing.assert_array_equal(result['dark_state_excluded'], excluded)
                    np.testing.assert_array_equal(result['valid'], ~excluded)
                    np.testing.assert_array_equal(np.isnan(result['gpr']), excluded)
                    np.testing.assert_array_equal(result['raw_gpr'], 2.)
                    np.testing.assert_array_equal(result['density_support'], True)
                    np.testing.assert_array_equal(rho, 2.)

    def test_dark_state_filter_requires_aligned_finite_frequency_and_disorder(self):
        for frequency, disorder in (([1938], 0), ([1938, np.nan], 0),
                                    ([1938, 1980], -1), ([1938, 1980], np.inf)):
            with self.subTest(frequency=frequency, disorder=disorder):
                with self.assertRaises(ValueError):
                    gpr_from_sums([2., 2.], [2., 2.], [2., 2.],
                                  num_groups=10, num_wavevectors=5,
                                  frequency_cm=frequency, disorder=disorder)

    def test_signed_denominators_and_support(self):
        rho = np.array([2., 2., 2., 0., 2., np.nan])
        rho2 = np.array([2., -2., 0., 2., 2., 2.])
        photon = np.array([1., 1., 1., 1., 0., 1.])
        result = gpr_from_sums(rho, rho2, photon, num_groups=10,
                               num_wavevectors=5)
        np.testing.assert_array_equal(result['valid'], [1, 0, 0, 0, 0, 0])
        self.assertEqual(result['gpr'][0], 2.)
        self.assertTrue(np.isnan(result['gpr'][1:]).all())
        self.assertEqual(result['raw_gpr'][1], -2.)
        np.testing.assert_array_equal(result['nonpositive_denominator'],
                                      [0, 1, 1, 0, 0, 0])
        self.assertTrue(result['nonfinite_input'][-1])
        np.testing.assert_array_equal(rho2, [2., -2., 0., 2., 2., 2.])

    def test_interpolation_preserves_gaps_and_endpoints(self):
        actual = interpolate_supported(
            [0, 1, 2, 3, 4, 5], [1, 3, np.nan, 7, np.nan, 11],
            [-1, 0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 5, 6],
        )
        np.testing.assert_allclose(
            actual, [np.nan, 1, 2, 3, np.nan, np.nan, np.nan,
                     7, np.nan, 11, np.nan], equal_nan=True,
        )

    def test_unchanged_grid_preserves_extended_precision(self):
        values = np.array([1, 2, np.nan], dtype=np.longdouble)
        values[0] += np.finfo(np.longdouble).eps
        actual = interpolate_supported([0, 1, 2], values, [0, 1, 2])
        np.testing.assert_array_equal(actual, values)

    def test_ratio_is_invariant_to_consistent_density_unit_conversion(self):
        rho, rho2, photon = np.array([2., 3.]), np.array([1., 3.]), np.ones(2)
        args = dict(num_groups=2, num_wavevectors=1,
                    matter_threshold=0, photon_threshold=0)
        original = gpr_from_sums(rho, rho2, photon, **args)
        factor = 1e-5
        converted = gpr_from_sums(rho * factor, rho2 * factor ** 2,
                                   photon * factor, **args)
        np.testing.assert_allclose(converted['gpr'], original['gpr'])

    def test_paired_means_use_identical_contributors(self):
        a = np.array([[1., np.nan, 2., np.nan], [3., 4., np.nan, np.nan]])
        b = np.array([[2., 5., 6., 7.], [4., 8., 9., 10.]])
        common = np.isfinite(a) & np.isfinite(b)
        mean_a, count_a = supported_mean(a, common)
        mean_b, count_b = supported_mean(b, common)
        np.testing.assert_array_equal(count_a, [2, 1, 1, 0])
        np.testing.assert_array_equal(count_a, count_b)
        np.testing.assert_allclose(mean_a, [2, 4, 2, np.nan], equal_nan=True)
        np.testing.assert_allclose(mean_b, [3, 8, 6, np.nan], equal_nan=True)

    def test_stack_does_not_extend_support(self):
        frequency, values = stack_supported_curves([
            ([0, 1, 2], [1, np.nan, 3]), ([1, 2, 3], [4, 5, 6]),
        ])
        np.testing.assert_array_equal(frequency, [0, 1, 2])
        mean, count = supported_mean(values)
        np.testing.assert_allclose(mean, [1, 4, 4])
        np.testing.assert_array_equal(count, [1, 1, 2])


if __name__ == '__main__':
    unittest.main()
