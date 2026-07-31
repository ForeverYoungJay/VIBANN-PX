import numpy as np
import pytest

from VIBANN.uncertainty import PredictiveDistribution, UncertaintyCalibration, combine_ensemble_predictions


def test_ensemble_total_variance_decomposition():
    means = np.array([[100.0, 200.0], [120.0, 180.0]], dtype=np.float32)
    variances = np.array([[25.0, 100.0], [75.0, 300.0]], dtype=np.float32)
    distribution = combine_ensemble_predictions(means, variances)
    assert np.allclose(distribution.mean, [110.0, 190.0])
    assert np.allclose(distribution.aleatoric_variance, [50.0, 200.0])
    assert np.allclose(distribution.epistemic_variance, [100.0, 100.0])
    assert np.allclose(distribution.standard_deviation**2, [150.0, 300.0])


def test_conformal_lcb_uses_calibrated_total_sigma():
    distribution = PredictiveDistribution(
        samples=np.array([[90.0], [110.0]], dtype=np.float32),
        mean=np.array([100.0], dtype=np.float32),
        standard_deviation=np.array([12.0], dtype=np.float32),
    )
    calibration = UncertaintyCalibration(normalized_residual_quantile=2.0, alpha=0.1, sample_count=20)
    assert np.allclose(calibration.lower_bound(distribution), [76.0])
    lower, upper = calibration.interval(distribution)
    assert np.allclose(lower, [76.0])
    assert np.allclose(upper, [124.0])


def test_ensemble_variance_rejects_negative_values():
    with pytest.raises(ValueError, match="non-negative"):
        combine_ensemble_predictions(np.ones((2, 1)), np.array([[1.0], [-1.0]]))
