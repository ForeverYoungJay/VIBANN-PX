import numpy as np
import pytest
import tensorflow as tf

from VIBANN.uncertainty import (
    ContinuousTaskCalibration,
    PredictiveDistribution,
    UncertaintyCalibration,
    combine_ensemble_predictions,
    conformal_units,
    structural_lower_bound,
)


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


def test_conformal_upper_bound_is_the_mirror_of_the_lower_bound():
    distribution = PredictiveDistribution(
        samples=np.array([[90.0], [110.0]], dtype=np.float32),
        mean=np.array([100.0], dtype=np.float32),
        standard_deviation=np.array([12.0], dtype=np.float32),
    )
    calibration = UncertaintyCalibration(normalized_residual_quantile=2.0, alpha=0.1, sample_count=20)
    assert np.allclose(calibration.upper_bound(distribution), [124.0])
    task = ContinuousTaskCalibration("UTS", 1.5, 0.1, 30, "available")
    mean, sigma = np.array([200.0]), np.array([10.0])
    assert np.allclose(task.lower_bound(mean, sigma), [185.0])
    assert np.allclose(task.upper_bound(mean, sigma), [215.0])


def test_group_conformal_units_take_one_conservative_score_per_group():
    scores = np.array([1.0, 5.0, 2.0, 3.0])
    means = np.array([10.0, 20.0, 30.0, 40.0])
    groups = np.array([7, 7, 8, 8])
    unit_scores, unit_means, count = conformal_units(scores, means, groups, "group")
    assert count == 2
    # The worst row in each group represents it, so the interval stays valid
    # for the whole group rather than for an average row.
    assert np.array_equal(unit_scores, [5.0, 3.0])
    assert np.array_equal(unit_means, [15.0, 35.0])
    row_scores, row_means, row_count = conformal_units(scores, means, groups, "row")
    assert row_count == 4
    assert np.array_equal(row_scores, scores)
    assert np.array_equal(row_means, means)


def test_conformal_unit_rejects_unknown_names():
    with pytest.raises(ValueError, match="conformal_unit"):
        conformal_units(np.zeros(2), np.zeros(2), np.zeros(2), "cluster")


def _wide_distribution() -> PredictiveDistribution:
    # A correction wider than the prediction itself, which is what pushes the
    # calibrated lower bound into physically impossible territory.
    mean = np.array([200.0, 900.0], dtype=np.float32)
    return PredictiveDistribution(
        samples=np.stack([mean - 5.0, mean + 5.0]),
        mean=mean,
        standard_deviation=np.array([400.0, 400.0], dtype=np.float32),
    )


def test_physical_floor_clamps_the_lower_bound_without_touching_the_upper():
    distribution = _wide_distribution()
    unclamped = UncertaintyCalibration(2.0, alpha=0.1, sample_count=40)
    clamped = UncertaintyCalibration(2.0, alpha=0.1, sample_count=40, physical_lower_bound=0.0)

    loose = unclamped.lower_bound(distribution)
    tight = clamped.lower_bound(distribution)
    # The first row's bound is physically impossible, the second one is valid.
    assert loose == pytest.approx([-600.0, 100.0])
    # Only the impossible one moves; the informative bound is left untouched.
    assert tight == pytest.approx([0.0, 100.0])
    assert np.array_equal(
        clamped.interval(distribution)[1], unclamped.interval(distribution)[1]
    )
    assert np.all(clamped.upper_bound(distribution) == unclamped.upper_bound(distribution))


def test_physical_floor_narrows_width_and_cannot_lose_coverage():
    distribution = _wide_distribution()
    observed = np.array([180.0, 950.0], dtype=np.float32)
    unclamped = UncertaintyCalibration(2.0, alpha=0.1, sample_count=40)
    clamped = UncertaintyCalibration(2.0, alpha=0.1, sample_count=40, physical_lower_bound=0.0)

    def coverage_and_width(calibration):
        lower, upper = calibration.interval(distribution)
        return float(np.mean((observed >= lower) & (observed <= upper))), float(
            np.mean(upper - lower)
        )

    loose_coverage, loose_width = coverage_and_width(unclamped)
    tight_coverage, tight_width = coverage_and_width(clamped)
    assert tight_coverage == loose_coverage == 1.0
    assert tight_width < loose_width


def test_continuous_task_floor_applies_to_numpy_and_tensor_paths():
    task = ContinuousTaskCalibration("UTS", 3.0, 0.1, 40, "available", physical_lower_bound=0.0)
    mean, sigma = np.array([100.0]), np.array([200.0])
    assert task.lower_bound(mean, sigma) == pytest.approx([0.0])
    assert task.upper_bound(mean, sigma) == pytest.approx([700.0])
    tensor_bound = task.lower_bound_tensor(
        tf.constant([100.0]), tf.constant([200.0])
    ).numpy()
    assert tensor_bound == pytest.approx([0.0])
    # The numpy and TensorFlow paths must agree, otherwise ranking and gradient
    # refinement would optimize different quantities.
    assert tensor_bound == pytest.approx(task.lower_bound(mean, sigma))


def test_structural_lower_bound_can_be_disabled_for_ablation():
    assert structural_lower_bound("YS", enforce=True) == 0.0
    assert structural_lower_bound("YS", enforce=False) is None
    assert structural_lower_bound("P_glass", enforce=True) is None
