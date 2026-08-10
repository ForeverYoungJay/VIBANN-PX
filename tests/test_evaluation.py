from math import sqrt

import numpy as np
import pytest

from VIBANN.evaluation import (
    _proper_scoring,
    _shared_quantile_grid_score,
    evaluate_distribution,
    evaluate_multitask_predictions,
    irreducible_label_noise,
)
from VIBANN.uncertainty import PredictiveDistribution, UncertaintyCalibration


def test_evaluation_reports_tail_and_coverage():
    observed = np.arange(100.0, 200.0, 10.0, dtype=np.float32)
    mean = observed + 2.0
    samples = np.stack([mean - 3.0, mean + 3.0])
    distribution = PredictiveDistribution(samples, mean, np.full_like(mean, 3.0))
    calibration = UncertaintyCalibration(2.0, alpha=0.1, sample_count=20)
    report = evaluate_distribution(observed, distribution, calibration)
    assert report.overall.count == 10
    assert report.top_20_percent.count == 2
    assert report.intervals.empirical_coverage == 1.0


def test_quantile_crps_is_zero_at_truth_and_never_negative():
    observed = np.array([100.0, 200.0, 300.0])
    levels = np.array([0.05, 0.10, 0.50, 0.90, 0.95])
    perfect = np.tile(observed, (len(levels), 1))
    crps, pinball = _shared_quantile_grid_score(observed, levels, perfect)
    assert crps == pytest.approx(0.0, abs=1.0e-12)
    assert pinball == pytest.approx(0.0, abs=1.0e-12)

    shifted = perfect + np.array([-20.0, -10.0, 0.0, 10.0, 20.0])[:, None]
    shifted_crps, shifted_pinball = _shared_quantile_grid_score(observed, levels, shifted)
    assert shifted_crps >= 0.0
    assert shifted_pinball >= 0.0


def test_gaussian_scoring_matches_independent_known_values():
    observed = np.array([0.0])
    distribution = PredictiveDistribution(
        samples=np.zeros((1, 1)),
        mean=np.zeros(1),
        standard_deviation=np.ones(1),
    )
    score = _proper_scoring(observed, distribution)
    # Exact CRPS for N(0, 1) evaluated at its mean.
    assert score.gaussian_crps_exact == pytest.approx(
        (sqrt(2.0) - 1.0) / sqrt(np.pi), rel=1.0e-12
    )
    # Independent regression value for the documented q05/q10/q50/q90/q95
    # zero-endpoint quadrature. Its coarse-grid bias is intentionally explicit.
    assert score.crps == pytest.approx(0.13178817716852875, rel=1.0e-12)
    assert score.crps >= 0.0


def test_conditional_coverage_counts_partition_every_observation():
    observed = np.arange(8.0, dtype=np.float32)
    mean = observed + 0.25
    distribution = PredictiveDistribution(
        samples=np.stack([mean - 0.5, mean + 0.5]),
        mean=mean,
        standard_deviation=np.ones_like(mean),
    )
    calibration = UncertaintyCalibration(1.0, alpha=0.1, sample_count=20)
    report = evaluate_distribution(
        observed, distribution, calibration, evaluation_bin_edges=(2.0, 5.0)
    )
    assert len(report.conditional_coverage) == 3
    assert sum(item.count for item in report.conditional_coverage) == len(observed)


def test_tail_hit_rate_is_one_for_strictly_monotone_predictions():
    observed = np.arange(1.0, 21.0, dtype=np.float32)
    mean = 3.0 * observed + 7.0
    distribution = PredictiveDistribution(
        samples=np.stack([mean - 1.0, mean + 1.0]),
        mean=mean,
        standard_deviation=np.ones_like(mean),
    )
    calibration = UncertaintyCalibration(1.0, alpha=0.1, sample_count=20)
    report = evaluate_distribution(observed, distribution, calibration)
    assert all(item.tail_hit_rate == pytest.approx(1.0) for item in report.tail_retrieval)


def test_multitask_evaluation_uses_each_task_mask_and_physical_scale():
    tasks = (
        "P_glass", "Tg", "Tx", "Tl", "Delta_Tx", "Dc", "E", "rho",
        "YS", "UTS", "elongation",
    )
    targets = {task: np.array([0.0, 1.0, 0.0], dtype=np.float32) for task in tasks}
    masks = {task: np.array([1.0, 1.0, 0.0], dtype=np.float32) for task in tasks}
    predictions = {task: values[:, None].copy() for task, values in targets.items()}
    means = {task: 100.0 for task in tasks}
    scales = {task: 10.0 for task in tasks}
    means["P_glass"], scales["P_glass"] = 0.0, 1.0
    report = evaluate_multitask_predictions(targets, masks, predictions, means, scales)
    assert report["P_glass"]["count"] == 2
    assert report["P_glass"]["accuracy_at_0_5"] == 1.0
    assert report["Tg"]["count"] == 2
    assert report["Tg"]["rmse"] == 0.0


def test_irreducible_noise_floor_isolates_rows_the_model_cannot_separate():
    # Rows 0 and 1 share every model input but disagree by 100 units; row 2 is
    # unique and therefore contributes nothing to the floor.
    model_inputs = np.array([[0.5, 0.5], [0.5, 0.5], [0.2, 0.8]])
    targets = {"YS": np.array([500.0, 600.0, 900.0])}
    masks = {"YS": np.array([1.0, 1.0, 1.0])}
    summary = irreducible_label_noise(model_inputs, targets, masks)["YS"]
    assert summary["observed_labels"] == 3
    assert summary["conflicting_groups"] == 1
    assert summary["conflicting_labels"] == 2
    assert summary["max_label_spread"] == 100.0
    # Best constant predictor inside the group: |500-550| + |600-550| over 3 rows.
    assert summary["mae_floor"] == pytest.approx(100.0 / 3.0)
    assert summary["rmse_floor"] == pytest.approx(np.sqrt(5000.0 / 3.0))


def test_irreducible_noise_floor_is_zero_without_conflicts():
    model_inputs = np.array([[0.1, 0.9], [0.5, 0.5]])
    summary = irreducible_label_noise(
        model_inputs, {"YS": np.array([1.0, 2.0])}, {"YS": np.array([1.0, 1.0])}
    )["YS"]
    assert summary["conflicting_groups"] == 0
    assert summary["mae_floor"] == 0.0
    assert summary["rmse_floor"] == 0.0
