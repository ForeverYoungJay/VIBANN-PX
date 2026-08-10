import numpy as np

from VIBANN.evaluation import evaluate_distribution, evaluate_multitask_predictions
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
