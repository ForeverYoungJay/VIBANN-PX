"""Leakage-free metrics, tail diagnostics, and report-table construction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

from .uncertainty import PredictiveDistribution, UncertaintyCalibration


@dataclass(frozen=True)
class RegressionMetrics:
    count: int
    r2: float
    mae: float
    rmse: float
    mape_percent: float
    mean_signed_error: float


@dataclass(frozen=True)
class IntervalMetrics:
    count: int
    empirical_coverage: float
    mean_width: float
    nominal_coverage: float


@dataclass(frozen=True)
class EvaluationReport:
    overall: RegressionMetrics
    top_20_percent: RegressionMetrics
    top_10_percent: RegressionMetrics
    intervals: IntervalMetrics
    conditional_intervals: dict[str, IntervalMetrics]

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def regression_metrics(observed: np.ndarray, predicted: np.ndarray) -> RegressionMetrics:
    y = np.asarray(observed, dtype=np.float64).reshape(-1)
    p = np.asarray(predicted, dtype=np.float64).reshape(-1)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("Observed and predicted arrays must be non-empty and equally shaped.")
    nonzero = np.abs(y) > 1.0e-12
    mape = float(np.mean(np.abs((y[nonzero] - p[nonzero]) / y[nonzero])) * 100.0)
    return RegressionMetrics(
        count=y.size,
        r2=float(r2_score(y, p)) if y.size > 1 else float("nan"),
        mae=float(mean_absolute_error(y, p)),
        rmse=float(np.sqrt(mean_squared_error(y, p))),
        mape_percent=mape,
        mean_signed_error=float(np.mean(p - y)),
    )


def _upper_tail(observed: np.ndarray, predicted: np.ndarray, fraction: float) -> RegressionMetrics:
    threshold = float(np.quantile(observed, 1.0 - fraction))
    mask = np.asarray(observed) >= threshold
    return regression_metrics(np.asarray(observed)[mask], np.asarray(predicted)[mask])


def evaluate_distribution(
    observed: np.ndarray,
    distribution: PredictiveDistribution,
    calibration: UncertaintyCalibration,
) -> EvaluationReport:
    y = np.asarray(observed, dtype=np.float32).reshape(-1)
    lower, upper = calibration.interval(distribution)
    intervals = IntervalMetrics(
        count=int(y.size),
        empirical_coverage=(
            float(np.mean((y >= lower) & (y <= upper))) if calibration.status == "available" else float("nan")
        ),
        mean_width=float(np.mean(upper - lower)) if calibration.status == "available" else float("nan"),
        nominal_coverage=1.0 - calibration.alpha,
    )
    assignments = np.digitize(
        distribution.mean, np.asarray(calibration.mondrian_edges), right=False
    ) if calibration.mondrian_edges and calibration.status == "available" else np.zeros(y.size, dtype=np.int32)
    conditional: dict[str, IntervalMetrics] = {}
    for bin_index in range(int(assignments.max()) + 1):
        selected = assignments == bin_index
        if not selected.any():
            continue
        conditional[f"predicted_hardness_bin_{bin_index}"] = IntervalMetrics(
            count=int(selected.sum()),
            empirical_coverage=(
                float(np.mean((y[selected] >= lower[selected]) & (y[selected] <= upper[selected])))
                if calibration.status == "available" else float("nan")
            ),
            mean_width=(
                float(np.mean(upper[selected] - lower[selected]))
                if calibration.status == "available" else float("nan")
            ),
            nominal_coverage=1.0 - calibration.alpha,
        )
    return EvaluationReport(
        overall=regression_metrics(y, distribution.mean),
        top_20_percent=_upper_tail(y, distribution.mean, 0.20),
        top_10_percent=_upper_tail(y, distribution.mean, 0.10),
        intervals=intervals,
        conditional_intervals=conditional,
    )


def prediction_table(
    observed: np.ndarray,
    distribution: PredictiveDistribution,
    calibration: UncertaintyCalibration,
    row_index: np.ndarray | None = None,
) -> pd.DataFrame:
    lower, upper = calibration.interval(distribution)
    table = pd.DataFrame(
        {
            "observed_HV": np.asarray(observed).reshape(-1),
            "predicted_HV": distribution.mean,
            "interval_lower_HV": lower,
            "interval_upper_HV": upper,
        }
    )
    table[f"{distribution.uncertainty_kind}_sigma_HV"] = distribution.standard_deviation
    if distribution.aleatoric_variance is not None:
        table["aleatoric_sigma_HV"] = np.sqrt(distribution.aleatoric_variance)
    if distribution.epistemic_variance is not None:
        table["epistemic_sigma_HV"] = np.sqrt(distribution.epistemic_variance)
    if row_index is not None:
        table.insert(0, "source_row", np.asarray(row_index).reshape(-1))
    return table


def evaluate_multitask_predictions(
    targets: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    predictions: dict[str, np.ndarray],
    task_means: dict[str, float],
    task_scales: dict[str, float],
) -> dict[str, dict[str, float | int]]:
    """Evaluate every task on its own observed subset."""
    result: dict[str, dict[str, float | int]] = {}
    for task in ("P_glass", "Tg", "Tx", "Tl", "Delta_Tx", "Dc", "E", "rho"):
        observed = np.asarray(masks[task], dtype=bool).reshape(-1)
        if observed.sum() == 0:
            continue
        actual = np.asarray(targets[task]).reshape(-1)[observed]
        predicted = np.asarray(predictions[task]).reshape(-1)[observed]
        if task == "P_glass":
            probability = np.clip(predicted, 1.0e-7, 1.0 - 1.0e-7)
            metrics: dict[str, float | int] = {
                "count": int(observed.sum()),
                "binary_cross_entropy": float(
                    -np.mean(actual * np.log(probability) + (1.0 - actual) * np.log1p(-probability))
                ),
                "brier_score": float(np.mean(np.square(actual - probability))),
            }
            bin_edges = np.linspace(0.0, 1.0, 11)
            bin_ids = np.clip(np.digitize(probability, bin_edges[1:-1]), 0, 9)
            ece = 0.0
            for bin_index in range(10):
                selected = bin_ids == bin_index
                if selected.any():
                    ece += selected.mean() * abs(actual[selected].mean() - probability[selected].mean())
            metrics["expected_calibration_error"] = float(ece)
            is_binary = np.all((actual == 0.0) | (actual == 1.0))
            if is_binary:
                labels = actual.astype(np.int32)
                metrics["accuracy_at_0_5"] = float(np.mean(labels == (probability >= 0.5)))
                metrics["roc_auc"] = (
                    float(roc_auc_score(labels, probability))
                    if np.unique(labels).size == 2
                    else float("nan")
                )
            result[task] = metrics
            continue
        mean, scale = task_means[task], task_scales[task]
        result[task] = asdict(regression_metrics(actual * scale + mean, predicted * scale + mean))
    return result


def multitask_prediction_table(
    row_index: np.ndarray,
    targets: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    predictions: dict[str, np.ndarray],
    task_means: dict[str, float],
    task_scales: dict[str, float],
) -> pd.DataFrame:
    """Build an all-row table; missing observations remain NaN."""
    table = pd.DataFrame({"source_row": np.asarray(row_index).reshape(-1)})
    for task in ("P_glass", "Tg", "Tx", "Tl", "Delta_Tx", "Dc", "E", "rho"):
        predicted = np.asarray(predictions[task]).reshape(-1)
        actual = np.asarray(targets[task]).reshape(-1)
        if task != "P_glass":
            predicted = predicted * task_scales[task] + task_means[task]
            actual = actual * task_scales[task] + task_means[task]
        observed = np.asarray(masks[task], dtype=bool).reshape(-1)
        table[f"observed_{task}"] = np.where(observed, actual, np.nan)
        table[f"predicted_{task}"] = predicted
    return table
