"""Leakage-free metrics, tail diagnostics, and report-table construction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

from .uncertainty import (
    ContinuousTaskCalibration,
    PredictiveDistribution,
    UncertaintyCalibration,
)
from .config import SUPERVISED_TASKS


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
    empirical_coverage: float
    one_sided_lower_coverage: float
    mean_width: float
    nominal_coverage: float


@dataclass(frozen=True)
class ConditionalCoverageMetrics:
    bin_index: int
    count: int
    predicted_min: float
    predicted_max: float
    bin_lower_edge: float | None
    bin_upper_edge: float | None
    empirical_coverage: float
    one_sided_lower_coverage: float
    mean_width: float


@dataclass(frozen=True)
class ProperScoringMetrics:
    crps: float
    crps_method: str
    gaussian_nll: float | None
    gaussian_nll_method: str | None
    gaussian_crps_exact: float | None
    mean_pinball_loss: float | None


@dataclass(frozen=True)
class TailRetrievalMetrics:
    fraction: float
    k: int
    overlap: int
    actual_top_count_with_ties: int
    predicted_top_count_with_ties: int
    actual_boundary_tie_count: int
    predicted_boundary_tie_count: int
    tail_hit_rate: float


@dataclass(frozen=True)
class EvaluationReport:
    overall: RegressionMetrics
    top_20_percent: RegressionMetrics
    top_10_percent: RegressionMetrics
    intervals: IntervalMetrics
    conditional_coverage: tuple[ConditionalCoverageMetrics, ...]
    proper_scoring: ProperScoringMetrics
    tail_retrieval: tuple[TailRetrievalMetrics, ...]

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def irreducible_label_noise(
    model_inputs: np.ndarray,
    targets: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    decimals: int = 6,
) -> dict[str, dict[str, float | int]]:
    """Error floor implied by rows the model cannot tell apart.

    Some records share every model input (composition and process context) yet
    carry different labels. No model of these inputs can separate them, so the
    best achievable error is the spread inside each such group. Reporting this
    floor keeps later metrics honest: it is the level at which a lower test
    error would mean memorized row identity rather than learned chemistry.
    """
    keys = np.round(np.asarray(model_inputs, dtype=np.float64), decimals)
    _, group_ids = np.unique(keys, axis=0, return_inverse=True)
    summary: dict[str, dict[str, float | int]] = {}
    for task, values in targets.items():
        observed = np.asarray(masks[task], dtype=bool).reshape(-1)
        actual = np.asarray(values, dtype=np.float64).reshape(-1)
        absolute: list[np.ndarray] = []
        squared: list[np.ndarray] = []
        spreads: list[float] = []
        conflicting_rows = 0
        for group in np.unique(group_ids[observed]):
            selected = actual[observed & (group_ids == group)]
            if selected.size < 2 or np.ptp(selected) == 0.0:
                continue
            conflicting_rows += int(selected.size)
            spreads.append(float(np.ptp(selected)))
            absolute.append(np.abs(selected - np.median(selected)))
            squared.append(np.square(selected - selected.mean()))
        total = int(observed.sum())
        if total == 0:
            continue
        summary[task] = {
            "observed_labels": total,
            "conflicting_groups": len(spreads),
            "conflicting_labels": conflicting_rows,
            "max_label_spread": max(spreads) if spreads else 0.0,
            "mae_floor": float(np.concatenate(absolute).sum() / total) if absolute else 0.0,
            "rmse_floor": (
                float(np.sqrt(np.concatenate(squared).sum() / total)) if squared else 0.0
            ),
        }
    return summary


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


def _interval_metrics(
    observed: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    nominal_coverage: float,
) -> IntervalMetrics:
    y = np.asarray(observed, dtype=np.float64).reshape(-1)
    lo = np.asarray(lower, dtype=np.float64).reshape(-1)
    hi = np.asarray(upper, dtype=np.float64).reshape(-1)
    return IntervalMetrics(
        empirical_coverage=float(np.mean((y >= lo) & (y <= hi))),
        one_sided_lower_coverage=float(np.mean(y >= lo)),
        mean_width=float(np.mean(hi - lo)),
        nominal_coverage=float(nominal_coverage),
    )


def _conditional_coverage(
    observed: np.ndarray,
    predicted: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    edges: tuple[float, ...],
) -> tuple[ConditionalCoverageMetrics, ...]:
    y = np.asarray(observed, dtype=np.float64).reshape(-1)
    mean = np.asarray(predicted, dtype=np.float64).reshape(-1)
    lo = np.asarray(lower, dtype=np.float64).reshape(-1)
    hi = np.asarray(upper, dtype=np.float64).reshape(-1)
    bins = np.digitize(mean, np.asarray(edges, dtype=np.float64), right=False)
    result: list[ConditionalCoverageMetrics] = []
    for index in range(len(edges) + 1):
        selected = bins == index
        if not selected.any():
            continue
        result.append(ConditionalCoverageMetrics(
            bin_index=index,
            count=int(selected.sum()),
            predicted_min=float(mean[selected].min()),
            predicted_max=float(mean[selected].max()),
            bin_lower_edge=None if index == 0 else float(edges[index - 1]),
            bin_upper_edge=None if index == len(edges) else float(edges[index]),
            empirical_coverage=float(np.mean((y[selected] >= lo[selected]) & (y[selected] <= hi[selected]))),
            one_sided_lower_coverage=float(np.mean(y[selected] >= lo[selected])),
            mean_width=float(np.mean(hi[selected] - lo[selected])),
        ))
    return tuple(result)


def _tail_retrieval(
    observed: np.ndarray,
    predicted: np.ndarray,
    fractions: tuple[float, ...] = (0.20, 0.10),
) -> tuple[TailRetrievalMetrics, ...]:
    y = np.asarray(observed, dtype=np.float64).reshape(-1)
    p = np.asarray(predicted, dtype=np.float64).reshape(-1)
    result: list[TailRetrievalMetrics] = []
    for fraction in fractions:
        k = max(1, int(np.ceil(y.size * fraction)))
        actual_threshold = float(np.sort(y)[-k])
        predicted_threshold = float(np.sort(p)[-k])
        # Include every boundary tie. This is deterministic and makes the
        # effective set sizes explicit instead of relying on argpartition's
        # arbitrary choice among equal values.
        actual_top = y >= actual_threshold
        predicted_top = p >= predicted_threshold
        overlap = int(np.sum(actual_top & predicted_top))
        predicted_count = int(predicted_top.sum())
        result.append(TailRetrievalMetrics(
            fraction=fraction,
            k=k,
            overlap=overlap,
            actual_top_count_with_ties=int(actual_top.sum()),
            predicted_top_count_with_ties=predicted_count,
            actual_boundary_tie_count=int(np.sum(y == actual_threshold)),
            predicted_boundary_tie_count=int(np.sum(p == predicted_threshold)),
            tail_hit_rate=overlap / max(predicted_count, 1),
        ))
    return tuple(result)


def _shared_quantile_grid_score(
    observed: np.ndarray,
    levels: np.ndarray,
    quantile_values: np.ndarray,
) -> tuple[float, float]:
    y = np.asarray(observed, dtype=np.float64).reshape(-1)
    tau = np.asarray(levels, dtype=np.float64).reshape(-1)
    values = np.asarray(quantile_values, dtype=np.float64)
    if values.shape != (tau.size, y.size):
        raise ValueError("Quantile predictions must be shaped (n_quantiles, n_samples).")
    errors = y[None, :] - values
    pinball = np.maximum(tau[:, None] * errors, (tau[:, None] - 1.0) * errors)
    mean_by_level = pinball.mean(axis=1)
    # rho_tau -> 0 at tau=0 and tau=1. Both model families use this exact
    # five-point grid and the same zero-endpoint trapezoidal approximation.
    extended_levels = np.concatenate(([0.0], tau, [1.0]))
    extended_losses = np.concatenate(([0.0], mean_by_level, [0.0]))
    return (
        float(2.0 * np.trapezoid(extended_losses, extended_levels)),
        float(mean_by_level.mean()),
    )


def _proper_scoring(
    observed: np.ndarray,
    distribution: PredictiveDistribution,
) -> ProperScoringMetrics:
    y = np.asarray(observed, dtype=np.float64).reshape(-1)
    if distribution.quantile_values is not None and distribution.quantile_levels:
        levels = np.asarray(distribution.quantile_levels, dtype=np.float64)
        values = np.asarray(distribution.quantile_values, dtype=np.float64)
        crps, mean_pinball = _shared_quantile_grid_score(y, levels, values)
        return ProperScoringMetrics(
            crps=crps,
            crps_method="shared_five_quantile_zero_endpoint_trapezoid",
            gaussian_nll=None,
            gaussian_nll_method=None,
            gaussian_crps_exact=None,
            mean_pinball_loss=mean_pinball,
        )
    sigma = np.maximum(np.asarray(distribution.standard_deviation, dtype=np.float64), 1.0e-8)
    residual = y - np.asarray(distribution.mean, dtype=np.float64)
    z = residual / sigma
    shared_levels = np.asarray((0.05, 0.10, 0.50, 0.90, 0.95), dtype=np.float64)
    gaussian_quantiles = np.asarray([
        distribution.mean + sigma * NormalDist().inv_cdf(float(level))
        for level in shared_levels
    ])
    shared_crps, mean_pinball = _shared_quantile_grid_score(
        y, shared_levels, gaussian_quantiles
    )
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    cdf = 0.5 * (1.0 + np.vectorize(math.erf)(z / np.sqrt(2.0)))
    exact_crps = sigma * (z * (2.0 * cdf - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi))
    nll = 0.5 * (np.log(2.0 * np.pi * sigma * sigma) + z * z)
    return ProperScoringMetrics(
        crps=shared_crps,
        crps_method="shared_five_quantile_zero_endpoint_trapezoid",
        gaussian_nll=float(np.mean(nll)),
        gaussian_nll_method="moment_matched_gaussian_predictive_distribution",
        gaussian_crps_exact=float(np.mean(exact_crps)),
        mean_pinball_loss=mean_pinball,
    )


def evaluate_distribution(
    observed: np.ndarray,
    distribution: PredictiveDistribution,
    calibration: UncertaintyCalibration,
    evaluation_bin_edges: tuple[float, ...] = (),
) -> EvaluationReport:
    y = np.asarray(observed, dtype=np.float32).reshape(-1)
    lower, upper = calibration.interval(distribution)
    intervals = _interval_metrics(y, lower, upper, 1.0 - calibration.alpha)
    return EvaluationReport(
        overall=regression_metrics(y, distribution.mean),
        top_20_percent=_upper_tail(y, distribution.mean, 0.20),
        top_10_percent=_upper_tail(y, distribution.mean, 0.10),
        intervals=intervals,
        conditional_coverage=_conditional_coverage(
            y, distribution.mean, lower, upper, evaluation_bin_edges
        ),
        proper_scoring=_proper_scoring(y, distribution),
        tail_retrieval=_tail_retrieval(y, distribution.mean),
    )


def evaluate_continuous_distribution(
    observed: np.ndarray,
    distribution: PredictiveDistribution,
    calibration: ContinuousTaskCalibration,
    evaluation_bin_edges: tuple[float, ...] = (),
) -> EvaluationReport:
    """Evaluate a heteroscedastic auxiliary task, including its conformal interval."""
    y = np.asarray(observed, dtype=np.float32).reshape(-1)
    lower, upper = calibration.interval(distribution.mean, distribution.standard_deviation)
    return EvaluationReport(
        overall=regression_metrics(y, distribution.mean),
        top_20_percent=_upper_tail(y, distribution.mean, 0.20),
        top_10_percent=_upper_tail(y, distribution.mean, 0.10),
        intervals=_interval_metrics(y, lower, upper, 1.0 - calibration.alpha),
        conditional_coverage=_conditional_coverage(
            y, distribution.mean, lower, upper, evaluation_bin_edges
        ),
        proper_scoring=_proper_scoring(y, distribution),
        tail_retrieval=_tail_retrieval(y, distribution.mean),
    )


def prediction_table(
    observed: np.ndarray,
    distribution: PredictiveDistribution,
    calibration: UncertaintyCalibration,
    row_index: np.ndarray | None = None,
    task: str = "YS",
) -> pd.DataFrame:
    lower, upper = calibration.interval(distribution)
    table = pd.DataFrame(
        {
            f"observed_{task}": np.asarray(observed).reshape(-1),
            f"predicted_{task}": distribution.mean,
            f"{distribution.uncertainty_kind}_sigma_{task}": distribution.standard_deviation,
            f"interval_lower_{task}": lower,
            f"interval_upper_{task}": upper,
        }
    )
    if distribution.aleatoric_variance is not None:
        table[f"aleatoric_sigma_{task}"] = np.sqrt(distribution.aleatoric_variance)
    if distribution.epistemic_variance is not None:
        table[f"epistemic_sigma_{task}"] = np.sqrt(distribution.epistemic_variance)
    if distribution.quantile_values is not None:
        for level, values in zip(distribution.quantile_levels, distribution.quantile_values):
            table[f"q{int(round(100 * level)):02d}_{task}"] = values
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
    for task in SUPERVISED_TASKS:
        if task == "hardness":
            continue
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
    for task in SUPERVISED_TASKS:
        if task == "hardness":
            continue
        predicted = np.asarray(predictions[task]).reshape(-1)
        actual = np.asarray(targets[task]).reshape(-1)
        if task != "P_glass":
            predicted = predicted * task_scales[task] + task_means[task]
            actual = actual * task_scales[task] + task_means[task]
        observed = np.asarray(masks[task], dtype=bool).reshape(-1)
        table[f"observed_{task}"] = np.where(observed, actual, np.nan)
        table[f"predicted_{task}"] = predicted
    return table
