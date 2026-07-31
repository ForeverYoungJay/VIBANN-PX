"""Deep-ensemble uncertainty decomposition and split-conformal calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from statistics import NormalDist

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .config import UncertaintyConfig
from .data import ArrayPartition, PreparedData, partition_model_inputs
from .model import set_mc_dropout


@dataclass(frozen=True)
class PredictiveDistribution:
    samples: np.ndarray
    mean: np.ndarray
    standard_deviation: np.ndarray
    aleatoric_variance: np.ndarray | None = None
    epistemic_variance: np.ndarray | None = None
    lower_quantile: np.ndarray | None = None
    upper_quantile: np.ndarray | None = None


@dataclass(frozen=True)
class UncertaintyCalibration:
    normalized_residual_quantile: float
    alpha: float
    sample_count: int
    method: str = "normalized_residual"
    cqr_correction: float = 0.0
    mondrian_edges: tuple[float, ...] = ()
    mondrian_corrections: tuple[float, ...] = ()
    mondrian_counts: tuple[int, ...] = ()
    status: str = "available"

    def _correction(self, mean: np.ndarray) -> np.ndarray:
        if not self.mondrian_edges or not self.mondrian_corrections:
            return np.full_like(mean, self.cqr_correction, dtype=np.float32)
        bins = np.digitize(mean, np.asarray(self.mondrian_edges), right=False)
        return np.asarray(self.mondrian_corrections, dtype=np.float32)[bins]

    def interval(self, distribution: PredictiveDistribution) -> tuple[np.ndarray, np.ndarray]:
        if self.status != "available":
            unavailable = np.full_like(distribution.mean, np.nan, dtype=np.float32)
            return unavailable, unavailable.copy()
        if self.method == "cqr":
            if distribution.lower_quantile is None or distribution.upper_quantile is None:
                raise ValueError("CQR calibration requires lower and upper quantile predictions.")
            correction = self._correction(distribution.mean)
            return distribution.lower_quantile - correction, distribution.upper_quantile + correction
        radius = self.normalized_residual_quantile * distribution.standard_deviation
        return distribution.mean - radius, distribution.mean + radius

    def lower_bound(self, distribution: PredictiveDistribution) -> np.ndarray:
        if self.status != "available":
            return np.full_like(distribution.mean, np.nan, dtype=np.float32)
        if self.method == "cqr":
            return self.interval(distribution)[0]
        return distribution.mean - self.normalized_residual_quantile * distribution.standard_deviation


@dataclass(frozen=True)
class ContinuousTaskCalibration:
    task: str
    residual_quantile: float
    alpha: float
    sample_count: int
    status: str

    def lower_bound(self, mean: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        if self.status != "available":
            return np.full_like(mean, np.nan, dtype=np.float32)
        return mean - self.residual_quantile * sigma


@dataclass(frozen=True)
class ProbabilityCalibration:
    method: str
    sample_count: int
    positive_count: int
    negative_count: int
    status: str
    x_thresholds: tuple[float, ...] = ()
    y_thresholds: tuple[float, ...] = ()
    coefficient: float = 1.0
    intercept: float = 0.0
    lower_bin_edges: tuple[float, ...] = ()
    lower_bin_bounds: tuple[float, ...] = ()
    lower_bin_counts: tuple[int, ...] = ()
    ece: float = float("nan")
    brier: float = float("nan")

    def transform(self, probability: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probability, dtype=np.float64), 1.0e-7, 1.0 - 1.0e-7)
        if self.status != "available":
            return np.full_like(p, np.nan, dtype=np.float32)
        if self.method == "isotonic" and self.x_thresholds:
            return np.interp(p, self.x_thresholds, self.y_thresholds).astype(np.float32)
        logit = np.log(p / (1.0 - p))
        return (1.0 / (1.0 + np.exp(-(self.coefficient * logit + self.intercept)))).astype(np.float32)

    def lower_bound(self, probability: np.ndarray) -> np.ndarray:
        calibrated = self.transform(probability)
        if self.status != "available" or not self.lower_bin_bounds:
            return np.full_like(calibrated, np.nan, dtype=np.float32)
        bins = np.digitize(calibrated, np.asarray(self.lower_bin_edges), right=False)
        return np.asarray(self.lower_bin_bounds, dtype=np.float32)[bins]


@dataclass(frozen=True)
class MultitaskCalibration:
    continuous: dict[str, ContinuousTaskCalibration]
    probability: ProbabilityCalibration | None

    def to_dict(self) -> dict[str, object]:
        return {
            "continuous": {name: calibration.__dict__ for name, calibration in self.continuous.items()},
            "probability": None if self.probability is None else self.probability.__dict__,
        }


def load_uncertainty_calibration(path: str | Path) -> UncertaintyCalibration:
    payload = json.loads((Path(path) / "uncertainty_calibration.json").read_text(encoding="utf-8"))
    for key in ("mondrian_edges", "mondrian_corrections", "mondrian_counts"):
        if key in payload:
            payload[key] = tuple(payload[key])
    return UncertaintyCalibration(**payload)


def load_multitask_calibration(path: str | Path) -> MultitaskCalibration:
    payload = json.loads((Path(path) / "multitask_calibration.json").read_text(encoding="utf-8"))
    continuous = {
        name: ContinuousTaskCalibration(**values) for name, values in payload.get("continuous", {}).items()
    }
    probability_payload = payload.get("probability")
    probability = None
    if probability_payload is not None:
        for key in (
            "x_thresholds", "y_thresholds", "lower_bin_edges", "lower_bin_bounds", "lower_bin_counts"
        ):
            probability_payload[key] = tuple(probability_payload.get(key, ()))
        probability = ProbabilityCalibration(**probability_payload)
    return MultitaskCalibration(continuous, probability)


def _hardness_outputs(output: object) -> tuple[tf.Tensor, tf.Tensor]:
    if not isinstance(output, dict):
        raise TypeError("A heteroscedastic model must return a dictionary of outputs.")
    if "hardness" not in output or "hardness_log_variance" not in output:
        raise ValueError("Model is missing hardness mean or log-variance output.")
    return tf.convert_to_tensor(output["hardness"]), tf.convert_to_tensor(output["hardness_log_variance"])


def combine_ensemble_predictions(
    member_means: np.ndarray,
    member_variances: np.ndarray,
) -> PredictiveDistribution:
    """Apply the law of total variance to aligned member predictions."""
    means = np.asarray(member_means, dtype=np.float64)
    variances = np.asarray(member_variances, dtype=np.float64)
    if means.ndim != 2 or variances.shape != means.shape or means.shape[0] < 2:
        raise ValueError("Member means and variances must be aligned arrays shaped (K >= 2, N).")
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(variances)):
        raise ValueError("Ensemble predictions must be finite.")
    if np.any(variances < 0.0):
        raise ValueError("Member variances must be non-negative.")
    aleatoric = np.mean(variances, axis=0)
    epistemic = np.var(means, axis=0, ddof=0)
    total = aleatoric + epistemic
    return PredictiveDistribution(
        samples=means.astype(np.float32),
        mean=means.mean(axis=0).astype(np.float32),
        standard_deviation=np.sqrt(total).astype(np.float32),
        aleatoric_variance=aleatoric.astype(np.float32),
        epistemic_variance=epistemic.astype(np.float32),
    )


def ensemble_predict(
    models: list[keras.Model] | tuple[keras.Model, ...],
    model_inputs: dict[str, np.ndarray],
    hardness_mean: float,
    hardness_scale: float,
    batch_size: int = 512,
    alpha: float = 0.10,
) -> PredictiveDistribution:
    """Combine independent heteroscedastic members in physical HV units.

    ``E[sigma_k^2]`` is aleatoric variance and ``Var(mu_k)`` is epistemic
    variance.  Their sum defines the uncertainty used by conformal calibration
    and candidate LCB ranking.
    """
    members = tuple(models)
    if len(members) < 2:
        raise ValueError("Ensemble prediction requires at least two models.")
    arrays = {key: np.asarray(value) for key, value in model_inputs.items()}
    lengths = {value.shape[0] for value in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("Model input arrays have different batch lengths.")
    dataset = tf.data.Dataset.from_tensor_slices(arrays).batch(batch_size)
    member_means: list[np.ndarray] = []
    member_variances: list[np.ndarray] = []
    member_lower: list[np.ndarray] = []
    member_upper: list[np.ndarray] = []
    scale = float(hardness_scale)
    for model in members:
        set_mc_dropout(model, False)
        means: list[np.ndarray] = []
        variances: list[np.ndarray] = []
        lower_batches: list[np.ndarray] = []
        upper_batches: list[np.ndarray] = []
        for inputs in dataset:
            output = model(inputs, training=False)
            if not isinstance(output, dict):
                raise TypeError("VIBANN model output must be a dictionary.")
            mean_scaled = tf.convert_to_tensor(output["hardness"])
            means.append(tf.reshape(mean_scaled, (-1,)).numpy())
            if "hardness_log_variance" in output:
                log_variance_scaled = tf.convert_to_tensor(output["hardness_log_variance"])
                variances.append(tf.exp(tf.clip_by_value(tf.reshape(log_variance_scaled, (-1,)), -12.0, 12.0)).numpy())
            else:
                lower_name = f"hardness_q{int(round(50 * alpha)):02d}"
                upper_name = f"hardness_q{int(round(100 * (1.0 - alpha / 2.0))):02d}"
                if lower_name not in output or upper_name not in output:
                    raise ValueError(f"CQR model must expose {lower_name} and {upper_name}.")
                lower_batches.append(tf.reshape(output[lower_name], (-1,)).numpy())
                upper_batches.append(tf.reshape(output[upper_name], (-1,)).numpy())
        member_means.append(np.concatenate(means) * scale + float(hardness_mean))
        if variances:
            member_variances.append(np.concatenate(variances) * scale**2)
        if lower_batches:
            member_lower.append(np.concatenate(lower_batches) * scale + float(hardness_mean))
            member_upper.append(np.concatenate(upper_batches) * scale + float(hardness_mean))
    if member_variances:
        return combine_ensemble_predictions(np.asarray(member_means), np.asarray(member_variances))
    means_array = np.asarray(member_means)
    epistemic = np.var(means_array, axis=0, ddof=0)
    return PredictiveDistribution(
        samples=means_array.astype(np.float32), mean=means_array.mean(axis=0).astype(np.float32),
        standard_deviation=np.sqrt(epistemic).astype(np.float32),
        epistemic_variance=epistemic.astype(np.float32),
        lower_quantile=np.mean(np.asarray(member_lower), axis=0).astype(np.float32),
        upper_quantile=np.mean(np.asarray(member_upper), axis=0).astype(np.float32),
    )


def mc_predict(
    model: keras.Model,
    model_inputs: dict[str, np.ndarray],
    hardness_mean: float,
    hardness_scale: float,
    passes: int,
    seed: int = 1,
    batch_size: int = 512,
    alpha: float = 0.10,
) -> PredictiveDistribution:
    """Sample epistemic predictions with dropout active and BN frozen."""
    if passes < 2:
        raise ValueError("At least two MC passes are required.")
    arrays = {key: np.asarray(value) for key, value in model_inputs.items()}
    required = {
        "element_ids",
        "fractions",
        "descriptors",
        "edge_features",
        "token_mask",
        "global_numeric",
        "global_categorical",
        "load_raw",
    }
    if set(arrays) != required:
        raise ValueError(f"Model inputs must have keys {sorted(required)}.")
    lengths = {value.shape[0] for value in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("Token input arrays have different batch lengths.")
    sample_count = lengths.pop()
    dataset = tf.data.Dataset.from_tensor_slices(arrays).batch(batch_size)
    samples = np.empty((passes, sample_count), dtype=np.float32)
    aleatoric_samples = np.full((passes, sample_count), np.nan, dtype=np.float32)
    lower_samples = np.full((passes, sample_count), np.nan, dtype=np.float32)
    upper_samples = np.full((passes, sample_count), np.nan, dtype=np.float32)
    toggled = set_mc_dropout(model, True)
    if toggled == 0:
        raise RuntimeError("The model contains no MCDropout layers.")
    try:
        for pass_index in range(passes):
            tf.keras.utils.set_random_seed(seed + pass_index)
            batches: list[np.ndarray] = []
            variance_batches: list[np.ndarray] = []
            lower_batches: list[np.ndarray] = []
            upper_batches: list[np.ndarray] = []
            for inputs in dataset:
                output = model(inputs, training=False)
                if not isinstance(output, dict):
                    raise TypeError("VIBANN model output must be a dictionary.")
                scaled = tf.convert_to_tensor(output["hardness"])
                scaled = tf.reshape(scaled, (-1,))
                batches.append(scaled.numpy().astype(np.float32))
                if "hardness_log_variance" in output:
                    log_variance = tf.convert_to_tensor(output["hardness_log_variance"])
                    variance_batches.append(
                        (tf.exp(tf.clip_by_value(tf.reshape(log_variance, (-1,)), -12.0, 12.0)).numpy()
                         * hardness_scale**2).astype(np.float32)
                    )
                else:
                    lower_name = f"hardness_q{int(round(50 * alpha)):02d}"
                    upper_name = f"hardness_q{int(round(100 * (1.0 - alpha / 2.0))):02d}"
                    lower_batches.append(tf.reshape(output[lower_name], (-1,)).numpy())
                    upper_batches.append(tf.reshape(output[upper_name], (-1,)).numpy())
            scaled_prediction = np.concatenate(batches)
            samples[pass_index] = scaled_prediction * hardness_scale + hardness_mean
            if variance_batches:
                aleatoric_samples[pass_index] = np.concatenate(variance_batches)
            if lower_batches:
                lower_samples[pass_index] = np.concatenate(lower_batches) * hardness_scale + hardness_mean
                upper_samples[pass_index] = np.concatenate(upper_batches) * hardness_scale + hardness_mean
    finally:
        set_mc_dropout(model, False)
    epistemic = samples.var(axis=0, ddof=0)
    if np.isfinite(aleatoric_samples).any():
        aleatoric = np.nanmean(aleatoric_samples, axis=0)
        total = aleatoric + epistemic
        lower_quantile = upper_quantile = None
    else:
        aleatoric = None
        total = epistemic
        lower_quantile = np.nanmean(lower_samples, axis=0).astype(np.float32)
        upper_quantile = np.nanmean(upper_samples, axis=0).astype(np.float32)
    return PredictiveDistribution(
        samples=samples,
        mean=samples.mean(axis=0).astype(np.float32),
        standard_deviation=np.sqrt(total).astype(np.float32),
        aleatoric_variance=None if aleatoric is None else aleatoric.astype(np.float32),
        epistemic_variance=epistemic.astype(np.float32),
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
    )


def calibrate_uncertainty(
    model: keras.Model | list[keras.Model] | tuple[keras.Model, ...],
    calibration: ArrayPartition,
    hardness_mean: float,
    hardness_scale: float,
    config: UncertaintyConfig = UncertaintyConfig(),
    seed: int = 1,
) -> tuple[UncertaintyCalibration, PredictiveDistribution]:
    """Calibrate predictive scale using only reserved calibration observations."""
    if isinstance(model, (list, tuple)):
        distribution = ensemble_predict(
            model, partition_model_inputs(calibration), hardness_mean, hardness_scale, alpha=config.alpha
        )
    else:
        distribution = mc_predict(
            model, partition_model_inputs(calibration), hardness_mean, hardness_scale,
            config.calibration_passes, seed, alpha=config.alpha,
        )
    observed_mask = calibration.task_masks["hardness"].astype(bool)
    if observed_mask.sum() < 2:
        raise ValueError("Uncertainty calibration requires at least two observed calibration hardness labels.")
    observed_values = calibration.hardness[observed_mask]
    n = int(observed_values.size)
    status = "available" if n >= config.minimum_calibration_labels else "unavailable_insufficient_labels"
    if distribution.lower_quantile is not None and distribution.upper_quantile is not None:
        lower = distribution.lower_quantile[observed_mask]
        upper = distribution.upper_quantile[observed_mask]
        scores = np.maximum.reduce([lower - observed_values, observed_values - upper, np.zeros(n)])
        quantile_level = min(1.0, np.ceil((n + 1) * (1.0 - config.alpha)) / n)
        correction = float(np.quantile(scores, quantile_level, method="higher"))
        edges: tuple[float, ...] = ()
        corrections: tuple[float, ...] = ()
        counts: tuple[int, ...] = ()
        if config.mondrian_bins > 1:
            means = distribution.mean[observed_mask]
            candidate_edges = np.unique(
                np.quantile(means, np.linspace(0.0, 1.0, config.mondrian_bins + 1)[1:-1])
            )
            bins = np.digitize(means, candidate_edges, right=False)
            local: list[float] = []
            local_counts: list[int] = []
            for bin_index in range(len(candidate_edges) + 1):
                selected = scores[bins == bin_index]
                local_counts.append(int(selected.size))
                if selected.size < config.minimum_mondrian_bin_labels:
                    local.append(correction)
                    continue
                level = min(1.0, np.ceil((selected.size + 1) * (1.0 - config.alpha)) / selected.size)
                local.append(float(np.quantile(selected, level, method="higher")))
            edges, corrections = tuple(float(value) for value in candidate_edges), tuple(local)
            counts = tuple(local_counts)
        return UncertaintyCalibration(
            0.0, config.alpha, n, method="cqr", cqr_correction=correction,
            mondrian_edges=edges, mondrian_corrections=corrections, status=status,
            mondrian_counts=counts,
        ), distribution
    sigma = np.maximum(distribution.standard_deviation[observed_mask], config.sigma_epsilon)
    scores = np.abs(observed_values - distribution.mean[observed_mask]) / sigma
    # Finite-sample split-conformal quantile ("higher" prevents interpolation).
    quantile_level = min(1.0, np.ceil((n + 1) * (1.0 - config.alpha)) / n)
    quantile = float(np.quantile(scores, quantile_level, method="higher"))
    return UncertaintyCalibration(quantile, config.alpha, n, status=status), distribution


def _expected_calibration_error(labels: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.clip(np.digitize(probabilities, edges[1:-1]), 0, bins - 1)
    error = 0.0
    for index in range(bins):
        selected = assignments == index
        if selected.any():
            error += selected.mean() * abs(labels[selected].mean() - probabilities[selected].mean())
    return float(error)


def calibrate_multitask(
    models: list[keras.Model] | tuple[keras.Model, ...],
    data: PreparedData,
    config: UncertaintyConfig = UncertaintyConfig(),
) -> MultitaskCalibration:
    """Fit task-appropriate calibration using only the reserved calibration split."""
    inputs = partition_model_inputs(data.calibration)
    outputs = [model.predict(inputs, batch_size=512, verbose=0) for model in models]
    continuous: dict[str, ContinuousTaskCalibration] = {}
    for task in ("Tg", "Tx", "Tl", "Delta_Tx", "Dc", "E", "rho"):
        if task not in data.active_tasks:
            continue
        observed = data.calibration.task_masks[task].astype(bool)
        n = int(observed.sum())
        member_mean_scaled = np.asarray(
            [np.asarray(output[task]).reshape(-1) for output in outputs], dtype=np.float64
        )
        member_mean = member_mean_scaled * data.task_scales[task] + data.task_means[task]
        epistemic = np.var(member_mean, axis=0, ddof=0)
        variance_name = f"{task}_log_variance"
        if all(variance_name in output for output in outputs):
            aleatoric = np.mean(
                [np.exp(np.clip(np.asarray(output[variance_name]).reshape(-1), -12.0, 12.0))
                 * data.task_scales[task] ** 2 for output in outputs], axis=0,
            )
        else:
            aleatoric = np.zeros(member_mean.shape[1], dtype=np.float64)
        sigma = np.sqrt(np.maximum(epistemic + aleatoric, config.sigma_epsilon ** 2))
        actual = (data.calibration.task_targets[task] * data.task_scales[task] + data.task_means[task])
        if n >= 2:
            scores = np.abs(actual[observed] - member_mean.mean(axis=0)[observed]) / sigma[observed]
            level = min(1.0, np.ceil((n + 1) * (1.0 - config.alpha)) / n)
            residual_quantile = float(np.quantile(scores, level, method="higher"))
        else:
            residual_quantile = float("nan")
        status = "available" if n >= config.minimum_calibration_labels else "unavailable_insufficient_labels"
        continuous[task] = ContinuousTaskCalibration(task, residual_quantile, config.alpha, n, status)

    probability: ProbabilityCalibration | None = None
    if "P_glass" in data.active_tasks:
        observed = data.calibration.task_masks["P_glass"].astype(bool)
        raw_labels = data.calibration.task_targets["P_glass"][observed]
        is_binary = bool(np.all((raw_labels == 0.0) | (raw_labels == 1.0)))
        labels = raw_labels.astype(np.int32)
        raw = np.mean(
            [np.asarray(output["P_glass"]).reshape(-1) for output in outputs], axis=0
        )[observed]
        positives, negatives = int(labels.sum()), int(labels.size - labels.sum())
        enough = is_binary and (
            labels.size >= config.minimum_calibration_labels
            and positives >= config.minimum_calibration_positives
            and negatives >= config.minimum_calibration_negatives
        )
        x_thresholds: tuple[float, ...] = ()
        y_thresholds: tuple[float, ...] = ()
        coefficient, intercept = 1.0, 0.0
        if is_binary and labels.size >= 2 and np.unique(labels).size == 2:
            if config.probability_calibration == "isotonic":
                estimator = IsotonicRegression(out_of_bounds="clip").fit(raw, labels)
                x_thresholds = tuple(float(value) for value in estimator.X_thresholds_)
                y_thresholds = tuple(float(value) for value in estimator.y_thresholds_)
                calibrated = estimator.predict(raw)
            else:
                logits = np.log(np.clip(raw, 1.0e-7, 1.0 - 1.0e-7) / np.clip(1.0 - raw, 1.0e-7, 1.0))
                estimator = LogisticRegression().fit(logits[:, None], labels)
                coefficient, intercept = float(estimator.coef_[0, 0]), float(estimator.intercept_[0])
                calibrated = estimator.predict_proba(logits[:, None])[:, 1]
        else:
            calibrated = np.clip(raw, 0.0, 1.0)
        edge_values = np.unique(np.quantile(
            calibrated, np.linspace(0.0, 1.0, config.probability_lower_bound_bins + 1)[1:-1]
        )) if calibrated.size else np.empty(0)
        assignments = np.digitize(calibrated, edge_values, right=False)
        z = NormalDist().inv_cdf(1.0 - config.alpha)
        lower_bounds: list[float] = []
        lower_counts: list[int] = []
        for index in range(len(edge_values) + 1):
            selected = labels[assignments == index]
            count = selected.size
            lower_counts.append(int(count))
            if count == 0:
                lower_bounds.append(float("nan"))
                continue
            rate = float(selected.mean())
            denominator = 1.0 + z * z / count
            centre = rate + z * z / (2.0 * count)
            radius = z * np.sqrt(rate * (1.0 - rate) / count + z * z / (4.0 * count * count))
            lower_bounds.append(max(0.0, (centre - radius) / denominator))
        probability = ProbabilityCalibration(
            config.probability_calibration, int(labels.size), positives, negatives,
            "available" if enough else (
                "unavailable_nonbinary_labels" if not is_binary else "unavailable_insufficient_class_counts"
            ),
            x_thresholds, y_thresholds, coefficient, intercept,
            tuple(float(value) for value in edge_values), tuple(lower_bounds), tuple(lower_counts),
            _expected_calibration_error(labels, calibrated) if labels.size else float("nan"),
            float(np.mean(np.square(labels - calibrated))) if labels.size else float("nan"),
        )
    return MultitaskCalibration(continuous, probability)


def predict_partition(
    model: keras.Model | list[keras.Model] | tuple[keras.Model, ...],
    partition: ArrayPartition,
    hardness_mean: float,
    hardness_scale: float,
    config: UncertaintyConfig = UncertaintyConfig(),
    seed: int = 1,
) -> PredictiveDistribution:
    if isinstance(model, (list, tuple)):
        return ensemble_predict(
            model, partition_model_inputs(partition), hardness_mean, hardness_scale, alpha=config.alpha
        )
    return mc_predict(
        model, partition_model_inputs(partition), hardness_mean, hardness_scale,
        config.evaluation_passes, seed, alpha=config.alpha,
    )
