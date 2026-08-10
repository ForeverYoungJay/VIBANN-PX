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

from .config import CONTINUOUS_TASKS, UncertaintyConfig
from .data import ArrayPartition, PreparedData, partition_model_inputs
from .model import set_mc_dropout

# Every continuous target is produced by a softplus-based head, so the model
# cannot emit a negative value and the dataset loader rejects negative labels.
# Their calibrated intervals may therefore be clamped at zero without giving up
# any coverage.
STRUCTURAL_LOWER_BOUNDS: dict[str, float] = {task: 0.0 for task in CONTINUOUS_TASKS}


def structural_lower_bound(task: str, enforce: bool) -> float | None:
    """Physical floor guaranteed by the prediction head, or None if disabled."""
    return STRUCTURAL_LOWER_BOUNDS.get(task) if enforce else None


@dataclass(frozen=True)
class PredictiveDistribution:
    samples: np.ndarray
    mean: np.ndarray
    standard_deviation: np.ndarray
    aleatoric_variance: np.ndarray | None = None
    epistemic_variance: np.ndarray | None = None
    lower_quantile: np.ndarray | None = None
    upper_quantile: np.ndarray | None = None
    quantile_levels: tuple[float, ...] = ()
    quantile_values: np.ndarray | None = None
    uncertainty_kind: str = "total"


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
    # Exchangeable unit behind the quantile: "row" or "group". Rows sharing a
    # composition or literature source are not independent, so the group unit
    # reports the honest effective sample size.
    unit: str = "row"
    unit_count: int = 0
    # Value the target cannot fall below by construction (the prediction heads
    # are softplus-based, so strength and elongation are non-negative). Clamping
    # the interval there removes a region no observation can occupy: coverage is
    # unchanged, while the width and the LCB stop being dominated by an
    # impossible range. ``None`` disables the clamp.
    physical_lower_bound: float | None = None

    def _correction(self, mean: np.ndarray) -> np.ndarray:
        if not self.mondrian_edges or not self.mondrian_corrections:
            return np.full_like(mean, self.cqr_correction, dtype=np.float32)
        bins = np.digitize(mean, np.asarray(self.mondrian_edges), right=False)
        return np.asarray(self.mondrian_corrections, dtype=np.float32)[bins]

    def _clamp(self, lower: np.ndarray) -> np.ndarray:
        if self.physical_lower_bound is None:
            return lower
        return np.maximum(lower, np.asarray(self.physical_lower_bound, dtype=lower.dtype))

    def interval(self, distribution: PredictiveDistribution) -> tuple[np.ndarray, np.ndarray]:
        if self.status != "available":
            unavailable = np.full_like(distribution.mean, np.nan, dtype=np.float32)
            return unavailable, unavailable.copy()
        if self.method == "cqr":
            if distribution.lower_quantile is None or distribution.upper_quantile is None:
                raise ValueError("CQR calibration requires lower and upper quantile predictions.")
            correction = self._correction(distribution.mean)
            return (
                self._clamp(distribution.lower_quantile - correction),
                distribution.upper_quantile + correction,
            )
        multiplier = (
            self._correction(distribution.mean)
            if self.mondrian_edges and self.mondrian_corrections
            else self.normalized_residual_quantile
        )
        radius = multiplier * distribution.standard_deviation
        return self._clamp(distribution.mean - radius), distribution.mean + radius

    def lower_bound(self, distribution: PredictiveDistribution) -> np.ndarray:
        if self.status != "available":
            return np.full_like(distribution.mean, np.nan, dtype=np.float32)
        return self.interval(distribution)[0]

    def upper_bound(self, distribution: PredictiveDistribution) -> np.ndarray:
        """Conservative bound for a property that should be minimized."""
        if self.status != "available":
            return np.full_like(distribution.mean, np.nan, dtype=np.float32)
        return self.interval(distribution)[1]

    def _correction_tensor(self, mean: tf.Tensor) -> tf.Tensor:
        if self.mondrian_edges and self.mondrian_corrections:
            bins = tf.searchsorted(
                tf.constant(self.mondrian_edges, dtype=mean.dtype), mean, side="right"
            )
            return tf.gather(tf.constant(self.mondrian_corrections, dtype=mean.dtype), bins)
        if self.method == "cqr":
            return tf.fill(tf.shape(mean), tf.cast(self.cqr_correction, mean.dtype))
        return tf.fill(tf.shape(mean), tf.cast(self.normalized_residual_quantile, mean.dtype))

    def lower_bound_tensor(
        self,
        mean: tf.Tensor,
        sigma: tf.Tensor,
        lower_quantile: tf.Tensor | None = None,
    ) -> tf.Tensor:
        """TensorFlow equivalent of ``lower_bound`` for differentiable design."""
        if self.status != "available":
            raise ValueError(f"Primary-task calibration is unavailable: {self.status}.")
        correction = self._correction_tensor(mean)
        if self.method == "cqr":
            if lower_quantile is None:
                raise ValueError("CQR tensor lower bound requires a lower quantile.")
            bound = lower_quantile - correction
        else:
            bound = mean - correction * sigma
        if self.physical_lower_bound is None:
            return bound
        return tf.maximum(bound, tf.cast(self.physical_lower_bound, bound.dtype))

    def upper_bound_tensor(
        self,
        mean: tf.Tensor,
        sigma: tf.Tensor,
        upper_quantile: tf.Tensor | None = None,
    ) -> tf.Tensor:
        """TensorFlow equivalent of ``upper_bound`` for differentiable design."""
        if self.status != "available":
            raise ValueError(f"Primary-task calibration is unavailable: {self.status}.")
        correction = self._correction_tensor(mean)
        if self.method == "cqr":
            if upper_quantile is None:
                raise ValueError("CQR tensor upper bound requires an upper quantile.")
            return upper_quantile + correction
        return mean + correction * sigma


@dataclass(frozen=True)
class ContinuousTaskCalibration:
    task: str
    residual_quantile: float
    alpha: float
    sample_count: int
    status: str
    unit: str = "row"
    unit_count: int = 0
    # See UncertaintyCalibration.physical_lower_bound.
    physical_lower_bound: float | None = None

    def _clamp(self, lower: np.ndarray) -> np.ndarray:
        if self.physical_lower_bound is None:
            return lower
        return np.maximum(lower, np.asarray(self.physical_lower_bound, dtype=lower.dtype))

    def lower_bound(self, mean: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        if self.status != "available":
            return np.full_like(mean, np.nan, dtype=np.float32)
        return self._clamp(mean - self.residual_quantile * sigma)

    def lower_bound_tensor(self, mean: tf.Tensor, sigma: tf.Tensor) -> tf.Tensor:
        """TensorFlow equivalent of ``lower_bound`` for differentiable design."""
        if self.status != "available":
            raise ValueError(f"Calibration for '{self.task}' is unavailable: {self.status}.")
        bound = mean - tf.cast(self.residual_quantile, mean.dtype) * sigma
        if self.physical_lower_bound is None:
            return bound
        return tf.maximum(bound, tf.cast(self.physical_lower_bound, bound.dtype))

    def upper_bound(self, mean: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        """Conservative bound for a property that should be minimized."""
        if self.status != "available":
            return np.full_like(mean, np.nan, dtype=np.float32)
        return mean + self.residual_quantile * sigma

    def interval(self, mean: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.status != "available":
            unavailable = np.full_like(mean, np.nan, dtype=np.float32)
            return unavailable, unavailable.copy()
        radius = self.residual_quantile * sigma
        return self._clamp(mean - radius), mean + radius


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

    def lower_bound_tensor(self, probability: tf.Tensor) -> tf.Tensor:
        """Exact calibrated/Wilson forward value with a smooth Platt STE gradient."""
        if self.status != "available" or not self.lower_bin_bounds:
            raise ValueError(f"P_glass calibration is unavailable: {self.status}.")
        p = tf.clip_by_value(probability, 1.0e-7, 1.0 - 1.0e-7)
        logit = tf.math.log(p / (1.0 - p))
        smooth = tf.math.sigmoid(
            tf.cast(self.coefficient, p.dtype) * logit + tf.cast(self.intercept, p.dtype)
        )
        if self.method == "isotonic" and self.x_thresholds:
            x = tf.constant(self.x_thresholds, dtype=p.dtype)
            y = tf.constant(self.y_thresholds, dtype=p.dtype)
            right = tf.clip_by_value(tf.searchsorted(x, p, side="right"), 1, tf.size(x) - 1)
            left = right - 1
            x0, x1 = tf.gather(x, left), tf.gather(x, right)
            y0, y1 = tf.gather(y, left), tf.gather(y, right)
            fraction = tf.math.divide_no_nan(p - x0, x1 - x0)
            isotonic = tf.where(p <= x[0], y[0], tf.where(p >= x[-1], y[-1], y0 + fraction * (y1 - y0)))
            calibrated = smooth + tf.stop_gradient(isotonic - smooth)
        else:
            calibrated = smooth
        bins = tf.searchsorted(
            tf.constant(self.lower_bin_edges, dtype=p.dtype), calibrated, side="right"
        )
        discrete_lower = tf.gather(
            tf.constant(self.lower_bin_bounds, dtype=p.dtype), bins
        )
        # The forward pass is exactly the same discrete lower bound used by
        # ranking; the backward pass follows the smooth Platt surrogate.
        return smooth + tf.stop_gradient(discrete_lower - smooth)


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


def predict_output_samples(
    models: keras.Model | list[keras.Model] | tuple[keras.Model, ...],
    inputs: dict[str, np.ndarray],
    mc_passes: int,
    seed: int,
    batch_size: int = 512,
) -> list[dict[str, np.ndarray]]:
    """Return aligned deterministic ensemble members or MC-dropout forward samples."""
    members = tuple(models) if isinstance(models, (list, tuple)) else (models,)
    if len(members) > 1:
        for member in members:
            set_mc_dropout(member, False)
        return [member.predict(inputs, batch_size=batch_size, verbose=0) for member in members]
    if mc_passes < 2:
        raise ValueError("MC-dropout output sampling requires at least two passes.")
    model = members[0]
    if set_mc_dropout(model, True) == 0:
        raise RuntimeError("The model contains no MCDropout layers.")
    outputs: list[dict[str, np.ndarray]] = []
    try:
        for pass_index in range(mc_passes):
            tf.keras.utils.set_random_seed(seed + pass_index)
            output = model.predict(inputs, batch_size=batch_size, verbose=0)
            if not isinstance(output, dict):
                raise TypeError("VIBANN model output must be a dictionary.")
            outputs.append(output)
    finally:
        set_mc_dropout(model, False)
    return outputs


def continuous_distribution_from_outputs(
    outputs: list[dict[str, np.ndarray]],
    task: str,
    task_mean: float,
    task_scale: float,
    sigma_epsilon: float = 1.0e-6,
) -> PredictiveDistribution:
    """Combine saved ensemble/MC outputs for one Gaussian auxiliary task."""
    if not outputs:
        raise ValueError("At least one prediction output is required.")
    samples = np.asarray([
        np.asarray(output[task], dtype=np.float64).reshape(-1) * task_scale + task_mean
        for output in outputs
    ])
    epistemic = np.var(samples, axis=0, ddof=0)
    variance_name = f"{task}_log_variance"
    if all(variance_name in output for output in outputs):
        aleatoric = np.mean([
            np.exp(np.clip(np.asarray(output[variance_name]).reshape(-1), -12.0, 12.0))
            * task_scale**2 for output in outputs
        ], axis=0)
    else:
        aleatoric = np.zeros(samples.shape[1], dtype=np.float64)
    total = np.maximum(epistemic + aleatoric, sigma_epsilon**2)
    return PredictiveDistribution(
        samples=samples.astype(np.float32),
        mean=samples.mean(axis=0).astype(np.float32),
        standard_deviation=np.sqrt(total).astype(np.float32),
        aleatoric_variance=aleatoric.astype(np.float32),
        epistemic_variance=epistemic.astype(np.float32),
        uncertainty_kind="total",
    )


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
    task_mean: float,
    task_scale: float,
    batch_size: int = 512,
    alpha: float = 0.10,
    expand_cqr_with_epistemic: bool = True,
    task: str = "YS",
) -> PredictiveDistribution:
    """Combine independent primary-task predictions in physical units.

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
    member_quantiles: dict[str, list[np.ndarray]] = {}
    scale = float(task_scale)
    for model in members:
        set_mc_dropout(model, False)
        means: list[np.ndarray] = []
        variances: list[np.ndarray] = []
        lower_batches: list[np.ndarray] = []
        upper_batches: list[np.ndarray] = []
        quantile_batches: dict[str, list[np.ndarray]] = {}
        for inputs in dataset:
            output = model(inputs, training=False)
            if not isinstance(output, dict):
                raise TypeError("VIBANN model output must be a dictionary.")
            mean_scaled = tf.convert_to_tensor(output[task])
            means.append(tf.reshape(mean_scaled, (-1,)).numpy())
            variance_name = f"{task}_log_variance"
            if variance_name in output:
                log_variance_scaled = tf.convert_to_tensor(output[variance_name])
                variances.append(tf.exp(tf.clip_by_value(tf.reshape(log_variance_scaled, (-1,)), -12.0, 12.0)).numpy())
            else:
                lower_name = f"{task}_q{int(round(50 * alpha)):02d}"
                upper_name = f"{task}_q{int(round(100 * (1.0 - alpha / 2.0))):02d}"
                if lower_name not in output or upper_name not in output:
                    raise ValueError(f"CQR model must expose {lower_name} and {upper_name}.")
                lower_batches.append(tf.reshape(output[lower_name], (-1,)).numpy())
                upper_batches.append(tf.reshape(output[upper_name], (-1,)).numpy())
                for name, value in output.items():
                    suffix = name.removeprefix(f"{task}_q")
                    if name.startswith(f"{task}_q") and suffix.isdigit():
                        quantile_batches.setdefault(name, []).append(
                            tf.reshape(value, (-1,)).numpy()
                        )
        member_means.append(np.concatenate(means) * scale + float(task_mean))
        if variances:
            member_variances.append(np.concatenate(variances) * scale**2)
        if lower_batches:
            member_lower.append(np.concatenate(lower_batches) * scale + float(task_mean))
            member_upper.append(np.concatenate(upper_batches) * scale + float(task_mean))
            for name, batches in quantile_batches.items():
                member_quantiles.setdefault(name, []).append(
                    np.concatenate(batches) * scale + float(task_mean)
                )
    if member_variances:
        return combine_ensemble_predictions(np.asarray(member_means), np.asarray(member_variances))
    means_array = np.asarray(member_means)
    epistemic = np.var(means_array, axis=0, ddof=0)
    lower = np.mean(np.asarray(member_lower), axis=0)
    upper = np.mean(np.asarray(member_upper), axis=0)
    if expand_cqr_with_epistemic:
        expansion = NormalDist().inv_cdf(1.0 - alpha / 2.0) * np.sqrt(epistemic)
        lower = lower - expansion
        upper = upper + expansion
    quantile_names = sorted(member_quantiles, key=lambda name: int(name.rsplit("q", 1)[1]))
    quantile_levels = tuple(int(name.rsplit("q", 1)[1]) / 100.0 for name in quantile_names)
    quantile_values = np.asarray([
        np.mean(np.asarray(member_quantiles[name]), axis=0) for name in quantile_names
    ], dtype=np.float32)
    return PredictiveDistribution(
        samples=means_array.astype(np.float32), mean=means_array.mean(axis=0).astype(np.float32),
        standard_deviation=np.sqrt(epistemic).astype(np.float32),
        epistemic_variance=epistemic.astype(np.float32),
        lower_quantile=lower.astype(np.float32), upper_quantile=upper.astype(np.float32),
        quantile_levels=quantile_levels, quantile_values=quantile_values,
        uncertainty_kind="epistemic",
    )


def mc_predict(
    model: keras.Model,
    model_inputs: dict[str, np.ndarray],
    task_mean: float,
    task_scale: float,
    passes: int,
    seed: int = 1,
    batch_size: int = 512,
    alpha: float = 0.10,
    expand_cqr_with_epistemic: bool = True,
    task: str = "YS",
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
    quantile_samples: dict[str, list[np.ndarray]] = {}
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
            quantile_batches: dict[str, list[np.ndarray]] = {}
            for inputs in dataset:
                output = model(inputs, training=False)
                if not isinstance(output, dict):
                    raise TypeError("VIBANN model output must be a dictionary.")
                scaled = tf.convert_to_tensor(output[task])
                scaled = tf.reshape(scaled, (-1,))
                batches.append(scaled.numpy().astype(np.float32))
                variance_name = f"{task}_log_variance"
                if variance_name in output:
                    log_variance = tf.convert_to_tensor(output[variance_name])
                    variance_batches.append(
                        (tf.exp(tf.clip_by_value(tf.reshape(log_variance, (-1,)), -12.0, 12.0)).numpy()
                         * task_scale**2).astype(np.float32)
                    )
                else:
                    lower_name = f"{task}_q{int(round(50 * alpha)):02d}"
                    upper_name = f"{task}_q{int(round(100 * (1.0 - alpha / 2.0))):02d}"
                    lower_batches.append(tf.reshape(output[lower_name], (-1,)).numpy())
                    upper_batches.append(tf.reshape(output[upper_name], (-1,)).numpy())
                    for name, value in output.items():
                        suffix = name.removeprefix(f"{task}_q")
                        if name.startswith(f"{task}_q") and suffix.isdigit():
                            quantile_batches.setdefault(name, []).append(
                                tf.reshape(value, (-1,)).numpy()
                            )
            scaled_prediction = np.concatenate(batches)
            samples[pass_index] = scaled_prediction * task_scale + task_mean
            if variance_batches:
                aleatoric_samples[pass_index] = np.concatenate(variance_batches)
            if lower_batches:
                lower_samples[pass_index] = np.concatenate(lower_batches) * task_scale + task_mean
                upper_samples[pass_index] = np.concatenate(upper_batches) * task_scale + task_mean
                for name, batches_for_quantile in quantile_batches.items():
                    quantile_samples.setdefault(name, []).append(
                        np.concatenate(batches_for_quantile) * task_scale + task_mean
                    )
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
        if expand_cqr_with_epistemic:
            expansion = NormalDist().inv_cdf(1.0 - alpha / 2.0) * np.sqrt(epistemic)
            lower_quantile -= expansion
            upper_quantile += expansion
    quantile_names = sorted(quantile_samples, key=lambda name: int(name.rsplit("q", 1)[1]))
    quantile_levels = tuple(int(name.rsplit("q", 1)[1]) / 100.0 for name in quantile_names)
    quantile_values = (
        np.asarray([
            np.mean(np.asarray(quantile_samples[name]), axis=0) for name in quantile_names
        ], dtype=np.float32)
        if quantile_names else None
    )
    return PredictiveDistribution(
        samples=samples,
        mean=samples.mean(axis=0).astype(np.float32),
        standard_deviation=np.sqrt(total).astype(np.float32),
        aleatoric_variance=None if aleatoric is None else aleatoric.astype(np.float32),
        epistemic_variance=epistemic.astype(np.float32),
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
        quantile_levels=quantile_levels,
        quantile_values=quantile_values,
        uncertainty_kind="total" if aleatoric is not None else "epistemic",
    )


def conformal_units(
    scores: np.ndarray,
    means: np.ndarray,
    groups: np.ndarray | None,
    unit: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Collapse calibration rows to exchangeable units before taking a quantile.

    Rows that share a composition or a literature source are not independent
    draws, so a row-level conformal quantile overstates the effective sample
    size. With ``unit='group'`` each connected group contributes exactly one
    score, taken as the worst row in that group so the resulting interval is
    conservative at the group level.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    means = np.asarray(means, dtype=np.float64).reshape(-1)
    if unit not in {"row", "group"}:
        raise ValueError(f"conformal_unit must be 'row' or 'group', got '{unit}'.")
    if unit == "row" or groups is None:
        return scores, means, int(scores.size)
    labels = np.asarray(groups).reshape(-1)
    if labels.size != scores.size:
        raise ValueError("Group labels must align with the calibration scores.")
    _, inverse = np.unique(labels, return_inverse=True)
    total = int(inverse.max()) + 1 if inverse.size else 0
    unit_scores = np.full(total, -np.inf, dtype=np.float64)
    unit_means = np.zeros(total, dtype=np.float64)
    counts = np.zeros(total, dtype=np.float64)
    np.maximum.at(unit_scores, inverse, scores)
    np.add.at(unit_means, inverse, means)
    np.add.at(counts, inverse, 1.0)
    return unit_scores, unit_means / np.maximum(counts, 1.0), total


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    count = int(np.asarray(scores).size)
    if count < 1:
        return float("nan")
    level = min(1.0, np.ceil((count + 1) * (1.0 - alpha)) / count)
    return float(np.quantile(scores, level, method="higher"))


def _mondrian_parameters(
    scores: np.ndarray,
    means: np.ndarray,
    global_correction: float,
    config: UncertaintyConfig,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[int, ...]]:
    if config.mondrian_bins <= 1:
        return (), (), ()
    candidate_edges = np.unique(
        np.quantile(means, np.linspace(0.0, 1.0, config.mondrian_bins + 1)[1:-1])
    )
    bins = np.digitize(means, candidate_edges, right=False)
    corrections: list[float] = []
    counts: list[int] = []
    for bin_index in range(len(candidate_edges) + 1):
        selected = scores[bins == bin_index]
        counts.append(int(selected.size))
        if selected.size < config.minimum_mondrian_bin_labels:
            corrections.append(global_correction)
            continue
        level = min(1.0, np.ceil((selected.size + 1) * (1.0 - config.alpha)) / selected.size)
        corrections.append(float(np.quantile(selected, level, method="higher")))
    return (
        tuple(float(value) for value in candidate_edges),
        tuple(corrections),
        tuple(counts),
    )


def calibrate_uncertainty(
    model: keras.Model | list[keras.Model] | tuple[keras.Model, ...],
    calibration: ArrayPartition,
    task: str,
    task_mean: float,
    task_scale: float,
    config: UncertaintyConfig = UncertaintyConfig(),
    seed: int = 1,
    calibration_mask: np.ndarray | None = None,
) -> tuple[UncertaintyCalibration, PredictiveDistribution]:
    """Calibrate predictive scale using only reserved calibration observations."""
    members = tuple(model) if isinstance(model, (list, tuple)) else (model,)
    if len(members) > 1:
        distribution = ensemble_predict(
            members, partition_model_inputs(calibration), task_mean, task_scale, alpha=config.alpha,
            expand_cqr_with_epistemic=config.expand_cqr_with_epistemic,
            task=task,
        )
    else:
        distribution = mc_predict(
            members[0], partition_model_inputs(calibration), task_mean, task_scale,
            config.calibration_passes, seed, alpha=config.alpha,
            expand_cqr_with_epistemic=config.expand_cqr_with_epistemic,
            task=task,
        )
    observed_mask = calibration.task_masks[task].astype(bool)
    if calibration_mask is not None:
        selected = np.asarray(calibration_mask, dtype=bool).reshape(-1)
        if selected.shape != observed_mask.shape:
            raise ValueError("calibration_mask must match the calibration partition length.")
        observed_mask &= selected
    if observed_mask.sum() < 2:
        raise ValueError(f"Uncertainty calibration requires at least two observed {task} labels.")
    observed_values = (
        calibration.task_targets[task][observed_mask] * task_scale + task_mean
    )
    n = int(observed_values.size)
    groups = getattr(calibration, "group", None)
    observed_groups = None if groups is None else np.asarray(groups)[observed_mask]
    observed_means = distribution.mean[observed_mask]
    if distribution.lower_quantile is not None and distribution.upper_quantile is not None:
        lower = distribution.lower_quantile[observed_mask]
        upper = distribution.upper_quantile[observed_mask]
        row_scores = np.maximum.reduce([lower - observed_values, observed_values - upper, np.zeros(n)])
        method = "cqr"
    else:
        sigma = np.maximum(distribution.standard_deviation[observed_mask], config.sigma_epsilon)
        row_scores = np.abs(observed_values - observed_means) / sigma
        method = "normalized_residual"
    scores, means, unit_count = conformal_units(
        row_scores, observed_means, observed_groups, config.conformal_unit
    )
    # The availability gate counts exchangeable units, not rows, because that is
    # what the finite-sample quantile actually depends on.
    status = (
        "available" if unit_count >= config.minimum_calibration_labels
        else "unavailable_insufficient_calibration_units"
    )
    quantile = _conformal_quantile(scores, config.alpha)
    edges, corrections, counts = _mondrian_parameters(scores, means, quantile, config)
    # The quantile itself is fitted on unclamped scores, so the conformal
    # construction is untouched; the floor only trims the reported interval.
    floor = structural_lower_bound(task, config.enforce_physical_bounds)
    if method == "cqr":
        return UncertaintyCalibration(
            0.0, config.alpha, n, method="cqr", cqr_correction=quantile,
            mondrian_edges=edges, mondrian_corrections=corrections, status=status,
            mondrian_counts=counts, unit=config.conformal_unit, unit_count=unit_count,
            physical_lower_bound=floor,
        ), distribution
    return UncertaintyCalibration(
        quantile, config.alpha, n, method="normalized_residual",
        mondrian_edges=edges, mondrian_corrections=corrections,
        mondrian_counts=counts, status=status,
        unit=config.conformal_unit, unit_count=unit_count,
        physical_lower_bound=floor,
    ), distribution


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
    seed: int = 1,
    calibration_mask: np.ndarray | None = None,
) -> MultitaskCalibration:
    """Fit task-appropriate calibration using only the reserved calibration split."""
    inputs = partition_model_inputs(data.calibration)
    outputs = predict_output_samples(
        models, inputs, config.calibration_passes, seed=seed, batch_size=512
    )
    continuous: dict[str, ContinuousTaskCalibration] = {}
    selected_calibration = (
        np.ones(len(data.calibration.row_index), dtype=bool)
        if calibration_mask is None else np.asarray(calibration_mask, dtype=bool).reshape(-1)
    )
    if selected_calibration.shape != (len(data.calibration.row_index),):
        raise ValueError("calibration_mask must match the calibration partition length.")
    for task in CONTINUOUS_TASKS:
        # The primary task has the stronger CQR/Mondrian calibration path and
        # must not be duplicated as a weaker global residual multiplier.
        if task in {"hardness", data.primary_task}:
            continue
        if task not in data.active_tasks:
            continue
        observed = data.calibration.task_masks[task].astype(bool) & selected_calibration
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
        unit_count = 0
        if n >= 2:
            row_scores = np.abs(actual[observed] - member_mean.mean(axis=0)[observed]) / sigma[observed]
            groups = getattr(data.calibration, "group", None)
            scores, _, unit_count = conformal_units(
                row_scores,
                member_mean.mean(axis=0)[observed],
                None if groups is None else np.asarray(groups)[observed],
                config.conformal_unit,
            )
            residual_quantile = _conformal_quantile(scores, config.alpha)
        else:
            residual_quantile = float("nan")
        status = (
            "available" if unit_count >= config.minimum_calibration_labels
            else "unavailable_insufficient_calibration_units"
        )
        continuous[task] = ContinuousTaskCalibration(
            task, residual_quantile, config.alpha, n, status,
            unit=config.conformal_unit, unit_count=unit_count,
            physical_lower_bound=structural_lower_bound(task, config.enforce_physical_bounds),
        )

    probability: ProbabilityCalibration | None = None
    if "P_glass" in data.active_tasks:
        observed = data.calibration.task_masks["P_glass"].astype(bool) & selected_calibration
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
            logits = np.log(
                np.clip(raw, 1.0e-7, 1.0 - 1.0e-7)
                / np.clip(1.0 - raw, 1.0e-7, 1.0)
            )
            platt = LogisticRegression().fit(logits[:, None], labels)
            coefficient, intercept = float(platt.coef_[0, 0]), float(platt.intercept_[0])
            if config.probability_calibration == "isotonic":
                estimator = IsotonicRegression(out_of_bounds="clip").fit(raw, labels)
                x_thresholds = tuple(float(value) for value in estimator.X_thresholds_)
                y_thresholds = tuple(float(value) for value in estimator.y_thresholds_)
                calibrated = estimator.predict(raw)
            else:
                calibrated = platt.predict_proba(logits[:, None])[:, 1]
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
    task: str,
    task_mean: float,
    task_scale: float,
    config: UncertaintyConfig = UncertaintyConfig(),
    seed: int = 1,
) -> PredictiveDistribution:
    members = tuple(model) if isinstance(model, (list, tuple)) else (model,)
    if len(members) > 1:
        return ensemble_predict(
            members, partition_model_inputs(partition), task_mean, task_scale, alpha=config.alpha,
            expand_cqr_with_epistemic=config.expand_cqr_with_epistemic,
            task=task,
        )
    return mc_predict(
        members[0], partition_model_inputs(partition), task_mean, task_scale,
        config.evaluation_passes, seed, alpha=config.alpha,
        expand_cqr_with_epistemic=config.expand_cqr_with_epistemic,
        task=task,
    )
