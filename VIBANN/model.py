"""Element-token Transformer implementation of VIBANN."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from .config import ModelConfig


@keras.utils.register_keras_serializable(package="VIBANN")
class MCDropout(keras.layers.Dropout):
    """Dropout that can be activated during inference without updating BN state."""

    def __init__(self, rate: float, mc_active: bool = False, **kwargs: Any):
        super().__init__(rate, **kwargs)
        self.mc_active = bool(mc_active)

    def call(self, inputs: tf.Tensor, training: bool | None = None) -> tf.Tensor:
        if training is None:
            training = self.mc_active
        elif training is False and self.mc_active:
            training = True
        return super().call(inputs, training=training)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "mc_active": self.mc_active}


@keras.utils.register_keras_serializable(package="VIBANN")
class FixedScale(keras.layers.Layer):
    """Serializable switch used by controlled architecture ablations."""

    def __init__(self, scale: float, **kwargs: Any):
        super().__init__(**kwargs)
        self.scale = float(scale)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return inputs * tf.cast(self.scale, inputs.dtype)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "scale": self.scale}


@keras.utils.register_keras_serializable(package="VIBANN")
class VIBLayer(keras.layers.Layer):
    def __init__(self, latent_dim: int = 16, beta_initial: float = 1.0e-3, **kwargs: Any):
        super().__init__(**kwargs)
        self.latent_dim = int(latent_dim)
        self.beta_initial = float(beta_initial)
        self.to_mean = keras.layers.Dense(self.latent_dim, name="mean")
        self.to_log_variance = keras.layers.Dense(self.latent_dim, name="log_variance")

    def build(self, input_shape: tf.TensorShape) -> None:
        self.beta = self.add_weight(
            name="beta", shape=(), initializer=keras.initializers.Constant(self.beta_initial), trainable=False
        )
        self.kl_per_dim = self.add_weight(name="kl_per_dim", shape=(), initializer="zeros", trainable=False)
        super().build(input_shape)

    def call(self, inputs: tf.Tensor, training: bool | None = None) -> tf.Tensor:
        mean = self.to_mean(inputs)
        log_variance = tf.clip_by_value(self.to_log_variance(inputs), -20.0, 10.0)

        def sample() -> tf.Tensor:
            noise = tf.random.normal(tf.shape(mean), dtype=mean.dtype)
            return mean + tf.exp(0.5 * log_variance) * noise

        if isinstance(training, tf.Tensor):
            latent = tf.cond(tf.cast(training, tf.bool), sample, lambda: mean)
        else:
            latent = sample() if training else mean
        kl_sample = 0.5 * tf.reduce_sum(
            tf.exp(log_variance) + tf.square(mean) - 1.0 - log_variance, axis=-1
        )
        kl = tf.reduce_mean(kl_sample) / tf.cast(self.latent_dim, mean.dtype)
        self.kl_per_dim.assign(tf.cast(kl, self.kl_per_dim.dtype))
        self.add_loss(tf.cast(self.beta, kl.dtype) * kl)
        return latent

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "latent_dim": self.latent_dim, "beta_initial": self.beta_initial}


@keras.utils.register_keras_serializable(package="VIBANN")
class DeterministicLatent(keras.layers.Layer):
    """Deterministic projection with the same external latent contract as VIBLayer."""

    def __init__(self, latent_dim: int = 16, **kwargs: Any):
        super().__init__(**kwargs)
        self.latent_dim = int(latent_dim)
        self.projection = keras.layers.Dense(self.latent_dim, name="projection")

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return self.projection(inputs)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "latent_dim": self.latent_dim}


@keras.utils.register_keras_serializable(package="VIBANN")
class PositiveQuantileHead(keras.layers.Layer):
    """Positive, globally non-crossing quantiles for a static material property."""

    def __init__(self, mean: float, scale: float, quantiles: tuple[float, ...], **kwargs: Any):
        super().__init__(**kwargs)
        self.mean = float(mean)
        self.scale = float(scale)
        self.quantiles = tuple(float(value) for value in quantiles)
        self.head = keras.layers.Dense(len(self.quantiles), name="increments")

    def call(self, latent: tf.Tensor) -> tuple[tf.Tensor, ...]:
        raw = self.head(latent)
        scale = tf.cast(max(self.scale, 1.0e-8), raw.dtype)
        multipliers = tf.concat([
            tf.ones((1,), dtype=raw.dtype),
            tf.fill((len(self.quantiles) - 1,), tf.cast(0.05, raw.dtype)),
        ], axis=0)
        physical = tf.cumsum(tf.nn.softplus(raw) * scale * multipliers[None, :], axis=-1)
        standardized = (physical - tf.cast(self.mean, raw.dtype)) / scale
        outputs = tuple(
            tf.expand_dims(standardized[:, index], -1) for index in range(len(self.quantiles))
        )
        return outputs + (physical,)

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "mean": self.mean,
            "scale": self.scale,
            "quantiles": self.quantiles,
        }


@keras.utils.register_keras_serializable(package="VIBANN")
class PrimaryPointWithinBand(keras.layers.Layer):
    """Tail-adaptive point estimate structurally bounded by two quantiles."""

    def __init__(self, lower_index: int, upper_index: int, **kwargs: Any):
        super().__init__(**kwargs)
        self.lower_index = int(lower_index)
        self.upper_index = int(upper_index)
        self.gate = keras.layers.Dense(1, activation="sigmoid", name="gate")

    def call(self, inputs: tuple[tf.Tensor, tf.Tensor, tf.Tensor]) -> tf.Tensor:
        latent, lower, upper = inputs
        gate = self.gate(tf.stop_gradient(latent))
        return tf.stop_gradient(lower) + gate * (tf.stop_gradient(upper) - tf.stop_gradient(lower))

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "lower_index": self.lower_index,
            "upper_index": self.upper_index,
        }


@keras.utils.register_keras_serializable(package="VIBANN")
class PositivePhysicalHead(keras.layers.Layer):
    """Predict a positive physical property and return its standardized value."""

    def __init__(self, mean: float, scale: float, **kwargs: Any):
        super().__init__(**kwargs)
        self.mean, self.scale = float(mean), float(scale)
        self.head = keras.layers.Dense(1, name="raw")

    def call(self, latent: tf.Tensor) -> tf.Tensor:
        reference = max(abs(self.mean), self.scale, 1.0) / np.log(2.0)
        physical = tf.nn.softplus(self.head(latent)) * tf.cast(reference, latent.dtype)
        return (physical - self.mean) / self.scale

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "mean": self.mean, "scale": self.scale}


@keras.utils.register_keras_serializable(package="VIBANN")
class OrderedThermalHead(keras.layers.Layer):
    """Guarantee 0 < Tg < Tx < Tl in physical units, then standardize."""

    def __init__(self, task_means: dict[str, float], task_scales: dict[str, float], **kwargs: Any):
        super().__init__(**kwargs)
        self.task_means = {key: float(task_means[key]) for key in ("Tg", "Tx", "Tl", "Delta_Tx")}
        self.task_scales = {key: float(task_scales[key]) for key in ("Tg", "Tx", "Tl", "Delta_Tx")}
        self.head = keras.layers.Dense(3, name="raw")

    def call(self, latent: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        raw = self.head(latent)
        ln2 = np.log(2.0)
        tg_ref = max(abs(self.task_means["Tg"]), self.task_scales["Tg"], 1.0) / ln2
        dx_ref = max(abs(self.task_means["Delta_Tx"]), self.task_scales["Delta_Tx"], 1.0) / ln2
        liquid_gap = max(self.task_means["Tl"] - self.task_means["Tx"], self.task_scales["Tl"], 1.0) / ln2
        tg_p = tf.nn.softplus(raw[:, 0:1]) * tf.cast(tg_ref, raw.dtype)
        delta_p = tf.nn.softplus(raw[:, 1:2]) * tf.cast(dx_ref, raw.dtype)
        tx_p = tg_p + delta_p
        tl_p = tx_p + tf.nn.softplus(raw[:, 2:3]) * tf.cast(liquid_gap, raw.dtype)
        def standardize(value: tf.Tensor, key: str) -> tf.Tensor:
            return (value - self.task_means[key]) / self.task_scales[key]
        return standardize(tg_p, "Tg"), standardize(tx_p, "Tx"), standardize(tl_p, "Tl"), standardize(delta_p, "Delta_Tx")

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "task_means": self.task_means, "task_scales": self.task_scales}


@keras.utils.register_keras_serializable(package="VIBANN")
class OrderedStrengthHead(keras.layers.Layer):
    """Guarantee positive yield strength and UTS >= YS in physical units."""

    def __init__(self, task_means: dict[str, float], task_scales: dict[str, float], **kwargs: Any):
        super().__init__(**kwargs)
        self.task_means = {key: float(task_means[key]) for key in ("YS", "UTS")}
        self.task_scales = {key: float(task_scales[key]) for key in ("YS", "UTS")}
        self.head = keras.layers.Dense(2, name="raw")

    def call(self, latent: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        raw = self.head(latent)
        ln2 = np.log(2.0)
        ys_ref = max(abs(self.task_means["YS"]), self.task_scales["YS"], 1.0) / ln2
        gap_ref = max(
            self.task_means["UTS"] - self.task_means["YS"],
            self.task_scales["UTS"],
            1.0,
        ) / ln2
        ys_physical = tf.nn.softplus(raw[:, 0:1]) * tf.cast(ys_ref, raw.dtype)
        uts_physical = ys_physical + tf.nn.softplus(raw[:, 1:2]) * tf.cast(gap_ref, raw.dtype)
        ys = (ys_physical - self.task_means["YS"]) / self.task_scales["YS"]
        uts = (uts_physical - self.task_means["UTS"]) / self.task_scales["UTS"]
        return ys, uts

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "task_means": self.task_means,
            "task_scales": self.task_scales,
        }


@keras.utils.register_keras_serializable(package="VIBANN")
class UltimateStrengthAboveYieldHead(keras.layers.Layer):
    """Predict UTS while structurally enforcing UTS >= a supplied YS value.

    ``block_yield_gradient`` separates two different needs that must not share
    one setting. During fitting it is ``True`` so that UTS supervision cannot
    move the primary YS point head. During differentiable inverse design it
    must be ``False``: the forward value is ``UTS = YS + gap``, so a permanent
    ``stop_gradient`` would let the optimizer see only the gap branch and walk
    an incomplete gradient. Use :func:`set_yield_gradient_block` to toggle it.
    """

    def __init__(
        self,
        task_means: dict[str, float],
        task_scales: dict[str, float],
        block_yield_gradient: bool = True,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.task_means = {key: float(task_means[key]) for key in ("YS", "UTS")}
        self.task_scales = {key: float(task_scales[key]) for key in ("YS", "UTS")}
        self.block_yield_gradient = bool(block_yield_gradient)
        self.gap = keras.layers.Dense(1, name="gap")

    def call(self, inputs: tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        latent, ys_scaled = inputs
        if self.block_yield_gradient:
            ys_scaled = tf.stop_gradient(ys_scaled)
        ys_physical = ys_scaled * self.task_scales["YS"] + self.task_means["YS"]
        reference = max(
            self.task_means["UTS"] - self.task_means["YS"],
            self.task_scales["UTS"],
            1.0,
        ) / np.log(2.0)
        uts_physical = ys_physical + tf.nn.softplus(self.gap(latent)) * tf.cast(
            reference, latent.dtype
        )
        return (uts_physical - self.task_means["UTS"]) / self.task_scales["UTS"]

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "task_means": self.task_means,
            "task_scales": self.task_scales,
            "block_yield_gradient": self.block_yield_gradient,
        }


@keras.utils.register_keras_serializable(package="VIBANN")
class DisentangledFusion(keras.layers.Layer):
    """Optional cross-covariance penalty; input separation remains structural."""

    def __init__(self, weight: float = 0.0, **kwargs: Any):
        super().__init__(**kwargs)
        self.weight = float(weight)

    def call(self, inputs: tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        chemical, context = inputs
        if self.weight > 0.0:
            c = chemical - tf.reduce_mean(chemical, axis=0, keepdims=True)
            p = context - tf.reduce_mean(context, axis=0, keepdims=True)
            denominator = tf.cast(tf.maximum(tf.shape(c)[0] - 1, 1), c.dtype)
            cross_covariance = tf.matmul(c, p, transpose_a=True) / denominator
            self.add_loss(tf.cast(self.weight, c.dtype) * tf.reduce_mean(tf.square(cross_covariance)))
        return tf.concat([chemical, context], axis=-1)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "weight": self.weight}


@keras.utils.register_keras_serializable(package="VIBANN")
class HeteroscedasticVIBANN(keras.Model):
    """Functional model with a configurable CQR or Gaussian primary task."""

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None, training=True):
        compiled_predictions = y_pred
        if isinstance(y, dict) and isinstance(y_pred, dict):
            # hardness_log_variance is trained by the NLL term below and has no
            # standalone label/loss entry. Exclude it from Keras' compiled-loss
            # structure so model outputs and supervised targets need not match.
            compiled_predictions = {name: y_pred[name] for name in y if name in y_pred}
        base_loss = super().compute_loss(
            x=x, y=y, y_pred=compiled_predictions, sample_weight=sample_weight, training=training
        )
        if not isinstance(y, dict) or not isinstance(y_pred, dict):
            return base_loss
        primary = str(getattr(self, "_primary_task", "YS"))
        target = tf.cast(y[primary], y_pred[primary].dtype)
        mean = y_pred[primary]
        mode = getattr(self, "_primary_uncertainty_mode", "gaussian_nll")
        if mode == "cqr":
            quantile_loss = tf.cast(0.0, mean.dtype)
            primary_weights = None if sample_weight is None else sample_weight.get(primary)
            if primary_weights is not None:
                primary_weights = tf.cast(tf.reshape(primary_weights, (-1, 1)), mean.dtype)
            for quantile in getattr(self, "_primary_quantiles", ()):
                prediction = y_pred[f"{primary}_q{int(round(100 * quantile)):02d}"]
                error = target - prediction
                q = tf.cast(quantile, mean.dtype)
                pinball = tf.maximum(q * error, (q - 1.0) * error)
                if primary_weights is not None:
                    pinball = pinball * primary_weights
                quantile_loss += tf.reduce_mean(pinball)
            total_loss = base_loss + tf.cast(
                getattr(self, "_quantile_loss_weight", 1.0), mean.dtype
            ) * quantile_loss
        else:
            log_variance = tf.clip_by_value(y_pred[f"{primary}_log_variance"], -12.0, 12.0)
            squared_error = tf.square(target - mean)
            mse = squared_error
            gaussian_nll = 0.5 * (log_variance + squared_error * tf.exp(-log_variance))
            weights = None if sample_weight is None else sample_weight.get(primary)
            if weights is not None:
                weights = tf.cast(tf.reshape(weights, (-1, 1)), mean.dtype)
                denominator = tf.cast(tf.size(squared_error), mean.dtype)
                mse = tf.reduce_sum(mse * weights) / denominator
                gaussian_nll = tf.reduce_sum(gaussian_nll * weights) / denominator
            else:
                mse = tf.reduce_mean(mse)
                gaussian_nll = tf.reduce_mean(gaussian_nll)
            primary_weight = tf.cast(getattr(self, "_primary_loss_weight", 1.0), mean.dtype)
            total_loss = base_loss + primary_weight * (gaussian_nll - mse)
        for task in getattr(self, "_continuous_aleatoric_tasks", ()):
            if task == primary:
                continue
            variance_name = f"{task}_log_variance"
            if task not in y or task not in y_pred or variance_name not in y_pred:
                continue
            task_target = tf.cast(y[task], y_pred[task].dtype)
            task_mean = y_pred[task]
            task_log_variance = tf.clip_by_value(y_pred[variance_name], -12.0, 12.0)
            task_squared = tf.square(task_target - task_mean)
            task_nll = 0.5 * (task_log_variance + task_squared * tf.exp(-task_log_variance))
            task_weights = None if sample_weight is None else sample_weight.get(task)
            if task_weights is not None:
                task_weights = tf.cast(tf.reshape(task_weights, (-1, 1)), task_mean.dtype)
                denominator = tf.cast(tf.size(task_squared), task_mean.dtype)
                task_mse = tf.reduce_sum(task_squared * task_weights) / denominator
                task_nll = tf.reduce_sum(task_nll * task_weights) / denominator
            else:
                task_mse, task_nll = tf.reduce_mean(task_squared), tf.reduce_mean(task_nll)
            weight = tf.cast(getattr(self, "_task_loss_weights", {}).get(task, 0.0), task_mean.dtype)
            total_loss += weight * (task_nll - task_mse)
        consistency_weight = float(getattr(self, "_gfa_consistency_weight", 0.0))
        if consistency_weight > 0.0 and all(name in y_pred for name in ("P_glass", "Delta_Tx", "Dc")):
            probability = tf.reshape(y_pred["P_glass"], (-1,))
            consistency = tf.cast(0.0, probability.dtype)
            for task in ("Delta_Tx", "Dc"):
                if sample_weight is None:
                    joint_weight = tf.ones_like(probability)
                else:
                    p_weight = tf.cast(tf.reshape(sample_weight.get("P_glass"), (-1,)), probability.dtype)
                    t_weight = tf.cast(tf.reshape(sample_weight.get(task), (-1,)), probability.dtype)
                    joint_weight = tf.minimum(p_weight, t_weight)
                joint_count = tf.reduce_sum(tf.cast(joint_weight > 0.0, probability.dtype))
                denominator = tf.reduce_sum(joint_weight)
                minimum_joint = tf.cast(
                    getattr(self, "_gfa_min_joint_labels", 8), probability.dtype
                )
                available = tf.cast(joint_count >= minimum_joint, probability.dtype)
                denominator = tf.maximum(denominator, tf.cast(1.0e-6, probability.dtype))
                value = tf.reshape(y_pred[task], (-1,))
                p_center = probability - tf.reduce_sum(joint_weight * probability) / denominator
                v_center = value - tf.reduce_sum(joint_weight * value) / denominator
                covariance = tf.reduce_sum(joint_weight * p_center * v_center) / denominator
                p_variance = tf.reduce_sum(joint_weight * tf.square(p_center)) / denominator
                v_variance = tf.reduce_sum(joint_weight * tf.square(v_center)) / denominator
                correlation = covariance / tf.sqrt(tf.maximum(p_variance * v_variance, 1.0e-8))
                target_correlation = tf.cast(
                    getattr(self, "_gfa_target_correlation", 0.10), probability.dtype
                )
                consistency += available * tf.nn.relu(target_correlation - correlation)
            total_loss += tf.cast(consistency_weight, probability.dtype) * consistency
        return total_loss


@keras.utils.register_keras_serializable(package="VIBANN")
class SparseSimplexDecoder(keras.layers.Layer):
    """Learn a variable-cardinality element support and simplex abundances.

    Training uses a Gumbel-sigmoid relaxation so that reconstruction gradients can
    reach every selector logit. Inference has an exactly binary top-k support. A
    straight-through relaxation preserves useful selector gradients during latent
    optimization while keeping the forward composition exactly sparse.
    """

    def __init__(
        self,
        n_elements: int,
        min_elements: int = 1,
        max_elements: int = 8,
        presence_threshold: float = 0.5,
        sparsity_weight: float = 1.0e-3,
        temperature: float = 0.67,
        epsilon: float = 1.0e-8,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.n_elements = int(n_elements)
        self.min_elements = int(min_elements)
        self.max_elements = min(int(max_elements), self.n_elements)
        self.presence_threshold = float(presence_threshold)
        self.sparsity_weight = float(sparsity_weight)
        self.temperature = float(temperature)
        self.epsilon = float(epsilon)
        if self.n_elements < 1:
            raise ValueError("n_elements must be positive.")
        if not 1 <= self.min_elements <= self.max_elements <= self.n_elements:
            raise ValueError("Element limits must satisfy 1 <= min <= max <= n_elements.")
        if not 0.0 < self.presence_threshold < 1.0:
            raise ValueError("presence_threshold must be in (0, 1).")
        if self.sparsity_weight < 0.0:
            raise ValueError("sparsity_weight must be non-negative.")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        self.selector = keras.layers.Dense(self.n_elements, name="selector_logits")
        self.abundance = keras.layers.Dense(self.n_elements, name="abundance_logits")

    def _relaxed_gates(self, logits: tf.Tensor, add_noise: bool) -> tf.Tensor:
        if add_noise:
            uniform = tf.random.uniform(
                tf.shape(logits), minval=self.epsilon, maxval=1.0 - self.epsilon, dtype=logits.dtype
            )
            logistic_noise = tf.math.log(uniform) - tf.math.log1p(-uniform)
            logits = logits + logistic_noise
        return tf.nn.sigmoid(logits / tf.cast(self.temperature, logits.dtype))

    def _hard_straight_through_gates(self, logits: tf.Tensor) -> tf.Tensor:
        relaxed = self._relaxed_gates(logits, add_noise=False)
        requested = tf.reduce_sum(
            tf.cast(relaxed >= tf.cast(self.presence_threshold, logits.dtype), tf.int32), axis=1
        )
        requested = tf.clip_by_value(requested, self.min_elements, self.max_elements)
        order = tf.argsort(logits, axis=1, direction="DESCENDING")
        rank = tf.argsort(order, axis=1)
        hard = tf.cast(rank < requested[:, None], logits.dtype)
        return relaxed + tf.stop_gradient(hard - relaxed)

    def call(self, inputs: tf.Tensor, training: bool | tf.Tensor | None = None) -> tf.Tensor:
        selection_logits = self.selector(inputs)
        values = tf.nn.softplus(self.abundance(inputs)) + tf.cast(self.epsilon, inputs.dtype)
        relaxed_presence = self._relaxed_gates(selection_logits, add_noise=False)
        self.add_loss(
            tf.cast(self.sparsity_weight, inputs.dtype) * tf.reduce_mean(tf.reduce_sum(relaxed_presence, axis=1))
        )

        if isinstance(training, tf.Tensor):
            gates = tf.cond(
                tf.cast(training, tf.bool),
                lambda: self._relaxed_gates(selection_logits, add_noise=True),
                lambda: self._hard_straight_through_gates(selection_logits),
            )
        elif training:
            gates = self._relaxed_gates(selection_logits, add_noise=True)
        else:
            gates = self._hard_straight_through_gates(selection_logits)

        masked_values = gates * values
        return masked_values / tf.maximum(
            tf.reduce_sum(masked_values, axis=-1, keepdims=True),
            tf.cast(self.epsilon, masked_values.dtype),
        )

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "n_elements": self.n_elements,
            "min_elements": self.min_elements,
            "max_elements": self.max_elements,
            "presence_threshold": self.presence_threshold,
            "sparsity_weight": self.sparsity_weight,
            "temperature": self.temperature,
            "epsilon": self.epsilon,
        }


@keras.utils.register_keras_serializable(package="VIBANN")
class SoftmaxSimplexDecoder(keras.layers.Layer):
    """Dense simplex reconstruction baseline without learned support selection."""

    def __init__(self, n_elements: int, **kwargs: Any):
        super().__init__(**kwargs)
        self.n_elements = int(n_elements)
        self.logits = keras.layers.Dense(self.n_elements, name="logits")

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return tf.nn.softmax(self.logits(inputs), axis=-1)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "n_elements": self.n_elements}


@keras.utils.register_keras_serializable(package="VIBANN")
class CompositionVectorizer(keras.layers.Layer):
    """Recover a fixed vocabulary-aligned composition vector from element tokens."""

    def __init__(self, n_elements: int, **kwargs: Any):
        super().__init__(**kwargs)
        self.n_elements = int(n_elements)

    def call(self, inputs: tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        element_ids, fractions = inputs
        basis = tf.one_hot(element_ids - 1, self.n_elements, dtype=fractions.dtype)
        return tf.reduce_sum(basis * fractions, axis=1)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "n_elements": self.n_elements}


@keras.utils.register_keras_serializable(package="VIBANN")
class ZeroInputAnchor(keras.layers.Layer):
    """Connect intentionally ablated inputs without changing the forward value."""

    def call(self, inputs: tuple[tf.Tensor, ...]) -> tf.Tensor:
        output = inputs[0]
        for value in inputs[1:]:
            anchor = tf.reshape(tf.cast(value, output.dtype), (tf.shape(value)[0], -1))[:, :1]
            output = output + anchor * 0.0
        return output

    def compute_output_shape(self, input_shape: tuple[tf.TensorShape, ...]) -> tf.TensorShape:
        return input_shape[0]


@keras.utils.register_keras_serializable(package="VIBANN")
class FractionFeatureEncoder(keras.layers.Layer):
    """Encode elemental fractions for controlled F0--F3 comparisons."""

    def __init__(
        self,
        representation: str = "f3",
        feature_dim: int = 32,
        pe_resolution: float = 100.0,
        pe_base: float = 50.0,
        log_epsilon: float = 1.0e-4,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.representation = str(representation).lower()
        self.feature_dim = int(feature_dim)
        self.pe_resolution = float(pe_resolution)
        self.pe_base = float(pe_base)
        self.log_epsilon = float(log_epsilon)
        if self.representation not in {"f0", "f1", "f2", "f3"}:
            raise ValueError("representation must be one of f0, f1, f2, f3")
        if self.feature_dim < 2:
            raise ValueError("feature_dim must be at least 2")
        if self.pe_resolution <= 0.0 or self.pe_base <= 1.0:
            raise ValueError("pe_resolution must be positive and pe_base must exceed 1")
        if not 0.0 < self.log_epsilon < 1.0:
            raise ValueError("log_epsilon must be in (0, 1)")
        self.mlp_hidden: keras.layers.Dense | None = None
        self.mlp_output: keras.layers.Dense | None = None
        if self.representation == "f1":
            self.mlp_hidden = keras.layers.Dense(
                self.feature_dim, activation="gelu", name="mlp_hidden"
            )
            self.mlp_output = keras.layers.Dense(
                self.feature_dim, activation="gelu", name="mlp_output"
            )

    def _sinusoidal_encoding(self, position: tf.Tensor, dimension: int) -> tf.Tensor:
        dtype = position.dtype
        channel = tf.cast(tf.range(dimension), dtype)
        exponent = 2.0 * tf.floor(channel / 2.0) / tf.cast(dimension, dtype)
        denominator = tf.pow(tf.cast(self.pe_base, dtype), exponent)
        angle = position * tf.cast(self.pe_resolution, dtype) / denominator
        even = tf.equal(tf.math.floormod(tf.range(dimension), 2), 0)
        return tf.where(even, tf.sin(angle), tf.cos(angle))

    def call(self, fractions: tf.Tensor) -> tf.Tensor:
        fractions = tf.cast(fractions, self.compute_dtype)
        epsilon = tf.cast(self.log_epsilon, fractions.dtype)
        safe = tf.clip_by_value(fractions, epsilon, tf.cast(1.0, fractions.dtype))
        raw = tf.concat([fractions, tf.math.log(safe)], axis=-1)
        active = tf.cast(fractions > 0.0, fractions.dtype)
        if self.representation == "f0":
            return raw * active
        if self.representation == "f1":
            if self.mlp_hidden is None or self.mlp_output is None:
                raise RuntimeError("F1 fraction MLP was not initialized")
            return self.mlp_output(self.mlp_hidden(raw)) * active
        if self.representation == "f2":
            return self._sinusoidal_encoding(fractions, self.feature_dim) * active

        linear_dim = self.feature_dim // 2
        log_dim = self.feature_dim - linear_dim
        log_position = tf.math.log(safe) / tf.math.log(epsilon)
        log_position = tf.clip_by_value(log_position, 0.0, 1.0)
        linear_pe = self._sinusoidal_encoding(fractions, linear_dim)
        log_pe = self._sinusoidal_encoding(log_position, log_dim)
        return tf.concat([linear_pe, log_pe], axis=-1) * active

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "representation": self.representation,
            "feature_dim": self.feature_dim,
            "pe_resolution": self.pe_resolution,
            "pe_base": self.pe_base,
            "log_epsilon": self.log_epsilon,
        }


@keras.utils.register_keras_serializable(package="VIBANN")
class ElementTokenFusion(keras.layers.Layer):
    """Fuse element embedding, fraction features, and physical descriptors."""

    def __init__(
        self,
        vocabulary_size: int,
        token_dim: int,
        embedding_dim: int,
        embedding_trainable: bool = True,
        embedding_initializer: keras.initializers.Initializer | str = "glorot_uniform",
        fraction_representation: str = "f3",
        fraction_feature_dim: int = 32,
        fraction_pe_resolution: float = 100.0,
        fraction_pe_base: float = 50.0,
        fraction_log_epsilon: float = 1.0e-4,
        fusion_strategy: str = "concat",
        gate_balance_weight: float = 0.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.vocabulary_size = int(vocabulary_size)
        self.token_dim = int(token_dim)
        self.embedding_dim = int(embedding_dim)
        self.embedding_trainable = bool(embedding_trainable)
        self.embedding_initializer = keras.initializers.get(embedding_initializer)
        self.fraction_representation = str(fraction_representation)
        self.fraction_feature_dim = int(fraction_feature_dim)
        self.fraction_pe_resolution = float(fraction_pe_resolution)
        self.fraction_pe_base = float(fraction_pe_base)
        self.fraction_log_epsilon = float(fraction_log_epsilon)
        self.fusion_strategy = str(fusion_strategy)
        self.gate_balance_weight = float(gate_balance_weight)
        if self.fusion_strategy not in {"gated_sum", "weighted_sum", "concat"}:
            raise ValueError("fusion_strategy must be gated_sum, weighted_sum, or concat")
        if self.gate_balance_weight < 0.0:
            raise ValueError("gate_balance_weight must be non-negative")
        self.embedding = keras.layers.Embedding(
            input_dim=self.vocabulary_size + 1,
            output_dim=self.embedding_dim,
            embeddings_initializer=self.embedding_initializer,
            trainable=self.embedding_trainable,
            mask_zero=True,
            name="element_embedding",
        )
        self.fraction_encoder = FractionFeatureEncoder(
            representation=self.fraction_representation,
            feature_dim=self.fraction_feature_dim,
            pe_resolution=self.fraction_pe_resolution,
            pe_base=self.fraction_pe_base,
            log_epsilon=self.fraction_log_epsilon,
            name="fraction_encoder",
        )
        self.fusion_projection: keras.layers.Dense | None = None
        self.element_projection: keras.layers.Dense | None = None
        self.fraction_projection: keras.layers.Dense | None = None
        self.descriptor_projection: keras.layers.Dense | None = None
        self.branch_fusion_logits: tf.Variable | None = None
        self.token_gate: keras.layers.Dense | None = None
        if self.fusion_strategy == "concat":
            self.fusion_projection = keras.layers.Dense(
                self.token_dim, activation="gelu", name="fusion_projection"
            )
        else:
            self.element_projection = keras.layers.Dense(
                self.token_dim, activation="gelu", name="element_projection"
            )
            self.fraction_projection = keras.layers.Dense(
                self.token_dim, activation="gelu", name="fraction_projection"
            )
            self.descriptor_projection = keras.layers.Dense(
                self.token_dim, activation="gelu", name="descriptor_projection"
            )
            if self.fusion_strategy == "weighted_sum":
                self.branch_fusion_logits = self.add_weight(
                    name="branch_fusion_logits",
                    shape=(3,),
                    initializer="zeros",
                    trainable=True,
                )
            else:
                self.token_gate = keras.layers.Dense(
                    3,
                    kernel_initializer="zeros",
                    bias_initializer="zeros",
                    name="token_gate",
                )
        self.normalization = keras.layers.LayerNormalization(name="token_normalization")

    def call(self, inputs: tuple[tf.Tensor, tf.Tensor, tf.Tensor]) -> tf.Tensor:
        element_ids, fractions, descriptors = inputs
        embedding = self.embedding(element_ids)
        fraction_features = self.fraction_encoder(fractions)
        if self.fusion_strategy == "concat":
            if self.fusion_projection is None:
                raise RuntimeError("Concat fusion projection was not initialized")
            fused = tf.concat([embedding, fraction_features, descriptors], axis=-1)
            return self.normalization(self.fusion_projection(fused))

        if (
            self.element_projection is None
            or self.fraction_projection is None
            or self.descriptor_projection is None
        ):
            raise RuntimeError("Weighted token fusion branches were not initialized")
        projected = [
            self.element_projection(embedding),
            self.fraction_projection(fraction_features),
            self.descriptor_projection(descriptors),
        ]
        branches = tf.stack(projected, axis=2)
        if self.fusion_strategy == "weighted_sum":
            if self.branch_fusion_logits is None:
                raise RuntimeError("Global branch fusion logits were not initialized")
            weights = tf.nn.softmax(tf.cast(self.branch_fusion_logits, branches.dtype))
            fused = tf.reduce_sum(branches * weights[None, None, :, None], axis=2)
            return self.normalization(fused)

        if self.token_gate is None:
            raise RuntimeError("Per-token fusion gate was not initialized")
        gate_inputs = tf.concat(
            [
                *projected,
                tf.cast(fractions, projected[0].dtype),
            ],
            axis=-1,
        )
        weights = tf.nn.softmax(self.token_gate(gate_inputs), axis=-1)
        if self.gate_balance_weight > 0.0:
            active = tf.cast(element_ids != 0, weights.dtype)
            denominator = tf.maximum(tf.reduce_sum(active), tf.cast(1.0, weights.dtype))
            mean_weights = tf.reduce_sum(weights * active[:, :, None], axis=(0, 1)) / denominator
            uniform_kl = tf.reduce_sum(
                mean_weights * tf.math.log(tf.maximum(3.0 * mean_weights, 1.0e-8))
            )
            uniform_kl = tf.maximum(uniform_kl, tf.cast(0.0, uniform_kl.dtype))
            self.add_loss(tf.cast(self.gate_balance_weight, uniform_kl.dtype) * uniform_kl)
        fused = tf.reduce_sum(branches * weights[:, :, :, None], axis=2)
        return self.normalization(fused)

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "vocabulary_size": self.vocabulary_size,
            "token_dim": self.token_dim,
            "embedding_dim": self.embedding_dim,
            "embedding_trainable": self.embedding_trainable,
            "embedding_initializer": keras.initializers.serialize(self.embedding_initializer),
            "fraction_representation": self.fraction_representation,
            "fraction_feature_dim": self.fraction_feature_dim,
            "fraction_pe_resolution": self.fraction_pe_resolution,
            "fraction_pe_base": self.fraction_pe_base,
            "fraction_log_epsilon": self.fraction_log_epsilon,
            "fusion_strategy": self.fusion_strategy,
            "gate_balance_weight": self.gate_balance_weight,
        }


@keras.utils.register_keras_serializable(package="VIBANN")
class GlobalStateEncoder(keras.layers.Layer):
    """Encode continuous process/test state and embedded categorical conditions."""

    def __init__(
        self,
        categorical_cardinalities: tuple[int, ...],
        categorical_embedding_dim: int,
        hidden_dim: int,
        dropout_rate: float,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.categorical_cardinalities = tuple(int(value) for value in categorical_cardinalities)
        self.categorical_embedding_dim = int(categorical_embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout_rate = float(dropout_rate)
        self.embeddings = [
            keras.layers.Embedding(cardinality, self.categorical_embedding_dim, name=f"categorical_{index}")
            for index, cardinality in enumerate(self.categorical_cardinalities)
        ]
        self.hidden = keras.layers.Dense(self.hidden_dim, activation="gelu", name="hidden")
        self.normalization = keras.layers.LayerNormalization(name="normalization")
        self.dropout = MCDropout(self.dropout_rate, name="dropout")

    def call(
        self,
        inputs: tuple[tf.Tensor, tf.Tensor],
        training: bool | None = None,
    ) -> tf.Tensor:
        numeric, categorical = inputs
        parts = [tf.cast(numeric, tf.float32)]
        for index, embedding in enumerate(self.embeddings):
            parts.append(embedding(categorical[:, index]))
        state = tf.concat(parts, axis=-1)
        state = self.normalization(self.hidden(state))
        return self.dropout(state, training=training)

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "categorical_cardinalities": self.categorical_cardinalities,
            "categorical_embedding_dim": self.categorical_embedding_dim,
            "hidden_dim": self.hidden_dim,
            "dropout_rate": self.dropout_rate,
        }


@keras.utils.register_keras_serializable(package="VIBANN")
class PhysicalEdgeMultiHeadAttention(keras.layers.Layer):
    """Multi-head attention with a learned per-head physical pair bias."""

    def __init__(
        self,
        token_dim: int,
        n_heads: int,
        edge_hidden_dim: int,
        dropout_rate: float,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if token_dim % n_heads:
            raise ValueError("token_dim must be divisible by n_heads.")
        self.token_dim = int(token_dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.token_dim // self.n_heads
        self.edge_hidden_dim = int(edge_hidden_dim)
        self.dropout_rate = float(dropout_rate)
        self.query = keras.layers.Dense(self.token_dim, use_bias=False, name="query")
        self.key = keras.layers.Dense(self.token_dim, use_bias=False, name="key")
        self.value = keras.layers.Dense(self.token_dim, use_bias=False, name="value")
        self.edge_hidden = keras.layers.Dense(self.edge_hidden_dim, activation="gelu", name="edge_hidden")
        self.edge_to_heads = keras.layers.Dense(self.n_heads, use_bias=False, name="edge_to_heads")
        self.attention_dropout = MCDropout(self.dropout_rate, name="attention_dropout")
        self.output_projection = keras.layers.Dense(self.token_dim, name="output_projection")

    def _split_heads(self, tensor: tf.Tensor) -> tf.Tensor:
        batch, tokens = tf.shape(tensor)[0], tf.shape(tensor)[1]
        tensor = tf.reshape(tensor, (batch, tokens, self.n_heads, self.head_dim))
        return tf.transpose(tensor, (0, 2, 1, 3))

    def call(
        self,
        tokens: tf.Tensor,
        edge_features: tf.Tensor,
        token_mask: tf.Tensor,
        training: bool | None = None,
    ) -> tuple[tf.Tensor, tf.Tensor]:
        query = self._split_heads(self.query(tokens))
        key = self._split_heads(self.key(tokens))
        value = self._split_heads(self.value(tokens))
        logits = tf.einsum("bhid,bhjd->bhij", query, key)
        logits /= tf.sqrt(tf.cast(self.head_dim, logits.dtype))
        edge_bias = self.edge_to_heads(self.edge_hidden(edge_features))
        edge_bias = tf.transpose(edge_bias, (0, 3, 1, 2))
        logits += tf.cast(edge_bias, logits.dtype)
        pair_mask = tf.logical_and(token_mask[:, :, None], token_mask[:, None, :])
        logits = tf.where(pair_mask[:, None, :, :], logits, tf.cast(-1.0e9, logits.dtype))
        weights = tf.nn.softmax(logits, axis=-1)
        stochastic_weights = self.attention_dropout(weights, training=training)
        context = tf.einsum("bhij,bhjd->bhid", stochastic_weights, value)
        context = tf.transpose(context, (0, 2, 1, 3))
        context = tf.reshape(context, (tf.shape(tokens)[0], tf.shape(tokens)[1], self.token_dim))
        return self.output_projection(context), weights

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "token_dim": self.token_dim,
            "n_heads": self.n_heads,
            "edge_hidden_dim": self.edge_hidden_dim,
            "dropout_rate": self.dropout_rate,
        }


@keras.utils.register_keras_serializable(package="VIBANN")
class TransformerEncoderBlock(keras.layers.Layer):
    def __init__(
        self,
        token_dim: int,
        n_heads: int,
        ff_dim: int,
        edge_hidden_dim: int,
        dropout_rate: float,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if token_dim % n_heads:
            raise ValueError("token_dim must be divisible by transformer_heads.")
        self.token_dim = int(token_dim)
        self.n_heads = int(n_heads)
        self.ff_dim = int(ff_dim)
        self.edge_hidden_dim = int(edge_hidden_dim)
        self.dropout_rate = float(dropout_rate)
        self.attention = PhysicalEdgeMultiHeadAttention(
            self.token_dim,
            self.n_heads,
            self.edge_hidden_dim,
            self.dropout_rate,
            name="physical_edge_attention",
        )
        self.norm_1 = keras.layers.LayerNormalization(name="norm_1")
        self.ff_1 = keras.layers.Dense(self.ff_dim, activation="gelu", name="ff_1")
        self.ff_2 = keras.layers.Dense(self.token_dim, name="ff_2")
        self.ff_dropout = MCDropout(self.dropout_rate, name="ff_dropout")
        self.norm_2 = keras.layers.LayerNormalization(name="norm_2")

    def call(
        self,
        tokens: tf.Tensor,
        edge_features: tf.Tensor,
        token_mask: tf.Tensor,
        training: bool | None = None,
    ) -> tuple[tf.Tensor, tf.Tensor]:
        attended, attention_weights = self.attention(tokens, edge_features, token_mask, training=training)
        tokens = self.norm_1(tokens + attended)
        feed_forward = self.ff_2(self.ff_1(tokens))
        tokens = self.norm_2(tokens + self.ff_dropout(feed_forward, training=training))
        return tokens * tf.cast(token_mask[:, :, None], tokens.dtype), attention_weights

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "token_dim": self.token_dim,
            "n_heads": self.n_heads,
            "ff_dim": self.ff_dim,
            "edge_hidden_dim": self.edge_hidden_dim,
            "dropout_rate": self.dropout_rate,
        }


@keras.utils.register_keras_serializable(package="VIBANN")
class MaskedAttentionPooling(keras.layers.Layer):
    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.score = keras.layers.Dense(1, name="score")

    def call(self, tokens: tf.Tensor, token_mask: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        logits = tf.squeeze(self.score(tokens), axis=-1)
        minimum = tf.cast(-1.0e9, logits.dtype)
        logits = tf.where(token_mask, logits, minimum)
        weights = tf.nn.softmax(logits, axis=-1)
        pooled = tf.reduce_sum(tokens * weights[:, :, None], axis=1)
        return pooled, weights


def load_mat2vec_embeddings(
    path: str | Path | None,
    elements: tuple[str, ...],
    fallback_dim: int,
    seed: int = 1,
) -> np.ndarray:
    """Load mat2vec vectors from NPZ/CSV/gensim, aligned to the element vocabulary.

    NPZ requires arrays ``elements`` and ``vectors``. CSV requires an ``element``
    column and numerical vector columns. Other suffixes are loaded lazily through
    gensim, so gensim is not required for CSV/NPZ workflows.
    """
    if path is None:
        rng = np.random.default_rng(seed)
        matrix = rng.normal(0.0, 0.02, size=(len(elements) + 1, fallback_dim)).astype(np.float32)
        matrix[0] = 0.0
        return matrix
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"mat2vec embedding file does not exist: {source}")
    if source.suffix.lower() == ".npz":
        payload = np.load(source, allow_pickle=False)
        names = [str(value) for value in payload["elements"]]
        vectors = np.asarray(payload["vectors"], dtype=np.float32)
        lookup = {name: vectors[index] for index, name in enumerate(names)}
    elif source.suffix.lower() == ".csv":
        frame = pd.read_csv(source)
        if "element" not in frame:
            raise ValueError("mat2vec CSV requires an 'element' column.")
        vector_columns = [column for column in frame.columns if column != "element"]
        lookup = {
            str(row["element"]): row[vector_columns].to_numpy(dtype=np.float32)
            for _, row in frame.iterrows()
        }
    else:
        try:
            from gensim.models import KeyedVectors, Word2Vec
        except ImportError as error:
            raise ImportError("Install the 'mat2vec' optional dependency to load a gensim model.") from error
        try:
            keyed = KeyedVectors.load(str(source), mmap="r")
        except Exception:
            keyed = Word2Vec.load(str(source)).wv
        lookup = {element: np.asarray(keyed[element], dtype=np.float32) for element in elements if element in keyed}
    missing = [element for element in elements if element not in lookup]
    if missing:
        raise ValueError(f"mat2vec has no vectors for elements: {missing}")
    dimension = int(np.asarray(lookup[elements[0]]).size)
    matrix = np.zeros((len(elements) + 1, dimension), dtype=np.float32)
    for index, element in enumerate(elements, start=1):
        vector = np.asarray(lookup[element], dtype=np.float32).reshape(-1)
        if vector.size != dimension or not np.isfinite(vector).all():
            raise ValueError(f"Invalid mat2vec vector for {element}.")
        matrix[index] = vector
    return matrix


def set_yield_gradient_block(model: keras.Model, active: bool) -> int:
    """Toggle the UTS head's ``stop_gradient`` on its YS input branch.

    Keep it active while fitting so UTS residuals cannot move the primary YS
    head. Switch it off for differentiable inverse design so that the gradient
    of ``UTS = YS + gap`` contains both terms, matching the forward value.
    Returns the number of heads that were toggled.
    """
    count, stack, visited = 0, list(model.layers), set()
    while stack:
        layer = stack.pop()
        if id(layer) in visited:
            continue
        visited.add(id(layer))
        if isinstance(layer, UltimateStrengthAboveYieldHead):
            layer.block_yield_gradient = bool(active)
            count += 1
        if isinstance(layer, keras.Model):
            stack.extend(layer.layers)
    return count


def set_mc_dropout(model: keras.Model, active: bool) -> int:
    count, stack, visited = 0, list(model.layers), set()
    while stack:
        layer = stack.pop()
        if id(layer) in visited:
            continue
        visited.add(id(layer))
        if isinstance(layer, MCDropout):
            layer.mc_active = bool(active)
            count += 1
        if isinstance(layer, keras.Model):
            stack.extend(layer.layers)
        if isinstance(layer, TransformerEncoderBlock):
            stack.extend([layer.attention, layer.ff_dropout])
        if isinstance(layer, PhysicalEdgeMultiHeadAttention):
            stack.append(layer.attention_dropout)
        if isinstance(layer, GlobalStateEncoder):
            stack.append(layer.dropout)
    return count


def _dense_block(x: tf.Tensor, units: int, dropout: float, prefix: str) -> tf.Tensor:
    x = keras.layers.Dense(units, activation="relu", name=f"{prefix}_dense")(x)
    x = keras.layers.BatchNormalization(name=f"{prefix}_bn")(x)
    return MCDropout(dropout, name=f"{prefix}_dropout")(x)


def build_vibann(
    n_elements: int,
    max_tokens: int,
    descriptor_dim: int,
    edge_dim: int,
    global_numeric_dim: int,
    categorical_cardinalities: tuple[int, ...],
    task_means: dict[str, float],
    task_scales: dict[str, float],
    config: ModelConfig = ModelConfig(),
    embedding_matrix: np.ndarray | None = None,
    primary_task: str = "YS",
    alloy_descriptor_dim: int = 0,
) -> keras.Model:
    """Build a variable-element-token Transformer followed by the VIB."""
    if embedding_matrix is None:
        embedding_matrix = load_mat2vec_embeddings(None, tuple(str(i) for i in range(n_elements)), config.token_dim)
    embedding_matrix = np.asarray(embedding_matrix, dtype=np.float32)
    if embedding_matrix.shape[0] != n_elements + 1:
        raise ValueError("Embedding matrix must include one padding row plus one row per element.")
    initializer = keras.initializers.Constant(embedding_matrix)

    element_ids = keras.Input((max_tokens,), dtype="int32", name="element_ids")
    fractions = keras.Input((max_tokens, 1), dtype="float32", name="fractions")
    descriptors = keras.Input((max_tokens, descriptor_dim), dtype="float32", name="descriptors")
    edge_features = keras.Input((max_tokens, max_tokens, edge_dim), dtype="float32", name="edge_features")
    token_mask = keras.Input((max_tokens,), dtype="bool", name="token_mask")
    global_numeric = keras.Input((global_numeric_dim,), dtype="float32", name="global_numeric")
    global_categorical = keras.Input(
        (len(categorical_cardinalities),), dtype="int32", name="global_categorical"
    )
    load_raw = keras.Input((1,), dtype="float32", name="load_raw")

    global_state = GlobalStateEncoder(
        categorical_cardinalities,
        config.categorical_embedding_dim,
        config.global_hidden_dim,
        config.dropout_rate,
        name="global_state_encoder",
    )((global_numeric, global_categorical))
    if not config.use_process_context:
        global_state = FixedScale(0.0, name="process_context_ablation")(global_state)
    attention_weights = None
    pair_attention_weights: list[tf.Tensor] = []
    if config.composition_encoder == "element_transformer":
        tokens = ElementTokenFusion(
            vocabulary_size=n_elements,
            token_dim=config.token_dim,
            embedding_dim=embedding_matrix.shape[1],
            embedding_trainable=config.element_embedding_trainable,
            embedding_initializer=initializer,
            fraction_representation=config.fraction_representation,
            fraction_feature_dim=config.fraction_feature_dim,
            fraction_pe_resolution=config.fraction_pe_resolution,
            fraction_pe_base=config.fraction_pe_base,
            fraction_log_epsilon=config.fraction_log_epsilon,
            fusion_strategy=config.token_fusion,
            gate_balance_weight=config.token_gate_balance_weight,
            name="element_token_fusion",
        )((element_ids, fractions, descriptors))
        attention_edge_features = edge_features
        if not config.use_physical_edge_bias:
            attention_edge_features = FixedScale(0.0, name="physical_edge_ablation")(edge_features)
        for layer_index in range(config.transformer_layers):
            tokens, layer_attention = TransformerEncoderBlock(
                config.token_dim,
                config.transformer_heads,
                config.transformer_ff_dim,
                config.edge_bias_hidden_dim,
                config.dropout_rate,
                name=f"transformer_{layer_index + 1}",
            )(tokens, attention_edge_features, token_mask)
            pair_attention_weights.append(layer_attention)
        pooled, attention_weights = MaskedAttentionPooling(name="token_pooling")(tokens, token_mask)
    else:
        composition_vector = CompositionVectorizer(
            n_elements, name="composition_vector"
        )((element_ids, fractions))
        pooled = _dense_block(
            composition_vector, config.transformer_ff_dim, config.dropout_rate, "composition_mlp_1"
        )
        pooled = _dense_block(pooled, config.token_dim, config.dropout_rate, "composition_mlp_2")
        pooled = ZeroInputAnchor(name="composition_mlp_ablation_anchor")((
            pooled, descriptors, edge_features, token_mask,
        ))

    def latent_projection(source: tf.Tensor, dimension: int, beta: float, name: str) -> tf.Tensor:
        if config.use_vib:
            return VIBLayer(dimension, beta, name=name)(source)
        return DeterministicLatent(dimension, name=name)(source)

    if config.factorized_latent:
        chemical_latent = latent_projection(
            pooled, config.chemical_latent_dim, config.chemical_beta_initial, "vib_chemical"
        )
        context_latent = latent_projection(
            global_state, config.context_latent_dim, config.context_beta_initial, "vib_context"
        )
        predictor_latent = DisentangledFusion(
            config.disentangle_weight, name="predictor_latent_fusion"
        )((chemical_latent, context_latent))
    else:
        joint_state = keras.layers.Concatenate(name="single_latent_inputs")([pooled, global_state])
        chemical_latent = latent_projection(
            joint_state,
            config.chemical_latent_dim + config.context_latent_dim,
            config.chemical_beta_initial,
            "vib_chemical",
        )
        predictor_latent = keras.layers.Identity(name="predictor_latent_fusion")(chemical_latent)

    # Keep the historical load input serializable for old inference schemas.
    # HEA strength is static, so it is connected only through an exact zero anchor.
    predictor_latent = ZeroInputAnchor(name="legacy_load_anchor")((predictor_latent, load_raw))
    primary_hidden = _dense_block(predictor_latent, 64, config.dropout_rate, "primary_1")
    auxiliary_outputs: dict[str, tf.Tensor] = {}
    if config.primary_uncertainty_mode == "cqr":
        quantile_result = PositiveQuantileHead(
            task_means[primary_task], task_scales[primary_task], config.primary_quantiles,
            name=f"{primary_task}_quantiles",
        )(primary_hidden)
        quantile_outputs = quantile_result[:-1]
        for quantile, output in zip(config.primary_quantiles, quantile_outputs):
            auxiliary_outputs[f"{primary_task}_q{int(round(100 * quantile)):02d}"] = output
        median_index = next(
            index for index, value in enumerate(config.primary_quantiles) if abs(value - 0.50) < 1.0e-8
        )
        upper_index = next(
            index for index, value in enumerate(config.primary_quantiles)
            if abs(value - config.primary_point_upper_quantile) < 1.0e-8
        )
        primary_prediction = PrimaryPointWithinBand(
            median_index, upper_index, name=f"{primary_task}_primary_point"
        )((
            primary_hidden,
            quantile_outputs[median_index],
            quantile_outputs[upper_index],
        ))
    else:
        primary_prediction = PositivePhysicalHead(
            task_means[primary_task], task_scales[primary_task], name=f"{primary_task}_primary_point"
        )(primary_hidden)
        auxiliary_outputs[f"{primary_task}_log_variance"] = keras.layers.Dense(
            1, bias_initializer=keras.initializers.Constant(-1.0),
            name=f"{primary_task}_log_variance",
        )(primary_hidden)

    hardness = PositivePhysicalHead(
        task_means["hardness"], task_scales["hardness"], name="hardness"
    )(predictor_latent)

    glass_probability = keras.layers.Dense(1, activation="sigmoid", name="P_glass")(predictor_latent)
    tg, tx, tl, delta_tx = OrderedThermalHead(task_means, task_scales, name="thermal_order")(
        predictor_latent
    )
    tg = keras.layers.Identity(name="Tg")(tg)
    tx = keras.layers.Identity(name="Tx")(tx)
    tl = keras.layers.Identity(name="Tl")(tl)
    delta_tx = keras.layers.Identity(name="Delta_Tx")(delta_tx)
    dc = PositivePhysicalHead(task_means["Dc"], task_scales["Dc"], name="Dc")(predictor_latent)
    elastic_modulus = PositivePhysicalHead(task_means["E"], task_scales["E"], name="E")(predictor_latent)
    density = PositivePhysicalHead(task_means["rho"], task_scales["rho"], name="rho")(predictor_latent)
    if primary_task == "YS":
        yield_strength = keras.layers.Identity(name="YS")(primary_prediction)
        ultimate_strength = UltimateStrengthAboveYieldHead(
            task_means, task_scales, name="UTS"
        )((predictor_latent, yield_strength))
    else:
        yield_strength, ultimate_strength = OrderedStrengthHead(
            task_means, task_scales, name="ordered_strength"
        )(predictor_latent)
        yield_strength = keras.layers.Identity(name="YS")(yield_strength)
        ultimate_strength = keras.layers.Identity(name="UTS")(ultimate_strength)
    elongation = PositivePhysicalHead(
        task_means["elongation"], task_scales["elongation"], name="elongation"
    )(predictor_latent)
    for task in config.continuous_aleatoric_tasks:
        if task == primary_task:
            continue
        auxiliary_outputs[f"{task}_log_variance"] = keras.layers.Dense(
            1, bias_initializer=keras.initializers.Constant(-1.0), name=f"{task}_log_variance"
        )(predictor_latent)
    decoded = _dense_block(chemical_latent, 128, config.dropout_rate, "decoder_1")
    decoded = _dense_block(decoded, 64, config.dropout_rate, "decoder_2")
    decoder_max = config.decoder_active_elements or config.decoder_max_elements
    if config.decoder_type == "sparse_simplex":
        reconstruction = SparseSimplexDecoder(
            n_elements,
            min_elements=min(config.decoder_min_elements, n_elements),
            max_elements=min(decoder_max, n_elements),
            presence_threshold=config.decoder_presence_threshold,
            sparsity_weight=config.decoder_sparsity_weight,
            temperature=config.decoder_gumbel_temperature,
            name="composition",
        )(decoded)
    else:
        reconstruction = SoftmaxSimplexDecoder(n_elements, name="composition")(decoded)
    outputs: dict[str, tf.Tensor] = {
        "hardness": hardness,
        "P_glass": glass_probability,
        "Tg": tg,
        "Tx": tx,
        "Tl": tl,
        "Delta_Tx": delta_tx,
        "Dc": dc,
        "E": elastic_modulus,
        "rho": density,
        "YS": yield_strength,
        "UTS": ultimate_strength,
        "elongation": elongation,
        "composition": reconstruction,
        **auxiliary_outputs,
    }
    if alloy_descriptor_dim > 0:
        # These dataset-level physics descriptors supervise chemistry only.
        # They are intentionally outputs, not inputs, so inverse-designed
        # compositions do not require unavailable precomputed descriptors.
        outputs["alloy_descriptors"] = keras.layers.Dense(
            alloy_descriptor_dim, name="alloy_descriptors"
        )(chemical_latent)
    model = HeteroscedasticVIBANN(
        inputs={
            "element_ids": element_ids,
            "fractions": fractions,
            "descriptors": descriptors,
            "edge_features": edge_features,
            "token_mask": token_mask,
            "global_numeric": global_numeric,
            "global_categorical": global_categorical,
            "load_raw": load_raw,
        },
        outputs=outputs,
        name="FactorizedHierarchicalVIBANN" if config.factorized_latent else "SingleLatentVIBANN",
    )
    model._vibann_attention_weights = attention_weights
    model._vibann_pair_attention_weights = pair_attention_weights
    model._primary_task = primary_task
    model._primary_uncertainty_mode = config.primary_uncertainty_mode
    model._primary_quantiles = config.primary_quantiles
    model._continuous_aleatoric_tasks = config.continuous_aleatoric_tasks
    model._composition_encoder = config.composition_encoder
    model._use_vib = config.use_vib
    model._factorized_latent = config.factorized_latent
    model._decoder_type = config.decoder_type
    return model


def make_latent_encoder(model: keras.Model) -> keras.Model:
    """Backward-compatible alias for the chemical encoder used in design."""
    return make_chemical_encoder(model)


def _named_model_inputs(model: keras.Model, names: tuple[str, ...]) -> dict[str, tf.Tensor]:
    inputs_by_name = {tensor.name.split(":")[0]: tensor for tensor in model.inputs}
    return {name: inputs_by_name[name] for name in names}


def make_chemical_encoder(model: keras.Model) -> keras.Model:
    try:
        model.get_layer("single_latent_inputs")
    except ValueError:
        pass
    else:
        raise ValueError(
            "Chemical-only encoding is undefined for the single-latent ablation; "
            "inverse design requires model.factorized_latent=true."
        )
    chemistry_names = ("element_ids", "fractions", "descriptors", "edge_features", "token_mask")
    inputs = _named_model_inputs(model, chemistry_names)
    return keras.Model(inputs, model.get_layer("vib_chemical").output, name="chemical_encoder")


def make_context_encoder(model: keras.Model) -> keras.Model:
    try:
        model.get_layer("single_latent_inputs")
    except ValueError:
        pass
    else:
        raise ValueError("A separate context encoder does not exist in the single-latent ablation.")
    context_names = ("global_numeric", "global_categorical")
    inputs = _named_model_inputs(model, context_names)
    return keras.Model(inputs, model.get_layer("vib_context").output, name="context_encoder")


def make_decoder(model: keras.Model) -> keras.Model:
    latent_dim = int(model.get_layer("vib_chemical").latent_dim)
    latent = keras.Input((latent_dim,), name="latent_input")
    x = model.get_layer("decoder_1_dense")(latent)
    x = model.get_layer("decoder_1_bn")(x, training=False)
    x = model.get_layer("decoder_1_dropout")(x, training=False)
    x = model.get_layer("decoder_2_dense")(x)
    x = model.get_layer("decoder_2_bn")(x, training=False)
    x = model.get_layer("decoder_2_dropout")(x, training=False)
    return keras.Model(latent, model.get_layer("composition")(x), name="vibann_decoder")


def make_attention_extractor(model: keras.Model) -> keras.Model:
    try:
        pooling = model.get_layer("token_pooling")
    except ValueError as error:
        raise ValueError("Attention extraction is unavailable for composition_encoder=composition_mlp.") from error
    names = ("element_ids", "fractions", "descriptors", "edge_features", "token_mask")
    return keras.Model(
        _named_model_inputs(model, names), pooling.output[1], name="token_attention"
    )


def make_pair_attention_extractor(model: keras.Model) -> keras.Model:
    """Return per-layer tensors shaped (batch, heads, token_i, token_j)."""
    outputs = []
    index = 1
    while True:
        try:
            outputs.append(model.get_layer(f"transformer_{index}").output[1])
        except ValueError:
            break
        index += 1
    if not outputs:
        raise ValueError("Model contains no Transformer encoder blocks.")
    names = ("element_ids", "fractions", "descriptors", "edge_features", "token_mask")
    return keras.Model(_named_model_inputs(model, names), outputs, name="physical_pair_attention")


CUSTOM_OBJECTS = {
    "MCDropout": MCDropout,
    "FixedScale": FixedScale,
    "VIBLayer": VIBLayer,
    "DeterministicLatent": DeterministicLatent,
    "PositiveQuantileHead": PositiveQuantileHead,
    "PrimaryPointWithinBand": PrimaryPointWithinBand,
    "PositivePhysicalHead": PositivePhysicalHead,
    "OrderedThermalHead": OrderedThermalHead,
    "OrderedStrengthHead": OrderedStrengthHead,
    "UltimateStrengthAboveYieldHead": UltimateStrengthAboveYieldHead,
    "DisentangledFusion": DisentangledFusion,
    "HeteroscedasticVIBANN": HeteroscedasticVIBANN,
    "SparseSimplexDecoder": SparseSimplexDecoder,
    "SoftmaxSimplexDecoder": SoftmaxSimplexDecoder,
    "CompositionVectorizer": CompositionVectorizer,
    "ZeroInputAnchor": ZeroInputAnchor,
    "FractionFeatureEncoder": FractionFeatureEncoder,
    "ElementTokenFusion": ElementTokenFusion,
    "GlobalStateEncoder": GlobalStateEncoder,
    "PhysicalEdgeMultiHeadAttention": PhysicalEdgeMultiHeadAttention,
    "TransformerEncoderBlock": TransformerEncoderBlock,
    "MaskedAttentionPooling": MaskedAttentionPooling,
}
