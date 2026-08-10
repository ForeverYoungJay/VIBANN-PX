"""Model fitting and artifact persistence; no evaluation on the test set."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import random

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .config import ExperimentConfig
from .data import ArrayPartition, PreparedData, partition_model_inputs
from .model import (
    CUSTOM_OBJECTS,
    VIBLayer,
    build_vibann,
    load_mat2vec_embeddings,
    set_mc_dropout,
    set_yield_gradient_block,
)


@dataclass(frozen=True)
class TrainingResult:
    model: keras.Model
    history: dict[str, list[float]]
    seed: int
    best_epoch: int


@dataclass(frozen=True)
class EnsembleTrainingResult:
    members: tuple[TrainingResult, ...]

    @property
    def models(self) -> tuple[keras.Model, ...]:
        return tuple(member.model for member in self.members)


def load_ensemble_models(path: str | Path) -> tuple[keras.Model, ...]:
    """Load a saved ensemble (or a single member directory) without recompiling."""
    root = Path(path)
    manifest = root / "ensemble.json"
    if manifest.is_file():
        entries = json.loads(manifest.read_text(encoding="utf-8"))["members"]
        model_paths = [root / entry["path"] / "model.keras" for entry in entries]
    else:
        model_paths = [root / "model.keras"]
    missing = [str(item) for item in model_paths if not item.is_file()]
    if missing:
        raise FileNotFoundError(f"Saved model files are missing: {missing}")
    return tuple(
        keras.models.load_model(item, custom_objects=CUSTOM_OBJECTS, compile=False) for item in model_paths
    )


@keras.utils.register_keras_serializable(package="VIBANN")
class TailAwarePrimaryLoss(keras.losses.Loss):
    """MSE plus weighted absolute error above a training-only primary-task threshold."""

    def __init__(
        self,
        tail_threshold: float,
        alpha: float = 1.0,
        tail_loss_weight: float = 1.0,
        reduction: str = "sum_over_batch_size",
        name: str = "tail_aware_primary_loss",
    ):
        if not np.isfinite(tail_threshold):
            raise ValueError("tail_threshold must be finite.")
        if not np.isfinite(alpha) or alpha < 0.0:
            raise ValueError("primary_tail_alpha must be non-negative.")
        if not np.isfinite(tail_loss_weight) or tail_loss_weight < 0.0:
            raise ValueError("primary_tail_loss_weight must be non-negative.")
        super().__init__(reduction=reduction, name=name)
        self.tail_threshold = float(tail_threshold)
        self.alpha = float(alpha)
        self.tail_loss_weight = float(tail_loss_weight)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true = tf.cast(y_true, y_pred.dtype)
        error = y_true - y_pred
        tail_weight = 1.0 + tf.cast(self.alpha, y_pred.dtype) * tf.cast(
            y_true > tf.cast(self.tail_threshold, y_pred.dtype), y_pred.dtype
        )
        tail_loss = tail_weight * tf.abs(error)
        combined = tf.square(error) + tf.cast(self.tail_loss_weight, y_pred.dtype) * tail_loss
        return tf.reduce_mean(combined, axis=-1)

    def get_config(self) -> dict[str, object]:
        return {
            **super().get_config(),
            "tail_threshold": self.tail_threshold,
            "alpha": self.alpha,
            "tail_loss_weight": self.tail_loss_weight,
        }


def _tail_threshold_scaled(data: PreparedData, task: str, quantile: float) -> float:
    if not 0.0 < quantile < 1.0:
        raise ValueError("primary_tail_quantile must be strictly between 0 and 1.")
    observed = data.train.task_masks[task].astype(bool)
    scaled = data.train.task_targets[task][observed]
    if scaled.size == 0:
        raise ValueError(f"Tail-aware loss requires observed training {task} labels.")
    return float(np.quantile(scaled, quantile))


class BetaController(keras.callbacks.Callback):
    def __init__(
        self,
        layer_name: str,
        trace_name: str,
        target: float,
        factor: float,
        minimum: float = 1.0e-6,
        maximum: float = 1.0e2,
    ):
        super().__init__()
        self.layer_name = str(layer_name)
        self.trace_name = str(trace_name)
        self.target = float(target)
        self.factor = float(factor)
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.beta_trace: list[float] = []
        self.kl_trace: list[float] = []
        self._epoch_kl_total = 0.0
        self._epoch_kl_batches = 0

    def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
        self._epoch_kl_total = 0.0
        self._epoch_kl_batches = 0

    def on_train_batch_end(self, batch: int, logs: dict | None = None) -> None:
        layer = self.model.get_layer(self.layer_name)
        self._epoch_kl_total += float(layer.kl_per_dim.numpy())
        self._epoch_kl_batches += 1

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        layer = self.model.get_layer(self.layer_name)
        if not isinstance(layer, VIBLayer):
            raise TypeError(f"Model layer named '{self.layer_name}' is not a VIBLayer.")
        kl = self._epoch_kl_total / max(self._epoch_kl_batches, 1)
        beta = float(layer.beta.numpy())
        beta = beta * self.factor if kl > self.target else beta / self.factor
        beta = float(np.clip(beta, self.minimum, self.maximum))
        layer.beta.assign(beta)
        self.beta_trace.append(beta)
        self.kl_trace.append(kl)
        if logs is not None:
            logs[f"{self.trace_name}_beta"] = beta
            logs[f"{self.trace_name}_kl_per_dim"] = kl


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except RuntimeError:
        pass


def _inputs(partition: ArrayPartition) -> dict[str, np.ndarray]:
    return partition_model_inputs(partition)


def _targets(partition: ArrayPartition) -> dict[str, np.ndarray]:
    targets = {task: values[:, None] for task, values in partition.task_targets.items()}
    targets["composition"] = partition.composition
    if partition.alloy_descriptors.shape[1] > 0:
        targets["alloy_descriptors"] = partition.alloy_descriptors
    return targets


def _weights(partition: ArrayPartition) -> dict[str, np.ndarray]:
    weights: dict[str, np.ndarray] = {}
    for task, mask in partition.task_masks.items():
        values = (partition.sample_weight * mask).astype(np.float32)
        # Keras' default reduction divides weighted losses by the batch size,
        # not by the number of observed labels. Rescaling to unit mean over the
        # complete partition prevents sparse tasks from being silently diluted.
        if values.sum() > 0.0:
            values *= len(values) / values.sum()
        weights[task] = values
    weights["composition"] = partition.sample_weight
    if partition.alloy_descriptors.shape[1] > 0:
        weights["alloy_descriptors"] = (
            partition.sample_weight * partition.alloy_descriptor_mask
        ).astype(np.float32)
    return weights


def train_once(data: PreparedData, config: ExperimentConfig, seed: int) -> TrainingResult:
    """Fit one seed using train/validation only.

    Calibration and test partitions are deliberately absent from this function's
    fitting logic, which makes accidental leakage harder.
    """
    set_global_seed(seed)
    keras.backend.clear_session()
    embedding_matrix = load_mat2vec_embeddings(
        config.model.mat2vec_path,
        data.element_vocabulary,
        config.model.token_dim,
        seed,
    )
    model = build_vibann(
        data.n_elements,
        data.max_tokens,
        data.descriptor_dim,
        data.edge_dim,
        data.global_state_schema.numeric_dim,
        data.global_state_schema.categorical_cardinalities,
        data.task_means,
        data.task_scales,
        config.model,
        embedding_matrix,
        primary_task=config.data.primary_task,
        alloy_descriptor_dim=len(data.alloy_descriptor_columns),
    )
    set_mc_dropout(model, False)
    # Fitting keeps the UTS head's YS branch blocked so UTS residuals cannot
    # move the primary head. Only inverse design releases it.
    set_yield_gradient_block(model, True)
    model._primary_task = config.data.primary_task
    model._primary_loss_weight = config.training.task_loss_weights[config.data.primary_task]
    model._task_loss_weights = dict(config.training.task_loss_weights)
    model._quantile_loss_weight = config.training.quantile_loss_weight
    model._primary_uncertainty_mode = config.model.primary_uncertainty_mode
    model._primary_quantiles = config.model.primary_quantiles
    model._continuous_aleatoric_tasks = config.model.continuous_aleatoric_tasks
    model._gfa_consistency_weight = config.training.gfa_consistency_weight
    model._gfa_target_correlation = config.training.gfa_target_correlation
    model._gfa_min_joint_labels = config.training.gfa_min_joint_labels
    primary_task = config.data.primary_task
    if config.training.use_tail_aware_primary_loss:
        primary_loss = TailAwarePrimaryLoss(
            tail_threshold=_tail_threshold_scaled(
                data, primary_task, config.training.primary_tail_quantile
            ),
            alpha=config.training.primary_tail_alpha,
            tail_loss_weight=config.training.primary_tail_loss_weight,
        )
    elif config.model.primary_uncertainty_mode == "cqr":
        primary_loss = keras.losses.MeanAbsoluteError()
    else:
        primary_loss = keras.losses.MeanSquaredError()
    losses = {
        "hardness": keras.losses.MeanSquaredError(),
        "P_glass": keras.losses.BinaryCrossentropy(),
        "Tg": keras.losses.MeanSquaredError(),
        "Tx": keras.losses.MeanSquaredError(),
        "Tl": keras.losses.MeanSquaredError(),
        "Delta_Tx": keras.losses.MeanSquaredError(),
        "Dc": keras.losses.MeanSquaredError(),
        "E": keras.losses.MeanSquaredError(),
        "rho": keras.losses.MeanSquaredError(),
        "YS": keras.losses.MeanSquaredError(),
        "UTS": keras.losses.MeanSquaredError(),
        "elongation": keras.losses.MeanSquaredError(),
        "composition": keras.losses.KLDivergence(),
    }
    # The model retains legacy output heads for artifact compatibility, but the
    # HEA configuration only enumerates trainable HEA tasks. Every unconfigured
    # output is compiled with zero weight instead of remaining a required config key.
    loss_weights = {
        task: float(config.training.task_loss_weights.get(task, 0.0)) for task in losses
    }
    for task in data.task_means:
        if task not in data.active_tasks:
            loss_weights[task] = 0.0
    if data.alloy_descriptor_columns:
        losses["alloy_descriptors"] = keras.losses.MeanSquaredError()
        loss_weights["alloy_descriptors"] = config.training.alloy_descriptor_loss_weight
    losses[primary_task] = primary_loss
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.training.learning_rate),
        loss=losses,
        loss_weights=loss_weights,
    )
    beta_controllers: list[BetaController] = []
    if config.model.use_vib:
        beta_controllers.append(BetaController(
            layer_name="vib_chemical",
            trace_name="chemical" if config.model.factorized_latent else "single",
            target=config.model.chemical_target_kl_per_dim,
            factor=config.model.beta_adjustment_factor,
        ))
        if config.model.factorized_latent:
            beta_controllers.append(BetaController(
                layer_name="vib_context",
                trace_name="context",
                target=config.model.context_target_kl_per_dim,
                factor=config.model.beta_adjustment_factor,
            ))
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=config.training.early_stopping_patience,
        restore_best_weights=True,
    )
    history = model.fit(
        _inputs(data.train),
        _targets(data.train),
        sample_weight=_weights(data.train),
        validation_data=(_inputs(data.validation), _targets(data.validation), _weights(data.validation)),
        epochs=config.training.epochs,
        batch_size=config.training.batch_size,
        callbacks=[*beta_controllers, early_stopping],
        verbose=config.training.verbose,
    )
    serializable_history = {key: [float(v) for v in values] for key, values in history.history.items()}
    for controller in beta_controllers:
        serializable_history[f"{controller.trace_name}_beta"] = controller.beta_trace
        serializable_history[f"{controller.trace_name}_kl_per_dim"] = controller.kl_trace
    val_loss = np.asarray(serializable_history.get("val_loss", [np.inf]))
    return TrainingResult(model, serializable_history, seed, int(np.argmin(val_loss)) + 1)


def train_ensemble(data: PreparedData, config: ExperimentConfig) -> EnsembleTrainingResult:
    """Train the configured ensemble, or one member for MC-dropout inference."""
    seeds = tuple(config.training.seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must be unique.")
    if config.uncertainty.backend == "deep_ensemble" and len(seeds) < 2:
        raise ValueError("Deep ensembles require at least two distinct seeds.")
    if config.uncertainty.backend == "mc_dropout" and len(seeds) != 1:
        raise ValueError("MC-dropout training requires exactly one seed.")
    return EnsembleTrainingResult(tuple(train_once(data, config, seed) for seed in seeds))


def save_training_artifacts(
    result: TrainingResult,
    data: PreparedData,
    config: ExperimentConfig,
    output_dir: str | Path,
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    set_mc_dropout(result.model, False)
    result.model.save(output / "model.keras")
    np.savez(
        output / "scalers.npz",
        load_mean=data.load_scaler.mean_,
        load_scale=data.load_scaler.scale_,
        hardness_mean=data.hardness_mean,
        hardness_scale=data.hardness_scale,
        composition_columns=np.asarray(data.composition_columns),
        element_descriptors=data.element_descriptors,
        element_edge_features=data.element_edge_features,
        descriptor_columns=np.asarray(data.descriptor_columns),
        edge_feature_names=np.asarray(data.edge_feature_names),
        max_tokens=data.max_tokens,
        global_continuous_medians=data.global_state_schema.continuous_medians,
        global_continuous_means=data.global_state_schema.continuous_means,
        global_continuous_scales=data.global_state_schema.continuous_scales,
        task_names=np.asarray(tuple(data.task_means)),
        task_means=np.asarray([data.task_means[name] for name in data.task_means]),
        task_scales=np.asarray([data.task_scales[name] for name in data.task_means]),
        active_tasks=np.asarray(data.active_tasks),
        task_label_counts=np.asarray([data.task_label_counts[name] for name in data.task_means]),
        alloy_descriptor_columns=np.asarray(data.alloy_descriptor_columns),
        alloy_descriptor_means=data.alloy_descriptor_means,
        alloy_descriptor_scales=data.alloy_descriptor_scales,
        load_median=data.load_median,
    )
    np.savez(
        output / "split_indices.npz",
        train=data.train.row_index,
        validation=data.validation.row_index,
        calibration=data.calibration.row_index,
        test=data.test.row_index,
        test_protocol_target=data.test.row_index[data.test.protocol_target.astype(bool)],
    )
    (output / "history.json").write_text(json.dumps(result.history, indent=2), encoding="utf-8")
    (output / "global_state_schema.json").write_text(
        json.dumps(
            {
                "load_column": data.global_state_schema.load_column,
                "numeric_columns": data.global_state_schema.numeric_columns,
                "categorical_columns": data.global_state_schema.categorical_columns,
                "categorical_vocabularies": data.global_state_schema.categorical_vocabularies,
                "numeric_transforms": data.global_state_schema.numeric_transforms,
                "indicator_names": data.global_state_schema.indicator_names,
                "categorical_canonicalizers": data.global_state_schema.categorical_canonicalizers,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    config.save(output / "config.json")
    (output / "run.json").write_text(
        json.dumps({"seed": result.seed, "best_epoch": result.best_epoch}, indent=2), encoding="utf-8"
    )
    return output


def save_ensemble_artifacts(
    result: EnsembleTrainingResult,
    data: PreparedData,
    config: ExperimentConfig,
    output_dir: str | Path,
) -> Path:
    """Persist each independently trained member and an ensemble manifest."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    members = []
    for index, member in enumerate(result.members, start=1):
        member_dir = output / f"member_{index}"
        save_training_artifacts(member, data, config, member_dir)
        members.append({"index": index, "seed": member.seed, "path": member_dir.name})
    (output / "ensemble.json").write_text(
        json.dumps({"member_count": len(members), "members": members}, indent=2), encoding="utf-8"
    )
    config.save(output / "config.json")
    return output
