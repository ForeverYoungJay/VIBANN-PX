"""Latent-density modeling, candidate generation, refinement, and gating."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.mixture import GaussianMixture
from tensorflow import keras

from .config import DesignConfig, UncertaintyConfig
from .data import PreparedData, composition_model_inputs, make_design_global_state, partition_model_inputs
from .model import make_decoder, make_latent_encoder, set_mc_dropout
from .uncertainty import (
    MultitaskCalibration, PredictiveDistribution, UncertaintyCalibration, ensemble_predict, mc_predict,
)


ModelOrEnsemble = keras.Model | list[keras.Model] | tuple[keras.Model, ...]


def _members(model: ModelOrEnsemble) -> tuple[keras.Model, ...]:
    return tuple(model) if isinstance(model, (list, tuple)) else (model,)


def _pareto_front(values: np.ndarray, epsilon: float = 1.0e-9) -> np.ndarray:
    """Incremental nondominated front for maximization objectives."""
    front: list[int] = []
    for index, candidate in enumerate(np.asarray(values, dtype=np.float64)):
        if not np.all(np.isfinite(candidate)):
            continue
        dominated = False
        survivors: list[int] = []
        for incumbent_index in front:
            incumbent = values[incumbent_index]
            if np.all(incumbent >= candidate - epsilon) and np.any(incumbent > candidate + epsilon):
                dominated = True
                break
            if not (np.all(candidate >= incumbent - epsilon) and np.any(candidate > incumbent + epsilon)):
                survivors.append(incumbent_index)
        if not dominated:
            survivors.append(index)
            front = survivors
    mask = np.zeros(len(values), dtype=bool)
    mask[front] = True
    return mask


def rank_multiobjective_table(
    table: pd.DataFrame,
    design: DesignConfig,
    base_feasible: np.ndarray | None = None,
) -> pd.DataFrame:
    """Attach robust utilities, feasibility and the nondominated Pareto front."""
    ranked = table.copy()
    robust_columns = {
        "hardness": "lower_bound_HV", "P_glass": "P_glass_lower_bound",
        "Delta_Tx": "lower_bound_Delta_Tx", "Dc": "lower_bound_Dc",
    }
    objectives = [name for name, weight in design.objective_weights.items() if weight > 0.0]
    missing = [name for name in objectives if robust_columns.get(name) not in ranked]
    if missing and design.require_calibrated_objectives:
        raise ValueError("Missing calibrated robust objectives: " + ", ".join(missing))
    objectives = [name for name in objectives if robust_columns.get(name) in ranked]
    score = np.zeros(len(ranked), dtype=np.float64)
    columns: list[np.ndarray] = []
    for name in objectives:
        values = ranked[robust_columns[name]].to_numpy(dtype=np.float64)
        if design.objective_directions[name] == "minimize":
            values = -values
        finite = values[np.isfinite(values)]
        centre = float(np.median(finite)) if finite.size else 0.0
        scale = float(np.subtract(*np.quantile(finite, [0.75, 0.25]))) if finite.size > 1 else 1.0
        standardized = (values - centre) / max(scale, 1.0e-8)
        ranked[f"robust_utility_{name}"] = standardized
        score += design.objective_weights[name] * standardized
        columns.append(values)
    ranked["multiobjective_score"] = score
    feasible = np.ones(len(ranked), dtype=bool) if base_feasible is None else np.asarray(base_feasible, dtype=bool)
    for name, minimum in design.minimum_constraints.items():
        column = robust_columns.get(name)
        if column not in ranked:
            raise ValueError(f"Constraint '{name}' has no calibrated robust prediction.")
        feasible &= ranked[column].to_numpy(dtype=np.float64) >= float(minimum)
    ranked["feasible"] = feasible
    front_all = np.zeros(len(ranked), dtype=bool)
    if columns and feasible.any():
        front_all[np.flatnonzero(feasible)] = _pareto_front(
            np.column_stack(columns)[feasible], design.pareto_epsilon
        )
    elif not columns:
        front_all = feasible
    ranked["pareto_optimal"] = front_all
    return ranked


def _distribution(
    model: ModelOrEnsemble,
    inputs: dict[str, np.ndarray],
    data: PreparedData,
    passes: int,
    seed: int,
    alpha: float = 0.10,
) -> PredictiveDistribution:
    members = _members(model)
    if len(members) > 1:
        return ensemble_predict(
            members, inputs, data.hardness_mean, data.hardness_scale, alpha=alpha
        )
    return mc_predict(
        members[0], inputs, data.hardness_mean, data.hardness_scale, passes, seed, alpha=alpha
    )


@dataclass(frozen=True)
class DesignThresholds:
    support_log_density: float
    novelty_distance: float
    uncertainty_cap: float
    hardness_lcb_target: float


@dataclass(frozen=True)
class LatentDesignSpace:
    encoder: keras.Model
    decoder: keras.Model
    density: GaussianMixture
    training_latents: np.ndarray
    training_compositions: np.ndarray
    design_global_numeric: np.ndarray
    design_global_categorical: np.ndarray
    design_load_raw: float


@dataclass(frozen=True)
class CandidateResult:
    table: pd.DataFrame
    latent_vectors: np.ndarray
    compositions: np.ndarray
    distribution: PredictiveDistribution
    thresholds: DesignThresholds


def _design_global_state(
    data: PreparedData,
    config: DesignConfig,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    return make_design_global_state(data, config.design_load, config.process_conditions, count)


def _unique_compositions(composition: np.ndarray, decimals: int = 8) -> tuple[np.ndarray, np.ndarray]:
    rounded = np.round(np.asarray(composition, dtype=np.float32), decimals)
    _, index = np.unique(rounded, axis=0, return_index=True)
    index = np.sort(index)
    return np.asarray(composition, dtype=np.float32)[index], index


def build_design_space(
    model: ModelOrEnsemble,
    data: PreparedData,
    config: DesignConfig = DesignConfig(),
) -> LatentDesignSpace:
    """Fit a BIC-selected full-dimensional GMM using training latents only."""
    if data.max_tokens < data.n_elements:
        raise ValueError(
            "Differentiable inverse design requires max_tokens >= the element vocabulary size; "
            "leave data.max_tokens unset or set it accordingly."
        )
    representative = _members(model)[0]
    set_mc_dropout(representative, False)
    encoder = make_latent_encoder(representative)
    decoder = make_decoder(representative)
    global_numeric, global_categorical = _design_global_state(
        data, config, data.train.composition.shape[0]
    )
    unique_compositions, unique_index = _unique_compositions(data.train.composition)
    encoder_inputs = partition_model_inputs(data.train)
    encoder_inputs = {
        key: value[unique_index]
        for key, value in encoder_inputs.items()
        if key in {"element_ids", "fractions", "descriptors", "edge_features", "token_mask"}
    }
    latents = encoder.predict(encoder_inputs, verbose=0).astype(np.float64)
    fitted: list[GaussianMixture] = []
    for components in config.gmm_components:
        if components > latents.shape[0]:
            continue
        density = GaussianMixture(
            n_components=components,
            covariance_type="full",
            reg_covar=1.0e-6,
            n_init=10,
            random_state=config.seed,
        ).fit(latents)
        fitted.append(density)
    if not fitted:
        raise ValueError("No valid GMM component count for the training set.")
    density = min(fitted, key=lambda candidate: candidate.bic(latents))
    return LatentDesignSpace(
        encoder,
        decoder,
        density,
        latents,
        unique_compositions,
        global_numeric[:1],
        global_categorical[:1],
        float(config.design_load),
    )


def _nearest_distances(reference: np.ndarray, query: np.ndarray, exclude_self: bool = False) -> np.ndarray:
    reference = np.asarray(reference, dtype=np.float32)
    query = np.asarray(query, dtype=np.float32)
    distances = np.empty(query.shape[0], dtype=np.float32)
    for start in range(0, query.shape[0], 512):
        batch = query[start : start + 512]
        squared = np.sum((batch[:, None, :] - reference[None, :, :]) ** 2, axis=-1)
        if exclude_self:
            if reference.shape[0] != query.shape[0]:
                raise ValueError("Self-excluding distance requires aligned reference and query arrays.")
            rows = np.arange(batch.shape[0])
            squared[rows, start + rows] = np.inf
        distances[start : start + batch.shape[0]] = np.sqrt(np.min(squared, axis=1))
    return distances


def calibrate_design_thresholds(
    model: ModelOrEnsemble,
    space: LatentDesignSpace,
    data: PreparedData,
    uncertainty_calibration: UncertaintyCalibration,
    design: DesignConfig = DesignConfig(),
    uncertainty: UncertaintyConfig = UncertaintyConfig(),
) -> DesignThresholds:
    """Derive all candidate gates without using the test partition."""
    training_log_density = space.density.score_samples(space.training_latents)
    support = float(np.quantile(training_log_density, design.support_quantile))
    train_spacing = _nearest_distances(
        space.training_compositions, space.training_compositions, exclude_self=True
    )
    novelty = float(np.quantile(train_spacing, design.novelty_quantile))

    calibration_numeric, calibration_categorical = _design_global_state(
        data, design, data.calibration.composition.shape[0]
    )
    calibration_distribution = _distribution(
        model,
        composition_model_inputs(
            data.calibration.composition,
            calibration_numeric,
            calibration_categorical,
            np.full((data.calibration.composition.shape[0], 1), design.design_load, dtype=np.float32),
            data,
        ),
        data,
        uncertainty.calibration_passes,
        design.seed + 50_000,
        uncertainty.alpha,
    )
    sigma_reference = float(
        np.quantile(calibration_distribution.standard_deviation, design.uncertainty_quantile)
    )
    uncertainty_cap = design.uncertainty_multiplier * sigma_reference
    lcb = uncertainty_calibration.lower_bound(calibration_distribution)
    near_peak = calibration_distribution.mean >= np.quantile(
        calibration_distribution.mean, design.peak_mean_quantile
    )
    if near_peak.sum() < 3:
        near_peak = np.ones_like(near_peak, dtype=bool)
    hardness_target = float(np.quantile(lcb[near_peak], design.peak_lcb_quantile))
    return DesignThresholds(support, novelty, uncertainty_cap, hardness_target)


def sample_candidates(
    model: ModelOrEnsemble,
    space: LatentDesignSpace,
    data: PreparedData,
    calibration: UncertaintyCalibration,
    thresholds: DesignThresholds,
    design: DesignConfig = DesignConfig(),
    uncertainty: UncertaintyConfig = UncertaintyConfig(),
    multitask_calibration: MultitaskCalibration | None = None,
) -> CandidateResult:
    """Sample the latent GMM and apply support, novelty, UQ, and LCB gates."""
    latent, _ = space.density.sample(design.proposal_count)
    latent = latent.astype(np.float32)
    set_mc_dropout(space.decoder, False)
    composition = space.decoder.predict(latent, batch_size=512, verbose=0).astype(np.float32)
    # The two-stage decoder returns an exactly sparse simplex during inference.
    if np.any(composition < -1.0e-6) or not np.allclose(composition.sum(axis=1), 1.0, atol=1.0e-5):
        raise RuntimeError("Decoder did not produce simplex-constrained compositions.")
    rounded = np.round(composition, 5)
    _, unique = np.unique(rounded, axis=0, return_index=True)
    unique = np.sort(unique)
    latent, composition = latent[unique], composition[unique]

    design_numeric, design_categorical = _design_global_state(data, design, composition.shape[0])
    candidate_inputs = composition_model_inputs(
        composition,
        design_numeric,
        design_categorical,
        np.full((composition.shape[0], 1), design.design_load, dtype=np.float32),
        data,
    )
    distribution = _distribution(
        model,
        candidate_inputs,
        data,
        uncertainty.evaluation_passes,
        design.seed + 100_000,
        uncertainty.alpha,
    )
    log_density = space.density.score_samples(latent)
    novelty = _nearest_distances(data.train.composition, composition)
    lower_bound = calibration.lower_bound(distribution)
    accepted = (
        (log_density >= thresholds.support_log_density)
        & (novelty >= thresholds.novelty_distance)
        & (distribution.standard_deviation <= thresholds.uncertainty_cap)
        & (lower_bound >= thresholds.hardness_lcb_target)
    )
    table = pd.DataFrame(
        {
            "predicted_HV": distribution.mean,
            "total_sigma_HV": distribution.standard_deviation,
            "lower_bound_HV": lower_bound,
            "latent_log_density": log_density,
            "novelty_distance": novelty,
            "accepted": accepted,
        }
    )
    if distribution.aleatoric_variance is not None:
        table["aleatoric_sigma_HV"] = np.sqrt(distribution.aleatoric_variance)
    if distribution.epistemic_variance is not None:
        table["epistemic_sigma_HV"] = np.sqrt(distribution.epistemic_variance)
    members = _members(model)
    for member in members:
        set_mc_dropout(member, False)
    member_outputs = [member.predict(candidate_inputs, batch_size=512, verbose=0) for member in members]
    for task in ("P_glass", "Tg", "Tx", "Tl", "Delta_Tx", "Dc", "E", "rho"):
        if task not in data.active_tasks:
            table[task] = np.nan
            continue
        member_values = np.asarray(
            [np.asarray(outputs[task], dtype=np.float32).reshape(-1) for outputs in member_outputs]
        )
        values = np.mean(member_values, axis=0)
        epistemic_sigma = np.std(member_values, axis=0)
        sigma = epistemic_sigma
        if task != "P_glass":
            values = values * data.task_scales[task] + data.task_means[task]
            epistemic_sigma = epistemic_sigma * data.task_scales[task]
            variance_name = f"{task}_log_variance"
            if all(variance_name in outputs for outputs in member_outputs):
                aleatoric_variance = np.mean([
                    np.exp(np.clip(np.asarray(outputs[variance_name]).reshape(-1), -12.0, 12.0))
                    * data.task_scales[task] ** 2 for outputs in member_outputs
                ], axis=0)
                sigma = np.sqrt(np.maximum(epistemic_sigma ** 2 + aleatoric_variance, 0.0))
                table[f"{task}_aleatoric_sigma"] = np.sqrt(aleatoric_variance)
            else:
                sigma = epistemic_sigma
            table[f"{task}_epistemic_sigma"] = epistemic_sigma
        table[task] = values
        table[f"{task}_total_sigma"] = sigma
        if task in {"Delta_Tx", "Dc"} and multitask_calibration is not None:
            task_calibration = multitask_calibration.continuous.get(task)
            if task_calibration is not None:
                table[f"lower_bound_{task}"] = task_calibration.lower_bound(values, sigma)
        if task == "P_glass" and multitask_calibration is not None and multitask_calibration.probability:
            probability_calibration = multitask_calibration.probability
            table["P_glass_calibrated"] = probability_calibration.transform(values)
            table["P_glass_lower_bound"] = probability_calibration.lower_bound(values)

    robust_columns: dict[str, str] = {"hardness": "lower_bound_HV"}
    if multitask_calibration is not None:
        robust_columns.update({
            "P_glass": "P_glass_lower_bound", "Delta_Tx": "lower_bound_Delta_Tx", "Dc": "lower_bound_Dc"
        })
    objective_names = [name for name, weight in design.objective_weights.items() if weight > 0.0]
    unavailable: list[str] = []
    if "hardness" in objective_names and calibration.status != "available":
        unavailable.append("hardness")
    if multitask_calibration is not None:
        for name in ("Delta_Tx", "Dc"):
            item = multitask_calibration.continuous.get(name)
            if name in objective_names and (item is None or item.status != "available"):
                unavailable.append(name)
        probability_item = multitask_calibration.probability
        if "P_glass" in objective_names and (
            probability_item is None or probability_item.status != "available"
        ):
            unavailable.append("P_glass")
    if unavailable and design.require_calibrated_objectives:
        raise ValueError(
            "Calibration sample-size gate rejected design objectives: " + ", ".join(sorted(set(unavailable)))
        )
    missing_objectives = [name for name in objective_names if robust_columns.get(name) not in table]
    if missing_objectives and design.require_calibrated_objectives:
        raise ValueError(
            "Calibrated robust values are unavailable for design objectives: " + ", ".join(missing_objectives)
        )
    table = rank_multiobjective_table(table, design, accepted)
    for column_index, column in enumerate(data.composition_columns):
        table[column] = composition[:, column_index]
    table = table.sort_values(
        ["pareto_optimal", "feasible", "multiobjective_score", "latent_log_density"],
        ascending=[False, False, False, False],
    )
    keep = table.index[: design.candidate_count].to_numpy()
    table = table.loc[keep].reset_index(drop=True)
    return CandidateResult(table, latent[keep], composition[keep], PredictiveDistribution(
        samples=distribution.samples[:, keep],
        mean=distribution.mean[keep],
        standard_deviation=distribution.standard_deviation[keep],
        aleatoric_variance=(
            None if distribution.aleatoric_variance is None else distribution.aleatoric_variance[keep]
        ),
        epistemic_variance=(
            None if distribution.epistemic_variance is None else distribution.epistemic_variance[keep]
        ),
        lower_quantile=(
            None if distribution.lower_quantile is None else distribution.lower_quantile[keep]
        ),
        upper_quantile=(
            None if distribution.upper_quantile is None else distribution.upper_quantile[keep]
        ),
    ), thresholds)


def refine_latents(
    model: ModelOrEnsemble,
    space: LatentDesignSpace,
    data: PreparedData,
    initial_latents: np.ndarray,
    steps: int,
    learning_rate: float,
    mc_passes: int = 16,
    lcb_multiplier: float = 1.645,
    seed: int = 1,
    design: DesignConfig | None = None,
    multitask_calibration: MultitaskCalibration | None = None,
    hardness_alpha: float = 0.10,
) -> np.ndarray:
    """Refine latents through decoder -> full model using one consistent simplex.

    This function uses the sparse decoder output directly, avoiding any second
    projection that could change the optimized material before final evaluation.
    """
    latent = tf.Variable(np.asarray(initial_latents, dtype=np.float32))
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    component = space.density.predict(initial_latents)
    means = tf.constant(space.density.means_[component], dtype=tf.float32)
    precision = tf.constant(space.density.precisions_[component], dtype=tf.float32)
    global_numeric_1 = tf.constant(space.design_global_numeric, dtype=tf.float32)
    global_categorical_1 = tf.constant(space.design_global_categorical, dtype=tf.int32)
    element_ids_1d = tf.range(1, data.n_elements + 1, dtype=tf.int32)
    descriptor_2d = tf.constant(data.element_descriptors, dtype=tf.float32)
    edge_features_3d = tf.constant(data.element_edge_features, dtype=tf.float32)
    members = _members(model)
    design = design or DesignConfig()
    for member in members:
        set_mc_dropout(member, len(members) == 1)
    # The representative decoder remains deterministic. For an ensemble, the
    # stochasticity comes from independently fitted members, not MC dropout.
    set_mc_dropout(space.decoder, False)
    try:
        for step in range(steps):
            with tf.GradientTape() as tape:
                composition = space.decoder(latent, training=False)
                batch_size = tf.shape(composition)[0]
                global_numeric = tf.tile(global_numeric_1, (batch_size, 1))
                global_categorical = tf.tile(global_categorical_1, (batch_size, 1))
                load_raw = tf.fill((batch_size, 1), tf.cast(space.design_load_raw, tf.float32))
                element_ids = tf.tile(element_ids_1d[None, :], (batch_size, 1))
                fractions = composition[:, :, None]
                descriptors = tf.tile(descriptor_2d[None, :, :], (batch_size, 1, 1))
                edge_features = tf.tile(edge_features_3d[None, :, :, :], (batch_size, 1, 1, 1))
                token_mask = composition > 0.0
                token_inputs = {
                    "element_ids": element_ids,
                    "fractions": fractions,
                    "descriptors": descriptors,
                    "edge_features": edge_features,
                    "token_mask": token_mask,
                    "global_numeric": global_numeric,
                    "global_categorical": global_categorical,
                    "load_raw": load_raw,
                }
                predictions = []
                aleatoric_variances = []
                outputs_for_objectives: list[dict[str, tf.Tensor]] = []
                prediction_models = members if len(members) > 1 else members * mc_passes
                for pass_index, member in enumerate(prediction_models):
                    if len(members) == 1:
                        tf.keras.utils.set_random_seed(seed + step * mc_passes + pass_index)
                    output = member(token_inputs, training=False)
                    outputs_for_objectives.append(output)
                    scaled = tf.reshape(output["hardness"], (-1,))
                    predictions.append(scaled * data.hardness_scale + data.hardness_mean)
                    if "hardness_log_variance" in output:
                        log_variance = tf.clip_by_value(
                            tf.reshape(output["hardness_log_variance"], (-1,)), -12.0, 12.0
                        )
                        aleatoric_variances.append(tf.exp(log_variance) * data.hardness_scale**2)
                samples = tf.stack(predictions)
                mean = tf.reduce_mean(samples, axis=0)
                epistemic_variance = tf.math.reduce_variance(samples, axis=0)
                if aleatoric_variances:
                    aleatoric_variance = tf.reduce_mean(tf.stack(aleatoric_variances), axis=0)
                    sigma = tf.sqrt(tf.maximum(aleatoric_variance + epistemic_variance, 0.0))
                else:
                    sigma = tf.sqrt(tf.maximum(epistemic_variance, 0.0))
                if "hardness_log_variance" in outputs_for_objectives[0]:
                    hardness_robust = mean - lcb_multiplier * sigma
                else:
                    lower_name = f"hardness_q{int(round(50 * hardness_alpha)):02d}"
                    hardness_robust = tf.reduce_mean(tf.stack([
                        tf.reshape(output[lower_name], (-1,)) * data.hardness_scale
                        + data.hardness_mean for output in outputs_for_objectives
                    ]), axis=0)

                utilities: list[tf.Tensor] = []
                for task, weight in design.objective_weights.items():
                    if weight <= 0.0:
                        continue
                    if task == "hardness":
                        robust = hardness_robust / max(data.hardness_scale, 1.0e-8)
                    elif task == "P_glass":
                        robust = tf.reduce_mean(tf.stack([
                            tf.reshape(output["P_glass"], (-1,)) for output in outputs_for_objectives
                        ]), axis=0)
                    elif task in {"Delta_Tx", "Dc"}:
                        task_samples = tf.stack([
                            tf.reshape(output[task], (-1,)) for output in outputs_for_objectives
                        ])
                        task_mean = tf.reduce_mean(task_samples, axis=0)
                        task_epistemic = tf.math.reduce_variance(task_samples, axis=0)
                        variance_name = f"{task}_log_variance"
                        if variance_name in outputs_for_objectives[0]:
                            task_aleatoric = tf.reduce_mean(tf.stack([
                                tf.exp(tf.clip_by_value(tf.reshape(output[variance_name], (-1,)), -12.0, 12.0))
                                for output in outputs_for_objectives
                            ]), axis=0)
                        else:
                            task_aleatoric = tf.zeros_like(task_epistemic)
                        multiplier = 0.0
                        if multitask_calibration is not None and task in multitask_calibration.continuous:
                            item = multitask_calibration.continuous[task]
                            if item.status == "available":
                                multiplier = item.residual_quantile
                        robust = task_mean - tf.cast(multiplier, task_mean.dtype) * tf.sqrt(
                            tf.maximum(task_epistemic + task_aleatoric, 0.0)
                        )
                    else:
                        continue
                    direction = 1.0 if design.objective_directions[task] == "maximize" else -1.0
                    utilities.append(tf.cast(weight * direction, robust.dtype) * robust)
                multiobjective_utility = tf.add_n(utilities) if utilities else hardness_robust
                delta = latent - means
                mahalanobis = tf.einsum("bi,bij,bj->b", delta, precision, delta)
                objective = -tf.reduce_mean(multiobjective_utility) + 0.01 * tf.reduce_mean(mahalanobis)
            gradient = tape.gradient(objective, latent)
            if gradient is None:
                raise RuntimeError("Latent refinement gradient is disconnected.")
            optimizer.apply_gradients([(tf.clip_by_norm(gradient, 5.0), latent)])
    finally:
        for member in members:
            set_mc_dropout(member, False)
    return latent.numpy().astype(np.float32)


def evaluate_compositions(
    model: ModelOrEnsemble,
    compositions: np.ndarray,
    data: PreparedData,
    calibration: UncertaintyCalibration,
    design: DesignConfig = DesignConfig(),
    uncertainty: UncertaintyConfig = UncertaintyConfig(),
    multitask_calibration: MultitaskCalibration | None = None,
) -> tuple[pd.DataFrame, PredictiveDistribution]:
    """Evaluate arbitrary simplex compositions under the configured design state."""
    composition = np.asarray(compositions, dtype=np.float32)
    numeric, categorical = _design_global_state(data, design, composition.shape[0])
    inputs = composition_model_inputs(
        composition,
        numeric,
        categorical,
        np.full((composition.shape[0], 1), design.design_load, dtype=np.float32),
        data,
    )
    distribution = _distribution(
        model, inputs, data, uncertainty.evaluation_passes, design.seed + 900_000, uncertainty.alpha
    )
    table = pd.DataFrame(
        {
            "predicted_HV": distribution.mean,
            "total_sigma_HV": distribution.standard_deviation,
            "lower_bound_HV": calibration.lower_bound(distribution),
        }
    )
    members = _members(model)
    outputs = [member.predict(inputs, batch_size=512, verbose=0) for member in members]
    for task in ("P_glass", "Tg", "Tx", "Tl", "Delta_Tx", "Dc", "E", "rho"):
        if task not in data.active_tasks:
            table[task] = np.nan
            continue
        member_values = np.asarray([np.asarray(item[task]).reshape(-1) for item in outputs])
        values = np.mean(member_values, axis=0)
        epistemic_sigma = np.std(member_values, axis=0)
        sigma = epistemic_sigma
        if task != "P_glass":
            values = values * data.task_scales[task] + data.task_means[task]
            epistemic_sigma *= data.task_scales[task]
            variance_name = f"{task}_log_variance"
            if all(variance_name in item for item in outputs):
                aleatoric = np.mean([
                    np.exp(np.clip(np.asarray(item[variance_name]).reshape(-1), -12.0, 12.0))
                    * data.task_scales[task] ** 2 for item in outputs
                ], axis=0)
                sigma = np.sqrt(np.maximum(epistemic_sigma ** 2 + aleatoric, 0.0))
                table[f"{task}_aleatoric_sigma"] = np.sqrt(aleatoric)
            else:
                sigma = epistemic_sigma
            table[f"{task}_epistemic_sigma"] = epistemic_sigma
        table[task] = values
        table[f"{task}_total_sigma"] = sigma
        if multitask_calibration is not None and task in multitask_calibration.continuous:
            table[f"lower_bound_{task}"] = multitask_calibration.continuous[task].lower_bound(values, sigma)
        if task == "P_glass" and multitask_calibration is not None and multitask_calibration.probability:
            table["P_glass_calibrated"] = multitask_calibration.probability.transform(values)
            table["P_glass_lower_bound"] = multitask_calibration.probability.lower_bound(values)
    for index, column in enumerate(data.composition_columns):
        table[column] = composition[:, index]
    return table, distribution
