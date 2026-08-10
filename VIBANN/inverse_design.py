"""Latent-density modeling, candidate generation, refinement, and gating."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.mixture import GaussianMixture
from tensorflow import keras

from .config import DesignConfig, SUPERVISED_TASKS, UncertaintyConfig
from .data import PreparedData, composition_model_inputs, make_design_global_state, partition_model_inputs
from .model import (
    make_decoder,
    make_latent_encoder,
    set_design_element_range,
    set_mc_dropout,
    set_yield_gradient_block,
)
from .uncertainty import (
    MultitaskCalibration, PredictiveDistribution, UncertaintyCalibration, ensemble_predict, mc_predict,
    predict_output_samples,
)


ModelOrEnsemble = keras.Model | list[keras.Model] | tuple[keras.Model, ...]


def _members(model: ModelOrEnsemble) -> tuple[keras.Model, ...]:
    return tuple(model) if isinstance(model, (list, tuple)) else (model,)


def _pareto_front(values: np.ndarray, epsilon: float = 1.0e-9) -> np.ndarray:
    """Presorted, vectorized skyline for maximization objectives."""
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("Pareto values must be a two-dimensional matrix.")
    # Descending lexicographic order makes strong candidates enter the skyline
    # early; dominance comparisons against the usually small front are vectorized.
    order = np.lexsort(tuple(-matrix[:, column] for column in reversed(range(matrix.shape[1]))))
    front_indices = np.empty(0, dtype=np.int64)
    front_values = np.empty((0, matrix.shape[1]), dtype=np.float64)
    for index in order:
        candidate = matrix[index]
        if not np.all(np.isfinite(candidate)):
            continue
        if front_values.size:
            dominated = np.all(front_values >= candidate - epsilon, axis=1) & np.any(
                front_values > candidate + epsilon, axis=1
            )
            if dominated.any():
                continue
            candidate_dominates = np.all(candidate >= front_values - epsilon, axis=1) & np.any(
                candidate > front_values + epsilon, axis=1
            )
            front_values = front_values[~candidate_dominates]
            front_indices = front_indices[~candidate_dominates]
        front_values = np.vstack([front_values, candidate])
        front_indices = np.append(front_indices, index)
    mask = np.zeros(len(matrix), dtype=bool)
    mask[front_indices] = True
    return mask


def robust_column_name(task: str, direction: str) -> str:
    """Name of the conservative bound for an objective in a given direction.

    A maximized property is judged by its lower confidence bound and a
    minimized property by its upper confidence bound. Negating a lower bound
    for a minimized property would reward optimistic candidates instead of
    conservative ones.
    """
    if direction not in {"maximize", "minimize"}:
        raise ValueError(f"Unknown objective direction '{direction}'.")
    return f"{'lower' if direction == 'maximize' else 'upper'}_bound_{task}"


def design_robust_columns(design: DesignConfig) -> dict[str, str]:
    """Robust column for every task the design stage reads.

    A task can enter as an objective, as a floor in ``minimum_constraints``, or
    as both. A constraint-only task still needs a conservative bound, and a
    floor is satisfied conservatively by the lower bound, so it is treated as a
    maximize-direction quantity even though it carries no objective weight.
    """
    columns = {
        name: robust_column_name(name, direction)
        for name, direction in design.objective_directions.items()
    }
    for name in design.minimum_constraints:
        columns.setdefault(name, robust_column_name(name, "maximize"))
    return columns


def rank_multiobjective_table(
    table: pd.DataFrame,
    design: DesignConfig,
    base_feasible: np.ndarray | None = None,
) -> pd.DataFrame:
    """Attach robust utilities, feasibility and the nondominated Pareto front."""
    ranked = table.copy()
    robust_columns = design_robust_columns(design)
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
            # The upper bound is already conservative; flip the sign so every
            # column is "larger is better" for the shared dominance test.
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
    expand_cqr_with_epistemic: bool = True,
) -> PredictiveDistribution:
    members = _members(model)
    if len(members) > 1:
        return ensemble_predict(
            members, inputs, data.task_means[data.primary_task], data.task_scales[data.primary_task],
            alpha=alpha, expand_cqr_with_epistemic=expand_cqr_with_epistemic,
            task=data.primary_task,
        )
    return mc_predict(
        members[0], inputs, data.task_means[data.primary_task], data.task_scales[data.primary_task],
        passes, seed, alpha=alpha,
        expand_cqr_with_epistemic=expand_cqr_with_epistemic,
        task=data.primary_task,
    )


@dataclass(frozen=True)
class DesignThresholds:
    support_log_density: float
    novelty_distance: float
    uncertainty_cap: float
    primary_lcb_target: float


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
    generation_metrics: dict[str, float | int]
    quality_metrics: dict[str, object]


def _hypervolume(points: np.ndarray, reference: np.ndarray) -> float:
    """Exact recursive hypervolume for maximization in the small objective space."""
    values = np.asarray(points, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if values.ndim != 2 or ref.shape != (values.shape[1],):
        raise ValueError("Hypervolume points/reference dimensions do not match.")
    values = values[np.all(values > ref[None, :], axis=1)]
    if not len(values):
        return 0.0
    values = values[_pareto_front(values)]
    if values.shape[1] == 1:
        return float(max(0.0, values[:, 0].max() - ref[0]))
    boundaries = np.unique(np.concatenate(([ref[0]], values[:, 0])))
    volume = 0.0
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        active = values[values[:, 0] >= right, 1:]
        if len(active):
            volume += (right - left) * _hypervolume(active, ref[1:])
    return float(volume)


def _generation_quality_summary(
    proposal_count: int,
    valid: np.ndarray,
    unique_count: int,
    accepted_unique: np.ndarray,
    novelty: np.ndarray,
    novelty_threshold: float,
    selected_count: int,
) -> dict[str, float | int]:
    """Compute auditable generation rates from aligned candidate masks."""
    valid_mask = np.asarray(valid, dtype=bool).reshape(-1)
    accepted_mask = np.asarray(accepted_unique, dtype=bool).reshape(-1)
    novelty_values = np.asarray(novelty, dtype=np.float64).reshape(-1)
    if proposal_count <= 0 or valid_mask.size != proposal_count:
        raise ValueError("Generation validity mask must match a positive proposal count.")
    if accepted_mask.size != unique_count or novelty_values.size != unique_count:
        raise ValueError("Accepted and novelty arrays must match the unique candidate count.")
    if unique_count <= 0:
        raise ValueError("Generation metrics require at least one unique candidate.")
    return {
        "proposal_count": int(proposal_count),
        "valid_count": int(valid_mask.sum()),
        "validity_rate": float(valid_mask.mean()),
        "unique_count": int(unique_count),
        "uniqueness_rate": float(unique_count / proposal_count),
        "accepted_unique_count": int(accepted_mask.sum()),
        "accepted_unique_rate": float(accepted_mask.mean()),
        "mean_novelty_distance_unique_pool": float(novelty_values.mean()),
        "median_novelty_distance_unique_pool": float(np.median(novelty_values)),
        "minimum_novelty_distance_unique_pool": float(novelty_values.min()),
        "maximum_novelty_distance_unique_pool": float(novelty_values.max()),
        "novelty_gate_pass_rate": float(np.mean(novelty_values >= novelty_threshold)),
        "selected_count": int(selected_count),
    }


def design_quality_metrics(
    table: pd.DataFrame,
    compositions: np.ndarray,
    data: PreparedData,
    design: DesignConfig,
    generation_metrics: dict[str, float | int] | None = None,
) -> dict[str, object]:
    """Summarize Pareto quality and generated-composition quality."""
    objectives = [name for name, weight in design.objective_weights.items() if weight > 0.0]
    front_mask = table["pareto_optimal"].to_numpy(dtype=bool)
    utilities: list[np.ndarray] = []
    references: list[float] = []
    reference_physical: dict[str, float] = {}
    for task in objectives:
        direction = design.objective_directions[task]
        sign = 1.0 if direction == "maximize" else -1.0
        robust = table[robust_column_name(task, direction)].to_numpy(dtype=np.float64)
        utilities.append(sign * (robust - data.task_means[task]) / data.task_scales[task])
        observed = data.train.task_targets[task][data.train.task_masks[task].astype(bool)]
        observed_utility = sign * np.asarray(observed, dtype=np.float64)
        span = float(np.ptp(observed_utility)) if observed_utility.size > 1 else 1.0
        reference = float(observed_utility.min() - 0.05 * max(span, 1.0))
        references.append(reference)
        reference_physical[task] = float(
            (reference / sign) * data.task_scales[task] + data.task_means[task]
        )
    objective_matrix = np.column_stack(utilities) if utilities else np.empty((len(table), 0))
    front = objective_matrix[front_mask]
    if len(front) > 1:
        distances = np.sqrt(np.sum((front[:, None, :] - front[None, :, :]) ** 2, axis=-1))
        np.fill_diagonal(distances, np.inf)
        nearest = distances.min(axis=1)
        pairwise = distances[np.triu_indices(len(front), 1)]
        uniformity_cv = float(nearest.std() / max(nearest.mean(), 1.0e-12))
        mean_pairwise = float(pairwise.mean())
    else:
        uniformity_cv = mean_pairwise = float("nan")
    # A hypervolume of exactly zero is a legitimate outcome when the reference
    # point dominates the whole front, but on its own it is indistinguishable
    # from a broken computation and it makes every such ablation tie at 0. The
    # contributing-point count and the per-objective shortfall say which it is.
    reference_array = np.asarray(references, dtype=np.float64)
    if len(front) and reference_array.size:
        beats_reference = np.all(front > reference_array[None, :], axis=1)
        shortfall = {
            task: float(np.max(reference_array[index] - front[:, index]))
            for index, task in enumerate(objectives)
            if np.any(front[:, index] <= reference_array[index])
        }
    else:
        beats_reference = np.zeros(len(front), dtype=bool)
        shortfall = {}
    metrics: dict[str, object] = {
        "pareto_front_size": int(front_mask.sum()),
        "pareto_hypervolume_standardized": (
            _hypervolume(front, reference_array) if objectives else float("nan")
        ),
        "hypervolume_reference_physical": reference_physical,
        "pareto_points_contributing_to_hypervolume": int(beats_reference.sum()),
        "hypervolume_is_degenerate": bool(len(front) and not beats_reference.any()),
        "hypervolume_shortfall_standardized": shortfall,
        "pareto_nearest_neighbor_cv": uniformity_cv,
        "pareto_mean_pairwise_distance_standardized": mean_pairwise,
    }
    if generation_metrics is not None:
        metrics["generation"] = generation_metrics
    composition = np.asarray(compositions, dtype=np.float64)
    if len(composition) > 1:
        distances = np.sqrt(np.sum(
            (composition[:, None, :] - composition[None, :, :]) ** 2, axis=-1
        ))
        metrics["composition_diversity_mean_pairwise"] = float(
            distances[np.triu_indices(len(composition), 1)].mean()
        )
    else:
        metrics["composition_diversity_mean_pairwise"] = float("nan")
    return metrics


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


def limit_compositions_to_token_budget(
    composition: np.ndarray, max_tokens: int
) -> np.ndarray:
    """Keep the largest fractions and renormalize dense decoder ablations."""
    values = np.asarray(composition, dtype=np.float32)
    if max_tokens >= values.shape[1]:
        return values
    keep = np.argpartition(values, -max_tokens, axis=1)[:, -max_tokens:]
    limited = np.zeros_like(values)
    rows = np.arange(values.shape[0])[:, None]
    limited[rows, keep] = values[rows, keep]
    return limited / np.maximum(limited.sum(axis=1, keepdims=True), 1.0e-12)


def build_design_space(
    model: ModelOrEnsemble,
    data: PreparedData,
    config: DesignConfig = DesignConfig(),
) -> LatentDesignSpace:
    """Fit a BIC-selected full-dimensional GMM using training latents only."""
    representative = _members(model)[0]
    set_mc_dropout(representative, False)
    encoder = make_latent_encoder(representative)
    decoder = make_decoder(representative)
    # Generation is narrowed to the configured design range. The decoder keeps
    # its wider trained reconstruction range, which is what lets it represent
    # the widest alloys in the data; only candidate cardinality is restricted.
    set_design_element_range(
        decoder, config.design_min_elements, config.design_max_elements
    )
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
        uncertainty.expand_cqr_with_epistemic,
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
    primary_target = float(np.quantile(lcb[near_peak], design.peak_lcb_quantile))
    return DesignThresholds(support, novelty, uncertainty_cap, primary_target)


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
    composition = limit_compositions_to_token_budget(composition, data.max_tokens)
    # Both decoder ablations return a valid simplex; sparse mode additionally
    # has exact zeros while the softmax baseline remains dense.
    if np.any(composition < -1.0e-6) or not np.allclose(composition.sum(axis=1), 1.0, atol=1.0e-5):
        raise RuntimeError("Decoder did not produce simplex-constrained compositions.")
    proposal_total = int(composition.shape[0])
    decoder_layer = space.decoder.get_layer("composition")
    # Validity is judged against the design range that generation actually used,
    # not against the wider range the decoder was trained to reconstruct.
    minimum_elements = int(getattr(decoder_layer, "active_min_elements", 1))
    maximum_elements = int(
        getattr(decoder_layer, "active_max_elements", data.n_elements)
    )
    active_counts = np.count_nonzero(composition > 1.0e-8, axis=1)
    valid = (
        (composition >= -1.0e-8).all(axis=1)
        & np.isclose(composition.sum(axis=1), 1.0, atol=1.0e-5)
        & (active_counts >= minimum_elements)
        & (active_counts <= maximum_elements)
    )
    rounded = np.round(composition, 5)
    _, unique = np.unique(rounded, axis=0, return_index=True)
    unique = np.sort(unique)
    latent, composition = latent[unique], composition[unique]
    unique_count = int(len(unique))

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
        uncertainty.expand_cqr_with_epistemic,
    )
    log_density = space.density.score_samples(latent)
    novelty = _nearest_distances(data.train.composition, composition)
    lower_bound = calibration.lower_bound(distribution)
    primary = data.primary_task
    accepted = (
        (log_density >= thresholds.support_log_density)
        & (novelty >= thresholds.novelty_distance)
        & (distribution.standard_deviation <= thresholds.uncertainty_cap)
        & (lower_bound >= thresholds.primary_lcb_target)
    )
    table = pd.DataFrame(
        {
            f"predicted_{primary}": distribution.mean,
            f"lower_bound_{primary}": lower_bound,
            f"upper_bound_{primary}": calibration.upper_bound(distribution),
            "latent_log_density": log_density,
            "novelty_distance": novelty,
            "accepted": accepted,
        }
    )
    table[f"{distribution.uncertainty_kind}_sigma_{primary}"] = distribution.standard_deviation
    if distribution.aleatoric_variance is not None:
        table[f"aleatoric_sigma_{primary}"] = np.sqrt(distribution.aleatoric_variance)
    if distribution.epistemic_variance is not None:
        table[f"epistemic_sigma_{primary}"] = np.sqrt(distribution.epistemic_variance)
    member_outputs = predict_output_samples(
        _members(model),
        candidate_inputs,
        uncertainty.evaluation_passes,
        design.seed + 200_000,
    )
    for task in SUPERVISED_TASKS:
        if task == primary:
            continue
        if task not in data.active_tasks:
            table[task] = np.nan
            continue
        member_values = np.asarray(
            [np.asarray(outputs[task], dtype=np.float32).reshape(-1) for outputs in member_outputs]
        )
        values = np.mean(member_values, axis=0)
        epistemic_sigma = np.std(member_values, axis=0)
        sigma = epistemic_sigma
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
        if task in {"UTS", "elongation"} and multitask_calibration is not None:
            task_calibration = multitask_calibration.continuous.get(task)
            if task_calibration is not None:
                table[f"lower_bound_{task}"] = task_calibration.lower_bound(values, sigma)
                table[f"upper_bound_{task}"] = task_calibration.upper_bound(values, sigma)

    robust_columns = design_robust_columns(design)
    objective_names = [name for name, weight in design.objective_weights.items() if weight > 0.0]
    # A constraint is as load-bearing as an objective: an uncalibrated floor
    # would silently admit infeasible candidates, so both are gated together.
    required_names = sorted(set(objective_names).union(design.minimum_constraints))
    unavailable: list[str] = []
    if primary in required_names and calibration.status != "available":
        unavailable.append(primary)
    if multitask_calibration is not None:
        for name in ("UTS", "elongation"):
            item = multitask_calibration.continuous.get(name)
            if name in required_names and (item is None or item.status != "available"):
                unavailable.append(name)
    if unavailable and design.require_calibrated_objectives:
        message = (
            "Calibration sample-size gate rejected design objectives/constraints: "
            + ", ".join(sorted(set(unavailable)))
        )
        raise ValueError(message)
    missing_objectives = [name for name in required_names if robust_columns.get(name) not in table]
    if missing_objectives and design.require_calibrated_objectives:
        raise ValueError(
            "Calibrated robust values are unavailable for design objectives/constraints: "
            + ", ".join(missing_objectives)
        )
    table = rank_multiobjective_table(table, design, accepted)
    for column_index, column in enumerate(data.composition_columns):
        table[column] = composition[:, column_index]
    table = table.sort_values(
        ["pareto_optimal", "feasible", "multiobjective_score", "latent_log_density"],
        ascending=[False, False, False, False],
    )
    generation_metrics = _generation_quality_summary(
        proposal_total,
        valid,
        unique_count,
        accepted,
        novelty,
        thresholds.novelty_distance,
        min(design.candidate_count, len(table)),
    )
    quality_metrics = design_quality_metrics(
        table, composition, data, design, generation_metrics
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
        quantile_levels=distribution.quantile_levels,
        quantile_values=(
            None if distribution.quantile_values is None else distribution.quantile_values[:, keep]
        ),
        uncertainty_kind=distribution.uncertainty_kind,
    ), thresholds, generation_metrics, quality_metrics)


def refine_latents(
    model: ModelOrEnsemble,
    space: LatentDesignSpace,
    data: PreparedData,
    initial_latents: np.ndarray,
    steps: int,
    learning_rate: float,
    mc_passes: int = 16,
    seed: int = 1,
    design: DesignConfig | None = None,
    multitask_calibration: MultitaskCalibration | None = None,
    primary_task: str = "YS",
    primary_alpha: float = 0.10,
    primary_calibration: UncertaintyCalibration | None = None,
    expand_cqr_with_epistemic: bool = True,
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
    descriptor_2d = tf.constant(data.element_descriptors, dtype=tf.float32)
    edge_features_3d = tf.constant(data.element_edge_features, dtype=tf.float32)
    members = _members(model)
    design = design or DesignConfig()
    objective_names = [name for name, weight in design.objective_weights.items() if weight > 0.0]
    required_tasks = set(objective_names).union(design.minimum_constraints)
    if primary_task != data.primary_task:
        raise ValueError(
            f"Refinement primary_task={primary_task!r} does not match prepared data "
            f"primary_task={data.primary_task!r}."
        )
    if primary_task in required_tasks and (
        primary_calibration is None or primary_calibration.status != "available"
    ):
        raise ValueError(f"Differentiable design requires available {primary_task} calibration.")
    auxiliary_required = required_tasks.difference({primary_task})
    for task in auxiliary_required:
        item = None if multitask_calibration is None else multitask_calibration.continuous.get(task)
        if item is None or item.status != "available":
            raise ValueError(f"Differentiable design requires available {task} calibration.")
    configured_weights = np.asarray([design.objective_weights[name] for name in objective_names], dtype=np.float32)
    configured_weights /= configured_weights.sum()
    rng = np.random.default_rng(seed)
    if design.refinement_scalarization == "random_chebyshev":
        concentration = configured_weights * design.chebyshev_concentration + 0.10
        refinement_weights = rng.dirichlet(concentration, size=len(initial_latents)).astype(np.float32)
    else:
        refinement_weights = np.tile(configured_weights, (len(initial_latents), 1))
    refinement_weights_tf = tf.constant(refinement_weights, dtype=tf.float32)
    best_latent = tf.Variable(np.asarray(initial_latents, dtype=np.float32), trainable=False)
    best_score = tf.Variable(np.full(len(initial_latents), -np.inf, dtype=np.float32), trainable=False)
    ideal_point: tf.Tensor | None = None
    for member in members:
        set_mc_dropout(member, len(members) == 1)
        # UTS = YS + gap. The training-time block on the YS branch would make the
        # optimizer follow a gradient that omits YS while the forward value still
        # contains it, so design must see the complete path.
        set_yield_gradient_block(member, False)
    # The representative decoder remains deterministic. For an ensemble, the
    # stochasticity comes from independently fitted members, not MC dropout.
    set_mc_dropout(space.decoder, False)
    try:
        for step in range(steps):
            latent_snapshot = tf.identity(latent)
            with tf.GradientTape() as tape:
                composition = space.decoder(latent, training=False)
                batch_size = tf.shape(composition)[0]
                global_numeric = tf.tile(global_numeric_1, (batch_size, 1))
                global_categorical = tf.tile(global_categorical_1, (batch_size, 1))
                load_raw = tf.fill((batch_size, 1), tf.cast(space.design_load_raw, tf.float32))
                # The model was trained with at most max_tokens. Keep the same
                # contract during differentiable design while retaining gradients
                # through the selected fractions.
                top = tf.math.top_k(composition, k=data.max_tokens, sorted=True)
                element_index = top.indices
                element_ids = element_index + 1
                fractions_2d = top.values / tf.maximum(
                    tf.reduce_sum(top.values, axis=1, keepdims=True), 1.0e-12
                )
                fractions = fractions_2d[:, :, None]
                descriptors = tf.gather(descriptor_2d, element_index)
                width = data.max_tokens
                left = tf.tile(element_index[:, :, None], (1, 1, width))
                right = tf.tile(element_index[:, None, :], (1, width, 1))
                edge_features = tf.gather_nd(edge_features_3d, tf.stack((left, right), axis=-1))
                pair_mass = 4.0 * fractions_2d[:, :, None] * fractions_2d[:, None, :]
                pair_mass *= 1.0 - tf.eye(
                    width, batch_shape=tf.reshape(batch_size, (1,)), dtype=tf.float32
                )
                edge_features = tf.concat(
                    [
                        edge_features[..., :5],
                        edge_features[..., 5:6] * pair_mass[..., None],
                        edge_features[..., 6:7] * pair_mass[..., None],
                        edge_features[..., 7:],
                    ],
                    axis=-1,
                )
                token_mask = fractions_2d > 0.0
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
                outputs_for_objectives: list[dict[str, tf.Tensor]] = []
                prediction_models = members if len(members) > 1 else members * mc_passes
                for pass_index, member in enumerate(prediction_models):
                    if len(members) == 1:
                        tf.keras.utils.set_random_seed(seed + step * mc_passes + pass_index)
                    output = member(token_inputs, training=False)
                    outputs_for_objectives.append(output)
                robust_physical: dict[str, tf.Tensor] = {}
                if primary_task in required_tasks:
                    primary_samples = tf.stack([
                        tf.reshape(output[primary_task], (-1,)) * data.task_scales[primary_task]
                        + data.task_means[primary_task] for output in outputs_for_objectives
                    ])
                    primary_mean = tf.reduce_mean(primary_samples, axis=0)
                    primary_epistemic = tf.math.reduce_variance(primary_samples, axis=0)
                    variance_name = f"{primary_task}_log_variance"
                    if variance_name in outputs_for_objectives[0]:
                        primary_aleatoric = tf.reduce_mean(tf.stack([
                            tf.exp(tf.clip_by_value(
                                tf.reshape(output[variance_name], (-1,)), -12.0, 12.0
                            )) * data.task_scales[primary_task] ** 2
                            for output in outputs_for_objectives
                        ]), axis=0)
                        primary_sigma = tf.sqrt(tf.maximum(
                            primary_epistemic + primary_aleatoric, 0.0
                        ))
                        lower_quantile = upper_quantile = None
                    else:
                        primary_sigma = tf.sqrt(tf.maximum(primary_epistemic, 0.0))
                        lower_name = f"{primary_task}_q{int(round(50 * primary_alpha)):02d}"
                        upper_name = (
                            f"{primary_task}_q{int(round(100 * (1.0 - primary_alpha / 2.0))):02d}"
                        )
                        lower_quantile = tf.reduce_mean(tf.stack([
                            tf.reshape(output[lower_name], (-1,)) * data.task_scales[primary_task]
                            + data.task_means[primary_task] for output in outputs_for_objectives
                        ]), axis=0)
                        upper_quantile = tf.reduce_mean(tf.stack([
                            tf.reshape(output[upper_name], (-1,)) * data.task_scales[primary_task]
                            + data.task_means[primary_task] for output in outputs_for_objectives
                        ]), axis=0)
                        if expand_cqr_with_epistemic:
                            z = NormalDist().inv_cdf(1.0 - primary_alpha / 2.0)
                            lower_quantile -= tf.cast(z, lower_quantile.dtype) * primary_sigma
                            upper_quantile += tf.cast(z, upper_quantile.dtype) * primary_sigma
                    assert primary_calibration is not None
                    if design.objective_directions.get(primary_task, "maximize") == "minimize":
                        robust_physical[primary_task] = primary_calibration.upper_bound_tensor(
                            primary_mean, primary_sigma, upper_quantile
                        )
                    else:
                        robust_physical[primary_task] = primary_calibration.lower_bound_tensor(
                            primary_mean, primary_sigma, lower_quantile
                        )

                for task in auxiliary_required:
                    variance_name = f"{task}_log_variance"
                    if not all(variance_name in output for output in outputs_for_objectives):
                        raise ValueError(
                            f"Differentiable design objective/constraint '{task}' requires "
                            f"model output '{variance_name}'. Retrain with {task} included in "
                            "model.continuous_aleatoric_tasks or remove it from the design objectives "
                            "and constraints."
                        )
                    task_samples = tf.stack([
                        tf.reshape(output[task], (-1,)) for output in outputs_for_objectives
                    ])
                    task_mean = tf.reduce_mean(task_samples, axis=0)
                    task_epistemic = tf.math.reduce_variance(task_samples, axis=0)
                    task_aleatoric = tf.reduce_mean(tf.stack([
                        tf.exp(tf.clip_by_value(
                            tf.reshape(output[variance_name], (-1,)), -12.0, 12.0
                        )) for output in outputs_for_objectives
                    ]), axis=0)
                    item = multitask_calibration.continuous[task]  # validated above
                    task_sigma = tf.sqrt(tf.maximum(task_epistemic + task_aleatoric, 0.0))
                    # Maximized properties are judged by their lower bound and
                    # minimized properties by their upper bound, so both stay
                    # conservative rather than optimistic. The physical floor is
                    # applied in physical units, exactly as the ranking stage does.
                    physical_mean = task_mean * data.task_scales[task] + data.task_means[task]
                    physical_sigma = task_sigma * data.task_scales[task]
                    if design.objective_directions.get(task, "maximize") == "minimize":
                        robust_physical[task] = physical_mean + tf.cast(
                            item.residual_quantile, physical_mean.dtype
                        ) * physical_sigma
                    else:
                        robust_physical[task] = item.lower_bound_tensor(
                            physical_mean, physical_sigma
                        )

                utility_columns: list[tf.Tensor] = []
                for task in objective_names:
                    scale = data.task_scales[task]
                    centre = data.task_means[task]
                    standardized = (robust_physical[task] - centre) / max(scale, 1.0e-8)
                    direction = 1.0 if design.objective_directions[task] == "maximize" else -1.0
                    utility_columns.append(tf.cast(direction, standardized.dtype) * standardized)
                utility_matrix = tf.stack(utility_columns, axis=1)
                if design.refinement_scalarization == "random_chebyshev":
                    observed_ideal = tf.reduce_max(utility_matrix, axis=0) + 0.10
                    if ideal_point is None:
                        ideal_point = tf.stop_gradient(observed_ideal)
                    else:
                        # Keep a monotone rolling reference so candidates that
                        # improve beyond the step-0 ideal do not make a
                        # Chebyshev gap negative and saturate another objective.
                        ideal_point = tf.stop_gradient(tf.maximum(ideal_point, observed_ideal))
                    weighted_gap = refinement_weights_tf * (ideal_point[None, :] - utility_matrix)
                    scalarized = -tf.reduce_max(weighted_gap, axis=1)
                    scalarized += tf.cast(design.chebyshev_augmentation, utility_matrix.dtype) * tf.reduce_sum(
                        refinement_weights_tf * utility_matrix, axis=1
                    )
                else:
                    scalarized = tf.reduce_sum(refinement_weights_tf * utility_matrix, axis=1)

                feasible = tf.ones([batch_size], dtype=tf.bool)
                constraint_penalty = tf.zeros([batch_size], dtype=tf.float32)
                for task, minimum in design.minimum_constraints.items():
                    value = robust_physical[task]
                    scale = data.task_scales[task]
                    violation = tf.nn.relu(
                        (tf.cast(minimum, value.dtype) - value) / tf.cast(max(scale, 1.0e-8), value.dtype)
                    )
                    constraint_penalty += tf.square(violation)
                    feasible &= value >= tf.cast(minimum, value.dtype)
                penalized_utility = scalarized - tf.cast(
                    design.constraint_penalty_weight, scalarized.dtype
                ) * constraint_penalty
                delta = latent - means
                mahalanobis = tf.einsum("bi,bij,bj->b", delta, precision, delta)
                objective = -tf.reduce_mean(penalized_utility) + 0.01 * tf.reduce_mean(mahalanobis)
            improvement = feasible & (scalarized > best_score)
            best_latent.assign(tf.where(improvement[:, None], latent_snapshot, best_latent))
            best_score.assign(tf.where(improvement, scalarized, best_score))
            gradient = tape.gradient(objective, latent)
            if gradient is None:
                raise RuntimeError("Latent refinement gradient is disconnected.")
            optimizer.apply_gradients([(tf.clip_by_norm(gradient, 5.0), latent)])
    finally:
        for member in members:
            set_mc_dropout(member, False)
            set_yield_gradient_block(member, True)
    if design.minimum_constraints and np.any(~np.isfinite(best_score.numpy())):
        raise RuntimeError("Refinement found no feasible iterate for at least one candidate.")
    return best_latent.numpy().astype(np.float32)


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
        model, inputs, data, uncertainty.evaluation_passes, design.seed + 900_000, uncertainty.alpha,
        uncertainty.expand_cqr_with_epistemic,
    )
    primary = data.primary_task
    table = pd.DataFrame(
        {
            f"predicted_{primary}": distribution.mean,
            f"lower_bound_{primary}": calibration.lower_bound(distribution),
            f"upper_bound_{primary}": calibration.upper_bound(distribution),
        }
    )
    table[f"{distribution.uncertainty_kind}_sigma_{primary}"] = distribution.standard_deviation
    outputs = predict_output_samples(
        _members(model),
        inputs,
        uncertainty.evaluation_passes,
        design.seed + 950_000,
    )
    for task in SUPERVISED_TASKS:
        if task == primary:
            continue
        if task not in data.active_tasks:
            table[task] = np.nan
            continue
        member_values = np.asarray([np.asarray(item[task]).reshape(-1) for item in outputs])
        values = np.mean(member_values, axis=0)
        epistemic_sigma = np.std(member_values, axis=0)
        sigma = epistemic_sigma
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
            task_calibration = multitask_calibration.continuous[task]
            table[f"lower_bound_{task}"] = task_calibration.lower_bound(values, sigma)
            table[f"upper_bound_{task}"] = task_calibration.upper_bound(values, sigma)
    for index, column in enumerate(data.composition_columns):
        table[column] = composition[:, index]
    return table, distribution
