"""Command-line entry points for the modular VIBANN pipeline."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .config import ExperimentConfig, SUPERVISED_TASKS
from .data import (
    dataset_fingerprint,
    load_dataset,
    load_preprocessing_artifacts,
    partition_model_inputs,
    prepare_data,
    prepare_inference_inputs,
)
from .evaluation import (
    evaluate_continuous_distribution,
    evaluate_distribution,
    evaluate_multitask_predictions,
    irreducible_label_noise,
    multitask_prediction_table,
    prediction_table,
)
from .model import make_chemical_encoder, make_decoder, set_mc_dropout
from .inverse_design import (
    build_design_space,
    calibrate_design_thresholds,
    design_quality_metrics,
    evaluate_compositions,
    limit_compositions_to_token_budget,
    rank_multiobjective_table,
    refine_latents,
    sample_candidates,
)
from .training import (
    load_ensemble_models,
    save_ensemble_artifacts,
    save_training_artifacts,
    train_ensemble,
    train_once,
)
from .uncertainty import (
    PredictiveDistribution, calibrate_multitask, calibrate_uncertainty,
    continuous_distribution_from_outputs,
    ensemble_predict, load_multitask_calibration, load_uncertainty_calibration,
    mc_predict, predict_output_samples, predict_partition,
)


def _subset_distribution(
    distribution: PredictiveDistribution, selected: np.ndarray
) -> PredictiveDistribution:
    mask = np.asarray(selected, dtype=bool)
    return PredictiveDistribution(
        samples=distribution.samples[:, mask],
        mean=distribution.mean[mask],
        standard_deviation=distribution.standard_deviation[mask],
        aleatoric_variance=(
            None if distribution.aleatoric_variance is None else distribution.aleatoric_variance[mask]
        ),
        epistemic_variance=(
            None if distribution.epistemic_variance is None else distribution.epistemic_variance[mask]
        ),
        lower_quantile=(
            None if distribution.lower_quantile is None else distribution.lower_quantile[mask]
        ),
        upper_quantile=(
            None if distribution.upper_quantile is None else distribution.upper_quantile[mask]
        ),
        quantile_levels=distribution.quantile_levels,
        quantile_values=(
            None if distribution.quantile_values is None else distribution.quantile_values[:, mask]
        ),
        uncertainty_kind=distribution.uncertainty_kind,
    )


def _source_group_diagnostics(frame: pd.DataFrame, data, data_config) -> tuple[dict, int]:
    partitions = {
        "train": data.train,
        "validation": data.validation,
        "calibration": data.calibration,
        "test": data.test,
    }
    all_groups = np.concatenate([partition.group for partition in partitions.values()])
    group_ids, group_counts = np.unique(all_groups, return_counts=True)
    largest_group = int(group_ids[np.argmax(group_counts)])
    total = len(frame)
    target_fractions = {
        "test": data_config.test_fraction,
        "calibration": (1.0 - data_config.test_fraction) * data_config.calibration_fraction,
        "validation": (
            (1.0 - data_config.test_fraction)
            * (1.0 - data_config.calibration_fraction)
            * data_config.validation_fraction
        ),
    }
    target_fractions["train"] = 1.0 - sum(target_fractions.values())
    partition_summary: dict[str, dict[str, int | float | bool]] = {}
    largest_location = "unknown"
    for name, partition in partitions.items():
        ids, counts = np.unique(partition.group, return_counts=True)
        largest_rows = int(np.sum(partition.group == largest_group))
        if largest_rows:
            largest_location = name
        partition_summary[name] = {
            "rows": int(len(partition.row_index)),
            "fraction": float(len(partition.row_index) / total),
            "target_fraction": float(target_fractions[name]),
            "fraction_deviation": float(len(partition.row_index) / total - target_fractions[name]),
            "groups": int(ids.size),
            "largest_local_group_rows": int(counts.max()),
            "contains_largest_global_group": bool(largest_rows),
        }
    if data_config.source_column in frame:
        source = frame[data_config.source_column].fillna("").astype(str).str.strip()
        present_source = source != ""
        source_rows = int(present_source.sum())
        unique_sources = int(source[present_source].nunique())
    else:
        source_rows = unique_sources = 0
    return {
        "total_groups": int(group_ids.size),
        "source_identified_rows": source_rows,
        "source_missing_rows": int(total - source_rows),
        "source_coverage_fraction": float(source_rows / total),
        "unique_nonempty_sources": unique_sources,
        "largest_group_id": largest_group,
        "largest_group_rows": int(group_counts.max()),
        "largest_group_fraction": float(group_counts.max() / total),
        "largest_group_partition": largest_location,
        "partitions": partition_summary,
        "scope_note": "source leakage protection applies only to rows with a nonempty source_id",
    }, largest_group


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vibann", description="Train and evaluate a modular VIBANN model.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    inspect = subcommands.add_parser("inspect-data", help="Validate and split a dataset without training.")
    inspect.add_argument("--data", required=True, type=Path)
    inspect.add_argument("--config", type=Path)
    train = subcommands.add_parser(
        "train", help="Train the configured uncertainty backend, calibrate it, and evaluate the test set."
    )
    train.add_argument("--data", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--config", type=Path)
    train.add_argument(
        "--seed", type=int, help="Optional first seed; preserves the configured backend member count."
    )
    member = subcommands.add_parser(
        "train-member", help="Train and save one ensemble member without calibration or test evaluation."
    )
    member.add_argument("--data", required=True, type=Path)
    member.add_argument("--output", required=True, type=Path)
    member.add_argument("--config", required=True, type=Path)
    member.add_argument("--seed", required=True, type=int)
    evaluate = subcommands.add_parser(
        "evaluate-ensemble", help="Calibrate and evaluate an already assembled ensemble."
    )
    evaluate.add_argument("--data", required=True, type=Path)
    evaluate.add_argument("--model", required=True, type=Path)
    evaluate.add_argument("--config", required=True, type=Path)
    predict = subcommands.add_parser("predict", help="Predict properties for new compositions.")
    predict.add_argument("--data", required=True, type=Path)
    predict.add_argument("--model", required=True, type=Path)
    predict.add_argument("--output", required=True, type=Path)
    inverse = subcommands.add_parser("inverse-design", help="Sample and refine inverse-design candidates.")
    inverse.add_argument("--data", required=True, type=Path, help="Original training dataset.")
    inverse.add_argument("--model", required=True, type=Path)
    inverse.add_argument("--output", required=True, type=Path)
    inverse.add_argument("--refined-output", type=Path)
    inverse.add_argument("--config", type=Path)
    return parser


def _config(path: Path | None) -> ExperimentConfig:
    return ExperimentConfig.load(path) if path else ExperimentConfig().validate()


def _saved_config(model_path: Path) -> ExperimentConfig:
    path = model_path / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Saved ensemble configuration is missing: {path}")
    return ExperimentConfig.load(path)


def _predict_command(args: argparse.Namespace) -> int:
    config = _saved_config(args.model)
    artifacts = load_preprocessing_artifacts(args.model)
    models = load_ensemble_models(args.model)
    frame = pd.read_csv(args.data)
    inputs, composition = prepare_inference_inputs(frame, artifacts, config.data)
    table = pd.DataFrame(index=np.arange(len(frame)))
    primary = config.data.primary_task
    predict_primary = ensemble_predict if len(models) > 1 else mc_predict
    if len(models) > 1:
        distribution = predict_primary(
            models, inputs, artifacts.task_means[primary], artifacts.task_scales[primary],
            alpha=config.uncertainty.alpha,
            expand_cqr_with_epistemic=config.uncertainty.expand_cqr_with_epistemic,
            task=primary,
        )
    else:
        distribution = predict_primary(
            models[0], inputs, artifacts.task_means[primary], artifacts.task_scales[primary],
            config.uncertainty.evaluation_passes, config.design.seed, alpha=config.uncertainty.alpha,
            expand_cqr_with_epistemic=config.uncertainty.expand_cqr_with_epistemic,
            task=primary,
        )
    table[f"predicted_{primary}"] = distribution.mean
    table[f"{distribution.uncertainty_kind}_sigma_{primary}"] = distribution.standard_deviation
    if distribution.lower_quantile is not None:
        table[f"raw_lower_quantile_{primary}"] = distribution.lower_quantile
        table[f"raw_upper_quantile_{primary}"] = distribution.upper_quantile
    calibration_path = args.model / "uncertainty_calibration.json"
    if calibration_path.is_file():
        saved_calibration = load_uncertainty_calibration(args.model)
        lower, upper = saved_calibration.interval(distribution)
        table[f"lower_bound_{primary}"] = lower
        table[f"upper_bound_{primary}"] = upper
    multitask_calibration_path = args.model / "multitask_calibration.json"
    saved_multitask = (
        load_multitask_calibration(args.model) if multitask_calibration_path.is_file() else None
    )
    member_outputs = predict_output_samples(
        models,
        inputs,
        config.uncertainty.evaluation_passes,
        config.training.seeds[0],
    )
    for task in SUPERVISED_TASKS:
        if task == primary:
            continue
        if task not in artifacts.active_tasks:
            table[task] = np.nan
            continue
        member_values = np.asarray([np.asarray(output[task]).reshape(-1) for output in member_outputs])
        values = np.mean(member_values, axis=0)
        epistemic_sigma = np.std(member_values, axis=0)
        sigma = epistemic_sigma
        values = values * artifacts.task_scales[task] + artifacts.task_means[task]
        epistemic_sigma *= artifacts.task_scales[task]
        variance_name = f"{task}_log_variance"
        if all(variance_name in output for output in member_outputs):
            aleatoric = np.mean([
                np.exp(np.clip(np.asarray(output[variance_name]).reshape(-1), -12.0, 12.0))
                * artifacts.task_scales[task] ** 2 for output in member_outputs
            ], axis=0)
            sigma = np.sqrt(np.maximum(epistemic_sigma ** 2 + aleatoric, 0.0))
            table[f"{task}_aleatoric_sigma"] = np.sqrt(aleatoric)
        else:
            sigma = epistemic_sigma
        table[f"{task}_epistemic_sigma"] = epistemic_sigma
        table[task] = values
        table[f"{task}_total_sigma"] = sigma
        if saved_multitask is not None and task in saved_multitask.continuous:
            table[f"lower_bound_{task}"] = saved_multitask.continuous[task].lower_bound(values, sigma)
    for index, column in enumerate(artifacts.composition_columns):
        table[column] = composition[:, index]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(json.dumps({"rows": len(table), "output": str(args.output), "active_tasks": artifacts.active_tasks}, indent=2))
    return 0


def _design_config(args: argparse.Namespace) -> ExperimentConfig:
    """Reuse the trained configuration; allow only the design section to change.

    Data, model, training and uncertainty settings determine the partition, the
    scalers and the conformal calibration. Letting a fresh ``--config`` override
    them would recalibrate the ensemble on rows it was fitted on.
    """
    saved = _saved_config(args.model)
    if args.config is None:
        return saved
    override = ExperimentConfig.load(args.config)
    frozen = {
        "data": (saved.data, override.data),
        "model": (saved.model, override.model),
        "training": (saved.training, override.training),
        "uncertainty": (saved.uncertainty, override.uncertainty),
    }
    changed = sorted(name for name, (left, right) in frozen.items() if left != right)
    if changed:
        raise ValueError(
            "inverse-design may only override the 'design' section. These sections differ "
            f"from the trained configuration: {', '.join(changed)}. Retrain if they must change."
        )
    return replace(saved, design=override.design).validate()


def _verify_saved_split(model_path: Path, data, fingerprint: dict[str, str]) -> None:
    """Fail loudly when the reloaded data or split differs from the trained one."""
    recorded_path = model_path / "data_fingerprint.json"
    if not recorded_path.is_file():
        raise FileNotFoundError(
            f"Missing {recorded_path}. Retrain so inverse design can verify it reuses the "
            "training partition."
        )
    recorded = json.loads(recorded_path.read_text(encoding="utf-8"))
    mismatched = sorted(key for key, value in fingerprint.items() if recorded.get(key) != value)
    if mismatched:
        raise ValueError(
            "The supplied --data/--config does not match the trained ensemble "
            f"({', '.join(mismatched)} differ). Inverse design would recalibrate on rows the "
            "model was fitted on."
        )
    manifest = model_path / "ensemble.json"
    member = model_path
    if manifest.is_file():
        member = model_path / json.loads(manifest.read_text(encoding="utf-8"))["members"][0]["path"]
    saved_indices = np.load(member / "split_indices.npz")
    rebuilt = {
        "train": data.train.row_index,
        "validation": data.validation.row_index,
        "calibration": data.calibration.row_index,
        "test": data.test.row_index,
    }
    differing = sorted(
        name for name, rows in rebuilt.items()
        if not np.array_equal(np.asarray(saved_indices[name]), np.asarray(rows))
    )
    if differing:
        raise RuntimeError(
            "Rebuilt partitions differ from the saved split for: " + ", ".join(differing)
        )


def _inverse_design_command(args: argparse.Namespace) -> int:
    config = _design_config(args)
    frame = load_dataset(args.data, config.data)
    data = prepare_data(frame, config.data)
    _verify_saved_split(args.model, data, dataset_fingerprint(args.data, config.data))
    primary = config.data.primary_task
    _require_primary_partitions(data, primary)
    models = load_ensemble_models(args.model)
    calibration, _ = calibrate_uncertainty(
        models, data.calibration, primary, data.task_means[primary], data.task_scales[primary],
        config.uncertainty,
        config.training.seeds[0],
    )
    if calibration.status != "available":
        raise ValueError(
            f"Inverse design requires usable {primary} calibration; status={calibration.status}, "
            f"n={calibration.sample_count}."
        )
    multitask_calibration = calibrate_multitask(
        models, data, config.uncertainty, config.training.seeds[0]
    )
    space = build_design_space(models, data, config.design)
    thresholds = calibrate_design_thresholds(
        models, space, data, calibration, config.design, config.uncertainty
    )
    candidates = sample_candidates(
        models, space, data, calibration, thresholds, config.design, config.uncertainty,
        multitask_calibration,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    candidates.table.to_csv(args.output, index=False)
    design_metrics_path = args.output.with_name(f"{args.output.stem}_metrics.json")
    design_metrics: dict[str, object] = {"sampled_pool": candidates.quality_metrics}
    refinement_mask = candidates.table["feasible"].to_numpy(dtype=bool)
    refinement_initial = candidates.latent_vectors[refinement_mask]
    if args.refined_output is not None and not refinement_initial.size:
        raise ValueError("No feasible sampled candidate is available for gradient refinement.")
    if args.refined_output is not None and refinement_initial.size:
        refined_latent = refine_latents(
            models,
            space,
            data,
            refinement_initial,
            config.design.gradient_steps,
            config.design.gradient_learning_rate,
            seed=config.design.seed,
            design=config.design,
            multitask_calibration=multitask_calibration,
            primary_task=primary,
            primary_alpha=config.uncertainty.alpha,
            primary_calibration=calibration,
            expand_cqr_with_epistemic=config.uncertainty.expand_cqr_with_epistemic,
        )
        refined_composition = limit_compositions_to_token_budget(
            space.decoder.predict(refined_latent, verbose=0), data.max_tokens
        )
        refined, _ = evaluate_compositions(
            models, refined_composition, data, calibration, config.design, config.uncertainty,
            multitask_calibration,
        )
        refined["latent_log_density"] = space.density.score_samples(refined_latent)
        refined = rank_multiobjective_table(refined, config.design)
        refined = refined.sort_values(
            ["pareto_optimal", "multiobjective_score", "latent_log_density"],
            ascending=[False, False, False],
        )
        refined_active = np.count_nonzero(refined_composition > 1.0e-8, axis=1)
        refined_max_elements = (
            config.model.decoder_max_elements
            if config.model.decoder_type == "sparse_simplex"
            else data.max_tokens
        )
        refined_valid = (
            (refined_composition >= -1.0e-8).all(axis=1)
            & np.isclose(refined_composition.sum(axis=1), 1.0, atol=1.0e-5)
            & (refined_active >= config.model.decoder_min_elements)
            & (refined_active <= refined_max_elements)
        )
        refined_unique = np.unique(np.round(refined_composition, 5), axis=0).shape[0]
        design_metrics["refined"] = design_quality_metrics(
            refined,
            refined_composition,
            data,
            config.design,
            {
                "proposal_count": int(len(refined_composition)),
                "valid_count": int(refined_valid.sum()),
                "validity_rate": float(refined_valid.mean()),
                "unique_count": int(refined_unique),
                "uniqueness_rate": float(refined_unique / max(len(refined_composition), 1)),
            },
        )
        args.refined_output.parent.mkdir(parents=True, exist_ok=True)
        refined.to_csv(args.refined_output, index=False)
    design_metrics_path.write_text(json.dumps(design_metrics, indent=2), encoding="utf-8")
    print(json.dumps({
        "candidates": len(candidates.table),
        "output": str(args.output),
        "metrics": str(design_metrics_path),
        **design_metrics,
    }, indent=2))
    return 0


def _require_primary_partitions(data, task: str) -> None:
    counts = {
        name: int((partition.task_masks[task] * (
            partition.protocol_target if name == "test" else 1.0
        )).sum())
        for name, partition in (("train", data.train), ("calibration", data.calibration), ("test", data.test))
    }
    insufficient = {name: count for name, count in counts.items() if count < 2}
    if insufficient:
        raise ValueError(
            f"Primary-task UQ requires at least two {task} labels in each partition: {insufficient}"
        )


def _decoder_relaxation_gap(model, data) -> dict[str, float]:
    """Quantify the sparse decoder's train/inference mismatch on the test split.

    Reconstruction is trained through a relaxed Gumbel gate in which every
    element is non-zero, while candidate generation uses the hard top-k support.
    The gap between the two reconstructions is therefore a property of the
    method, not a bug, but it must be reported rather than assumed negligible.
    """
    encoder = make_chemical_encoder(model)
    decoder = make_decoder(model)
    set_mc_dropout(model, False)
    inputs = partition_model_inputs(data.test)
    latents = encoder.predict(
        {key: inputs[key] for key in
         ("element_ids", "fractions", "descriptors", "edge_features", "token_mask")},
        verbose=0,
    )
    hard = np.asarray(decoder(latents, training=False))
    soft = np.asarray(decoder(latents, training=True))
    truth = np.asarray(data.test.composition, dtype=np.float64)
    return {
        "mean_absolute_difference_soft_vs_hard": float(np.abs(soft - hard).sum(axis=1).mean()),
        "mean_absolute_reconstruction_error_hard": float(np.abs(hard - truth).sum(axis=1).mean()),
        "mean_absolute_reconstruction_error_soft": float(np.abs(soft - truth).sum(axis=1).mean()),
        "mean_active_elements_hard": float(np.count_nonzero(hard > 1.0e-8, axis=1).mean()),
        "mean_active_elements_soft": float(np.count_nonzero(soft > 1.0e-8, axis=1).mean()),
    }


def _irreducible_noise_floor(data) -> dict[str, dict[str, float | int]]:
    """Error floor from rows that share every model input but differ in label."""
    partitions = (data.train, data.validation, data.calibration, data.test)
    model_inputs = np.concatenate([
        np.concatenate(
            [
                partition.composition,
                partition.global_numeric,
                partition.global_categorical.astype(np.float64),
            ],
            axis=1,
        )
        for partition in partitions
    ])
    targets: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for task in data.active_tasks:
        if task not in data.task_means:
            continue
        targets[task] = np.concatenate([
            partition.task_targets[task] * data.task_scales[task] + data.task_means[task]
            for partition in partitions
        ])
        masks[task] = np.concatenate([partition.task_masks[task] for partition in partitions])
    return irreducible_label_noise(model_inputs, targets, masks)


def _fixed_evaluation_edges(data, task: str, bins: int) -> tuple[float, ...]:
    """Build a model-independent evaluation grid from physical training labels."""
    if bins <= 1 or task not in data.task_means:
        return ()
    observed = data.train.task_masks[task].astype(bool)
    values = (
        data.train.task_targets[task][observed] * data.task_scales[task]
        + data.task_means[task]
    )
    if values.size < 2:
        return ()
    raw_edges = np.quantile(values, np.linspace(0.0, 1.0, bins + 1)[1:-1])
    return tuple(float(value) for value in np.unique(raw_edges))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "predict":
        return _predict_command(args)
    if args.command == "inverse-design":
        return _inverse_design_command(args)
    config = _config(args.config)
    frame = load_dataset(args.data, config.data)
    data = prepare_data(frame, config.data)
    evaluation_edges = {
        task: _fixed_evaluation_edges(data, task, config.uncertainty.evaluation_bins)
        for task in (config.data.primary_task, "UTS", "elongation")
    }
    source_grouping, largest_group_id = _source_group_diagnostics(
        frame, data, config.data
    )
    sizes = {
        "split_protocol": data.split_protocol,
        "source_grouping": source_grouping,
        # Half the rows carry no source identifier and calibration groups hold
        # several correlated rows, so no unconditional finite-sample claim is
        # made. In-distribution splits report empirical marginal coverage over
        # the configured exchangeable unit; OOD splits break exchangeability by
        # construction and report empirical coverage only.
        "conformal_guarantee": (
            f"empirical_marginal_coverage_over_{config.uncertainty.conformal_unit}_units"
            if data.split_protocol in {"composition_source", "composition_group"}
            else (
                "diagnostic_row_split_empirical_marginal_coverage"
                if data.split_protocol == "bajpai_kmeans_stratified"
                else "empirical_ood_only_nonexchangeable"
            )
        ),
        "train": len(data.train.row_index),
        "validation": len(data.validation.row_index),
        "calibration": len(data.calibration.row_index),
        "test": len(data.test.row_index),
        "test_protocol_target_rows": int(data.test.protocol_target.sum()),
        "test_group_closure_rows": int(
            len(data.test.row_index) - data.test.protocol_target.sum()
        ),
        "elements": data.n_elements,
        "max_tokens": data.max_tokens,
        "descriptor_dim": data.descriptor_dim,
        "edge_dim": data.edge_dim,
        "physical_edge_bias_enabled": config.model.use_physical_edge_bias,
        "alloy_descriptor_auxiliary_targets": data.alloy_descriptor_columns,
        "alloy_descriptor_auxiliary_dim": len(data.alloy_descriptor_columns),
        "global_numeric_dim": data.global_state_schema.numeric_dim,
        "global_numeric_columns": data.global_state_schema.numeric_columns,
        "global_numeric_transforms": data.global_state_schema.numeric_transforms,
        "global_indicator_features": data.global_state_schema.indicator_names,
        "global_categorical_cardinalities": data.global_state_schema.categorical_cardinalities,
        "global_categorical_canonicalizers": (
            data.global_state_schema.categorical_canonicalizers
        ),
        "global_categorical_train_vocabularies": (
            data.global_state_schema.categorical_vocabularies
        ),
        "active_tasks": data.active_tasks,
        "observed_labels": {
            name: {
                partition_name: int((
                    partition.task_masks[name]
                    * (partition.protocol_target if partition_name == "test" else 1.0)
                ).sum())
                for partition_name, partition in (
                    ("train", data.train),
                    ("validation", data.validation),
                    ("calibration", data.calibration),
                    ("test", data.test),
                )
            }
            for name in data.task_means
        },
        "irreducible_label_noise": _irreducible_noise_floor(data),
    }
    if args.command == "inspect-data":
        print(json.dumps(sizes, indent=2))
        return 0
    if config.data.primary_task not in data.active_tasks:
        raise ValueError(
            f"Configured primary task '{config.data.primary_task}' has fewer than "
            f"{config.data.minimum_task_labels} training labels."
        )

    if args.command == "train-member":
        member_config = replace(
            config,
            training=replace(config.training, seeds=(args.seed,)),
            uncertainty=replace(config.uncertainty, backend="mc_dropout"),
        )
        member_result = train_once(data, member_config, args.seed)
        output = save_training_artifacts(member_result, data, member_config, args.output)
        (output / "data_fingerprint.json").write_text(
            json.dumps(dataset_fingerprint(args.data, config.data), indent=2), encoding="utf-8"
        )
        print(json.dumps({
            "seed": args.seed,
            "best_epoch": member_result.best_epoch,
            "output": str(output),
        }, indent=2))
        return 0

    if args.command == "evaluate-ensemble":
        output = args.model
        models = load_ensemble_models(output)
        _verify_saved_split(output, data, dataset_fingerprint(args.data, config.data))
    else:
        if args.seed is not None:
            seeds = tuple(range(args.seed, args.seed + len(config.training.seeds)))
            config = replace(config, training=replace(config.training, seeds=seeds))
        result = train_ensemble(data, config)
        output = save_ensemble_artifacts(result, data, config, args.output)
        models = result.models
        # Recorded so inverse design can prove it is reusing the same rows, the same
        # split and the same scalers rather than silently recalibrating.
        (output / "data_fingerprint.json").write_text(
            json.dumps(dataset_fingerprint(args.data, config.data), indent=2), encoding="utf-8"
        )

    seed = config.training.seeds[0]
    primary = config.data.primary_task
    _require_primary_partitions(data, primary)
    calibration, _ = calibrate_uncertainty(
        models, data.calibration, primary, data.task_means[primary],
        data.task_scales[primary], config.uncertainty, seed
    )
    multitask_calibration = calibrate_multitask(models, data, config.uncertainty, seed)
    calibration_without_largest = None
    multitask_calibration_without_largest = None
    calibration_keep = data.calibration.group != largest_group_id
    if calibration_keep.sum() < len(calibration_keep):
        if int((data.calibration.task_masks[primary].astype(bool) & calibration_keep).sum()) >= 2:
            calibration_without_largest, _ = calibrate_uncertainty(
                models,
                data.calibration,
                primary,
                data.task_means[primary],
                data.task_scales[primary],
                config.uncertainty,
                seed,
                calibration_mask=calibration_keep,
            )
        multitask_calibration_without_largest = calibrate_multitask(
            models,
            data,
            config.uncertainty,
            seed,
            calibration_mask=calibration_keep,
        )
    distribution = predict_partition(
        models, data.test, primary, data.task_means[primary],
        data.task_scales[primary], config.uncertainty, seed
    )
    observed = data.test.task_masks[primary].astype(bool) & data.test.protocol_target.astype(bool)
    if observed.sum() < 2:
        raise ValueError(f"Test evaluation requires at least two observed {primary} labels.")
    observed_distribution = _subset_distribution(distribution, observed)
    observed_primary = (
        data.test.task_targets[primary][observed] * data.task_scales[primary]
        + data.task_means[primary]
    )
    report = evaluate_distribution(
        observed_primary, observed_distribution, calibration, evaluation_edges[primary]
    )
    report.save(output / f"test_{primary}_metrics.json")
    primary_sensitivity = None
    without_largest = observed & (data.test.group != largest_group_id)
    if without_largest.sum() >= 2 and without_largest.sum() < observed.sum():
        sensitivity_distribution = _subset_distribution(distribution, without_largest)
        sensitivity_observed = (
            data.test.task_targets[primary][without_largest] * data.task_scales[primary]
            + data.task_means[primary]
        )
        primary_sensitivity = evaluate_distribution(
            sensitivity_observed,
            sensitivity_distribution,
            calibration,
            evaluation_edges[primary],
        )
        primary_sensitivity.save(
            output / f"test_{primary}_excluding_largest_source_group_metrics.json"
        )
    if (
        calibration_without_largest is not None
        and calibration_without_largest.status == "available"
    ):
        evaluate_distribution(
            observed_primary,
            observed_distribution,
            calibration_without_largest,
            evaluation_edges[primary],
        ).save(output / f"test_{primary}_calibrated_without_largest_group_metrics.json")
    (output / "evaluation_context.json").write_text(json.dumps({
        "split_protocol": data.split_protocol,
        # Half the rows carry no source identifier and calibration groups hold
        # several correlated rows, so no unconditional finite-sample claim is
        # made. In-distribution splits report empirical marginal coverage over
        # the configured exchangeable unit; OOD splits break exchangeability by
        # construction and report empirical coverage only.
        "conformal_guarantee": (
            f"empirical_marginal_coverage_over_{config.uncertainty.conformal_unit}_units"
            if data.split_protocol in {"composition_source", "composition_group"}
            else (
                "diagnostic_row_split_empirical_marginal_coverage"
                if data.split_protocol == "bajpai_kmeans_stratified"
                else "empirical_ood_only_nonexchangeable"
            )
        ),
        "primary_task": primary,
        "evaluation_bin_source": "training_labels_in_physical_units",
        "evaluation_bins_requested": config.uncertainty.evaluation_bins,
        "evaluation_bin_edges": evaluation_edges,
        "largest_group_sensitivity_reported": primary_sensitivity is not None,
        "largest_group_calibration_sensitivity_reported": (
            calibration_without_largest is not None
            and calibration_without_largest.status == "available"
        ),
        "primary_calibration_status": calibration.status,
        "primary_calibration_n": calibration.sample_count,
        "primary_calibration_unit": calibration.unit,
        "primary_calibration_units": calibration.unit_count,
        "decoder_relaxation_gap": (
            _decoder_relaxation_gap(models[0], data)
            if config.model.factorized_latent
            else {
                "status": "not_applicable",
                "reason": (
                    "chemical-only encoding is undefined when "
                    "model.factorized_latent=false"
                ),
            }
        ),
        "primary_point_estimator": (
            (
                "tail_aware_gate_between_q50_and_upper_quantile"
                if config.model.primary_point_estimator == "quantile_gate"
                else "direct_conditional_mean"
            )
            if config.model.primary_uncertainty_mode == "cqr"
            else "conditional_mean"
        ),
        "primary_point_upper_quantile": (
            config.model.primary_point_upper_quantile
            if config.model.primary_uncertainty_mode == "cqr"
            else None
        ),
        "primary_point_metric": (
            "rmse_with_upper_tail_mae_diagnostics"
            if config.model.primary_uncertainty_mode == "cqr"
            else "rmse"
        ),
        "uncertainty_kind": distribution.uncertainty_kind,
        "uncertainty_backend": config.uncertainty.backend,
        "trained_member_count": len(models),
        "stochastic_evaluation_passes": (
            config.uncertainty.evaluation_passes
            if config.uncertainty.backend == "mc_dropout"
            else 1
        ),
        "parameters_per_member": int(models[0].count_params()),
        "trainable_parameters_per_member": int(sum(
            np.prod(variable.shape) for variable in models[0].trainable_weights
        )),
        "composition_encoder": config.model.composition_encoder,
        "physical_edge_bias_enabled": config.model.use_physical_edge_bias,
        "alloy_descriptor_auxiliary_targets": data.alloy_descriptor_columns,
        "latent_type": "vib" if config.model.use_vib else "deterministic",
        "latent_factorization": "factorized" if config.model.factorized_latent else "single",
        "decoder_type": config.model.decoder_type,
        "cqr_ensemble_aggregation": (
            "vincentized_quantiles_plus_epistemic_expansion"
            if config.model.primary_uncertainty_mode == "cqr"
            and config.uncertainty.expand_cqr_with_epistemic
            else "not_applicable_or_plain_vincentization"
        ),
    }, indent=2), encoding="utf-8")
    prediction_table(
        observed_primary, observed_distribution, calibration, data.test.row_index[observed], task=primary
    ).to_csv(
        output / f"test_{primary}_predictions.csv", index=False
    )
    member_predictions = predict_output_samples(
        models,
        partition_model_inputs(data.test),
        config.uncertainty.evaluation_passes,
        seed + 100_000,
    )
    auxiliary_uncertainty_metrics: dict[str, dict] = {}
    for task in ("UTS", "elongation"):
        task_calibration = multitask_calibration.continuous.get(task)
        task_observed = (
            data.test.task_masks[task].astype(bool)
            & data.test.protocol_target.astype(bool)
        )
        if (
            task not in data.active_tasks
            or task_calibration is None
            or task_calibration.status != "available"
            or task_observed.sum() < 2
        ):
            auxiliary_uncertainty_metrics[task] = {
                "status": "unavailable",
                "calibration_status": None if task_calibration is None else task_calibration.status,
                "test_count": int(task_observed.sum()),
            }
            continue
        full_task_distribution = continuous_distribution_from_outputs(
            member_predictions,
            task,
            data.task_means[task],
            data.task_scales[task],
            config.uncertainty.sigma_epsilon,
        )
        task_distribution = _subset_distribution(full_task_distribution, task_observed)
        task_actual = (
            data.test.task_targets[task][task_observed] * data.task_scales[task]
            + data.task_means[task]
        )
        task_report = evaluate_continuous_distribution(
            task_actual, task_distribution, task_calibration, evaluation_edges[task]
        )
        auxiliary_uncertainty_metrics[task] = {
            "status": "available",
            "calibration_n": task_calibration.sample_count,
            **task_report.to_dict(),
        }
        if multitask_calibration_without_largest is not None:
            reduced_calibration = multitask_calibration_without_largest.continuous.get(task)
            if reduced_calibration is not None and reduced_calibration.status == "available":
                auxiliary_uncertainty_metrics[task][
                    "calibrated_without_largest_group"
                ] = evaluate_continuous_distribution(
                    task_actual,
                    task_distribution,
                    reduced_calibration,
                    evaluation_edges[task],
                ).to_dict()
        lower, upper = task_calibration.interval(
            task_distribution.mean, task_distribution.standard_deviation
        )
        pd.DataFrame({
            "source_row": data.test.row_index[task_observed],
            f"observed_{task}": task_actual,
            f"predicted_{task}": task_distribution.mean,
            f"total_sigma_{task}": task_distribution.standard_deviation,
            f"interval_lower_{task}": lower,
            f"interval_upper_{task}": upper,
        }).to_csv(output / f"test_{task}_uncertainty_predictions.csv", index=False)
        task_without_largest = task_observed & (data.test.group != largest_group_id)
        if task_without_largest.sum() >= 2 and task_without_largest.sum() < task_observed.sum():
            reduced_distribution = _subset_distribution(
                full_task_distribution, task_without_largest
            )
            reduced_actual = (
                data.test.task_targets[task][task_without_largest] * data.task_scales[task]
                + data.task_means[task]
            )
            reduced_report = evaluate_continuous_distribution(
                reduced_actual,
                reduced_distribution,
                task_calibration,
                evaluation_edges[task],
            )
            auxiliary_uncertainty_metrics[task][
                "excluding_largest_source_group"
            ] = reduced_report.to_dict()
    (output / "test_auxiliary_uncertainty_metrics.json").write_text(
        json.dumps(auxiliary_uncertainty_metrics, indent=2), encoding="utf-8"
    )
    multitask_predictions = {
        task: np.mean(
            [np.asarray(prediction[task], dtype=np.float32) for prediction in member_predictions], axis=0
        )
        for task in SUPERVISED_TASKS
    }
    for task in multitask_predictions:
        if task not in data.active_tasks:
            multitask_predictions[task] = np.full_like(multitask_predictions[task], np.nan)
    test_masks = {
        task: mask * data.test.protocol_target.astype(np.float32)
        for task, mask in data.test.task_masks.items()
    }
    multitask_metrics = evaluate_multitask_predictions(
        data.test.task_targets,
        test_masks,
        multitask_predictions,
        data.task_means,
        data.task_scales,
    )
    (output / "test_multitask_metrics.json").write_text(
        json.dumps(multitask_metrics, indent=2), encoding="utf-8"
    )
    multitask_prediction_table(
        data.test.row_index,
        data.test.task_targets,
        test_masks,
        multitask_predictions,
        data.task_means,
        data.task_scales,
    ).to_csv(output / "test_multitask_predictions.csv", index=False)
    (output / "uncertainty_calibration.json").write_text(
        json.dumps(calibration.__dict__, indent=2), encoding="utf-8"
    )
    (output / "multitask_calibration.json").write_text(
        json.dumps(multitask_calibration.to_dict(), indent=2), encoding="utf-8"
    )
    print(json.dumps({
        **sizes,
        **report.to_dict(),
        "multitask": multitask_metrics,
        "auxiliary_uncertainty": auxiliary_uncertainty_metrics,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
