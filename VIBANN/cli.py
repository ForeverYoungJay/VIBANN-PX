"""Command-line entry points for the modular VIBANN pipeline."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data import (
    load_dataset,
    load_preprocessing_artifacts,
    partition_model_inputs,
    prepare_data,
    prepare_inference_inputs,
)
from .evaluation import (
    evaluate_distribution,
    evaluate_multitask_predictions,
    multitask_prediction_table,
    prediction_table,
)
from .inverse_design import (
    build_design_space,
    calibrate_design_thresholds,
    evaluate_compositions,
    rank_multiobjective_table,
    refine_latents,
    sample_candidates,
)
from .training import load_ensemble_models, save_ensemble_artifacts, train_ensemble
from .uncertainty import (
    PredictiveDistribution, calibrate_multitask, calibrate_uncertainty,
    ensemble_predict, load_multitask_calibration, load_uncertainty_calibration,
    mc_predict, predict_output_samples, predict_partition,
)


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
    if len(models) > 1:
        distribution = ensemble_predict(
            models, inputs, artifacts.task_means["hardness"], artifacts.task_scales["hardness"],
            alpha=config.uncertainty.alpha,
            expand_cqr_with_epistemic=config.uncertainty.expand_cqr_with_epistemic,
        )
    else:
        distribution = mc_predict(
            models[0], inputs, artifacts.task_means["hardness"], artifacts.task_scales["hardness"],
            config.uncertainty.evaluation_passes, config.design.seed, alpha=config.uncertainty.alpha,
            expand_cqr_with_epistemic=config.uncertainty.expand_cqr_with_epistemic,
        )
    table = pd.DataFrame({
        "Load_used": inputs["load_raw"].reshape(-1),
        "predicted_HV": distribution.mean,
    })
    table[f"{distribution.uncertainty_kind}_sigma_HV"] = distribution.standard_deviation
    if distribution.aleatoric_variance is not None:
        table["aleatoric_sigma_HV"] = np.sqrt(distribution.aleatoric_variance)
    if distribution.epistemic_variance is not None:
        table["epistemic_sigma_HV"] = np.sqrt(distribution.epistemic_variance)
    if distribution.lower_quantile is not None:
        table["raw_lower_quantile_HV"] = distribution.lower_quantile
        table["raw_upper_quantile_HV"] = distribution.upper_quantile
    calibration_path = args.model / "uncertainty_calibration.json"
    if calibration_path.is_file():
        saved_calibration = load_uncertainty_calibration(args.model)
        lower, upper = saved_calibration.interval(distribution)
        table["lower_bound_HV"] = lower
        table["upper_bound_HV"] = upper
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
    for task in ("P_glass", "Tg", "Tx", "Tl", "Delta_Tx", "Dc", "E", "rho"):
        if task not in artifacts.active_tasks:
            table[task] = np.nan
            continue
        member_values = np.asarray([np.asarray(output[task]).reshape(-1) for output in member_outputs])
        values = np.mean(member_values, axis=0)
        epistemic_sigma = np.std(member_values, axis=0)
        sigma = epistemic_sigma
        if task != "P_glass":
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
        if task == "P_glass" and saved_multitask is not None and saved_multitask.probability:
            table["P_glass_calibrated"] = saved_multitask.probability.transform(values)
            table["P_glass_lower_bound"] = saved_multitask.probability.lower_bound(values)
    for index, column in enumerate(artifacts.composition_columns):
        table[column] = composition[:, index]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(json.dumps({"rows": len(table), "output": str(args.output), "active_tasks": artifacts.active_tasks}, indent=2))
    return 0


def _inverse_design_command(args: argparse.Namespace) -> int:
    config = _config(args.config) if args.config else _saved_config(args.model)
    frame = load_dataset(args.data, config.data)
    data = prepare_data(frame, config.data)
    _require_hardness_partitions(data)
    models = load_ensemble_models(args.model)
    calibration, _ = calibrate_uncertainty(
        models, data.calibration, data.hardness_mean, data.hardness_scale, config.uncertainty,
        config.training.seeds[0],
    )
    if calibration.status != "available":
        raise ValueError(
            f"Inverse design requires usable hardness calibration; status={calibration.status}, "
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
            lcb_multiplier=calibration.normalized_residual_quantile,
            seed=config.design.seed,
            design=config.design,
            multitask_calibration=multitask_calibration,
            hardness_alpha=config.uncertainty.alpha,
            hardness_calibration=calibration,
            expand_cqr_with_epistemic=config.uncertainty.expand_cqr_with_epistemic,
        )
        refined_composition = space.decoder.predict(refined_latent, verbose=0)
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
        args.refined_output.parent.mkdir(parents=True, exist_ok=True)
        refined.to_csv(args.refined_output, index=False)
    print(json.dumps({"candidates": len(candidates.table), "output": str(args.output)}, indent=2))
    return 0


def _require_hardness_partitions(data) -> None:
    counts = {
        name: int((partition.task_masks["hardness"] * (
            partition.protocol_target if name == "test" else 1.0
        )).sum())
        for name, partition in (("train", data.train), ("calibration", data.calibration), ("test", data.test))
    }
    insufficient = {name: count for name, count in counts.items() if count < 2}
    if insufficient:
        raise ValueError(f"Hardness/UQ pipeline requires at least two HV labels in each partition: {insufficient}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "predict":
        return _predict_command(args)
    if args.command == "inverse-design":
        return _inverse_design_command(args)
    config = _config(args.config)
    frame = load_dataset(args.data, config.data)
    data = prepare_data(frame, config.data)
    sizes = {
        "split_protocol": data.split_protocol,
        "conformal_guarantee": (
            "finite_sample_marginal" if data.split_protocol == "composition_source"
            else "empirical_ood_only_nonexchangeable"
        ),
        "train": len(data.train.row_index),
        "validation": len(data.validation.row_index),
        "calibration": len(data.calibration.row_index),
        "test": len(data.test.row_index),
        "elements": data.n_elements,
        "max_tokens": data.max_tokens,
        "descriptor_dim": data.descriptor_dim,
        "edge_dim": data.edge_dim,
        "global_numeric_dim": data.global_state_schema.numeric_dim,
        "global_categorical_cardinalities": data.global_state_schema.categorical_cardinalities,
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
    }
    if args.command == "inspect-data":
        print(json.dumps(sizes, indent=2))
        return 0

    _require_hardness_partitions(data)

    if args.seed is not None:
        seeds = tuple(range(args.seed, args.seed + len(config.training.seeds)))
        config = replace(config, training=replace(config.training, seeds=seeds))
    seed = config.training.seeds[0]
    result = train_ensemble(data, config)
    output = save_ensemble_artifacts(result, data, config, args.output)
    calibration, _ = calibrate_uncertainty(
        result.models, data.calibration, data.hardness_mean, data.hardness_scale, config.uncertainty, seed
    )
    multitask_calibration = calibrate_multitask(result.models, data, config.uncertainty, seed)
    distribution = predict_partition(
        result.models, data.test, data.hardness_mean, data.hardness_scale, config.uncertainty, seed
    )
    observed = data.test.task_masks["hardness"].astype(bool) & data.test.protocol_target.astype(bool)
    if observed.sum() < 2:
        raise ValueError("Test evaluation requires at least two observed hardness labels.")
    observed_distribution = PredictiveDistribution(
        samples=distribution.samples[:, observed],
        mean=distribution.mean[observed],
        standard_deviation=distribution.standard_deviation[observed],
        aleatoric_variance=(
            None if distribution.aleatoric_variance is None else distribution.aleatoric_variance[observed]
        ),
        epistemic_variance=(
            None if distribution.epistemic_variance is None else distribution.epistemic_variance[observed]
        ),
        lower_quantile=(
            None if distribution.lower_quantile is None else distribution.lower_quantile[observed]
        ),
        upper_quantile=(
            None if distribution.upper_quantile is None else distribution.upper_quantile[observed]
        ),
        uncertainty_kind=distribution.uncertainty_kind,
    )
    report = evaluate_distribution(data.test.hardness[observed], observed_distribution, calibration)
    report.save(output / "test_metrics.json")
    (output / "evaluation_context.json").write_text(json.dumps({
        "split_protocol": data.split_protocol,
        "conformal_guarantee": (
            "finite_sample_marginal" if data.split_protocol == "composition_source"
            else "empirical_ood_only_nonexchangeable"
        ),
        "hardness_calibration_status": calibration.status,
        "hardness_calibration_n": calibration.sample_count,
        "hardness_point_estimator": (
            "tail_aware_gate_between_q50_and_upper_quantile"
            if config.model.hardness_uncertainty_mode == "cqr"
            else "conditional_mean"
        ),
        "hardness_point_upper_quantile": (
            config.model.hardness_point_upper_quantile
            if config.model.hardness_uncertainty_mode == "cqr"
            else None
        ),
        "hardness_primary_point_metric": (
            "rmse_with_upper_tail_mae_diagnostics"
            if config.model.hardness_uncertainty_mode == "cqr"
            else "rmse"
        ),
        "uncertainty_kind": distribution.uncertainty_kind,
        "uncertainty_backend": config.uncertainty.backend,
        "trained_member_count": len(result.models),
        "stochastic_evaluation_passes": (
            config.uncertainty.evaluation_passes
            if config.uncertainty.backend == "mc_dropout"
            else 1
        ),
        "parameters_per_member": int(result.models[0].count_params()),
        "trainable_parameters_per_member": int(sum(
            np.prod(variable.shape) for variable in result.models[0].trainable_weights
        )),
        "composition_encoder": config.model.composition_encoder,
        "latent_type": "vib" if config.model.use_vib else "deterministic",
        "latent_factorization": "factorized" if config.model.factorized_latent else "single",
        "decoder_type": config.model.decoder_type,
        "cqr_ensemble_aggregation": (
            "vincentized_quantiles_plus_epistemic_expansion"
            if config.model.hardness_uncertainty_mode == "cqr"
            and config.uncertainty.expand_cqr_with_epistemic
            else "not_applicable_or_plain_vincentization"
        ),
    }, indent=2), encoding="utf-8")
    prediction_table(
        data.test.hardness[observed], observed_distribution, calibration, data.test.row_index[observed]
    ).to_csv(
        output / "test_predictions.csv", index=False
    )
    member_predictions = predict_output_samples(
        result.models,
        partition_model_inputs(data.test),
        config.uncertainty.evaluation_passes,
        seed + 100_000,
    )
    multitask_predictions = {
        task: np.mean(
            [np.asarray(prediction[task], dtype=np.float32) for prediction in member_predictions], axis=0
        )
        for task in ("P_glass", "Tg", "Tx", "Tl", "Delta_Tx", "Dc", "E", "rho")
    }
    for task in multitask_predictions:
        if task not in data.active_tasks:
            multitask_predictions[task] = np.full_like(multitask_predictions[task], np.nan)
    if (
        multitask_calibration.probability is not None
        and multitask_calibration.probability.status == "available"
        and "P_glass" in data.active_tasks
    ):
        multitask_predictions["P_glass"] = multitask_calibration.probability.transform(
            multitask_predictions["P_glass"]
        ).reshape(-1, 1)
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
    print(json.dumps({**sizes, **report.to_dict(), "multitask": multitask_metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
