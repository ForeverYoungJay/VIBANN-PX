"""Evaluate the same ensemble point predictor on every data partition."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from VIBANN.config import ExperimentConfig
from VIBANN.data import load_dataset, partition_model_inputs, prepare_data
from VIBANN.evaluation import regression_metrics
from VIBANN.training import load_ensemble_models


def _predict(models, partition, task: str, mean: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
    inputs = partition_model_inputs(partition)
    members = np.stack([
        np.asarray(model.predict(inputs, verbose=0)[task]).reshape(-1) * scale + mean
        for model in models
    ])
    return members.mean(axis=0), members


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()

    config = ExperimentConfig.load(args.config)
    data = prepare_data(load_dataset(args.data, config.data), config.data)
    models = load_ensemble_models(args.model)
    task = config.data.primary_task
    mean, scale = data.task_means[task], data.task_scales[task]
    reports: dict[str, dict] = {}

    for name in ("train", "validation", "calibration", "test"):
        partition = getattr(data, name)
        predicted, member_predictions = _predict(models, partition, task, mean, scale)
        observed_mask = partition.task_masks[task].astype(bool)
        if name == "test":
            observed_mask &= partition.protocol_target.astype(bool)
        observed = partition.task_targets[task] * scale + mean
        y, p = observed[observed_mask], predicted[observed_mask]
        ensemble_metrics = asdict(regression_metrics(y, p))
        member_metrics = [
            asdict(regression_metrics(y, member[observed_mask]))
            for member in member_predictions
        ]
        tail = {}
        for fraction in (0.20, 0.10):
            threshold = float(np.quantile(y, 1.0 - fraction))
            selected = y >= threshold
            tail[f"top_{int(100 * fraction)}_percent"] = asdict(
                regression_metrics(y[selected], p[selected])
            )
        reports[name] = {
            "ensemble": ensemble_metrics,
            "members": member_metrics,
            **tail,
        }
        pd.DataFrame({
            "row_index": partition.row_index[observed_mask],
            "group": partition.group[observed_mask],
            "observed": y,
            "predicted": p,
            "residual": p - y,
        }).to_csv(args.model / f"{name}_{task}_point_predictions.csv", index=False)

    payload = {
        "role": (
            "diagnostic_comparability_only"
            if config.data.split_protocol == "bajpai_kmeans_stratified"
            else "formal" if config.data.split_protocol == "composition_source"
            else "intermediate_diagnostic"
        ),
        "split_protocol": config.data.split_protocol,
        "composition_encoder": config.model.composition_encoder,
        "primary_uncertainty_mode": config.model.primary_uncertainty_mode,
        "primary_point_estimator": config.model.primary_point_estimator,
        "use_vib": config.model.use_vib,
        "task_loss_weights": config.training.task_loss_weights,
        "alloy_descriptor_loss_weight": config.training.alloy_descriptor_loss_weight,
        "member_count": len(models),
        "partitions": reports,
    }
    (args.model / "point_diagnostics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
