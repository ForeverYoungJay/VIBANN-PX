"""Leakage-closed ExtraTrees baselines on the exact VIBANN split."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from VIBANN.config import ExperimentConfig
from VIBANN.data import load_dataset, prepare_data
from VIBANN.evaluation import regression_metrics


def report(observed: np.ndarray, predicted: np.ndarray) -> dict[str, object]:
    result = {"overall": asdict(regression_metrics(observed, predicted))}
    for label, fraction in (("top_20_percent", 0.20), ("top_10_percent", 0.10)):
        selected = observed >= np.quantile(observed, 1.0 - fraction)
        result[label] = asdict(regression_metrics(observed[selected], predicted[selected]))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-phase", action="store_true")
    args = parser.parse_args()

    config = ExperimentConfig.load(args.config)
    frame = load_dataset(args.data, config.data)
    data = prepare_data(frame, config.data)
    numeric = [
        *config.data.element_columns,
        *config.data.alloy_descriptor_columns,
        *config.data.process_numeric_columns,
    ]
    categorical = list(config.data.process_categorical_columns)
    if args.include_phase and "phase" not in categorical:
        categorical.append("phase")
    columns = numeric + categorical
    train_rows = data.train.row_index
    validation_rows = data.validation.row_index
    test_rows = data.test.row_index[data.test.protocol_target.astype(bool)]
    target = config.data.yield_strength_column

    train_mask = frame.loc[train_rows, target].notna().to_numpy()
    validation_mask = frame.loc[validation_rows, target].notna().to_numpy()
    test_mask = frame.loc[test_rows, target].notna().to_numpy()
    train_rows = train_rows[train_mask]
    validation_rows = validation_rows[validation_mask]
    test_rows = test_rows[test_mask]

    transformer = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    member_predictions: list[np.ndarray] = []
    validation_predictions: list[np.ndarray] = []
    for seed in config.training.seeds:
        estimator = Pipeline([
            ("features", transformer),
            ("model", ExtraTreesRegressor(
                n_estimators=1000,
                min_samples_leaf=2,
                max_features=0.8,
                n_jobs=-1,
                random_state=seed,
            )),
        ])
        estimator.fit(frame.loc[train_rows, columns], frame.loc[train_rows, target])
        validation_predictions.append(estimator.predict(frame.loc[validation_rows, columns]))
        member_predictions.append(estimator.predict(frame.loc[test_rows, columns]))

    validation_observed = frame.loc[validation_rows, target].to_numpy(dtype=np.float64)
    test_observed = frame.loc[test_rows, target].to_numpy(dtype=np.float64)
    validation_mean = np.mean(validation_predictions, axis=0)
    test_mean = np.mean(member_predictions, axis=0)
    result = {
        "model": "ExtraTreesRegressor",
        "include_phase": bool(args.include_phase),
        "split_protocol": data.split_protocol,
        "seeds": list(config.training.seeds),
        "validation": report(validation_observed, validation_mean),
        "test": report(test_observed, test_mean),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame({
        "source_row": test_rows,
        "observed_YS": test_observed,
        "predicted_YS": test_mean,
    }).to_csv(args.output / "test_YS_predictions.csv", index=False)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
