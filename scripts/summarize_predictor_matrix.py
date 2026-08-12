"""Summarize architecture/split diagnostics with paired bootstrap intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


EXPERIMENTS = (
    "strict_a_mlp_mse", "strict_b_transformer_mse", "strict_c_parallel_cqr",
    "strict_d1_decoder", "strict_d2_vib", "strict_d3_multitask", "strict_full_gate",
    "group_a_mlp_mse", "group_b_transformer_mse", "group_full_gate",
    "bajpai_a_mlp_mse", "bajpai_b_transformer_mse", "bajpai_full_gate",
)
PAIRS = (
    ("strict_b_transformer_mse", "strict_a_mlp_mse"),
    ("strict_c_parallel_cqr", "strict_b_transformer_mse"),
    ("strict_d1_decoder", "strict_c_parallel_cqr"),
    ("strict_d2_vib", "strict_d1_decoder"),
    ("strict_d3_multitask", "strict_d2_vib"),
    ("strict_full_gate", "strict_d3_multitask"),
    ("group_b_transformer_mse", "group_a_mlp_mse"),
    ("group_full_gate", "group_b_transformer_mse"),
    ("bajpai_b_transformer_mse", "bajpai_a_mlp_mse"),
    ("bajpai_full_gate", "bajpai_b_transformer_mse"),
)


def _metrics(frame: pd.DataFrame) -> dict[str, float]:
    error = frame["predicted"].to_numpy() - frame["observed"].to_numpy()
    return {
        "r2": float(r2_score(frame["observed"], frame["predicted"])),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
    }


def _paired(candidate: pd.DataFrame, reference: pd.DataFrame, seed: int = 20260811) -> dict:
    joined = candidate.merge(reference, on="row_index", suffixes=("_candidate", "_reference"))
    if len(joined) != len(candidate) or len(joined) != len(reference):
        raise ValueError("Paired experiments do not contain identical test rows")
    if not np.array_equal(joined["group_candidate"], joined["group_reference"]):
        raise ValueError("Paired experiments do not contain identical bootstrap groups")
    units = joined["group_candidate"].to_numpy()
    unique = np.unique(units)
    rng = np.random.default_rng(seed)

    def delta(sample: pd.DataFrame) -> np.ndarray:
        c = sample.rename(columns={"observed_candidate": "observed", "predicted_candidate": "predicted"})
        r = sample.rename(columns={"observed_reference": "observed", "predicted_reference": "predicted"})
        cm = _metrics(c[["observed", "predicted"]])
        rm = _metrics(r[["observed", "predicted"]])
        return np.asarray([cm["r2"] - rm["r2"], cm["mae"] - rm["mae"], cm["rmse"] - rm["rmse"]])

    boot = []
    for _ in range(4000):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        blocks = [joined[units == unit] for unit in sampled]
        boot.append(delta(pd.concat(blocks, ignore_index=True)))
    values = delta(joined)
    intervals = np.quantile(np.asarray(boot), [0.025, 0.975], axis=0)
    names = ("delta_r2", "delta_mae", "delta_rmse")
    return {
        name: {"estimate": float(values[i]), "ci95": intervals[:, i].tolist()}
        for i, name in enumerate(names)
    } | {"paired_rows": len(joined), "bootstrap_units": len(unique)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/predictor_matrix"))
    args = parser.parse_args()
    frames = {
        name: pd.read_csv(args.root / name / "model" / "test_YS_point_predictions.csv")
        for name in EXPERIMENTS
    }
    summary = {name: _metrics(frame) | {"test_rows": len(frame)} for name, frame in frames.items()}
    comparisons = {
        f"{candidate}_vs_{reference}": _paired(frames[candidate], frames[reference])
        for candidate, reference in PAIRS
    }
    payload = {"experiments": summary, "paired_comparisons": comparisons}
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "matrix_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame.from_dict(summary, orient="index").to_csv(args.root / "matrix_summary.csv")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
