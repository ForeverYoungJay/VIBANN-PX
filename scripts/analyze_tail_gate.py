"""Diagnose how a q50--q95 point gate uses its permitted upper range."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(path: Path, tail_quantile: float) -> dict[str, float | int | str]:
    table = pd.read_csv(path)
    required = {"observed_YS", "predicted_YS", "q50_YS", "q95_YS"}
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    observed = table["observed_YS"].to_numpy(dtype=np.float64)
    point = table["predicted_YS"].to_numpy(dtype=np.float64)
    q50 = table["q50_YS"].to_numpy(dtype=np.float64)
    q95 = table["q95_YS"].to_numpy(dtype=np.float64)
    width = q95 - q50
    valid = width > 1.0e-8
    ratio = np.full(len(table), np.nan, dtype=np.float64)
    ratio[valid] = (point[valid] - q50[valid]) / width[valid]
    threshold = float(np.quantile(observed, tail_quantile))
    tail = observed >= threshold

    def fraction(mask: np.ndarray) -> float:
        return float(np.mean(mask)) if mask.size else float("nan")

    return {
        "predictions": str(path),
        "rows": int(len(table)),
        "valid_gate_rows": int(valid.sum()),
        "tail_quantile": float(tail_quantile),
        "tail_threshold_YS": threshold,
        "gate_ratio_mean": float(np.nanmean(ratio)),
        "gate_ratio_median": float(np.nanmedian(ratio)),
        "gate_ratio_p90": float(np.nanquantile(ratio, 0.90)),
        "gate_ratio_ge_0.90": fraction(ratio[valid] >= 0.90),
        "gate_ratio_ge_0.95": fraction(ratio[valid] >= 0.95),
        "gate_ratio_ge_0.99": fraction(ratio[valid] >= 0.99),
        "tail_gate_ratio_mean": float(np.nanmean(ratio[tail])),
        "tail_gate_ratio_ge_0.90": fraction(ratio[tail & valid] >= 0.90),
        "observed_above_q95": fraction(observed > q95),
        "tail_observed_above_q95": fraction(observed[tail] > q95[tail]),
        "point_standard_deviation": float(np.std(point)),
        "observed_standard_deviation": float(np.std(observed)),
        "q95_mean": float(np.mean(q95)),
        "point_mean": float(np.mean(point)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--tail-quantile", type=float, default=0.80)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0.0 < args.tail_quantile < 1.0:
        raise ValueError("--tail-quantile must be in (0, 1)")
    if args.names is not None and len(args.names) != len(args.predictions):
        raise ValueError("--names must match the number of prediction files")
    names = args.names or [path.parent.parent.name for path in args.predictions]
    result = {
        name: summarize(path, args.tail_quantile)
        for name, path in zip(names, args.predictions)
    }
    payload = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
