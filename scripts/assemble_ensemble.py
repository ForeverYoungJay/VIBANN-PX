"""Validate independently trained members and assemble one ensemble artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from VIBANN.config import ExperimentConfig


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()

    config = ExperimentConfig.load(args.config)
    root = args.model
    entries: list[dict[str, int | str]] = []
    reference_splits: dict[str, np.ndarray] | None = None
    reference_fingerprint: dict | None = None

    for index, seed in enumerate(config.training.seeds, start=1):
        member = root / f"member_{index}"
        required = (
            member / "model.keras",
            member / "scalers.npz",
            member / "split_indices.npz",
            member / "data_fingerprint.json",
            member / "run.json",
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Member {index} is incomplete: {missing}")

        run = json.loads((member / "run.json").read_text(encoding="utf-8"))
        if int(run["seed"]) != seed:
            raise ValueError(f"Member {index} has seed {run['seed']}, expected {seed}")

        with np.load(member / "split_indices.npz") as saved:
            splits = {name: np.asarray(saved[name]) for name in saved.files}
        if reference_splits is None:
            reference_splits = splits
        elif any(
            name not in splits or not np.array_equal(values, splits[name])
            for name, values in reference_splits.items()
        ):
            raise ValueError(f"Member {index} was trained with a different data split")

        fingerprint = json.loads(
            (member / "data_fingerprint.json").read_text(encoding="utf-8")
        )
        if reference_fingerprint is None:
            reference_fingerprint = fingerprint
        elif fingerprint != reference_fingerprint:
            raise ValueError(f"Member {index} was trained on a different dataset")

        entries.append({"index": index, "seed": seed, "path": member.name})

    root.mkdir(parents=True, exist_ok=True)
    (root / "ensemble.json").write_text(
        json.dumps({"member_count": len(entries), "members": entries}, indent=2),
        encoding="utf-8",
    )
    config.save(root / "config.json")
    (root / "data_fingerprint.json").write_text(
        json.dumps(reference_fingerprint, indent=2), encoding="utf-8"
    )
    print(json.dumps({"model": str(root), "members": entries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
