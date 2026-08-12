"""Resolve and optionally run one-factor HEA ablation experiments."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

from VIBANN.config import ExperimentConfig


def _merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("configs/ablations/manifest.json"))
    parser.add_argument("--data", type=Path, default=Path("data/New_HEA_dataset.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/ablations"))
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    base_path = Path(manifest["base_config"])
    base = json.loads(base_path.read_text(encoding="utf-8"))
    base = _merge(base, manifest.get("base_override", {}))
    selected = set(args.only)
    unknown = selected.difference(manifest["experiments"])
    if unknown:
        raise ValueError(f"Unknown ablation names: {sorted(unknown)}")

    for name, override in manifest["experiments"].items():
        if selected and name not in selected:
            continue
        run_dir = args.output / name
        run_dir.mkdir(parents=True, exist_ok=True)
        resolved_path = run_dir / "resolved_config.json"
        resolved = _merge(base, override)
        resolved_path.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
        ExperimentConfig.load(resolved_path)
        print(json.dumps({"experiment": name, "config": str(resolved_path), "dry_run": args.dry_run}))
        if not args.dry_run:
            subprocess.run(
                [
                    sys.executable, "-m", "VIBANN.cli", "train",
                    "--data", str(args.data),
                    "--config", str(resolved_path),
                    "--output", str(run_dir / "model"),
                ],
                check=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
