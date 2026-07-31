"""Resolve and run the controlled VIBANN ablation matrix.

The script never shares fitted artifacts between experiments. Use ``--dry-run``
to materialize all resolved configurations without launching training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def _merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible VIBANN ablations.")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("configs/ablations/manifest.json"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--only", nargs="*", help="Optional experiment names.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    root = args.manifest.resolve().parents[2]
    base_path = root / manifest["base_config"]
    base = json.loads(base_path.read_text(encoding="utf-8"))
    selected = set(args.only or manifest["experiments"])
    unknown = selected.difference(manifest["experiments"])
    if unknown:
        raise ValueError(f"Unknown ablation experiments: {sorted(unknown)}")

    resolved_root = args.output / "resolved_configs"
    resolved_root.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, object]] = []
    for name, override in manifest["experiments"].items():
        if name not in selected:
            continue
        config = _merge(base, override)
        config_path = resolved_root / f"{name}.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        run_output = args.output / name
        command = [
            sys.executable, "-m", "VIBANN.cli", "train", "--data", str(args.data),
            "--config", str(config_path), "--output", str(run_output),
        ]
        record: dict[str, object] = {"name": name, "config": str(config_path), "output": str(run_output)}
        if not args.dry_run:
            completed = subprocess.run(command, cwd=root, check=False)
            record["return_code"] = completed.returncode
            if completed.returncode != 0:
                runs.append(record)
                (args.output / "ablation_runs.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")
                return completed.returncode
        runs.append(record)
    (args.output / "ablation_runs.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")
    if not args.dry_run:
        summary: dict[str, object] = {}
        for record in runs:
            run_output = Path(str(record["output"]))
            metrics_path = run_output / "test_metrics.json"
            multitask_path = run_output / "test_multitask_metrics.json"
            context_path = run_output / "evaluation_context.json"
            summary[str(record["name"])] = {
                "hardness": json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else None,
                "multitask": json.loads(multitask_path.read_text(encoding="utf-8")) if multitask_path.is_file() else None,
                "context": json.loads(context_path.read_text(encoding="utf-8")) if context_path.is_file() else None,
            }
        (args.output / "ablation_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
