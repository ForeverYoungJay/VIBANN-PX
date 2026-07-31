"""Materialize and run family/base/process/time external-validation protocols."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def _run(root: Path, data: Path, output: Path, base: dict, name: str, data_override: dict,
         dry_run: bool) -> int:
    config = json.loads(json.dumps(base))
    config["data"].update(data_override)
    config_path = output / "resolved_configs" / f"{name}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    if dry_run:
        return 0
    command = [sys.executable, "-m", "VIBANN.cli", "train", "--data", str(data),
               "--config", str(config_path), "--output", str(output / name)]
    return subprocess.run(command, cwd=root, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VIBANN external-validation protocols.")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/paper_baseline.json"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--families", nargs="*", help="Comma-separated exact families, e.g. B,Fe,Nb")
    parser.add_argument("--base-elements", nargs="*")
    parser.add_argument("--process", nargs="*", help="Entries formatted as column=value")
    parser.add_argument("--temporal-cutoffs", nargs="*", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.config.resolve().parents[1]
    base = json.loads(args.config.read_text(encoding="utf-8"))
    jobs: list[tuple[str, dict]] = []
    for value in args.families or ():
        family = sorted(item.strip() for item in value.split(",") if item.strip())
        jobs.append(("leave_family_" + "-".join(family),
                     {"split_protocol": "leave_family_out", "holdout_family": family}))
    for element in args.base_elements or ():
        jobs.append((f"leave_base_{element}",
                     {"split_protocol": "leave_base_element_out", "holdout_base_element": element}))
    for item in args.process or ():
        if "=" not in item:
            raise ValueError("--process entries must use column=value.")
        column, value = item.split("=", 1)
        jobs.append((f"leave_process_{column}_{value}", {
            "split_protocol": "leave_process_out", "holdout_process_column": column,
            "holdout_process_value": value,
        }))
    for cutoff in args.temporal_cutoffs or ():
        jobs.append((f"temporal_after_{cutoff}",
                     {"split_protocol": "temporal", "temporal_cutoff": cutoff}))
    if not jobs:
        raise ValueError("Specify at least one family, base element, process, or temporal cutoff.")
    records: list[dict[str, object]] = []
    for name, override in jobs:
        code = _run(root, args.data, args.output, base, name, override, args.dry_run)
        records.append({"name": name, "data_override": override, "return_code": code})
        if code:
            break
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "external_validation_runs.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )
    if not args.dry_run:
        summary: dict[str, object] = {}
        for record in records:
            run_output = args.output / str(record["name"])
            metrics = run_output / "test_metrics.json"
            multitask = run_output / "test_multitask_metrics.json"
            context = run_output / "evaluation_context.json"
            summary[str(record["name"])] = {
                "hardness": json.loads(metrics.read_text(encoding="utf-8")) if metrics.is_file() else None,
                "multitask": json.loads(multitask.read_text(encoding="utf-8")) if multitask.is_file() else None,
                "context": json.loads(context.read_text(encoding="utf-8")) if context.is_file() else None,
            }
        (args.output / "external_validation_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    return int(records[-1]["return_code"] if records else 0)


if __name__ == "__main__":
    raise SystemExit(main())
