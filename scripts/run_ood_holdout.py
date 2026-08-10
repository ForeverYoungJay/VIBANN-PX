"""Materialize, inspect, run, and summarize HEA OOD holdout protocols."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import subprocess
import sys

from VIBANN.config import ExperimentConfig


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip()).strip("-")


def _jobs(args: argparse.Namespace) -> list[tuple[str, dict[str, object]]]:
    jobs: list[tuple[str, dict[str, object]]] = []
    if args.baseline:
        jobs.append(("composition_source", {"split_protocol": "composition_source"}))
    for value in args.families:
        family = sorted(item.strip() for item in value.split(",") if item.strip())
        if not family:
            raise ValueError("--families entries must contain at least one element.")
        jobs.append(("leave_family_" + "-".join(family), {
            "split_protocol": "leave_family_out", "holdout_family": family,
        }))
    for element in args.base_elements:
        jobs.append((f"leave_base_{_slug(element)}", {
            "split_protocol": "leave_base_element_out",
            "holdout_base_element": element,
        }))
    for item in args.process:
        if "=" not in item:
            raise ValueError("--process entries must use column=value.")
        column, value = item.split("=", 1)
        jobs.append((f"leave_process_{_slug(column)}_{_slug(value)}", {
            "split_protocol": "leave_process_out",
            "holdout_process_column": column,
            "holdout_process_value": value,
        }))
    for cutoff in args.temporal_cutoffs:
        jobs.append((f"temporal_after_{cutoff}", {
            "split_protocol": "temporal",
            "temporal_column": args.temporal_column,
            "temporal_cutoff": cutoff,
        }))
    if not jobs:
        raise ValueError("No OOD holdout protocol was selected.")
    names = [name for name, _ in jobs]
    if len(names) != len(set(names)):
        raise ValueError("External-validation job names must be unique.")
    return jobs


def _resolved_config(base: dict, data_override: dict[str, object]) -> dict:
    resolved = deepcopy(base)
    resolved.setdefault("data", {}).update(data_override)
    return resolved


def _run_command(command: list[str], root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=root, check=False, text=True, capture_output=True)


def _load_if_present(path: Path) -> object | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run leakage-closed composition/source and OOD validation protocols."
    )
    parser.add_argument("--data", type=Path, default=Path("data/New_HEA_dataset.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/new_hea_dataset.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/ood_holdout"))
    parser.add_argument("--baseline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--families", nargs="*", default=[])
    parser.add_argument("--base-elements", nargs="*", default=[])
    parser.add_argument("--process", nargs="*", default=[], help="Entries formatted column=value")
    parser.add_argument("--temporal-cutoffs", nargs="*", type=int, default=[])
    parser.add_argument("--temporal-column", default="year")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    config_path = args.config if args.config.is_absolute() else root / args.config
    data_path = args.data if args.data.is_absolute() else root / args.data
    output = args.output if args.output.is_absolute() else root / args.output
    base = json.loads(config_path.read_text(encoding="utf-8"))
    primary = str(base.get("data", {}).get("primary_task", "YS"))
    records: list[dict[str, object]] = []

    for name, override in _jobs(args):
        run_dir = output / name
        run_dir.mkdir(parents=True, exist_ok=True)
        resolved_path = run_dir / "resolved_config.json"
        resolved = _resolved_config(base, override)
        resolved_path.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
        ExperimentConfig.load(resolved_path)
        record: dict[str, object] = {
            "name": name,
            "data_override": override,
            "resolved_config": str(resolved_path),
            "status": "configured" if args.dry_run else "pending",
        }
        if not args.dry_run:
            inspect_command = [
                sys.executable, "-m", "VIBANN.cli", "inspect-data",
                "--data", str(data_path), "--config", str(resolved_path),
            ]
            inspected = _run_command(inspect_command, root)
            record["inspect_return_code"] = inspected.returncode
            if inspected.returncode == 0:
                diagnostics = json.loads(inspected.stdout)
                (run_dir / "split_diagnostics.json").write_text(
                    json.dumps(diagnostics, indent=2), encoding="utf-8"
                )
                record["split_diagnostics"] = diagnostics
                record["status"] = "inspected"
            else:
                record["status"] = "inspect_failed"
                record["stderr"] = inspected.stderr
            if inspected.returncode == 0 and not args.inspect_only:
                train_command = [
                    sys.executable, "-m", "VIBANN.cli", "train",
                    "--data", str(data_path), "--config", str(resolved_path),
                    "--output", str(run_dir / "model"),
                ]
                trained = subprocess.run(train_command, cwd=root, check=False)
                record["train_return_code"] = trained.returncode
                record["status"] = "completed" if trained.returncode == 0 else "train_failed"
        records.append(record)
        if str(record["status"]).endswith("failed") and not args.continue_on_error:
            break

    output.mkdir(parents=True, exist_ok=True)
    (output / "ood_holdout_runs.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )
    summary: dict[str, object] = {}
    for record in records:
        model_dir = output / str(record["name"]) / "model"
        summary[str(record["name"])] = {
            "status": record["status"],
            "split_diagnostics": record.get("split_diagnostics"),
            "primary": _load_if_present(model_dir / f"test_{primary}_metrics.json"),
            "auxiliary_uncertainty": _load_if_present(
                model_dir / "test_auxiliary_uncertainty_metrics.json"
            ),
            "multitask": _load_if_present(model_dir / "test_multitask_metrics.json"),
            "context": _load_if_present(model_dir / "evaluation_context.json"),
        }
    (output / "ood_holdout_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    failures = sum(str(record["status"]).endswith("failed") for record in records)
    print(json.dumps({"runs": records, "summary": str(output / "ood_holdout_summary.json")}, indent=2))
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
