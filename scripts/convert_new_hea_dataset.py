#!/usr/bin/env python3
"""Convert the supplied HEA workbook into the canonical VIBANN-PX CSV schema."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ELEMENTS = (
    "Al", "B", "C", "Co", "Cr", "Cu", "Fe", "Ga", "Ge", "Hf", "Li", "Mg", "Mn", "Mo",
    "Nb", "Ni", "Pd", "Re", "Sc", "Si", "Sn", "Ta", "Ti", "V", "W", "Y", "Zn", "Zr",
)
DOI_PATTERN = re.compile(r"(?:https?://)?(?:dx\.)?doi\.org/|^10\.\d{4,9}/", re.IGNORECASE)


def _is_doi(value: object) -> bool:
    return isinstance(value, str) and bool(DOI_PATTERN.search(value.strip()))


def _normalize_doi(value: object) -> str:
    text = str(value).strip()
    text = re.sub(
        r"^(?:https?://)?(?:dx\.)?doi\.org/", "", text, flags=re.IGNORECASE
    )
    return text.lower().rstrip(". ")


def convert(
    source: Path,
    destination: Path,
    simplex_tolerance: float = 0.02,
    rejected_output: Path | None = None,
) -> pd.DataFrame:
    frame = pd.read_excel(source, sheet_name="All", engine="openpyxl")
    missing = sorted(set(ELEMENTS).difference(frame.columns))
    if missing:
        raise ValueError(f"Workbook is missing expected element columns: {missing}")

    # The workbook table ends with two MIN/MAX formula rows. They have no
    # composition and are summary cells, not material records.
    composition_present = frame.loc[:, ELEMENTS].notna().any(axis=1)
    frame = frame.loc[composition_present].copy()
    composition_sum = frame.loc[:, ELEMENTS].sum(axis=1)
    rejected_mask = (composition_sum - 1.0).abs() > simplex_tolerance + 1.0e-12
    source_excel_rows = frame.index.to_numpy() + 2

    unnamed = [column for column in frame.columns if str(column).startswith("Unnamed:")]
    if len(unnamed) != 2:
        raise ValueError(f"Expected exactly two unnamed provenance columns, found {unnamed}")
    raw_process = frame[unnamed[0]].copy()
    raw_reference = frame[unnamed[1]].copy()

    frame = frame.rename(columns={
        "Phase": "phase",
        "% rolling": "rolling_pct",
        "Annealing Temperature (K)": "T_anneal",
        "Annealing time (min)": "t_anneal",
        "%E": "elongation_pct",
    })
    frame = frame.drop(columns=unnamed)

    frame["process_route"] = raw_process.where(~raw_process.map(_is_doi))
    source_ids: list[object] = []
    notes: list[object] = []
    for first, second in zip(raw_process, raw_reference):
        doi_values = [_normalize_doi(value) for value in (first, second) if _is_doi(value)]
        note_values = [
            str(value).strip()
            for value in (second,)
            if pd.notna(value) and not _is_doi(value) and str(value).strip()
        ]
        source_ids.append(" | ".join(doi_values) if doi_values else None)
        notes.append(" | ".join(note_values) if note_values else None)
    frame["source_id"] = source_ids
    frame["notes"] = notes
    # Preserve both ambiguous source cells verbatim for auditability.
    frame["source_raw_1"] = raw_process.to_numpy()
    frame["source_raw_2"] = raw_reference.to_numpy()

    rejected = frame.loc[rejected_mask].copy()
    rejected.insert(0, "source_excel_row", source_excel_rows[rejected_mask.to_numpy()])
    rejected.insert(1, "composition_sum", composition_sum.loc[rejected_mask].to_numpy())
    rejected.insert(
        2,
        "simplex_deviation",
        (composition_sum.loc[rejected_mask] - 1.0).abs().to_numpy(),
    )
    frame = frame.loc[~rejected_mask].copy()

    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    audit_path = rejected_output or destination.with_name(
        f"{destination.stem}_rejected_simplex{destination.suffix}"
    )
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    rejected.to_csv(audit_path, index=False)
    return frame


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--simplex-tolerance", type=float, default=0.02)
    parser.add_argument("--rejected-output", type=Path)
    args = parser.parse_args()
    if not 0.0 <= args.simplex_tolerance < 1.0:
        parser.error("--simplex-tolerance must be in [0, 1)")
    frame = convert(
        args.source,
        args.destination,
        simplex_tolerance=args.simplex_tolerance,
        rejected_output=args.rejected_output,
    )
    print(f"wrote {len(frame)} rows and {len(frame.columns)} columns to {args.destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
