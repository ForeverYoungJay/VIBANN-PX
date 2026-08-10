#!/usr/bin/env python3
"""Add composition-weighted elemental-property descriptors to an alloy CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROPERTY_STATISTICS = {
    "metallic_radius": ("RM_avg",),
    "electronegativity": ("chi_avg",),
    "shear_modulus": ("G_avg",),
    "bulk_modulus": ("B_avg",),
    "atomic_volume": ("atomic_volume_avg", "atomic_volume_std"),
    "d_valence_electrons": ("d_electron_avg", "d_electron_std"),
    "mendeleev_number": ("Mendeleev_avg", "Mendeleev_std", "Mendeleev_range"),
    "dipole_polarizability": ("polarizability_avg", "polarizability_std"),
    "first_ionization_energy": ("IE1_avg", "IE1_std"),
    "electron_affinity": ("electron_affinity_avg", "electron_affinity_std"),
}


def add_descriptors(
    frame: pd.DataFrame,
    element_descriptors: pd.DataFrame,
    elements: tuple[str, ...],
) -> pd.DataFrame:
    missing_elements = sorted(set(elements).difference(frame.columns))
    if missing_elements:
        raise ValueError(f"Alloy table is missing composition columns: {missing_elements}")
    table = element_descriptors.set_index("element")
    missing_rows = sorted(set(elements).difference(table.index))
    if missing_rows:
        raise ValueError(f"Element descriptor table is missing rows: {missing_rows}")

    fractions = frame.loc[:, elements].to_numpy(dtype=float)
    if not np.isfinite(fractions).all() or (fractions < 0).any():
        raise ValueError("Composition columns must be finite and non-negative.")
    totals = fractions.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("Every alloy must contain at least one positive element fraction.")
    fractions = fractions / totals
    active = fractions > 0
    result = frame.copy()

    for property_name, output_names in PROPERTY_STATISTICS.items():
        if property_name not in table:
            raise ValueError(f"Element descriptor table lacks '{property_name}'.")
        values = table.loc[list(elements), property_name].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Element property '{property_name}' contains non-finite values.")
        mean = fractions @ values
        result[output_names[0]] = mean
        if len(output_names) >= 2:
            variance = np.sum(fractions * (values[None, :] - mean[:, None]) ** 2, axis=1)
            result[output_names[1]] = np.sqrt(np.maximum(variance, 0.0))
        if len(output_names) == 3:
            row_min = np.where(active, values[None, :], np.inf).min(axis=1)
            row_max = np.where(active, values[None, :], -np.inf).max(axis=1)
            result[output_names[2]] = row_max - row_min

    vec = table.loc[list(elements), "vec"].to_numpy(dtype=float)
    d_electrons = table.loc[list(elements), "d_valence_electrons"].to_numpy(dtype=float)
    vec_mean = fractions @ vec
    result["d_valence_fraction"] = np.divide(
        fractions @ d_electrons,
        vec_mean,
        out=np.zeros(len(frame), dtype=float),
        where=vec_mean > 0,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("element_descriptors", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--elements", nargs="+")
    args = parser.parse_args()
    frame = pd.read_csv(args.source)
    descriptors = pd.read_csv(args.element_descriptors)
    elements = tuple(args.elements or descriptors["element"].astype(str).tolist())
    enriched = add_descriptors(frame, descriptors, elements)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(args.destination, index=False)
    print(f"wrote {len(enriched)} rows and {len(enriched.columns)} columns to {args.destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
