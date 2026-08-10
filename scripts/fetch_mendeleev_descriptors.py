#!/usr/bin/env python3
"""Export traceable element descriptors from the bundled Mendeleev database."""

from __future__ import annotations

import argparse
import json
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ELEMENTS = (
    "Al", "B", "C", "Co", "Cr", "Cu", "Fe", "Ga", "Ge", "Hf", "Li", "Mg", "Mn", "Mo",
    "Nb", "Ni", "Pd", "Re", "Sc", "Si", "Sn", "Ta", "Ti", "V", "W", "Y", "Zn", "Zr",
)
KJ_PER_MOL_PER_EV_PER_ATOM = 96.4853321233


def _phase_change_temperatures(phase_transitions: pd.DataFrame) -> pd.DataFrame:
    """Choose one solid-to-fluid transition temperature per element.

    Mendeleev records no conventional melting point for carbon. In that one
    case its solid/gas triple-point temperature is the physically meaningful
    phase-change proxy.
    """
    rows: list[dict[str, object]] = []
    for atomic_number, group in phase_transitions.groupby("atomic_number", sort=False):
        conventional = group.loc[group["melting_point"].notna() & (group["is_transition"] != 1)]
        if not conventional.empty:
            row = conventional.sort_values(["allotrope"], na_position="first").iloc[0]
            rows.append({
                "atomic_number": atomic_number,
                "melting_point": float(row["melting_point"]),
                "melting_point_source": "phasetransitions.melting_point",
            })
            continue
        sublimation = group.loc[
            (group["is_sublimation_point"] == 1) & group["triple_point_temperature"].notna()
        ]
        if not sublimation.empty:
            row = sublimation.iloc[0]
            rows.append({
                "atomic_number": atomic_number,
                "melting_point": float(row["triple_point_temperature"]),
                "melting_point_source": "phasetransitions.triple_point_temperature (sublimation)",
            })
    return pd.DataFrame(rows)


def build_model_table(
    element_table: pd.DataFrame,
    phase_transitions: pd.DataFrame,
    symbols: tuple[str, ...],
    valence_electrons: dict[str, int],
    outer_shell_electrons: dict[str, int],
    matminer_properties: pd.DataFrame,
    first_ionization_energies: pd.DataFrame,
) -> pd.DataFrame:
    """Map Mendeleev and matminer fields to the numeric schema consumed by VIBANN."""
    selected = element_table.loc[element_table["symbol"].isin(symbols)].copy()
    missing = sorted(set(symbols).difference(selected["symbol"]))
    if missing:
        raise ValueError(f"Mendeleev has no rows for elements: {missing}")
    selected = selected.merge(_phase_change_temperatures(phase_transitions), on="atomic_number", how="left")
    selected = selected.merge(matminer_properties, on="symbol", how="left")
    selected = selected.merge(first_ionization_energies, on="atomic_number", how="left")
    selected = selected.set_index("symbol").loc[list(symbols)].reset_index()

    electron_affinity = selected["electron_affinity"].fillna(selected["electron_affinity_matminer"])
    electron_affinity_source = np.where(
        selected["electron_affinity"].notna(),
        "mendeleev.elements.electron_affinity",
        "matminer.MagpieData.ElectronAffinity / 96.4853321233",
    )
    bulk = selected["bulk_modulus"]
    shear = selected["shear_modulus"]
    elastic = 9.0 * bulk * shear / (3.0 * bulk + shear)
    crystal = selected["lattice_structure"].astype(str).str.upper()

    result = pd.DataFrame({
        "element": selected["symbol"],
        "atomic_number": selected["atomic_number"],
        "pettifor_number": selected["pettifor_number"],
        "atomic_radius": selected["atomic_radius"],
        # Use the internally consistent coordination-number-12 metallic radius.
        "metallic_radius": selected["metallic_radius_c12"],
        "covalent_radius": selected["covalent_radius_pyykko"],
        "electronegativity": selected["en_pauling"],
        "valence_electrons": selected["symbol"].map(outer_shell_electrons),
        "vec": selected["symbol"].map(valence_electrons),
        "s_valence_electrons": selected["s_valence_electrons"],
        "p_valence_electrons": selected["p_valence_electrons"],
        "d_valence_electrons": selected["d_electrons"],
        "f_valence_electrons": selected["f_valence_electrons"],
        "melting_point": selected["melting_point"],
        "heat_of_fusion": selected["heat_of_fusion"],
        "cohesive_energy": selected["cohesive_energy"],
        "elastic_modulus": elastic,
        "shear_modulus": shear,
        "bulk_modulus": bulk,
        "atomic_weight": selected["atomic_weight"],
        "atomic_volume": selected["atomic_weight"] / selected["density"],
        "density": selected["density"],
        "electron_affinity": electron_affinity,
        "mendeleev_number": selected["mendeleev_number"],
        "dipole_polarizability": selected["dipole_polarizability"],
        "first_ionization_energy": selected["IE1"],
        "magnetic_moment": selected["magnetic_moment"],
        "period": selected["period"],
        "group": selected["group_id"],
        "crystal_fcc": (crystal == "FCC").astype(float),
        "crystal_bcc": (crystal == "BCC").astype(float),
        "crystal_hcp": (crystal == "HEX").astype(float),
        "crystal_other": (~crystal.isin(["FCC", "BCC", "HEX"])).astype(float),
        "ground_state_crystal_structure": selected["lattice_structure"],
        "melting_point_source": selected["melting_point_source"],
        "electron_affinity_source": electron_affinity_source,
    })
    numeric = result.drop(columns=[
        "element",
        "ground_state_crystal_structure",
        "melting_point_source",
        "electron_affinity_source",
    ])
    bad = numeric.columns[~np.isfinite(numeric.to_numpy(dtype=float)).all(axis=0)].tolist()
    if bad:
        details = {column: result.loc[result[column].isna(), "element"].tolist() for column in bad}
        raise ValueError(f"Non-finite model descriptors: {details}")
    return result


def fetch(
    symbols: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str, str]:
    try:
        import matminer
        import mendeleev
        from matminer.featurizers.composition.alloy import Miedema
        from matminer.utils.data import CohesiveEnergyData, MagpieData, MixingEnthalpy
        from mendeleev import element
        from mendeleev.fetch import fetch_ionization_energies, fetch_table
        from pymatgen.core import Element
    except ImportError as exc:
        raise RuntimeError(
            "Mendeleev and matminer are required; run "
            "`uv sync --python 3.12 --extra descriptors`."
        ) from exc

    elements = fetch_table("elements")
    phase_transitions = fetch_table("phasetransitions")
    ionization = fetch_ionization_energies(degree=1).reset_index()
    instances = {symbol: element(symbol) for symbol in symbols}
    valence = {symbol: int(instance.nvalence()) for symbol, instance in instances.items()}
    outer = {
        symbol: int(sum(occupation for (n, _), occupation in instance.ec.conf.items()
                        if n == instance.period))
        for symbol, instance in instances.items()
    }
    magpie = MagpieData(impute_nan=False)
    cohesive = CohesiveEnergyData(impute_nan=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        miedema = Miedema().df_dataset
    matminer_properties = pd.DataFrame({
        "symbol": symbols,
        "s_valence_electrons": [
            magpie.get_elemental_property(Element(s), "NsValence") for s in symbols
        ],
        "p_valence_electrons": [
            magpie.get_elemental_property(Element(s), "NpValence") for s in symbols
        ],
        "d_electrons": [magpie.get_elemental_property(Element(s), "NdValence") for s in symbols],
        "f_valence_electrons": [
            magpie.get_elemental_property(Element(s), "NfValence") for s in symbols
        ],
        "heat_of_fusion": [
            magpie.get_elemental_property(Element(s), "HeatFusion") for s in symbols
        ],
        "magnetic_moment": [
            magpie.get_elemental_property(Element(s), "GSmagmom") for s in symbols
        ],
        # Magpie stores electron affinity in kJ/mol; use it only where Mendeleev is missing.
        "electron_affinity_matminer": [
            magpie.get_elemental_property(Element(s), "ElectronAffinity")
            / KJ_PER_MOL_PER_EV_PER_ATOM
            for s in symbols
        ],
        "cohesive_energy": [cohesive.get_elemental_property(s, "cohesive energy") for s in symbols],
        # Miedema.csv calls this column compressibility, but the tabulated values
        # are bulk-modulus-scale values in GPa (for example Fe=168.3).
        "bulk_modulus": [float(miedema.loc[s, "compressibility"]) for s in symbols],
        "shear_modulus": [float(miedema.loc[s, "shear_modulus"]) for s in symbols],
    })
    model = build_model_table(
        elements, phase_transitions, symbols, valence, outer, matminer_properties, ionization
    )
    mixing_source = MixingEnthalpy()
    mixing_rows: list[tuple[str, str, float]] = []
    for i, first in enumerate(symbols):
        for second in symbols[i + 1:]:
            value = mixing_source.get_mixing_enthalpy(Element(first), Element(second))
            if value is None or not np.isfinite(value):
                raise ValueError(f"Matminer mixing enthalpy is unavailable for {first}-{second}.")
            mixing_rows.append((first, second, float(value)))
    mixing_enthalpy = pd.DataFrame(
        mixing_rows,
        columns=["element_i", "element_j", "mixing_enthalpy"],
    )
    raw = elements.loc[elements["symbol"].isin(symbols)].copy()
    raw = raw.set_index("symbol").loc[list(symbols)].reset_index()
    return model, raw, mixing_enthalpy, str(mendeleev.__version__), str(matminer.__version__)


def metadata(mendeleev_version: str, matminer_version: str, symbols: tuple[str, ...]) -> dict[str, object]:
    return {
        "sources": ["mendeleev", "matminer"],
        "mendeleev_version": mendeleev_version,
        "matminer_version": matminer_version,
        "documentation": "https://mendeleev.readthedocs.io/en/stable/notebooks/bulk_data_access.html",
        "matminer_documentation": (
            "https://hackingmaterials.lbl.gov/matminer/matminer.featurizers.composition.html"
        ),
        "generated_utc": datetime.now(UTC).isoformat(),
        "elements": list(symbols),
        "descriptor_units": {
            "atomic_number": "proton count",
            "pettifor_number": "Pettifor chemical scale",
            "atomic_radius": "pm",
            "metallic_radius": "pm (metallic_radius_c12)",
            "covalent_radius": "pm (covalent_radius_pyykko)",
            "electronegativity": "Pauling scale",
            "valence_electrons": "count in outermost principal shell",
            "vec": "Mendeleev Element.nvalence() count",
            "s_valence_electrons": "count (matminer Magpie NsValence)",
            "p_valence_electrons": "count (matminer Magpie NpValence)",
            "d_valence_electrons": "count (matminer Magpie NdValence)",
            "f_valence_electrons": "count (matminer Magpie NfValence)",
            "melting_point": "K",
            "heat_of_fusion": "kJ/mol (matminer Magpie HeatFusion)",
            "cohesive_energy": "eV/atom (matminer CohesiveEnergyData)",
            "elastic_modulus": "GPa (9BG/(3B+G))",
            "shear_modulus": "GPa (matminer Miedema data)",
            "bulk_modulus": "GPa (matminer Miedema data; source column: compressibility)",
            "atomic_weight": "Da",
            "atomic_volume": "cm^3/mol (atomic_weight / density)",
            "density": "g/cm^3",
            "electron_affinity": "eV",
            "mendeleev_number": "Mendeleev periodic-system number",
            "dipole_polarizability": "atomic units",
            "first_ionization_energy": "eV",
            "magnetic_moment": "Bohr magneton/atom (matminer Magpie GSmagmom)",
            "period": "periodic-table index",
            "group": "IUPAC group index",
            "crystal_fcc": "one-hot from Mendeleev lattice_structure",
            "crystal_bcc": "one-hot from Mendeleev lattice_structure",
            "crystal_hcp": "one-hot from Mendeleev HEX lattice_structure",
            "crystal_other": "one-hot from Mendeleev lattice_structure",
        },
        "special_cases": {
            "C.melting_point": (
                "Mendeleev has no conventional melting point for carbon; the graphite "
                "solid/gas triple-point temperature is used as a phase-change proxy."
            ),
            "electron_affinity": (
                "Mendeleev values are used when present. Mg, Mn, and Zn use MagpieData "
                "ElectronAffinity converted from kJ/mol to eV; Magpie records these as zero."
            ),
            "bulk_modulus": (
                "The matminer Miedema.csv field is named compressibility, although its values "
                "are bulk moduli in GPa; this is recorded explicitly rather than inverted."
            ),
            "orbital_valence_counts": (
                "Ns/Np/Nd/NfValence follow Magpie definitions. They can include filled inner "
                "subshells (for example 4f14 in Hf-Ta-W-Re), so they are descriptors rather "
                "than oxidation-state-specific bonding electron counts."
            ),
            "magnetic_moment": (
                "Magpie GSmagmom is a net ground-state moment; antiferromagnetic elements can "
                "therefore have a near-zero value despite nonzero local moments."
            ),
        },
        "composition_statistics": {
            "weighted_mean": "sum_i(x_i * p_i)",
            "weighted_std": "sqrt(sum_i(x_i * (p_i - p_avg)^2))",
            "range": "max(p_i for x_i > 0) - min(p_i for x_i > 0)",
            "RM_avg": "weighted_mean(metallic_radius)",
            "chi_avg": "weighted_mean(electronegativity)",
            "G_avg": "weighted_mean(shear_modulus)",
            "B_avg": "weighted_mean(bulk_modulus)",
            "d_valence_fraction": "weighted_mean(d_valence_electrons) / weighted_mean(vec)",
        },
        "pair_descriptors": {
            "mixing_enthalpy": "kJ/mol from matminer MixingEnthalpy; one row per unordered pair"
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Model-ready descriptor CSV")
    parser.add_argument("--raw-output", type=Path, help="Optional raw Mendeleev elements CSV")
    parser.add_argument("--metadata-output", type=Path, help="Optional provenance JSON")
    parser.add_argument("--mixing-enthalpy-output", type=Path, help="Optional binary-pair CSV")
    parser.add_argument("--elements", nargs="+", default=DEFAULT_ELEMENTS)
    args = parser.parse_args()
    symbols = tuple(args.elements)
    model, raw, mixing_enthalpy, mendeleev_version, matminer_version = fetch(symbols)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.to_csv(args.output, index=False)
    if args.raw_output:
        args.raw_output.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(args.raw_output, index=False)
    if args.metadata_output:
        args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
        args.metadata_output.write_text(
            json.dumps(
                metadata(mendeleev_version, matminer_version, symbols),
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
    if args.mixing_enthalpy_output:
        args.mixing_enthalpy_output.parent.mkdir(parents=True, exist_ok=True)
        mixing_enthalpy.to_csv(args.mixing_enthalpy_output, index=False)
    numeric_count = model.select_dtypes(include=np.number).shape[1]
    print(f"wrote {len(model)} elements and {numeric_count} numeric descriptors to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
