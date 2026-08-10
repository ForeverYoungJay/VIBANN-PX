"""Data loading, validation, group-aware splitting, and scaling.

No target information is used to choose a split. Exact repeated compositions
(including measurements made at different loads) are always kept together.
The test and calibration partitions are never consumed by model fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from .config import CONTINUOUS_TASKS, DataConfig


def task_columns(config: DataConfig) -> dict[str, str]:
    return {
        "hardness": config.target_column,
        "P_glass": config.glass_probability_column,
        "Tg": config.tg_column,
        "Tx": config.tx_column,
        "Tl": config.tl_column,
        "Delta_Tx": config.delta_tx_column,
        "Dc": config.critical_diameter_column,
        "E": config.elastic_modulus_column,
        "rho": config.density_column,
        "YS": config.yield_strength_column,
        "UTS": config.ultimate_tensile_strength_column,
        "elongation": config.elongation_column,
    }


@dataclass(frozen=True)
class GlobalStateSchema:
    load_column: str
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    continuous_medians: np.ndarray
    continuous_means: np.ndarray
    continuous_scales: np.ndarray
    categorical_vocabularies: tuple[tuple[str, ...], ...]

    @property
    def numeric_dim(self) -> int:
        # The legacy indentation-load field is not part of HEA process context.
        return 2 * len(self.numeric_columns)

    @property
    def categorical_cardinalities(self) -> tuple[int, ...]:
        return tuple(len(vocabulary) + 1 for vocabulary in self.categorical_vocabularies)


@dataclass(frozen=True)
class ArrayPartition:
    composition: np.ndarray
    element_ids: np.ndarray
    fractions: np.ndarray
    descriptors: np.ndarray
    edge_features: np.ndarray
    token_mask: np.ndarray
    global_numeric: np.ndarray
    global_categorical: np.ndarray
    load_raw: np.ndarray
    load_scaled: np.ndarray
    hardness: np.ndarray
    hardness_scaled: np.ndarray
    task_targets: dict[str, np.ndarray]
    task_masks: dict[str, np.ndarray]
    alloy_descriptors: np.ndarray
    alloy_descriptor_mask: np.ndarray
    sample_weight: np.ndarray
    row_index: np.ndarray
    group: np.ndarray
    protocol_target: np.ndarray


@dataclass(frozen=True)
class PreparedData:
    train: ArrayPartition
    validation: ArrayPartition
    calibration: ArrayPartition
    test: ArrayPartition
    composition_columns: tuple[str, ...]
    element_vocabulary: tuple[str, ...]
    descriptor_columns: tuple[str, ...]
    element_descriptors: np.ndarray
    element_edge_features: np.ndarray
    edge_feature_names: tuple[str, ...]
    global_state_schema: GlobalStateSchema
    task_means: dict[str, float]
    task_scales: dict[str, float]
    active_tasks: tuple[str, ...]
    task_label_counts: dict[str, int]
    alloy_descriptor_columns: tuple[str, ...]
    alloy_descriptor_means: np.ndarray
    alloy_descriptor_scales: np.ndarray
    load_median: float
    max_tokens: int
    load_scaler: StandardScaler
    hardness_mean: float
    hardness_scale: float
    split_protocol: str
    primary_task: str

    @property
    def n_elements(self) -> int:
        return len(self.composition_columns)

    @property
    def descriptor_dim(self) -> int:
        return int(self.element_descriptors.shape[1])

    @property
    def edge_dim(self) -> int:
        return int(self.element_edge_features.shape[-1])


@dataclass(frozen=True)
class PreprocessingArtifacts:
    composition_columns: tuple[str, ...]
    element_descriptors: np.ndarray
    element_edge_features: np.ndarray
    max_tokens: int
    global_state_schema: GlobalStateSchema
    task_means: dict[str, float]
    task_scales: dict[str, float]
    active_tasks: tuple[str, ...]
    load_median: float


def load_preprocessing_artifacts(path: str | Path) -> PreprocessingArtifacts:
    root = Path(path)
    member = root / "member_1" if (root / "member_1").is_dir() else root
    payload = np.load(member / "scalers.npz", allow_pickle=False)
    schema_raw = json.loads((member / "global_state_schema.json").read_text(encoding="utf-8"))
    task_names = tuple(str(value) for value in payload["task_names"].tolist())
    schema = GlobalStateSchema(
        load_column=str(schema_raw["load_column"]),
        numeric_columns=tuple(schema_raw["numeric_columns"]),
        categorical_columns=tuple(schema_raw["categorical_columns"]),
        continuous_medians=payload["global_continuous_medians"].astype(np.float32),
        continuous_means=payload["global_continuous_means"].astype(np.float32),
        continuous_scales=payload["global_continuous_scales"].astype(np.float32),
        categorical_vocabularies=tuple(tuple(values) for values in schema_raw["categorical_vocabularies"]),
    )
    return PreprocessingArtifacts(
        composition_columns=tuple(str(value) for value in payload["composition_columns"].tolist()),
        element_descriptors=payload["element_descriptors"].astype(np.float32),
        element_edge_features=payload["element_edge_features"].astype(np.float32),
        max_tokens=int(payload["max_tokens"]),
        global_state_schema=schema,
        task_means={name: float(value) for name, value in zip(task_names, payload["task_means"])},
        task_scales={name: float(value) for name, value in zip(task_names, payload["task_scales"])},
        active_tasks=tuple(str(value) for value in payload["active_tasks"].tolist()),
        load_median=float(payload["load_median"]),
    )


def prepare_inference_inputs(
    frame: pd.DataFrame,
    artifacts: PreprocessingArtifacts,
    config: DataConfig,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    frame = _apply_configured_units(frame.copy(), config)
    if artifacts.global_state_schema.load_column not in frame:
        frame[artifacts.global_state_schema.load_column] = np.nan
    missing = sorted(set(artifacts.composition_columns).difference(frame.columns))
    if missing:
        raise ValueError(f"Inference data is missing element columns: {missing}")
    composition = normalize_simplex(
        frame.loc[:, artifacts.composition_columns].to_numpy(dtype=np.float32),
        tolerance=config.simplex_tolerance,
        row_labels=frame.index.to_numpy(),
    )
    element_ids, fractions, descriptors, edges, mask = tokenize_compositions(
        composition,
        artifacts.element_descriptors,
        artifacts.element_edge_features,
        artifacts.max_tokens,
    )
    global_numeric, global_categorical = transform_global_state(frame, artifacts.global_state_schema)
    raw_load = pd.to_numeric(frame[artifacts.global_state_schema.load_column], errors="coerce").to_numpy(
        dtype=np.float32
    )
    load = np.where(np.isfinite(raw_load), raw_load, artifacts.load_median).astype(np.float32)[:, None]
    return {
        "element_ids": element_ids,
        "fractions": fractions,
        "descriptors": descriptors,
        "edge_features": edges,
        "token_mask": mask,
        "global_numeric": global_numeric,
        "global_categorical": global_categorical,
        "load_raw": load,
    }, composition


def partition_model_inputs(partition: ArrayPartition) -> dict[str, np.ndarray]:
    return {
        "element_ids": partition.element_ids,
        "fractions": partition.fractions,
        "descriptors": partition.descriptors,
        "edge_features": partition.edge_features,
        "token_mask": partition.token_mask,
        "global_numeric": partition.global_numeric,
        "global_categorical": partition.global_categorical,
        "load_raw": partition.load_raw,
    }


def composition_model_inputs(
    composition: np.ndarray,
    global_numeric: np.ndarray,
    global_categorical: np.ndarray,
    load_raw: np.ndarray,
    data: PreparedData,
) -> dict[str, np.ndarray]:
    element_ids, fractions, descriptors, edge_features, token_mask = tokenize_compositions(
        composition, data.element_descriptors, data.element_edge_features, data.max_tokens
    )
    return {
        "element_ids": element_ids,
        "fractions": fractions,
        "descriptors": descriptors,
        "edge_features": edge_features,
        "token_mask": token_mask,
        "global_numeric": np.asarray(global_numeric, dtype=np.float32),
        "global_categorical": np.asarray(global_categorical, dtype=np.int32),
        "load_raw": np.asarray(load_raw, dtype=np.float32).reshape(-1, 1),
    }


def fit_global_state_schema(
    frame: pd.DataFrame,
    train_indices: np.ndarray,
    config: DataConfig,
) -> GlobalStateSchema:
    continuous: list[np.ndarray] = []
    for column in config.process_numeric_columns:
        if column in frame:
            continuous.append(pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64))
        else:
            continuous.append(np.full(len(frame), np.nan, dtype=np.float64))
    raw = np.column_stack(continuous) if continuous else np.empty((len(frame), 0), dtype=np.float64)
    medians = np.zeros(raw.shape[1], dtype=np.float64)
    for column in range(raw.shape[1]):
        observed = raw[train_indices, column]
        observed = observed[np.isfinite(observed)]
        medians[column] = float(np.median(observed)) if observed.size else 0.0
    filled = np.where(np.isfinite(raw), raw, medians[None, :])
    means = filled[train_indices].mean(axis=0) if raw.shape[1] else np.empty(0, dtype=np.float64)
    scales = filled[train_indices].std(axis=0) if raw.shape[1] else np.empty(0, dtype=np.float64)
    scales[scales < 1.0e-8] = 1.0

    vocabularies: list[tuple[str, ...]] = []
    for column in config.process_categorical_columns:
        if column not in frame:
            vocabularies.append(tuple())
            continue
        values = frame.iloc[train_indices][column].dropna().astype(str)
        values = values[values.str.len() > 0]
        vocabularies.append(tuple(sorted(values.unique().tolist())))
    return GlobalStateSchema(
        load_column=config.load_column,
        numeric_columns=tuple(config.process_numeric_columns),
        categorical_columns=tuple(config.process_categorical_columns),
        continuous_medians=medians.astype(np.float32),
        continuous_means=means.astype(np.float32),
        continuous_scales=scales.astype(np.float32),
        categorical_vocabularies=tuple(vocabularies),
    )


def transform_global_state(
    frame: pd.DataFrame,
    schema: GlobalStateSchema,
) -> tuple[np.ndarray, np.ndarray]:
    continuous: list[np.ndarray] = []
    missing_flags: list[np.ndarray] = []
    for column in schema.numeric_columns:
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
        else:
            values = np.full(len(frame), np.nan, dtype=np.float64)
        continuous.append(values)
        missing_flags.append((~np.isfinite(values)).astype(np.float32))
    raw = np.column_stack(continuous) if continuous else np.empty((len(frame), 0), dtype=np.float64)
    filled = np.where(np.isfinite(raw), raw, schema.continuous_medians[None, :])
    standardized = (filled - schema.continuous_means[None, :]) / schema.continuous_scales[None, :]
    if missing_flags:
        global_numeric = np.concatenate([standardized, np.column_stack(missing_flags)], axis=1)
    else:
        global_numeric = standardized

    categorical = np.zeros((len(frame), len(schema.categorical_columns)), dtype=np.int32)
    for column_index, (column, vocabulary) in enumerate(
        zip(schema.categorical_columns, schema.categorical_vocabularies)
    ):
        if column not in frame:
            continue
        lookup = {value: index + 1 for index, value in enumerate(vocabulary)}
        values = frame[column]
        categorical[:, column_index] = [
            lookup.get(str(value), 0) if pd.notna(value) and str(value) else 0 for value in values
        ]
    return global_numeric.astype(np.float32), categorical


def make_design_global_state(
    data: PreparedData,
    design_load: float,
    process_conditions: dict[str, float | str],
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    schema = data.global_state_schema
    values: dict[str, list[float | str]] = {}
    for column in (*schema.numeric_columns, *schema.categorical_columns):
        if column in process_conditions:
            values[column] = [process_conditions[column]] * count
    return transform_global_state(pd.DataFrame(values), schema)


def _apply_configured_units(frame: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """Convert explicitly declared input units to the internal canonical units."""
    if not config.column_units:
        return frame
    converted = frame.copy()
    temperature_columns = {config.tg_column, config.tx_column, config.tl_column, config.delta_tx_column,
                           "T_anneal"}
    factors = {
        ("Load", "mn"): 1.0e-3, ("Load", "gf"): 0.00980665, ("Load", "kgf"): 9.80665,
        ("Dc", "cm"): 10.0, ("Dc", "m"): 1000.0, ("Dc", "um"): 1.0e-3,
        ("D_cast", "cm"): 10.0, ("D_cast", "m"): 1000.0, ("D_cast", "um"): 1.0e-3,
        ("E", "mpa"): 1.0e-3, ("E", "pa"): 1.0e-9,
        ("rho", "kg/m3"): 1.0e-3,
        ("t_anneal", "min"): 60.0, ("t_anneal", "h"): 3600.0,
    }
    canonical = {
        config.load_column: "n", config.critical_diameter_column: "mm", "D_cast": "mm",
        config.elastic_modulus_column: "gpa", config.density_column: "g/cm3", "t_anneal": "s",
    }
    for column, unit in config.column_units.items():
        if column not in converted:
            continue
        values = pd.to_numeric(converted[column], errors="coerce")
        normalized = str(unit).strip().lower().replace("°", "")
        if column in temperature_columns:
            if normalized in {"k", "kelvin"}:
                pass
            elif normalized in {"c", "celsius"}:
                if column == config.delta_tx_column:
                    pass  # temperature differences have identical K and C magnitudes
                else:
                    values = values + 273.15
            else:
                raise ValueError(f"Unsupported temperature unit '{unit}' for '{column}'.")
        elif normalized == canonical.get(column):
            pass
        elif (column, normalized) in factors:
            values = values * factors[(column, normalized)]
        else:
            raise ValueError(f"Unsupported unit '{unit}' for column '{column}'.")
        converted[column] = values
    return converted


def load_dataset(path: str | Path, config: DataConfig = DataConfig()) -> pd.DataFrame:
    """Load a CSV and validate the numerical composition/load/target contract."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset does not exist: {source}")
    frame = pd.read_csv(source)
    frame = _apply_configured_units(frame, config)
    if config.load_column not in frame:
        frame[config.load_column] = np.nan
    required = {config.load_column}
    process_columns = set(config.process_numeric_columns) | set(config.process_categorical_columns)
    configured_tasks = set(task_columns(config).values())
    excluded = required | process_columns | configured_tasks | set(config.metadata_columns)
    if config.element_columns is not None:
        missing_elements = sorted(set(config.element_columns).difference(frame.columns))
        if missing_elements:
            raise ValueError(f"Configured element columns are missing: {missing_elements}")
        composition_columns = list(config.element_columns)
    else:
        composition_columns = [c for c in frame.columns if c not in excluded]
    if not composition_columns:
        raise ValueError("No composition columns were found.")
    numerical = composition_columns
    bad = [c for c in numerical if not pd.api.types.is_numeric_dtype(frame[c])]
    if bad:
        raise TypeError(f"Non-numeric model columns: {bad}")
    values = frame[numerical].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Dataset contains NaN or infinite model values.")
    load_values = pd.to_numeric(frame[config.load_column], errors="coerce")
    invalid_load = frame[config.load_column].notna() & load_values.isna()
    if invalid_load.any() or np.isinf(load_values.to_numpy(dtype=np.float64)).any():
        raise ValueError("Load must be numeric, finite, or missing.")
    if np.any(load_values.dropna().to_numpy() <= 0):
        raise ValueError("Observed indentation loads must be positive.")
    observed_task_count = 0
    converted_tasks: dict[str, pd.Series] = {}
    for task, column in task_columns(config).items():
        if column not in frame:
            continue
        converted = pd.to_numeric(frame[column], errors="coerce")
        converted_tasks[task] = converted
        invalid = frame[column].notna() & converted.isna()
        if invalid.any() or np.isinf(converted.to_numpy(dtype=np.float64)).any():
            raise ValueError(f"Task column '{column}' must be numeric, finite, or missing.")
        observed_task_count += int(converted.notna().sum())
        if task == "P_glass":
            observed = converted.dropna().to_numpy(dtype=np.float64)
            if np.any((observed < 0) | (observed > 1)):
                raise ValueError("P_glass labels must lie in [0, 1].")
        if task in {"Tg", "Tx", "Tl", "Dc", "E", "rho", "YS", "UTS"} and np.any(
            converted.dropna() <= 0
        ):
            raise ValueError(f"Observed labels for '{task}' must be positive in canonical units.")
        if task in {"Delta_Tx", "elongation"} and np.any(converted.dropna() < 0):
            raise ValueError(f"Observed labels for '{task}' must be non-negative.")
    if observed_task_count == 0:
        raise ValueError("Dataset contains no observed multi-task labels.")
    if "Tg" in converted_tasks and "Tx" in converted_tasks:
        valid = converted_tasks["Tg"].notna() & converted_tasks["Tx"].notna()
        if np.any(converted_tasks["Tx"][valid] < converted_tasks["Tg"][valid]):
            raise ValueError("Tx must be greater than or equal to Tg.")
    if "Tx" in converted_tasks and "Tl" in converted_tasks:
        valid = converted_tasks["Tx"].notna() & converted_tasks["Tl"].notna()
        if np.any(converted_tasks["Tl"][valid] < converted_tasks["Tx"][valid]):
            raise ValueError("Tl must be greater than or equal to Tx.")
    if "YS" in converted_tasks and "UTS" in converted_tasks:
        valid = converted_tasks["YS"].notna() & converted_tasks["UTS"].notna()
        if np.any(converted_tasks["UTS"][valid] < converted_tasks["YS"][valid]):
            raise ValueError("UTS must be greater than or equal to YS when both are observed.")
    for column in config.process_numeric_columns:
        if column in frame:
            converted = pd.to_numeric(frame[column], errors="coerce")
            invalid = frame[column].notna() & converted.isna()
            if invalid.any():
                raise TypeError(f"Process column '{column}' contains non-numeric values.")
            if np.isinf(converted.to_numpy(dtype=np.float64)).any():
                raise ValueError(f"Process column '{column}' contains infinite values.")
    if (frame[composition_columns].to_numpy() < 0).any():
        raise ValueError("Composition fractions must be non-negative.")
    if (frame[composition_columns].sum(axis=1) <= 0).any():
        raise ValueError("Every row must contain at least one positive element fraction.")
    validate_simplex_totals(
        frame[composition_columns].to_numpy(dtype=np.float64),
        config.simplex_tolerance,
        frame.index.to_numpy(),
    )
    return frame


def validate_simplex_totals(
    values: np.ndarray,
    tolerance: float,
    row_labels: np.ndarray | None = None,
) -> None:
    """Reject compositions too far from unit sum before any normalization."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Composition array must be 2D, got {x.shape}.")
    totals = x.sum(axis=1)
    invalid = np.flatnonzero(np.abs(totals - 1.0) > tolerance + 1.0e-12)
    if invalid.size == 0:
        return
    labels = np.arange(len(x)) if row_labels is None else np.asarray(row_labels)
    preview = ", ".join(
        f"row {labels[index]}: sum={totals[index]:.6g}" for index in invalid[:12]
    )
    raise ValueError(
        f"{invalid.size} composition rows exceed simplex_tolerance={tolerance:g}; "
        f"normalization was not applied. {preview}"
    )


def normalize_simplex(
    values: np.ndarray,
    epsilon: float = 1.0e-12,
    tolerance: float | None = None,
    row_labels: np.ndarray | None = None,
) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Composition array must be 2D, got {x.shape}.")
    if np.any(x < 0):
        raise ValueError("Composition array contains negative values.")
    total = x.sum(axis=1, keepdims=True)
    if np.any(total <= epsilon):
        raise ValueError("Composition array contains an empty row.")
    if tolerance is not None:
        validate_simplex_totals(x, tolerance, row_labels)
    return (x / total).astype(np.float32)


def composition_groups(composition: np.ndarray, decimals: int = 5) -> np.ndarray:
    """Create stable group IDs so repeated compositions cannot cross splits."""
    rounded = np.round(normalize_simplex(composition), decimals=decimals)
    _, groups = np.unique(rounded, axis=0, return_inverse=True)
    return groups.astype(np.int64)


def leakage_groups(
    composition: np.ndarray,
    frame: pd.DataFrame,
    config: DataConfig,
) -> np.ndarray:
    """Connected groups sharing either an exact composition or a literature source."""
    comp = composition_groups(composition, config.composition_round_decimals)
    if not config.group_by_source or config.source_column not in frame:
        return comp
    n = len(frame)
    parent = np.arange(n)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    def union(first: int, second: int) -> None:
        a, b = find(first), find(second)
        if a != b:
            parent[b] = a

    first_composition: dict[int, int] = {}
    first_source: dict[str, int] = {}
    for row, comp_id in enumerate(comp):
        if int(comp_id) in first_composition:
            union(row, first_composition[int(comp_id)])
        else:
            first_composition[int(comp_id)] = row
        source = frame.iloc[row][config.source_column]
        if pd.notna(source) and str(source).strip():
            key = str(source).strip()
            if key in first_source:
                union(row, first_source[key])
            else:
                first_source[key] = row
    roots = np.asarray([find(row) for row in range(n)])
    _, encoded = np.unique(roots, return_inverse=True)
    return encoded.astype(np.int64)


def load_element_descriptors(
    elements: tuple[str, ...],
    config: DataConfig,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Load and standardize a descriptor matrix in element-vocabulary order.

    When no descriptor file is configured, a single zero-valued placeholder is
    returned so that data inspection and random-embedding baselines still work.
    A descriptor-enabled experiment should always provide ``descriptor_path``.
    """
    if config.descriptor_path is None:
        placeholder = np.zeros((len(elements), 1), dtype=np.float32)
        return placeholder, placeholder.copy(), ("descriptor_placeholder",)
    path = Path(config.descriptor_path)
    if not path.is_file():
        raise FileNotFoundError(f"Element descriptor table does not exist: {path}")
    table = pd.read_csv(path)
    if config.descriptor_element_column not in table:
        raise ValueError(f"Descriptor table lacks '{config.descriptor_element_column}'.")
    requested = tuple(config.descriptor_columns)
    missing_columns = [column for column in requested if column not in table]
    if missing_columns:
        raise ValueError(f"Descriptor table lacks columns: {missing_columns}")
    if table[config.descriptor_element_column].duplicated().any():
        raise ValueError("Descriptor table contains duplicate element rows.")
    indexed = table.set_index(config.descriptor_element_column)
    missing_elements = [element for element in elements if element not in indexed.index]
    if missing_elements:
        raise ValueError(f"Descriptors are missing for elements: {missing_elements}")
    matrix = indexed.loc[list(elements), list(requested)].to_numpy(dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Element descriptor table contains NaN or infinite values.")
    mean = matrix.mean(axis=0, keepdims=True)
    scale = matrix.std(axis=0, keepdims=True)
    scale[scale < 1.0e-8] = 1.0
    return ((matrix - mean) / scale).astype(np.float32), matrix.astype(np.float32), requested


def build_element_pair_features(
    elements: tuple[str, ...],
    raw_descriptors: np.ndarray,
    descriptor_columns: tuple[str, ...],
    config: DataConfig,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build directional physical edge features for every ordered element pair."""
    names = (
        "abs_atomic_radius_difference",
        "abs_electronegativity_difference",
        "mixing_enthalpy",
        "abs_vec_difference",
        "melting_point_difference",
        "cohesive_energy_difference",
    )
    edge = np.zeros((len(elements), len(elements), len(names)), dtype=np.float32)
    if descriptor_columns != ("descriptor_placeholder",):
        required = {"atomic_radius", "electronegativity", "vec", "melting_point", "cohesive_energy"}
        missing = sorted(required.difference(descriptor_columns))
        if missing:
            raise ValueError(f"Cannot construct physical edges; node descriptors are missing: {missing}")
        column_index = {name: descriptor_columns.index(name) for name in required}
        radius = raw_descriptors[:, column_index["atomic_radius"]]
        electronegativity = raw_descriptors[:, column_index["electronegativity"]]
        vec = raw_descriptors[:, column_index["vec"]]
        melting = raw_descriptors[:, column_index["melting_point"]]
        cohesive = raw_descriptors[:, column_index["cohesive_energy"]]
        edge[:, :, 0] = np.abs(radius[:, None] - radius[None, :])
        edge[:, :, 1] = np.abs(electronegativity[:, None] - electronegativity[None, :])
        edge[:, :, 3] = np.abs(vec[:, None] - vec[None, :])
        edge[:, :, 4] = melting[:, None] - melting[None, :]
        edge[:, :, 5] = cohesive[:, None] - cohesive[None, :]

    if config.mixing_enthalpy_path is not None:
        pair_path = Path(config.mixing_enthalpy_path)
        if not pair_path.is_file():
            raise FileNotFoundError(f"Mixing-enthalpy table does not exist: {pair_path}")
        pairs = pd.read_csv(pair_path)
        pair_columns = (
            config.mixing_enthalpy_element_i_column,
            config.mixing_enthalpy_element_j_column,
            config.mixing_enthalpy_value_column,
        )
        missing_columns = [column for column in pair_columns if column not in pairs]
        if missing_columns:
            raise ValueError(f"Mixing-enthalpy table lacks columns: {missing_columns}")
        lookup: dict[frozenset[str], float] = {}
        for _, row in pairs.iterrows():
            first, second = str(row[pair_columns[0]]), str(row[pair_columns[1]])
            value = float(row[pair_columns[2]])
            if first == second or not np.isfinite(value):
                raise ValueError(f"Invalid mixing-enthalpy row: {first}, {second}, {value}")
            key = frozenset((first, second))
            if key in lookup and not np.isclose(lookup[key], value):
                raise ValueError(f"Conflicting mixing enthalpy for pair {first}-{second}.")
            lookup[key] = value
        missing_pairs: list[str] = []
        for i, first in enumerate(elements):
            for j in range(i + 1, len(elements)):
                second = elements[j]
                key = frozenset((first, second))
                if key not in lookup:
                    missing_pairs.append(f"{first}-{second}")
                    continue
                edge[i, j, 2] = edge[j, i, 2] = lookup[key]
        if missing_pairs and config.require_complete_mixing_enthalpy:
            preview = ", ".join(missing_pairs[:12])
            raise ValueError(f"Mixing enthalpy is missing for {len(missing_pairs)} pairs: {preview}")

    off_diagonal = ~np.eye(len(elements), dtype=bool)
    for feature in range(edge.shape[-1]):
        values = edge[:, :, feature][off_diagonal]
        scale = float(values.std())
        if scale > 1.0e-8:
            edge[:, :, feature] = (edge[:, :, feature] - float(values.mean())) / scale
        else:
            edge[:, :, feature] = 0.0
    edge[np.arange(len(elements)), np.arange(len(elements)), :] = 0.0
    return edge.astype(np.float32), names


def tokenize_compositions(
    composition: np.ndarray,
    element_descriptors: np.ndarray,
    element_edge_features: np.ndarray,
    max_tokens: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert dense global compositions to padded nonzero-element token sets."""
    composition = normalize_simplex(composition)
    descriptor_matrix = np.asarray(element_descriptors, dtype=np.float32)
    if descriptor_matrix.shape[0] != composition.shape[1]:
        raise ValueError("Descriptor vocabulary and composition width differ.")
    counts = np.count_nonzero(composition > 1.0e-12, axis=1)
    if np.any(counts > max_tokens):
        raise ValueError(
            f"At least one composition has {int(counts.max())} elements, exceeding max_tokens={max_tokens}."
        )
    n_rows, descriptor_dim = composition.shape[0], descriptor_matrix.shape[1]
    element_ids = np.zeros((n_rows, max_tokens), dtype=np.int32)
    fractions = np.zeros((n_rows, max_tokens, 1), dtype=np.float32)
    descriptors = np.zeros((n_rows, max_tokens, descriptor_dim), dtype=np.float32)
    edge_dim = int(element_edge_features.shape[-1])
    edges = np.zeros((n_rows, max_tokens, max_tokens, edge_dim), dtype=np.float32)
    mask = np.zeros((n_rows, max_tokens), dtype=bool)
    for row in range(n_rows):
        active = np.flatnonzero(composition[row] > 1.0e-12)
        order = active[np.argsort(-composition[row, active], kind="stable")]
        width = order.size
        element_ids[row, :width] = order + 1  # zero is reserved for padding
        fractions[row, :width, 0] = composition[row, order]
        descriptors[row, :width] = descriptor_matrix[order]
        edges[row, :width, :width] = element_edge_features[np.ix_(order, order)]
        mask[row, :width] = True
    return element_ids, fractions, descriptors, edges, mask


def _cluster_balance_score(labels: np.ndarray, selected: np.ndarray, fraction: float) -> float:
    global_hist = np.bincount(labels) / labels.size
    local_hist = np.bincount(labels[selected], minlength=global_hist.size) / selected.size
    size_error = abs(selected.size / labels.size - fraction)
    return float(np.abs(global_hist - local_hist).sum() + 2.0 * size_error)


def _balanced_group_holdout(
    indices: np.ndarray,
    groups: np.ndarray,
    labels: np.ndarray,
    fraction: float,
    seed: int,
    candidates: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"Split fraction must be between 0 and 1, got {fraction}.")
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for offset in range(max(1, candidates)):
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed + offset)
        left_rel, right_rel = next(splitter.split(indices, groups=groups[indices]))
        left, right = indices[left_rel], indices[right_rel]
        score = _cluster_balance_score(labels[indices], right_rel, fraction)
        if best is None or score < best[0]:
            best = (score, left, right)
    assert best is not None
    return best[1], best[2]


def _family_keys(composition: np.ndarray, columns: Iterable[str]) -> list[tuple[str, ...]]:
    names = np.asarray(tuple(columns), dtype=object)
    return [tuple(names[row > 1.0e-12].tolist()) for row in composition]


def _training_family_weights(
    composition: np.ndarray,
    columns: tuple[str, ...],
    train_indices: np.ndarray,
    config: DataConfig,
) -> np.ndarray:
    if not config.family_frequency_weighting:
        return np.ones(len(composition), dtype=np.float32)
    keys = _family_keys(composition, columns)
    counts: dict[tuple[str, ...], int] = {}
    for index in train_indices:
        key = keys[index]
        counts[key] = counts.get(key, 0) + 1
    weights = np.ones(len(keys), dtype=np.float32)
    for index, key in enumerate(keys):
        weights[index] = 1.0 / np.sqrt(max(1, counts.get(key, 1)))
        override_key = "+".join(sorted(key))
        weights[index] *= float(config.family_weight_overrides.get(override_key, 1.0))
    train_mean = float(weights[train_indices].mean())
    weights /= max(train_mean, 1.0e-12)
    return np.clip(weights, config.weight_min, config.weight_max).astype(np.float32)


def _prepare_task_arrays(
    frame: pd.DataFrame,
    train_indices: np.ndarray,
    config: DataConfig,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, float],
    dict[str, float],
]:
    raw: dict[str, np.ndarray] = {}
    for task, column in task_columns(config).items():
        if column in frame:
            raw[task] = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float32)
        else:
            raw[task] = np.full(len(frame), np.nan, dtype=np.float32)
    derived_delta = raw["Tx"] - raw["Tg"]
    comparable = np.isfinite(raw["Delta_Tx"]) & np.isfinite(derived_delta)
    inconsistent = comparable & (
        np.abs(raw["Delta_Tx"] - derived_delta) > config.delta_tx_consistency_tolerance
    )
    if inconsistent.any():
        raise ValueError(
            f"Delta_Tx differs from Tx-Tg beyond tolerance in {int(inconsistent.sum())} rows."
        )
    raw["Delta_Tx"] = np.where(np.isfinite(raw["Delta_Tx"]), raw["Delta_Tx"], derived_delta)

    load = pd.to_numeric(frame[config.load_column], errors="coerce").to_numpy(dtype=np.float32)
    invalid_hardness = np.isfinite(raw["hardness"]) & ~np.isfinite(load)
    if invalid_hardness.any():
        raise ValueError("Every observed hardness label requires an observed indentation load.")

    masks = {task: np.isfinite(values).astype(np.float32) for task, values in raw.items()}
    means: dict[str, float] = {}
    scales: dict[str, float] = {}
    scaled: dict[str, np.ndarray] = {}
    for task in CONTINUOUS_TASKS:
        observed = raw[task][train_indices]
        observed = observed[np.isfinite(observed)]
        mean = float(observed.mean()) if observed.size else 0.0
        scale = float(observed.std()) if observed.size > 1 else 1.0
        if scale < 1.0e-8:
            scale = 1.0
        means[task], scales[task] = mean, scale
        scaled[task] = np.where(np.isfinite(raw[task]), (raw[task] - mean) / scale, 0.0).astype(np.float32)
    scaled["P_glass"] = np.where(np.isfinite(raw["P_glass"]), raw["P_glass"], 0.0).astype(np.float32)
    means["P_glass"], scales["P_glass"] = 0.0, 1.0
    return raw, scaled, masks, means, scales


def _label_availability_signature(frame: pd.DataFrame, config: DataConfig) -> np.ndarray:
    """Encode label presence only, never label values, for split balancing."""
    present: dict[str, np.ndarray] = {}
    for task, column in task_columns(config).items():
        if column in frame:
            present[task] = pd.to_numeric(frame[column], errors="coerce").notna().to_numpy()
        else:
            present[task] = np.zeros(len(frame), dtype=bool)
    present["Delta_Tx"] |= present["Tg"] & present["Tx"]
    signature = np.zeros(len(frame), dtype=np.int64)
    for bit, task in enumerate(task_columns(config)):
        signature |= present[task].astype(np.int64) << bit
    return signature


def prepare_data(frame: pd.DataFrame, config: DataConfig = DataConfig()) -> PreparedData:
    """Create strict train/validation/calibration/test partitions.

    Scalers and family-frequency weights are learned from the training partition
    only. K-means and label-presence flags select balanced group splits; label
    values and indentation loads are never used to choose a partition.
    """
    if config.load_column not in frame:
        frame = frame.copy()
        frame[config.load_column] = np.nan
    excluded = {
        config.load_column,
        *task_columns(config).values(),
        *config.process_numeric_columns,
        *config.process_categorical_columns,
        *config.metadata_columns,
    }
    columns = tuple(config.element_columns or tuple(c for c in frame.columns if c not in excluded))
    composition = normalize_simplex(
        frame.loc[:, columns].to_numpy(dtype=np.float32),
        tolerance=config.simplex_tolerance,
        row_labels=frame.index.to_numpy(),
    )
    element_descriptors, raw_descriptors, descriptor_columns = load_element_descriptors(columns, config)
    element_edge_features, edge_feature_names = build_element_pair_features(
        columns, raw_descriptors, descriptor_columns, config
    )
    # Default to the complete vocabulary length. Sparse training alloys still use
    # masks, while decoded candidates can represent any selected element support
    # during differentiable inverse design.
    max_tokens = int(config.max_tokens or composition.shape[1])
    element_ids, fractions, token_descriptors, token_edges, token_mask = tokenize_compositions(
        composition, element_descriptors, element_edge_features, max_tokens
    )
    load_observed = pd.to_numeric(frame[config.load_column], errors="coerce").to_numpy(dtype=np.float32)
    groups = leakage_groups(composition, frame, config)

    unique_groups = np.unique(groups).size
    if unique_groups < 8:
        raise ValueError("At least eight distinct compositions are required for four partitions.")
    n_clusters = min(3, unique_groups)
    cluster = KMeans(n_clusters=n_clusters, n_init=20, random_state=config.seed).fit_predict(composition)
    availability = _label_availability_signature(frame, config)
    balance_labels = cluster.astype(np.int64) * (1 << len(task_columns(config))) + availability
    all_indices = np.arange(len(frame), dtype=np.int64)

    development, test = _balanced_group_holdout(
        all_indices, groups, balance_labels, config.test_fraction, config.seed, config.split_candidates
    )
    fit_pool, calibration = _balanced_group_holdout(
        development,
        groups,
        balance_labels,
        config.calibration_fraction,
        config.seed + 10_000,
        config.split_candidates,
    )
    train, validation = _balanced_group_holdout(
        fit_pool,
        groups,
        balance_labels,
        config.validation_fraction,
        config.seed + 20_000,
        config.split_candidates,
    )

    partitions = [train, validation, calibration, test]
    for i, first in enumerate(partitions):
        for second in partitions[i + 1 :]:
            overlap = np.intersect1d(groups[first], groups[second])
            if overlap.size:
                raise RuntimeError("Composition group leakage detected between partitions.")

    global_state_schema = fit_global_state_schema(frame, train, config)
    global_numeric, global_categorical = transform_global_state(frame, global_state_schema)
    observed_train_load = load_observed[train][np.isfinite(load_observed[train])]
    load_median = float(np.median(observed_train_load)) if observed_train_load.size else 1.0
    load_filled = np.where(np.isfinite(load_observed), load_observed, load_median).astype(np.float32)[:, None]
    load_scaler = StandardScaler().fit(load_filled[train])
    load_scaled = load_scaler.transform(load_filled).astype(np.float32)
    raw_tasks, scaled_tasks, task_masks, task_means, task_scales = _prepare_task_arrays(
        frame, train, config
    )
    alloy_descriptor_columns = tuple(config.alloy_descriptor_columns)
    if alloy_descriptor_columns:
        missing_descriptors = sorted(set(alloy_descriptor_columns).difference(frame.columns))
        if missing_descriptors:
            raise ValueError(f"Missing configured alloy descriptors: {missing_descriptors}")
        raw_alloy_descriptors = frame.loc[:, alloy_descriptor_columns].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=np.float32)
        alloy_descriptor_mask = np.isfinite(raw_alloy_descriptors).all(axis=1).astype(np.float32)
        observed_train = raw_alloy_descriptors[train]
        if not np.isfinite(observed_train).all():
            raise ValueError(
                "Configured alloy descriptors must be complete in the training partition; "
                "use a curated subset of complete descriptor columns."
            )
        alloy_descriptor_means = observed_train.mean(axis=0).astype(np.float32)
        alloy_descriptor_scales = observed_train.std(axis=0).astype(np.float32)
        alloy_descriptor_scales = np.where(
            alloy_descriptor_scales < 1.0e-8, 1.0, alloy_descriptor_scales
        ).astype(np.float32)
        alloy_descriptors = np.where(
            np.isfinite(raw_alloy_descriptors),
            (raw_alloy_descriptors - alloy_descriptor_means) / alloy_descriptor_scales,
            0.0,
        ).astype(np.float32)
    else:
        alloy_descriptors = np.empty((len(frame), 0), dtype=np.float32)
        alloy_descriptor_mask = np.zeros(len(frame), dtype=np.float32)
        alloy_descriptor_means = np.empty(0, dtype=np.float32)
        alloy_descriptor_scales = np.empty(0, dtype=np.float32)
    hardness = raw_tasks["hardness"]
    hardness_scaled = scaled_tasks["hardness"]
    hardness_mean = task_means["hardness"]
    hardness_scale = task_scales["hardness"]
    weights = _training_family_weights(composition, columns, train, config)
    task_label_counts = {task: int(mask[train].sum()) for task, mask in task_masks.items()}
    active_tasks = tuple(
        task for task, count in task_label_counts.items() if count >= config.minimum_task_labels
    )

    def build(index: np.ndarray) -> ArrayPartition:
        return ArrayPartition(
            composition=composition[index],
            element_ids=element_ids[index],
            fractions=fractions[index],
            descriptors=token_descriptors[index],
            edge_features=token_edges[index],
            token_mask=token_mask[index],
            global_numeric=global_numeric[index],
            global_categorical=global_categorical[index],
            load_raw=load_filled[index],
            load_scaled=load_scaled[index],
            hardness=hardness[index],
            hardness_scaled=hardness_scaled[index],
            task_targets={task: values[index] for task, values in scaled_tasks.items()},
            task_masks={task: values[index] for task, values in task_masks.items()},
            alloy_descriptors=alloy_descriptors[index],
            alloy_descriptor_mask=alloy_descriptor_mask[index],
            sample_weight=weights[index],
            row_index=index,
            group=groups[index],
            protocol_target=np.ones(len(index), dtype=np.float32),
        )

    return PreparedData(
        train=build(train),
        validation=build(validation),
        calibration=build(calibration),
        test=build(test),
        composition_columns=columns,
        element_vocabulary=columns,
        descriptor_columns=descriptor_columns,
        element_descriptors=element_descriptors,
        element_edge_features=element_edge_features,
        edge_feature_names=edge_feature_names,
        global_state_schema=global_state_schema,
        task_means=task_means,
        task_scales=task_scales,
        active_tasks=active_tasks,
        task_label_counts=task_label_counts,
        alloy_descriptor_columns=alloy_descriptor_columns,
        alloy_descriptor_means=alloy_descriptor_means,
        alloy_descriptor_scales=alloy_descriptor_scales,
        load_median=load_median,
        max_tokens=max_tokens,
        load_scaler=load_scaler,
        hardness_mean=hardness_mean,
        hardness_scale=hardness_scale,
        split_protocol=config.split_protocol,
        primary_task=config.primary_task,
    )
