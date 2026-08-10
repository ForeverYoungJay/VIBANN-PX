import numpy as np
import pandas as pd
import pytest

from VIBANN.config import DataConfig
from VIBANN.data import fit_global_state_schema, load_dataset, prepare_data, transform_global_state


def _synthetic_frame(n_compositions=80):
    rng = np.random.default_rng(7)
    composition = rng.dirichlet(np.ones(5), size=n_compositions)
    rows = []
    for index, comp in enumerate(composition):
        for load in (0.5, 1.0):
            hardness = 800.0 + 900.0 * comp[0] + 50.0 * load + index
            rows.append([*comp, load, hardness])
    return pd.DataFrame(rows, columns=["B", "Fe", "Nb", "W", "Co", "Load", "HV"])


def test_group_split_has_no_composition_leakage():
    data = prepare_data(_synthetic_frame(), DataConfig(split_candidates=16))
    partitions = [data.train, data.validation, data.calibration, data.test]
    for i, first in enumerate(partitions):
        assert np.allclose(first.composition.sum(axis=1), 1.0)
        assert first.element_ids.shape[1] == data.n_elements
        assert first.edge_features.shape[1:] == (data.n_elements, data.n_elements, 6)
        assert np.allclose(first.fractions.sum(axis=1).reshape(-1), 1.0)
        assert np.array_equal(first.token_mask, first.element_ids != 0)
        for second in partitions[i + 1 :]:
            assert np.intersect1d(first.group, second.group).size == 0


def test_scalers_are_fit_on_training_only():
    data = prepare_data(_synthetic_frame(), DataConfig(split_candidates=16))
    assert np.allclose(data.train.load_scaled.mean(axis=0), 0.0, atol=1.0e-6)
    assert np.isclose(data.train.hardness_scaled.mean(), 0.0, atol=1.0e-6)
    assert data.train.global_numeric.shape[1] == 8
    assert data.train.global_categorical.shape[1] == 2


def test_process_columns_become_global_state_not_elements():
    frame = _synthetic_frame()
    frame["D_cast"] = np.linspace(1.0, 3.0, len(frame))
    frame["R_cool"] = np.nan
    frame["T_anneal"] = 600.0
    frame["t_anneal"] = 30.0
    frame["synthesis_method"] = np.where(np.arange(len(frame)) % 2, "arc", "melt-spin")
    frame["sample_type"] = "bulk"
    data = prepare_data(frame, DataConfig(split_candidates=8))
    assert "D_cast" not in data.composition_columns
    assert "synthesis_method" not in data.composition_columns
    assert data.global_state_schema.numeric_dim == 8
    assert data.global_state_schema.categorical_cardinalities[0] >= 2
    # Continuous layout: 4 process values followed by 4 missing flags; Load is separate.
    assert np.all(data.train.global_numeric[:, 5] == 1.0)


def test_global_category_vocabulary_is_fit_on_training_only():
    frame = pd.DataFrame(
        {
            "Load": [0.5, 1.0, 0.5],
            "synthesis_method": ["arc", "arc", "unseen_method"],
            "sample_type": ["bulk", "bulk", "film"],
        }
    )
    schema = fit_global_state_schema(frame, np.array([0, 1]), DataConfig())
    numeric, categorical = transform_global_state(frame, schema)
    assert numeric.shape == (3, 8)
    assert np.array_equal(categorical[:2, 0], [1, 1])
    assert categorical[2, 0] == 0
    assert categorical[2, 1] == 0


def test_incomplete_multitask_labels_are_masked_not_dropped():
    frame = _synthetic_frame()
    frame["P_glass"] = np.nan
    frame.loc[frame.index[:20], "P_glass"] = np.tile([0.0, 1.0], 10)
    frame["Tg"] = np.nan
    frame.loc[frame.index[::3], "Tg"] = 650.0
    frame["Tx"] = np.nan
    frame.loc[frame.index[::6], "Tx"] = 710.0
    frame.loc[frame.index[-10:], "HV"] = np.nan
    frame.loc[frame.index[-10:], "Load"] = np.nan
    data = prepare_data(frame, DataConfig(split_candidates=8))
    all_partitions = (data.train, data.validation, data.calibration, data.test)
    assert sum(part.task_masks["P_glass"].sum() for part in all_partitions) == 20
    assert sum(part.task_masks["hardness"].sum() for part in all_partitions) == len(frame) - 10
    assert sum(part.task_masks["Delta_Tx"].sum() for part in all_partitions) > 0
    for partition in all_partitions:
        missing = partition.task_masks["Tg"] == 0
        assert np.all(partition.task_targets["Tg"][missing] == 0.0)


def test_property_only_source_may_omit_load_column(tmp_path):
    frame = pd.DataFrame({"B": [0.5], "Fe": [0.5], "Tg": [700.0]})
    path = tmp_path / "thermal_only.csv"
    frame.to_csv(path, index=False)
    loaded = load_dataset(path)
    assert "Load" in loaded
    assert loaded["Load"].isna().all()


def test_load_dataset_rejects_compositions_outside_simplex_tolerance(tmp_path):
    frame = pd.DataFrame({"B": [0.70], "Fe": [0.15], "YS": [500.0]})
    path = tmp_path / "bad_simplex.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"simplex_tolerance=0.02.*sum=0.85"):
        load_dataset(path, DataConfig(element_columns=("B", "Fe")))


def test_prepare_data_accepts_and_normalizes_only_within_simplex_tolerance():
    frame = _synthetic_frame()
    frame.loc[0, ["B", "Fe", "Nb", "W", "Co"]] *= 1.01
    data = prepare_data(frame, DataConfig(split_candidates=8, simplex_tolerance=0.02))
    assert np.allclose(data.train.composition.sum(axis=1), 1.0)


def test_metadata_and_source_are_not_elements_and_source_does_not_leak():
    frame = _synthetic_frame()
    frame["year"] = 2026
    frame["source_id"] = np.repeat([f"paper_{i}" for i in range(20)], 8)
    data = prepare_data(frame, DataConfig(split_candidates=8))
    assert "year" not in data.composition_columns
    assert "source_id" not in data.composition_columns
    partitions = (data.train, data.validation, data.calibration, data.test)
    source_sets = [set(frame.iloc[part.row_index]["source_id"]) for part in partitions]
    for index, first in enumerate(source_sets):
        for second in source_sets[index + 1 :]:
            assert first.isdisjoint(second)


def test_configured_units_are_converted_to_canonical_units(tmp_path):
    frame = pd.DataFrame({"B": [0.5], "Fe": [0.5], "Load": [1000.0], "HV": [500.0], "Tg": [426.85]})
    path = tmp_path / "units.csv"
    frame.to_csv(path, index=False)
    loaded = load_dataset(path, DataConfig(column_units={"Load": "mN", "Tg": "C"}))
    assert np.isclose(loaded.loc[0, "Load"], 1.0)
    assert np.isclose(loaded.loc[0, "Tg"], 700.0)


def test_descriptor_table_is_aligned_and_standardized(tmp_path):
    columns = list(DataConfig().descriptor_columns)
    descriptor = pd.DataFrame({"element": ["B", "Fe", "Nb", "W", "Co"]})
    for offset, column in enumerate(columns):
        descriptor[column] = np.arange(5, dtype=float) + offset
    path = tmp_path / "descriptors.csv"
    descriptor.to_csv(path, index=False)
    data = prepare_data(
        _synthetic_frame(),
        DataConfig(split_candidates=8, descriptor_path=str(path)),
    )
    assert data.element_descriptors.shape == (5, len(columns))
    assert data.element_edge_features.shape == (5, 5, 6)
    assert np.allclose(data.element_descriptors.mean(axis=0), 0.0, atol=1.0e-6)


def test_mixing_enthalpy_populates_symmetric_edge_feature(tmp_path):
    elements = ["B", "Fe", "Nb", "W", "Co"]
    descriptor_columns = list(DataConfig().descriptor_columns)
    descriptor = pd.DataFrame({"element": elements})
    for offset, column in enumerate(descriptor_columns):
        descriptor[column] = np.arange(5, dtype=float) + offset
    descriptor_path = tmp_path / "descriptors.csv"
    descriptor.to_csv(descriptor_path, index=False)
    pairs = []
    for i, first in enumerate(elements):
        for j in range(i + 1, len(elements)):
            pairs.append((first, elements[j], float(i + j + 1)))
    pair_path = tmp_path / "mixing.csv"
    pd.DataFrame(pairs, columns=["element_i", "element_j", "mixing_enthalpy"]).to_csv(pair_path, index=False)
    data = prepare_data(
        _synthetic_frame(),
        DataConfig(split_candidates=8, descriptor_path=str(descriptor_path), mixing_enthalpy_path=str(pair_path)),
    )
    assert np.allclose(data.element_edge_features[:, :, 2], data.element_edge_features[:, :, 2].T)
    assert np.allclose(np.diag(data.element_edge_features[:, :, 2]), 0.0)
