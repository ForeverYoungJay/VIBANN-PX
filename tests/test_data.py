import numpy as np
import pandas as pd
import pytest

from VIBANN.config import DataConfig
from VIBANN.data import (
    _protocol_test_mask,
    canonicalize_process_route,
    dataset_fingerprint,
    fit_global_state_schema,
    load_element_descriptors,
    load_dataset,
    make_design_global_state,
    prepare_data,
    tokenize_compositions,
    transform_global_state,
)


def _synthetic_frame(n_compositions=80):
    """Two process variants per composition, so groups span several rows."""
    rng = np.random.default_rng(7)
    composition = rng.dirichlet(np.ones(5), size=n_compositions)
    rows = []
    for index, comp in enumerate(composition):
        for rolling in (0.0, 40.0):
            strength = 800.0 + 900.0 * comp[0] + 2.0 * rolling + index
            rows.append([*comp, rolling, strength])
    return pd.DataFrame(rows, columns=["B", "Fe", "Nb", "W", "Co", "rolling_pct", "YS"])


def test_group_split_has_no_composition_leakage():
    data = prepare_data(_synthetic_frame(), DataConfig(split_candidates=16))
    partitions = [data.train, data.validation, data.calibration, data.test]
    for i, first in enumerate(partitions):
        assert np.allclose(first.composition.sum(axis=1), 1.0)
        assert first.element_ids.shape[1] == data.n_elements
        assert first.edge_features.shape[1:] == (data.n_elements, data.n_elements, 10)
        assert np.allclose(first.fractions.sum(axis=1).reshape(-1), 1.0)
        assert np.array_equal(first.token_mask, first.element_ids != 0)
        for second in partitions[i + 1 :]:
            assert np.intersect1d(first.group, second.group).size == 0


def test_composition_group_ignores_source_connections_but_keeps_compositions_closed():
    frame = _synthetic_frame()
    frame["source_id"] = "shared_source"
    data = prepare_data(
        frame,
        DataConfig(split_protocol="composition_group", split_candidates=8),
    )
    partitions = [data.train, data.validation, data.calibration, data.test]
    for i, first in enumerate(partitions):
        for second in partitions[i + 1:]:
            assert np.intersect1d(first.group, second.group).size == 0


def test_bajpai_split_is_row_stratified_and_deliberately_allows_composition_overlap():
    data = prepare_data(
        _synthetic_frame(),
        DataConfig(split_protocol="bajpai_kmeans_stratified", split_candidates=8),
    )
    assert len(data.test.row_index) == 32
    train_compositions = {tuple(row) for row in np.round(data.train.composition, 6)}
    other_compositions = {
        tuple(row)
        for partition in (data.validation, data.calibration, data.test)
        for row in np.round(partition.composition, 6)
    }
    assert train_compositions & other_compositions


def test_scalers_are_fit_on_training_only():
    config = DataConfig(split_candidates=16)
    data = prepare_data(_synthetic_frame(), config)
    assert np.allclose(data.train.load_scaled.mean(axis=0), 0.0, atol=1.0e-6)
    assert np.isclose(data.train.hardness_scaled.mean(), 0.0, atol=1.0e-6)
    assert data.train.global_numeric.shape[1] == (
        len(config.process_numeric_columns) + len(config.process_indicator_features)
    )
    assert data.train.global_categorical.shape[1] == len(config.process_categorical_columns)


def test_process_columns_become_global_state_not_elements():
    frame = _synthetic_frame()
    frame["rolling_pct"] = np.linspace(0.0, 90.0, len(frame))
    frame["T_anneal"] = 600.0
    frame["t_anneal"] = 30.0
    frame["process_route"] = np.where(np.arange(len(frame)) % 2, "CAST", "ST-WQ")
    config = DataConfig(split_candidates=8)
    data = prepare_data(frame, config)
    assert "rolling_pct" not in data.composition_columns
    assert "process_route" not in data.composition_columns
    assert data.global_state_schema.numeric_dim == (
        len(config.process_numeric_columns) + len(config.process_indicator_features)
    )
    assert data.global_state_schema.categorical_cardinalities[0] >= 2
    # Continuous layout: three transformed values, then physical process indicators.
    expected_rolling = (
        frame.iloc[data.train.row_index]["rolling_pct"].to_numpy() > 0.0
    ).astype(np.float32)
    assert np.array_equal(data.train.global_numeric[:, 3], expected_rolling)
    assert np.all(data.train.global_numeric[:, 4] == 1.0)


def test_design_context_has_one_row_per_candidate_without_process_conditions():
    """Regression: an empty process_conditions used to yield a zero-row context.

    Every downstream design stage broadcasts this context against N candidate
    compositions, so a zero-row frame made the default inverse-design run fail
    on mismatched input lengths.
    """
    frame = _synthetic_frame()
    frame["rolling_pct"] = np.linspace(0.0, 90.0, len(frame))
    frame["T_anneal"] = 600.0
    frame["t_anneal"] = 30.0
    frame["process_route"] = np.where(np.arange(len(frame)) % 2, "CAST", "ST-WQ")
    data = prepare_data(frame, DataConfig(split_candidates=8))

    numeric, categorical = make_design_global_state(data, 0.5, {}, 7)
    assert numeric.shape == (7, data.global_state_schema.numeric_dim)
    assert categorical.shape == (7, len(data.global_state_schema.categorical_columns))
    # Nothing was supplied: continuous values use training medians and treatment flags are false.
    assert np.all(numeric[:, len(data.global_state_schema.numeric_columns):] == 0.0)
    assert np.all(categorical == 0)

    conditioned, categories = make_design_global_state(
        data, 0.5, {"T_anneal": 900.0, "process_route": "CAST"}, 7
    )
    assert conditioned.shape == numeric.shape
    assert not np.allclose(conditioned, numeric)
    assert np.all(categories[:, 0] > 0)


def test_design_context_rejects_unknown_conditions_and_empty_requests():
    data = prepare_data(_synthetic_frame(), DataConfig(split_candidates=8))
    with pytest.raises(ValueError, match="global state schema"):
        make_design_global_state(data, 0.5, {"not_a_column": 1.0}, 3)
    with pytest.raises(ValueError, match="at least one row"):
        make_design_global_state(data, 0.5, {}, 0)


def test_dataset_fingerprint_tracks_both_rows_and_split_settings(tmp_path):
    path = tmp_path / "data.csv"
    _synthetic_frame(n_compositions=12).to_csv(path, index=False)
    config = DataConfig(split_candidates=8)
    baseline = dataset_fingerprint(path, config)
    assert baseline == dataset_fingerprint(path, config)

    reseeded = dataset_fingerprint(path, DataConfig(split_candidates=8, seed=config.seed + 1))
    assert reseeded["dataset_sha256"] == baseline["dataset_sha256"]
    assert reseeded["data_config_sha256"] != baseline["data_config_sha256"]

    _synthetic_frame(n_compositions=13).to_csv(path, index=False)
    assert dataset_fingerprint(path, config)["dataset_sha256"] != baseline["dataset_sha256"]


def test_global_category_vocabulary_is_fit_on_training_only():
    frame = pd.DataFrame(
        {
            "Load": [0.5, 1.0, 0.5],
            "process_route": ["CAST", "CAST", "unseen_method"],
        }
    )
    config = DataConfig()
    schema = fit_global_state_schema(frame, np.array([0, 1]), config)
    numeric, categorical = transform_global_state(frame, schema)
    assert numeric.shape == (
        3, len(config.process_numeric_columns) + len(config.process_indicator_features)
    )
    assert np.array_equal(categorical[:2, 0], [1, 1])
    assert categorical[2, 0] == 0


def test_process_route_is_canonicalized_with_train_only_vocabulary():
    assert canonicalize_process_route("As-cast") == "CAST"
    assert canonicalize_process_route("vacuum arc melted") == "ARC_OR_INDUCTION_MELT"
    assert canonicalize_process_route("cold rolling, Annealing at 800°C") == "THERMOMECHANICAL"
    assert canonicalize_process_route("ST-WQ") == "SOLUTION_TREATED_WQ"
    assert canonicalize_process_route("ST-FC") == "SOLUTION_TREATED_OTHER_COOL"
    assert canonicalize_process_route("SPS") == "POWDER_METALLURGY"
    assert canonicalize_process_route(np.nan) == ""

    frame = pd.DataFrame(
        {
            "rolling_pct": [0.0, 50.0, 0.0],
            "T_anneal": [298.0, 1073.0, 298.0],
            "t_anneal": [0.0, 60.0, 0.0],
            "process_route": ["As-cast", "CAST", "SPS"],
        }
    )
    schema = fit_global_state_schema(frame, np.array([0, 1]), DataConfig())
    numeric, categorical = transform_global_state(frame, schema)

    assert schema.numeric_transforms == ("identity", "identity", "log1p")
    assert schema.indicator_names == ("has_rolling", "has_anneal")
    assert schema.categorical_vocabularies == (("CAST",),)
    assert schema.numeric_dim == 5
    assert np.array_equal(numeric[:, 3:], [[0, 0], [1, 1], [0, 0]])
    # Both missing and a family absent from the training partition use reserved ID 0.
    assert np.array_equal(categorical[:, 0], [1, 1, 0])


def test_incomplete_multitask_labels_are_masked_not_dropped():
    frame = _synthetic_frame()
    frame["UTS"] = np.nan
    frame.loc[frame.index[:20], "UTS"] = 1200.0
    frame["elongation_pct"] = np.nan
    frame.loc[frame.index[::3], "elongation_pct"] = 18.0
    frame.loc[frame.index[-10:], "YS"] = np.nan
    data = prepare_data(frame, DataConfig(split_candidates=8))
    all_partitions = (data.train, data.validation, data.calibration, data.test)
    assert sum(part.task_masks["UTS"].sum() for part in all_partitions) == 20
    assert sum(part.task_masks["YS"].sum() for part in all_partitions) == len(frame) - 10
    assert sum(part.task_masks["elongation"].sum() for part in all_partitions) > 0
    for partition in all_partitions:
        missing = partition.task_masks["elongation"] == 0
        assert np.all(partition.task_targets["elongation"][missing] == 0.0)


def test_property_only_source_may_omit_load_column(tmp_path):
    frame = pd.DataFrame({"B": [0.5], "Fe": [0.5], "elongation_pct": [12.0]})
    path = tmp_path / "elongation_only.csv"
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


def test_all_ood_protocol_masks_are_group_closed_and_keep_exact_targets():
    columns = ("Al", "Fe", "Ti")
    composition = np.array([
        [0.6, 0.4, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.5],
        [0.4, 0.0, 0.6],
    ])
    frame = pd.DataFrame({
        "process_route": ["CAST", "WROUGHT", "ST-WQ", "CAST"],
        "year": [2018, 2019, 2022, 2017],
    })
    groups = np.array([0, 1, 2, 2])

    assert _protocol_test_mask(
        composition, columns, frame, groups, DataConfig(split_protocol="composition_source")
    ) is None
    cases = (
        (
            DataConfig(split_protocol="leave_family_out", holdout_family=("Fe", "Ti")),
            [False, False, True, False],
            [False, False, True, True],
        ),
        (
            DataConfig(split_protocol="leave_base_element_out", holdout_base_element="Ti"),
            [False, False, True, True],
            [False, False, True, True],
        ),
        (
            DataConfig(
                split_protocol="leave_process_out",
                holdout_process_column="process_route",
                holdout_process_value="ST-WQ",
            ),
            [False, False, True, False],
            [False, False, True, True],
        ),
        (
            DataConfig(split_protocol="temporal", temporal_column="year", temporal_cutoff=2020),
            [False, False, True, False],
            [False, False, True, True],
        ),
    )
    for config, expected_target, expected_closed in cases:
        closed, target = _protocol_test_mask(composition, columns, frame, groups, config)
        assert np.array_equal(target, expected_target)
        assert np.array_equal(closed, expected_closed)


def test_prepare_data_uses_protocol_holdout_instead_of_random_test_split():
    frame = _synthetic_frame()
    composition_id = np.repeat(np.arange(80), 2)
    frame["process_route"] = np.where(composition_id < 12, "ST-WQ", "CAST")
    data = prepare_data(
        frame,
        DataConfig(
            split_protocol="leave_process_out",
            holdout_process_column="process_route",
            holdout_process_value="ST-WQ",
            process_categorical_columns=("process_route",),
            split_candidates=8,
        ),
    )
    assert data.split_protocol == "leave_process_out"
    assert set(frame.iloc[data.test.row_index]["process_route"]) == {"ST-WQ"}
    assert np.all(data.test.protocol_target == 1.0)
    assert "ST-WQ" not in set(frame.iloc[data.train.row_index]["process_route"])


def test_configured_units_are_converted_to_canonical_units(tmp_path):
    frame = pd.DataFrame(
        {"B": [0.5], "Fe": [0.5], "Load": [1000.0], "YS": [500.0], "t_anneal": [30.0]}
    )
    path = tmp_path / "units.csv"
    frame.to_csv(path, index=False)
    loaded = load_dataset(path, DataConfig(column_units={"Load": "mN", "t_anneal": "min"}))
    assert np.isclose(loaded.loc[0, "Load"], 1.0)
    assert np.isclose(loaded.loc[0, "t_anneal"], 1800.0)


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
    assert data.element_edge_features.shape == (5, 5, 10)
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
        DataConfig(
            split_candidates=8,
            descriptor_path=str(descriptor_path),
            mixing_enthalpy_path=str(pair_path),
        ),
    )
    assert np.allclose(data.element_edge_features[:, :, 4], data.element_edge_features[:, :, 4].T)
    assert np.allclose(np.diag(data.element_edge_features[:, :, 4]), 0.0)


def test_selected_descriptors_are_log_scaled_before_standardization(tmp_path):
    elements = ("B", "Fe", "Nb", "W", "Co")
    columns = list(DataConfig().descriptor_columns)
    descriptor = pd.DataFrame({"element": elements})
    for offset, column in enumerate(columns, start=1):
        descriptor[column] = np.arange(1, 6, dtype=float) + offset
    descriptor["heat_of_fusion"] = np.exp(np.arange(1, 6, dtype=float))
    path = tmp_path / "descriptors.csv"
    descriptor.to_csv(path, index=False)
    scaled, raw, selected = load_element_descriptors(
        elements, DataConfig(descriptor_path=str(path))
    )
    index = selected.index("heat_of_fusion")
    expected = np.arange(1, 6, dtype=float)
    expected = (expected - expected.mean()) / expected.std()
    assert np.allclose(scaled[:, index], expected)
    assert np.allclose(raw[:, index], np.exp(np.arange(1, 6, dtype=float)))


def test_composition_conditioned_edge_terms_use_pair_mass_and_zero_diagonal():
    composition = np.array([[0.5, 0.3, 0.2]], dtype=np.float32)
    descriptors = np.zeros((3, 1), dtype=np.float32)
    base_edges = np.zeros((3, 3, 10), dtype=np.float32)
    base_edges[:, :, 5] = 2.0
    base_edges[:, :, 6] = 1.0
    _, _, _, edges, _ = tokenize_compositions(composition, descriptors, base_edges, 3)
    pair_mass = 4.0 * np.outer(composition[0], composition[0])
    np.fill_diagonal(pair_mass, 0.0)
    assert np.allclose(edges[0, :, :, 5], 2.0 * pair_mass)
    assert np.allclose(edges[0, :, :, 6], pair_mass)
    assert np.allclose(np.diag(edges[0, :, :, 6]), 0.0)
