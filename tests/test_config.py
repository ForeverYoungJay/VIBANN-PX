from dataclasses import asdict, replace

import pytest

from VIBANN.config import ExperimentConfig


def test_config_round_trip(tmp_path):
    expected = ExperimentConfig()
    path = tmp_path / "config.json"
    expected.save(path)
    actual = ExperimentConfig.load(path)
    assert actual == expected
    assert actual.training.batch_size == 16
    assert actual.training.learning_rate == 1.0e-4
    assert actual.model.transformer_heads == 4
    assert actual.model.token_dim == 128
    assert actual.model.chemical_latent_dim == 16
    assert actual.model.context_latent_dim == 4
    assert actual.model.fraction_representation == "f3"
    assert actual.model.fraction_feature_dim == 32
    assert actual.model.token_fusion == "gated_sum"
    assert actual.model.primary_point_estimator == "quantile_gate"
    assert actual.model.global_hidden_dim == 16
    assert actual.model.categorical_embedding_dim == 4
    assert actual.data.use_composition_edge_terms
    assert "heat_of_fusion" in actual.data.descriptor_log_columns
    assert actual.data.process_numeric_columns == ("rolling_pct", "T_anneal", "t_anneal")
    assert actual.data.process_log1p_columns == ("t_anneal",)
    assert actual.data.process_indicator_features == ("has_rolling", "has_anneal")
    assert actual.data.canonicalize_process_route
    assert actual.data.yield_strength_column == "YS"
    assert actual.data.simplex_tolerance == 0.02
    assert set(actual.training.task_loss_weights) == {
        "YS", "UTS", "elongation", "composition"
    }


def test_paper_baseline_does_not_drift_from_the_main_config():
    """paper_baseline is a full parameter dump of the same study.

    It validated happily while still carrying the stale 1-8 decoder range, so
    nothing flagged that it could neither reconstruct the widest alloys nor
    forbid single-element designs. Only an explicit whitelist catches that.
    """
    main = ExperimentConfig.load("configs/new_hea_dataset.json")
    baseline = ExperimentConfig.load("configs/paper_baseline.json")
    intentional = {"mat2vec_path"}
    for section in ("data", "model", "training", "uncertainty", "design"):
        left, right = asdict(getattr(main, section)), asdict(getattr(baseline, section))
        drifted = {key for key in left if left[key] != right[key]} - intentional
        assert not drifted, f"{section} drifted from the main config: {sorted(drifted)}"


def test_decoder_range_spans_the_observed_element_counts():
    # The dataset holds 2-10 non-zero elements and no single-element alloy.
    for path in ("configs/new_hea_dataset.json", "configs/paper_baseline.json"):
        config = ExperimentConfig.load(path)
        assert config.model.decoder_min_elements <= 2
        assert config.model.decoder_max_elements >= 10, path


def test_ys_elongation_variant_differs_only_in_its_design_section():
    """inverse-design refuses any config whose non-design sections drifted.

    The two-objective variant must therefore stay a pure design override of the
    main config, or it silently stops being usable against a trained ensemble.
    """
    main = ExperimentConfig.load("configs/new_hea_dataset.json")
    variant = ExperimentConfig.load("configs/new_hea_ys_elongation.json")
    assert variant.data == main.data
    assert variant.model == main.model
    assert variant.training == main.training
    assert variant.uncertainty == main.uncertainty
    assert set(variant.design.objective_weights) == {"YS", "elongation"}
    assert variant.design != main.design


def test_design_element_range_must_sit_inside_the_reconstruction_range():
    config = ExperimentConfig()
    assert config.model.decoder_min_elements <= config.design.design_min_elements
    assert config.design.design_max_elements <= config.model.decoder_max_elements
    with pytest.raises(ValueError, match="design element limits"):
        replace(
            config,
            design=replace(config.design, design_max_elements=config.model.decoder_max_elements + 1),
        ).validate()
    with pytest.raises(ValueError, match="design element limits"):
        replace(
            config,
            design=replace(config.design, design_min_elements=config.model.decoder_min_elements - 1),
        ).validate()


def test_config_validation_fails_before_model_build():
    config = ExperimentConfig()
    invalid = replace(config, model=replace(config.model, transformer_heads=3))
    with pytest.raises(ValueError, match="divisible"):
        invalid.validate()


def test_fraction_representation_validation():
    config = ExperimentConfig()
    invalid = replace(config, model=replace(config.model, fraction_representation="unknown"))
    with pytest.raises(ValueError, match="fraction_representation"):
        invalid.validate()


def test_token_fusion_validation():
    config = ExperimentConfig()
    invalid = replace(config, model=replace(config.model, token_fusion="unknown"))
    with pytest.raises(ValueError, match="token_fusion"):
        invalid.validate()


def test_beta_controller_config_validation():
    config = ExperimentConfig()
    with pytest.raises(ValueError, match="adjustment_factor"):
        replace(config, model=replace(config.model, beta_adjustment_factor=1.0)).validate()
    with pytest.raises(ValueError, match="beta limits"):
        replace(config, model=replace(config.model, beta_minimum=1.0, beta_maximum=0.5)).validate()
    with pytest.raises(ValueError, match="initial beta"):
        replace(config, model=replace(config.model, beta_maximum=1.0e-4)).validate()


def test_process_feature_validation_checks_transforms_and_indicator_dependencies():
    config = ExperimentConfig()
    invalid_transform = replace(
        config,
        data=replace(config.data, process_log1p_columns=("not_a_process_column",)),
    )
    with pytest.raises(ValueError, match="process_log1p_columns"):
        invalid_transform.validate()

    missing_dependency = replace(
        config,
        data=replace(
            config.data,
            process_numeric_columns=("T_anneal", "t_anneal"),
            process_log1p_columns=("t_anneal",),
        ),
    )
    with pytest.raises(ValueError, match="has_rolling.*rolling_pct"):
        missing_dependency.validate()


@pytest.mark.parametrize(
    ("protocol", "message"),
    [
        ("leave_family_out", "holdout_family"),
        ("leave_base_element_out", "holdout_base_element"),
        ("leave_process_out", "holdout_process_column"),
        ("temporal", "temporal_cutoff"),
    ],
)
def test_ood_protocols_require_their_holdout_parameters(protocol, message):
    config = ExperimentConfig()
    invalid = replace(config, data=replace(config.data, split_protocol=protocol))
    with pytest.raises(ValueError, match=message):
        invalid.validate()


def test_point_mse_and_diagnostic_split_protocols_are_valid():
    config = ExperimentConfig()
    replace(
        config,
        data=replace(config.data, split_protocol="bajpai_kmeans_stratified"),
        model=replace(config.model, primary_uncertainty_mode="point_mse"),
    ).validate()
    replace(config, data=replace(config.data, split_protocol="composition_group")).validate()
