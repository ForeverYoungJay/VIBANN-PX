from dataclasses import replace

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
    assert actual.model.global_hidden_dim == 16
    assert actual.model.categorical_embedding_dim == 4
    assert actual.data.use_composition_edge_terms
    assert "heat_of_fusion" in actual.data.descriptor_log_columns
    assert actual.model.hardness_exponent_min > 0.0
    assert actual.data.process_numeric_columns == ("rolling_pct", "T_anneal", "t_anneal")
    assert actual.data.process_log1p_columns == ("t_anneal",)
    assert actual.data.process_indicator_features == ("has_rolling", "has_anneal")
    assert actual.data.canonicalize_process_route
    assert actual.data.glass_probability_column == "P_glass"
    assert actual.data.simplex_tolerance == 0.02
    assert set(actual.training.task_loss_weights) == {
        "YS", "UTS", "elongation", "composition"
    }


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
