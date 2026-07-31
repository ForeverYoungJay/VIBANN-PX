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
    assert actual.model.hardness_exponent_min > 0.0
    assert actual.data.process_numeric_columns == ("D_cast", "R_cool", "T_anneal", "t_anneal")
    assert actual.data.glass_probability_column == "P_glass"
    assert set(actual.training.task_loss_weights) == {
        "hardness", "P_glass", "Tg", "Tx", "Tl", "Delta_Tx", "Dc", "E", "rho", "composition"
    }


def test_config_validation_fails_before_model_build():
    config = ExperimentConfig()
    invalid = replace(config, model=replace(config.model, transformer_heads=3))
    with pytest.raises(ValueError, match="divisible"):
        invalid.validate()
