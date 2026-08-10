import numpy as np
import tensorflow as tf

from VIBANN.data import ArrayPartition
from VIBANN.config import ModelConfig
from VIBANN.model import VIBLayer, build_vibann
from VIBANN.training import BetaController, _weights


def test_masked_task_weights_ignore_missing_labels_and_preserve_scale():
    partition = object.__new__(ArrayPartition)
    object.__setattr__(partition, "sample_weight", np.ones(4, dtype=np.float32))
    object.__setattr__(
        partition,
        "task_masks",
        {
            "hardness": np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32),
            "Tg": np.zeros(4, dtype=np.float32),
        },
    )
    weights = _weights(partition)
    assert np.array_equal(weights["hardness"], [2.0, 0.0, 2.0, 0.0])
    assert np.array_equal(weights["Tg"], np.zeros(4, dtype=np.float32))
    assert np.array_equal(weights["composition"], np.ones(4, dtype=np.float32))


def test_beta_controller_uses_epoch_mean_not_last_batch():
    inputs = tf.keras.Input((3,))
    layer = VIBLayer(2, beta_initial=1.0, name="vib_test")
    model = tf.keras.Model(inputs, layer(inputs))
    controller = BetaController("vib_test", "test", target=0.5, factor=2.0)
    controller.set_model(model)
    controller.on_epoch_begin(0)
    for value in (0.1, 0.2, 1.0):
        layer.kl_per_dim.assign(value)
        controller.on_train_batch_end(0)
    controller.on_epoch_end(0)
    assert np.isclose(controller.kl_trace[-1], (0.1 + 0.2 + 1.0) / 3.0)
    assert np.isclose(controller.beta_trace[-1], 0.5)


def test_heteroscedastic_multitask_model_runs_one_training_step():
    tasks = (
        "hardness", "P_glass", "Tg", "Tx", "Tl", "Delta_Tx", "Dc", "E", "rho",
        "YS", "UTS", "elongation",
    )
    means = {task: 0.0 for task in tasks}
    scales = {task: 1.0 for task in tasks}
    model = build_vibann(
        4, 4, 1, 6, 8, (2, 2), means, scales,
        ModelConfig(token_dim=16, transformer_heads=4, transformer_ff_dim=32, chemical_latent_dim=3,
                    context_latent_dim=2, decoder_max_elements=4, dropout_rate=0.0),
        np.zeros((5, 8), dtype=np.float32),
    )
    losses = {task: ("binary_crossentropy" if task == "P_glass" else "mse") for task in tasks}
    losses["composition"] = "kullback_leibler_divergence"
    model._hardness_loss_weight = 1.0
    model.compile(optimizer="adam", loss=losses)
    batch = 3
    inputs = {
        "element_ids": np.tile(np.arange(1, 5), (batch, 1)),
        "fractions": np.full((batch, 4, 1), 0.25, dtype=np.float32),
        "descriptors": np.zeros((batch, 4, 1), dtype=np.float32),
        "edge_features": np.zeros((batch, 4, 4, 6), dtype=np.float32),
        "token_mask": np.ones((batch, 4), dtype=bool),
        "global_numeric": np.zeros((batch, 8), dtype=np.float32),
        "global_categorical": np.zeros((batch, 2), dtype=np.int32),
        "load_raw": np.ones((batch, 1), dtype=np.float32),
    }
    targets = {task: np.zeros((batch, 1), dtype=np.float32) for task in tasks}
    targets["composition"] = np.full((batch, 4), 0.25, dtype=np.float32)
    value = model.train_on_batch(inputs, targets)
    assert np.all(np.isfinite(np.asarray(value)))
