import numpy as np
import tensorflow as tf

from VIBANN.config import ModelConfig
from VIBANN.model import (
    HardnessCurveLayer,
    PhysicalEdgeMultiHeadAttention,
    SparseSimplexDecoder,
    build_vibann,
    load_mat2vec_embeddings,
    make_chemical_encoder,
    make_context_encoder,
    make_decoder,
    make_hardness_parameter_model,
    make_pair_attention_extractor,
    set_mc_dropout,
)


def _task_stats():
    names = (
        "hardness", "P_glass", "Tg", "Tx", "Tl", "Delta_Tx", "Dc", "E", "rho",
        "YS", "UTS", "elongation",
    )
    means = {name: 0.0 for name in names}
    scales = {name: 1.0 for name in names}
    means["hardness"], scales["hardness"] = 1000.0, 200.0
    return means, scales


def _inputs(batch=3, elements=6, descriptor_dim=12):
    return {
        "element_ids": np.tile(np.arange(1, elements + 1), (batch, 1)).astype(np.int32),
        "fractions": np.full((batch, elements, 1), 1.0 / elements, dtype=np.float32),
        "descriptors": np.zeros((batch, elements, descriptor_dim), dtype=np.float32),
        "edge_features": np.zeros((batch, elements, elements, 6), dtype=np.float32),
        "token_mask": np.ones((batch, elements), dtype=bool),
        "global_numeric": np.zeros((batch, 8), dtype=np.float32),
        "global_categorical": np.zeros((batch, 2), dtype=np.int32),
        "load_raw": np.ones((batch, 1), dtype=np.float32),
    }


def test_model_contract_and_simplex_decoder():
    config = ModelConfig(
        chemical_latent_dim=4, context_latent_dim=2, token_dim=32, transformer_ff_dim=64, dropout_rate=0.2
    )
    embedding = np.zeros((7, 16), dtype=np.float32)
    means, scales = _task_stats()
    model = build_vibann(6, 6, 12, 6, 8, (3, 4), means, scales, config, embedding)
    inputs = _inputs()
    output = model(inputs, training=False)
    assert output["hardness"].shape == (3, 1)
    assert output["hardness_log_variance"].shape == (3, 1)
    assert output["composition"].shape == (3, 6)
    assert set(output) == {
        "hardness", "hardness_log_variance", "P_glass", "Tg", "Tx", "Tl",
        "Delta_Tx", "Dc", "E", "rho", "YS", "UTS", "elongation", "composition"
    }
    assert np.allclose(output["composition"].numpy().sum(axis=1), 1.0)

    decoder = make_decoder(model)
    decoded = decoder(np.zeros((3, 4), dtype=np.float32), training=False).numpy()
    assert np.all(decoded >= 0.0)
    assert np.allclose(decoded.sum(axis=1), 1.0)
    counts = np.count_nonzero(decoded, axis=1)
    assert np.all((counts >= config.decoder_min_elements) & (counts <= config.decoder_max_elements))
    chemistry_inputs = {
        key: inputs[key]
        for key in ("element_ids", "fractions", "descriptors", "edge_features", "token_mask")
    }
    pair_attention = make_pair_attention_extractor(model)(chemistry_inputs, training=False)
    assert len(pair_attention) == config.transformer_layers
    assert pair_attention[0].shape == (3, config.transformer_heads, 6, 6)


def test_sparse_decoder_training_relaxation_and_deterministic_inference():
    tf.keras.utils.set_random_seed(7)
    config = ModelConfig(
        chemical_latent_dim=4,
        context_latent_dim=2,
        token_dim=32,
        transformer_ff_dim=64,
        dropout_rate=0.0,
        decoder_min_elements=1,
        decoder_max_elements=5,
        decoder_gumbel_temperature=0.5,
    )
    means, scales = _task_stats()
    model = build_vibann(
        6, 6, 12, 6, 8, (3, 4), means, scales, config, np.zeros((7, 16), dtype=np.float32)
    )
    decoder = make_decoder(model)
    latent = tf.zeros((2, 4), dtype=tf.float32)
    first = decoder(latent, training=False).numpy()
    second = decoder(latent, training=False).numpy()
    relaxed = decoder(latent, training=True).numpy()
    assert np.array_equal(first, second)
    assert np.all((np.count_nonzero(first, axis=1) >= 1) & (np.count_nonzero(first, axis=1) <= 5))
    assert np.all(np.count_nonzero(relaxed, axis=1) == 6)
    assert np.allclose(relaxed.sum(axis=1), 1.0)


def test_mc_dropout_changes_predictions_without_updating_batch_norm():
    tf.keras.utils.set_random_seed(11)
    config = ModelConfig(
        chemical_latent_dim=4, context_latent_dim=2, token_dim=32, transformer_ff_dim=64, dropout_rate=0.4
    )
    means, scales = _task_stats()
    model = build_vibann(6, 6, 12, 6, 8, (3, 4), means, scales, config, np.zeros((7, 16), dtype=np.float32))
    inputs = _inputs(batch=16)
    batch_norm = model.get_layer("hardness_1_bn")
    before = batch_norm.moving_mean.numpy().copy()
    assert set_mc_dropout(model, True) > 0
    first = model(inputs, training=False)["hardness"].numpy()
    second = model(inputs, training=False)["hardness"].numpy()
    set_mc_dropout(model, False)
    assert not np.allclose(first, second)
    assert np.array_equal(before, batch_norm.moving_mean.numpy())


def test_mat2vec_csv_is_aligned_to_vocabulary(tmp_path):
    path = tmp_path / "mat2vec.csv"
    path.write_text("element,v0,v1\nFe,1,2\nB,3,4\n", encoding="utf-8")
    matrix = load_mat2vec_embeddings(path, ("B", "Fe"), fallback_dim=8)
    assert matrix.shape == (3, 2)
    assert np.array_equal(matrix[0], [0.0, 0.0])
    assert np.array_equal(matrix[1], [3.0, 4.0])


def test_encoder_is_invariant_to_token_order():
    tf.keras.utils.set_random_seed(17)
    config = ModelConfig(
        chemical_latent_dim=4, context_latent_dim=2, token_dim=32, transformer_ff_dim=64, dropout_rate=0.0
    )
    means, scales = _task_stats()
    model = build_vibann(6, 6, 12, 6, 8, (3, 4), means, scales, config, np.zeros((7, 16), dtype=np.float32))
    inputs = _inputs(batch=1)
    baseline = model(inputs, training=False)["hardness"].numpy()
    permutation = np.array([3, 0, 5, 2, 1, 4])
    permuted = {key: value.copy() for key, value in inputs.items()}
    for key in ("element_ids", "fractions", "descriptors", "token_mask"):
        permuted[key] = permuted[key][:, permutation]
    permuted["edge_features"] = permuted["edge_features"][:, permutation][:, :, permutation]
    actual = model(permuted, training=False)["hardness"].numpy()
    assert np.allclose(baseline, actual, atol=1.0e-5)


def test_physical_edges_change_attention_bias():
    tf.keras.utils.set_random_seed(23)
    layer = PhysicalEdgeMultiHeadAttention(16, 4, 8, 0.0)
    tokens = tf.ones((1, 3, 16), dtype=tf.float32)
    mask = tf.ones((1, 3), dtype=tf.bool)
    zero_edges = tf.zeros((1, 3, 3, 6), dtype=tf.float32)
    biased_edges = tf.tensor_scatter_nd_update(zero_edges, [[0, 0, 1, 2]], [10.0])
    _, zero_weights = layer(tokens, zero_edges, mask, training=False)
    _, biased_weights = layer(tokens, biased_edges, mask, training=False)
    assert not np.allclose(zero_weights.numpy(), biased_weights.numpy())


def test_global_state_changes_prediction_for_same_composition():
    tf.keras.utils.set_random_seed(29)
    config = ModelConfig(
        chemical_latent_dim=4, context_latent_dim=2, token_dim=32, transformer_ff_dim=64, dropout_rate=0.0
    )
    means, scales = _task_stats()
    model = build_vibann(6, 6, 12, 6, 8, (3, 4), means, scales, config, np.zeros((7, 16), dtype=np.float32))
    inputs = _inputs(batch=2)
    inputs["global_numeric"][1, 0] = 2.0
    inputs["global_categorical"][1] = [1, 2]
    output = model(inputs, training=False)
    prediction = output["hardness"].numpy().reshape(-1)
    assert not np.isclose(prediction[0], prediction[1])
    assert np.allclose(output["composition"].numpy()[0], output["composition"].numpy()[1], atol=1.0e-6)


def test_factorized_chemical_and_context_latents():
    config = ModelConfig(
        chemical_latent_dim=5, context_latent_dim=3, token_dim=32, transformer_ff_dim=64, dropout_rate=0.0
    )
    means, scales = _task_stats()
    model = build_vibann(6, 6, 12, 6, 8, (3, 4), means, scales, config, np.zeros((7, 16), dtype=np.float32))
    inputs = _inputs(batch=2)
    chemistry_inputs = {
        key: inputs[key]
        for key in ("element_ids", "fractions", "descriptors", "edge_features", "token_mask")
    }
    context_inputs = {key: inputs[key] for key in ("global_numeric", "global_categorical")}
    chemical = make_chemical_encoder(model)(chemistry_inputs, training=False)
    context = make_context_encoder(model)(context_inputs, training=False)
    assert chemical.shape == (2, 5)
    assert context.shape == (2, 3)
    assert make_decoder(model).input_shape == (None, 5)


def test_hardness_curve_is_positive_continuous_and_monotone():
    layer = HardnessCurveLayer(1000.0, 200.0)
    identical_material = tf.ones((3, 8), dtype=tf.float32)
    load = tf.constant([[0.5], [1.0], [2.0]], dtype=tf.float32)
    scaled, parameters = layer(identical_material, load)
    physical = scaled.numpy().reshape(-1) * 200.0 + 1000.0
    assert np.all(physical > 0.0)
    assert physical[0] >= physical[1] >= physical[2]
    assert parameters.shape == (3, 3)


def test_full_model_curve_parameters_do_not_depend_on_load():
    config = ModelConfig(
        chemical_latent_dim=4, context_latent_dim=2, token_dim=32, transformer_ff_dim=64, dropout_rate=0.0
    )
    means, scales = _task_stats()
    model = build_vibann(6, 6, 12, 6, 8, (3, 4), means, scales, config, np.zeros((7, 16), dtype=np.float32))
    inputs = _inputs(batch=2)
    inputs["load_raw"][:, 0] = [0.5, 2.0]
    parameters = make_hardness_parameter_model(model)(inputs, training=False).numpy()
    assert np.allclose(parameters[0], parameters[1], atol=1.0e-6)


def test_sparse_decoder_support_cardinality_is_variable():
    layer = SparseSimplexDecoder(6, min_elements=1, max_elements=5, presence_threshold=0.5)
    inputs = tf.constant([[-10.0], [10.0]])
    layer(inputs, training=False)  # build weights
    layer.selector.kernel.assign(tf.ones_like(layer.selector.kernel))
    layer.selector.bias.assign(tf.zeros_like(layer.selector.bias))
    decoded = layer(inputs, training=False).numpy()
    assert np.array_equal(np.count_nonzero(decoded, axis=1), [1, 5])


def test_model_round_trip_preserves_custom_decoder(tmp_path):
    config = ModelConfig(
        chemical_latent_dim=4, context_latent_dim=2, token_dim=32, transformer_ff_dim=64, dropout_rate=0.0
    )
    means, scales = _task_stats()
    model = build_vibann(6, 6, 12, 6, 8, (3, 4), means, scales, config, np.zeros((7, 16), dtype=np.float32))
    path = tmp_path / "model.keras"
    model.save(path)
    restored = tf.keras.models.load_model(path, compile=False)
    assert np.allclose(
        model(_inputs(), training=False)["hardness"],
        restored(_inputs(), training=False)["hardness"],
    )
