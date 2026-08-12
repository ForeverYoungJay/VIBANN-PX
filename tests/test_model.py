import numpy as np
import pytest
import tensorflow as tf

from VIBANN.config import ModelConfig
from VIBANN.model import (
    FractionFeatureEncoder,
    PhysicalEdgeMultiHeadAttention,
    PositivePhysicalHead,
    PositiveQuantileHead,
    SparseSimplexDecoder,
    UltimateStrengthAboveYieldHead,
    build_vibann,
    load_mat2vec_embeddings,
    make_chemical_encoder,
    make_context_encoder,
    make_decoder,
    make_pair_attention_extractor,
    set_design_element_range,
    set_mc_dropout,
    set_yield_gradient_block,
)

PRIMARY = "YS"


def _task_stats():
    names = ("YS", "UTS", "elongation")
    means = {name: 0.0 for name in names}
    scales = {name: 1.0 for name in names}
    means["YS"], scales["YS"] = 600.0, 300.0
    means["UTS"], scales["UTS"] = 900.0, 400.0
    means["elongation"], scales["elongation"] = 20.0, 15.0
    return means, scales


def _config(**overrides) -> ModelConfig:
    base = dict(
        chemical_latent_dim=4, context_latent_dim=2, token_dim=32,
        transformer_ff_dim=64, dropout_rate=0.2,
    )
    base.update(overrides)
    return ModelConfig(**base)


def _build(config: ModelConfig, alloy_descriptor_dim: int = 0):
    means, scales = _task_stats()
    return build_vibann(
        6, 6, 12, 6, 8, (3, 4), means, scales, config,
        np.zeros((7, 16), dtype=np.float32),
        primary_task=PRIMARY,
        alloy_descriptor_dim=alloy_descriptor_dim,
    )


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


def test_fraction_representations_have_expected_shapes_and_mask_padding():
    fractions = tf.constant([[[0.5], [0.1], [0.0]]], dtype=tf.float32)
    expected_dimensions = {"f0": 2, "f1": 32, "f2": 32, "f3": 32}
    for representation, dimension in expected_dimensions.items():
        encoded = FractionFeatureEncoder(representation, feature_dim=32)(fractions)
        assert encoded.shape == (1, 3, dimension)
        assert np.isfinite(encoded.numpy()).all()
        assert np.allclose(encoded.numpy()[:, 2], 0.0)

    raw = FractionFeatureEncoder("f0", feature_dim=32)(fractions).numpy()
    assert np.allclose(raw[0, :2, 0], [0.5, 0.1])
    assert np.allclose(raw[0, :2, 1], np.log([0.5, 0.1]))


def test_log_fraction_encoding_uses_most_of_its_dynamic_range():
    """The log channel exists to resolve minor constituents.

    With the previous 1e-8 normalizer, real HEA fractions occupied under half of
    the available range. The default must keep realistic compositions spread out
    while staying below the smallest observed fraction so nothing saturates.
    """
    encoder = FractionFeatureEncoder("f3", feature_dim=32)
    assert encoder.log_epsilon == pytest.approx(1.0e-4)
    smallest_observed = 2.0e-4
    assert encoder.log_epsilon < smallest_observed

    position = lambda x: np.log(x) / np.log(encoder.log_epsilon)  # noqa: E731
    assert position(1.0) == pytest.approx(0.0)
    assert position(smallest_observed) < 1.0  # no saturation
    assert position(smallest_observed) - position(0.999) > 0.9

    # Two fractions an order of magnitude apart must stay clearly separated.
    encoded = encoder(tf.constant([[[0.30], [0.03]]], dtype=tf.float32)).numpy()
    assert np.linalg.norm(encoded[0, 0] - encoded[0, 1]) > 1.0


def test_fraction_pe_is_continuous_and_differentiable_for_inverse_design():
    for representation in ("f2", "f3"):
        fractions = tf.Variable([[[0.55], [0.30], [0.15]]], dtype=tf.float32)
        encoder = FractionFeatureEncoder(representation, feature_dim=32)
        with tf.GradientTape() as tape:
            encoded = encoder(fractions)
            objective = tf.reduce_sum(encoded)
        gradient = tape.gradient(objective, fractions)
        assert gradient is not None
        assert np.isfinite(gradient.numpy()).all()
        assert np.any(np.abs(gradient.numpy()) > 1.0e-6)


def test_all_fraction_representations_build_full_model():
    inputs = _inputs(batch=1)
    for representation in ("f0", "f1", "f2", "f3"):
        model = _build(_config(fraction_representation=representation, dropout_rate=0.0))
        assert model(inputs, training=False)[PRIMARY].shape == (1, 1)


def test_weighted_token_fusion_projects_each_branch_and_normalizes_weights():
    config = _config(token_dim=32, token_fusion="weighted_sum", dropout_rate=0.0)
    model = _build(config)
    model(_inputs(batch=1), training=False)
    fusion = model.get_layer("element_token_fusion")
    assert fusion.element_projection.kernel.shape[-1] == config.token_dim
    assert fusion.fraction_projection.kernel.shape[-1] == config.token_dim
    assert fusion.descriptor_projection.kernel.shape[-1] == config.token_dim
    weights = tf.nn.softmax(fusion.branch_fusion_logits).numpy()
    assert np.allclose(weights, np.full(3, 1.0 / 3.0))
    assert np.isclose(weights.sum(), 1.0)


def test_gated_token_fusion_starts_uniform_and_varies_per_token_after_update():
    config = _config(token_dim=32, token_fusion="gated_sum", dropout_rate=0.0)
    model = _build(config)
    inputs = _inputs(batch=1)
    model(inputs, training=False)
    fusion = model.get_layer("element_token_fusion")
    assert fusion.token_gate is not None
    gate_input_dim = fusion.token_gate.kernel.shape[0]
    initial = tf.nn.softmax(fusion.token_gate(tf.zeros((1, 2, gate_input_dim))), axis=-1)
    assert np.allclose(initial.numpy(), np.full((1, 2, 3), 1.0 / 3.0))
    kernel = np.zeros(fusion.token_gate.kernel.shape, dtype=np.float32)
    kernel[-1] = np.array([2.0, -1.0, 0.0], dtype=np.float32)
    fusion.token_gate.kernel.assign(kernel)
    probe = np.zeros((1, 2, gate_input_dim), dtype=np.float32)
    probe[0, :, -1] = [0.1, 0.9]
    updated = tf.nn.softmax(fusion.token_gate(probe), axis=-1).numpy()
    assert not np.allclose(updated[:, 0], updated[:, 1])


def test_legacy_concat_token_fusion_still_builds():
    model = _build(_config(token_fusion="concat", dropout_rate=0.0))
    assert model(_inputs(batch=1), training=False)[PRIMARY].shape == (1, 1)


def test_model_contract_and_simplex_decoder():
    config = _config()
    model = _build(config)
    inputs = _inputs()
    output = model(inputs, training=False)
    assert output[PRIMARY].shape == (3, 1)
    assert output["composition"].shape == (3, 6)
    expected = {"YS", "UTS", "elongation", "composition"}
    expected |= {
        f"{PRIMARY}_q{int(round(100 * q)):02d}" for q in config.primary_quantiles
    }
    expected |= {f"{task}_log_variance" for task in config.continuous_aleatoric_tasks}
    assert set(output) == expected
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


def test_alloy_descriptor_head_is_present_only_when_requested():
    without = _build(_config(), alloy_descriptor_dim=0)
    assert "alloy_descriptors" not in without(_inputs(), training=False)
    with_head = _build(_config(), alloy_descriptor_dim=5)
    assert with_head(_inputs(), training=False)["alloy_descriptors"].shape == (3, 5)


def test_primary_quantiles_are_positive_and_never_cross():
    layer = PositiveQuantileHead(600.0, 300.0, (0.05, 0.10, 0.50, 0.90, 0.95))
    latent = tf.random.stateless_normal((8, 12), seed=(3, 5))
    result = layer(latent)
    curves = np.concatenate([value.numpy() for value in result[:-1]], axis=1) * 300.0 + 600.0
    assert np.all(curves > 0.0)
    assert np.all(np.diff(curves, axis=1) > 0.0)


def test_point_estimate_stays_inside_its_own_quantile_band():
    config = _config(dropout_rate=0.0)
    model = _build(config)
    output = model(_inputs(batch=4), training=False)
    point = output[PRIMARY].numpy().reshape(-1)
    lower = output[f"{PRIMARY}_q50"].numpy().reshape(-1)
    upper = output[f"{PRIMARY}_q95"].numpy().reshape(-1)
    assert np.all(point >= lower - 1.0e-6)
    assert np.all(point <= upper + 1.0e-6)


def test_uts_yield_gradient_block_is_training_only():
    means, scales = _task_stats()
    head = UltimateStrengthAboveYieldHead(means, scales)
    latent = tf.ones((2, 6), dtype=tf.float32)
    ys = tf.Variable(np.zeros((2, 1), dtype=np.float32))

    head.block_yield_gradient = True
    with tf.GradientTape() as tape:
        blocked = tf.reduce_sum(head((latent, ys)))
    assert tape.gradient(blocked, ys) is None

    head.block_yield_gradient = False
    with tf.GradientTape() as tape:
        released = tf.reduce_sum(head((latent, ys)))
    gradient = tape.gradient(released, ys)
    assert gradient is not None
    # UTS = YS + gap in physical units, so d(UTS_scaled)/d(YS_scaled) is the
    # ratio of their scales and must not be zero.
    assert np.allclose(gradient.numpy(), scales["YS"] / scales["UTS"])


def test_set_yield_gradient_block_reaches_the_model_head():
    model = _build(_config(dropout_rate=0.0))
    assert set_yield_gradient_block(model, False) == 1
    assert set_yield_gradient_block(model, True) == 1


def test_uts_is_never_below_ys():
    model = _build(_config(dropout_rate=0.0))
    means, scales = _task_stats()
    output = model(_inputs(batch=8), training=False)
    ys = output["YS"].numpy().reshape(-1) * scales["YS"] + means["YS"]
    uts = output["UTS"].numpy().reshape(-1) * scales["UTS"] + means["UTS"]
    assert np.all(uts >= ys - 1.0e-4)


def test_sparse_decoder_training_relaxation_and_deterministic_inference():
    tf.keras.utils.set_random_seed(7)
    config = _config(
        dropout_rate=0.0,
        decoder_min_elements=1,
        decoder_max_elements=5,
        decoder_gumbel_temperature=0.5,
    )
    model = _build(config)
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
    model = _build(_config(dropout_rate=0.4))
    inputs = _inputs(batch=16)
    batch_norm = model.get_layer("primary_1_bn")
    before = batch_norm.moving_mean.numpy().copy()
    assert set_mc_dropout(model, True) > 0
    first = model(inputs, training=False)[PRIMARY].numpy()
    second = model(inputs, training=False)[PRIMARY].numpy()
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
    model = _build(_config(dropout_rate=0.0))
    inputs = _inputs(batch=1)
    baseline = model(inputs, training=False)[PRIMARY].numpy()
    permutation = np.array([3, 0, 5, 2, 1, 4])
    permuted = {key: value.copy() for key, value in inputs.items()}
    for key in ("element_ids", "fractions", "descriptors", "token_mask"):
        permuted[key] = permuted[key][:, permutation]
    permuted["edge_features"] = permuted["edge_features"][:, permutation][:, :, permutation]
    actual = model(permuted, training=False)[PRIMARY].numpy()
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
    model = _build(_config(dropout_rate=0.0))
    inputs = _inputs(batch=2)
    inputs["global_numeric"][1, 0] = 2.0
    inputs["global_categorical"][1] = [1, 2]
    output = model(inputs, training=False)
    prediction = output[PRIMARY].numpy().reshape(-1)
    assert not np.isclose(prediction[0], prediction[1])
    assert np.allclose(output["composition"].numpy()[0], output["composition"].numpy()[1], atol=1.0e-6)


def test_factorized_chemical_and_context_latents():
    config = _config(chemical_latent_dim=5, context_latent_dim=3, dropout_rate=0.0)
    model = _build(config)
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


def test_static_primary_prediction_ignores_the_legacy_load_input():
    model = _build(_config(dropout_rate=0.0))
    inputs = _inputs(batch=2)
    inputs["load_raw"][:, 0] = [0.5, 2.0]
    prediction = model(inputs, training=False)[PRIMARY].numpy()
    assert np.allclose(prediction[0], prediction[1], atol=1.0e-6)


def test_direct_mean_primary_estimator_keeps_cqr_heads():
    model = _build(_config(dropout_rate=0.0, primary_point_estimator="direct_mean"))
    assert isinstance(model.get_layer("YS_primary_point"), PositivePhysicalHead)
    outputs = model(_inputs(batch=2), training=False)
    assert "YS" in outputs
    assert "YS_q50" in outputs
    assert "YS_q95" in outputs


def test_point_mse_primary_has_no_uncertainty_heads():
    model = _build(_config(dropout_rate=0.0, primary_uncertainty_mode="point_mse"))
    outputs = model(_inputs(batch=2), training=False)
    assert "YS" in outputs
    assert not any(name.startswith("YS_q") for name in outputs)
    assert "YS_log_variance" not in outputs


def test_quantile_loss_averages_instead_of_scaling_with_head_count():
    """Summing pinball terms would rescale the objective with the grid size.

    A five-head and a seven-head model would then be trained against different
    effective weights, so their losses and ablations could not be compared.
    """
    means, scales = _task_stats()
    losses = {}
    for quantiles in ((0.05, 0.10, 0.50, 0.90, 0.95), (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)):
        tf.keras.utils.set_random_seed(3)
        model = _build(_config(dropout_rate=0.0, primary_quantiles=quantiles))
        model._primary_task = PRIMARY
        model._primary_quantiles = quantiles
        model._primary_uncertainty_mode = "cqr"
        model._quantile_loss_weight = 1.0
        inputs = _inputs(batch=4)
        predictions = model(inputs, training=False)
        # Constant, non-zero residual so every pinball term is identical.
        targets = {PRIMARY: np.zeros((4, 1), dtype=np.float32) + 2.0}
        losses[len(quantiles)] = float(
            model.compute_loss(x=inputs, y=targets, y_pred=predictions, training=False)
        )
    assert losses[5] == pytest.approx(losses[7], rel=0.35)


def test_design_element_range_narrows_generation_without_retraining():
    config = _config(dropout_rate=0.0, decoder_min_elements=2, decoder_max_elements=6)
    model = _build(config)
    decoder = make_decoder(model)
    latent = tf.random.stateless_normal((16, 4), seed=(11, 13))

    trained = np.count_nonzero(decoder(latent, training=False).numpy() > 1.0e-8, axis=1)
    assert trained.min() >= 2 and trained.max() <= 6

    assert set_design_element_range(decoder, 2, 3) == 1
    narrowed = np.count_nonzero(decoder(latent, training=False).numpy() > 1.0e-8, axis=1)
    assert narrowed.min() >= 2 and narrowed.max() <= 3

    # Restoring must return the full reconstruction capability.
    set_design_element_range(decoder, None, None)
    restored = np.count_nonzero(decoder(latent, training=False).numpy() > 1.0e-8, axis=1)
    assert np.array_equal(restored, trained)

    # The design range can only narrow, never widen, the trained support.
    with pytest.raises(ValueError, match="trained reconstruction range"):
        set_design_element_range(decoder, 2, 7)


def test_sparse_decoder_support_cardinality_is_variable():
    layer = SparseSimplexDecoder(6, min_elements=1, max_elements=5, presence_threshold=0.5)
    inputs = tf.constant([[-10.0], [10.0]])
    layer(inputs, training=False)  # build weights
    layer.selector.kernel.assign(tf.ones_like(layer.selector.kernel))
    layer.selector.bias.assign(tf.zeros_like(layer.selector.bias))
    decoded = layer(inputs, training=False).numpy()
    assert np.array_equal(np.count_nonzero(decoded, axis=1), [1, 5])


def test_model_round_trip_preserves_custom_decoder(tmp_path):
    model = _build(_config(dropout_rate=0.0))
    path = tmp_path / "model.keras"
    model.save(path)
    restored = tf.keras.models.load_model(path, compile=False)
    assert np.allclose(
        model(_inputs(), training=False)[PRIMARY],
        restored(_inputs(), training=False)[PRIMARY],
    )
