"""Serializable configuration shared by the VIBANN pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import json


# The metallic-glass study this project grew out of is finished. Only the HEA
# mechanical targets remain; the former BMG heads carried zero loss weight and
# no labels, so they were pure inference cost and dead configuration surface.
CONTINUOUS_TASKS: tuple[str, ...] = ("YS", "UTS", "elongation")
SUPERVISED_TASKS: tuple[str, ...] = CONTINUOUS_TASKS


@dataclass(frozen=True)
class DataConfig:
    primary_task: str = "YS"
    load_column: str = "Load"
    yield_strength_column: str = "YS"
    ultimate_tensile_strength_column: str = "UTS"
    elongation_column: str = "elongation_pct"
    alloy_descriptor_columns: tuple[str, ...] = ()
    element_columns: tuple[str, ...] | None = None
    metadata_columns: tuple[str, ...] = (
        "sample_id", "composition_id", "source_id", "doi", "reference", "year", "units", "notes"
    )
    source_column: str = "source_id"
    group_by_source: bool = True
    split_protocol: str = "composition_source"
    holdout_family: tuple[str, ...] = ()
    holdout_base_element: str | None = None
    base_element_min_fraction: float = 0.35
    holdout_process_column: str | None = None
    holdout_process_value: str | None = None
    temporal_column: str = "year"
    temporal_cutoff: int | None = None
    column_units: dict[str, str] = field(default_factory=dict)
    minimum_task_labels: int = 2
    process_numeric_columns: tuple[str, ...] = ("rolling_pct", "T_anneal", "t_anneal")
    process_categorical_columns: tuple[str, ...] = ("process_route",)
    process_log1p_columns: tuple[str, ...] = ("t_anneal",)
    process_indicator_features: tuple[str, ...] = ("has_rolling", "has_anneal")
    canonicalize_process_route: bool = True
    test_fraction: float = 0.20
    calibration_fraction: float = 0.20
    validation_fraction: float = 0.20
    split_candidates: int = 128
    composition_round_decimals: int = 5
    simplex_tolerance: float = 0.02
    max_tokens: int | None = None
    descriptor_path: str | None = None
    descriptor_element_column: str = "element"
    mixing_enthalpy_path: str | None = None
    mixing_enthalpy_element_i_column: str = "element_i"
    mixing_enthalpy_element_j_column: str = "element_j"
    mixing_enthalpy_value_column: str = "mixing_enthalpy"
    require_complete_mixing_enthalpy: bool = True
    descriptor_columns: tuple[str, ...] = (
        "atomic_number",
        "pettifor_number",
        "atomic_radius",
        "metallic_radius",
        "covalent_radius",
        "electronegativity",
        "valence_electrons",
        "vec",
        "s_valence_electrons",
        "p_valence_electrons",
        "d_valence_electrons",
        "f_valence_electrons",
        "melting_point",
        "heat_of_fusion",
        "cohesive_energy",
        "elastic_modulus",
        "shear_modulus",
        "bulk_modulus",
        "atomic_weight",
        "atomic_volume",
        "density",
        "electron_affinity",
        "mendeleev_number",
        "dipole_polarizability",
        "first_ionization_energy",
        "magnetic_moment",
        "period",
        "group",
        "crystal_fcc",
        "crystal_bcc",
        "crystal_hcp",
        "crystal_other",
    )
    descriptor_log_columns: tuple[str, ...] = (
        "heat_of_fusion",
        "shear_modulus",
        "elastic_modulus",
        "first_ionization_energy",
        "bulk_modulus",
        "atomic_weight",
        "density",
        "dipole_polarizability",
    )
    descriptor_exclude_columns: tuple[str, ...] = ()
    use_composition_edge_terms: bool = True
    include_melting_point_edge: bool = True
    family_frequency_weighting: bool = True
    family_weight_overrides: dict[str, float] = field(default_factory=dict)
    weight_min: float = 0.25
    weight_max: float = 4.0
    seed: int = 1


@dataclass(frozen=True)
class ModelConfig:
    composition_encoder: str = "element_transformer"
    use_vib: bool = True
    factorized_latent: bool = True
    decoder_type: str = "sparse_simplex"
    chemical_latent_dim: int = 16
    context_latent_dim: int = 4
    dropout_rate: float = 0.33
    token_dim: int = 128
    transformer_heads: int = 4
    transformer_layers: int = 2
    transformer_ff_dim: int = 256
    edge_bias_hidden_dim: int = 64
    global_hidden_dim: int = 16
    categorical_embedding_dim: int = 4
    mat2vec_path: str | None = None
    element_embedding_trainable: bool = True
    fraction_representation: str = "f3"
    fraction_feature_dim: int = 32
    fraction_pe_resolution: float = 100.0
    fraction_pe_base: float = 50.0
    # Normalizer of the F3 log channel: log(x) / log(epsilon) is mapped onto
    # [0, 1]. 1e-8 wasted the resolution this channel exists for -- real HEA
    # fractions then occupied only 46% of the range, and the 5-95% bulk 15%.
    # 1e-4 lifts those to 92.5% and 30% while staying safely below the smallest
    # observed fraction (2e-4), so nothing saturates. Ablation: fraction_log_epsilon_1e8.
    fraction_log_epsilon: float = 1.0e-4
    token_fusion: str = "gated_sum"
    token_gate_balance_weight: float = 1.0e-3
    decoder_active_elements: int | None = None  # legacy alias for decoder_max_elements
    # Reconstruction range. It must span the cardinalities present in the data
    # (the HEA table holds 2-10 non-zero elements), otherwise hard inference
    # cannot reproduce the widest training alloys. Candidate complexity is
    # controlled separately by design.design_{min,max}_elements.
    decoder_min_elements: int = 2
    decoder_max_elements: int = 10
    decoder_presence_threshold: float = 0.50
    decoder_sparsity_weight: float = 1.0e-3
    decoder_gumbel_temperature: float = 0.67
    chemical_beta_initial: float = 1.0e-3
    context_beta_initial: float = 1.0e-3
    chemical_target_kl_per_dim: float = 0.15
    context_target_kl_per_dim: float = 0.10
    beta_adjustment_factor: float = 1.05
    beta_minimum: float = 1.0e-6
    beta_maximum: float = 1.0e2
    primary_uncertainty_mode: str = "cqr"
    primary_quantiles: tuple[float, ...] = (0.05, 0.10, 0.50, 0.90, 0.95)
    # ``quantile_gate`` preserves the historical bounded q50--q95 point
    # estimate. ``direct_mean`` gives RMSE/R2 an independently trained mean
    # head while retaining the quantile heads for CQR uncertainty.
    primary_point_estimator: str = "quantile_gate"
    primary_point_upper_quantile: float = 0.95
    continuous_aleatoric_tasks: tuple[str, ...] = ("UTS", "elongation")
    disentangle_weight: float = 0.0
    use_physical_edge_bias: bool = False
    use_process_context: bool = True


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 1000
    batch_size: int = 16
    learning_rate: float = 1.0e-4
    early_stopping_patience: int = 100
    seeds: tuple[int, ...] = tuple(range(1, 6))
    verbose: int = 1
    use_tail_aware_primary_loss: bool = True
    primary_tail_quantile: float = 0.80
    primary_tail_alpha: float = 1.0
    primary_tail_loss_weight: float = 1.0
    quantile_loss_weight: float = 1.0
    alloy_descriptor_loss_weight: float = 0.25
    task_loss_weights: dict[str, float] = field(
        default_factory=lambda: {
            "YS": 1.0,
            "UTS": 0.5,
            "elongation": 0.5,
            "composition": 0.5,
        }
    )


@dataclass(frozen=True)
class UncertaintyConfig:
    backend: str = "deep_ensemble"
    evaluation_passes: int = 100
    calibration_passes: int = 300
    alpha: float = 0.10
    lcb_z: float = 1.645
    sigma_epsilon: float = 1.0e-6
    minimum_calibration_labels: int = 20
    # Rows sharing a composition or literature source are not independent draws.
    # "group" gives each connected calibration group one conservative score;
    # "row" reproduces the classical row-level quantile for ablation.
    conformal_unit: str = "group"
    # The prediction heads are softplus-based and the loader rejects negative
    # labels, so clamping calibrated lower bounds at zero removes a region no
    # observation can occupy. Coverage is preserved; width and LCB stop being
    # dominated by an impossible range. Disable only for the ablation.
    enforce_physical_bounds: bool = True
    minimum_calibration_positives: int = 5
    minimum_calibration_negatives: int = 5
    probability_calibration: str = "isotonic"
    probability_lower_bound_bins: int = 5
    mondrian_bins: int = 2
    evaluation_bins: int = 2
    minimum_mondrian_bin_labels: int = 20
    expand_cqr_with_epistemic: bool = True


@dataclass(frozen=True)
class DesignConfig:
    design_load: float = 0.5
    process_conditions: dict[str, float | str] = field(default_factory=dict)
    gmm_components: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    support_quantile: float = 0.10
    novelty_quantile: float = 0.80
    uncertainty_quantile: float = 0.80
    uncertainty_multiplier: float = 2.5
    peak_mean_quantile: float = 0.98
    peak_lcb_quantile: float = 0.85
    # Candidate complexity, independent of the decoder's reconstruction range.
    # Designs are kept simpler than the widest alloy on record so that proposals
    # stay synthesizable, without limiting what the autoencoder can represent.
    design_min_elements: int = 2
    design_max_elements: int = 8
    proposal_count: int = 20_000
    candidate_count: int = 200
    gradient_steps: int = 1000
    gradient_learning_rate: float = 1.0e-4
    seed: int = 1
    objective_weights: dict[str, float] = field(
        default_factory=lambda: {"YS": 1.0, "UTS": 0.5, "elongation": 0.5}
    )
    objective_directions: dict[str, str] = field(
        default_factory=lambda: {"YS": "maximize", "UTS": "maximize", "elongation": "maximize"}
    )
    minimum_constraints: dict[str, float] = field(default_factory=dict)
    require_calibrated_objectives: bool = True
    pareto_epsilon: float = 1.0e-9
    refinement_scalarization: str = "random_chebyshev"
    chebyshev_augmentation: float = 0.05
    chebyshev_concentration: float = 4.0
    constraint_penalty_weight: float = 25.0


@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    design: DesignConfig = field(default_factory=DesignConfig)

    def validate(self) -> "ExperimentConfig":
        errors: list[str] = []
        if not 0.0 < self.data.test_fraction < 1.0:
            errors.append("data.test_fraction must be in (0, 1)")
        for name in ("calibration_fraction", "validation_fraction"):
            if not 0.0 < getattr(self.data, name) < 1.0:
                errors.append(f"data.{name} must be in (0, 1)")
        if self.data.max_tokens is not None and self.data.max_tokens < 1:
            errors.append("data.max_tokens must be positive")
        if (
            self.data.max_tokens is not None
            and self.data.element_columns is not None
            and self.data.max_tokens > len(self.data.element_columns)
        ):
            errors.append("data.max_tokens cannot exceed the element vocabulary size")
        if self.data.minimum_task_labels < 1:
            errors.append("data.minimum_task_labels must be positive")
        if not 0.0 <= self.data.simplex_tolerance < 1.0:
            errors.append("data.simplex_tolerance must be in [0, 1)")
        if self.data.primary_task != "YS":
            errors.append("data.primary_task must be YS for the current HEA strength model")
        split_protocols = {
            "composition_source", "composition_group", "bajpai_kmeans_stratified",
            "leave_family_out", "leave_base_element_out",
            "leave_process_out", "temporal",
        }
        if self.data.split_protocol not in split_protocols:
            errors.append(f"data.split_protocol must be one of {sorted(split_protocols)}")
        if self.data.split_protocol == "leave_family_out" and not self.data.holdout_family:
            errors.append("leave_family_out requires data.holdout_family")
        if self.data.split_protocol == "leave_base_element_out" and not self.data.holdout_base_element:
            errors.append("leave_base_element_out requires data.holdout_base_element")
        if self.data.split_protocol == "leave_process_out" and (
            not self.data.holdout_process_column or self.data.holdout_process_value is None
        ):
            errors.append(
                "leave_process_out requires data.holdout_process_column and holdout_process_value"
            )
        if self.data.split_protocol == "temporal" and self.data.temporal_cutoff is None:
            errors.append("temporal split requires data.temporal_cutoff")
        if not 0.0 < self.data.base_element_min_fraction <= 1.0:
            errors.append("data.base_element_min_fraction must be in (0, 1]")
        if any(value <= 0.0 for value in self.data.family_weight_overrides.values()):
            errors.append("data.family_weight_overrides values must be positive")
        unknown_log_columns = set(self.data.process_log1p_columns).difference(
            self.data.process_numeric_columns
        )
        if unknown_log_columns:
            errors.append(
                "data.process_log1p_columns must be process numeric columns: "
                + ", ".join(sorted(unknown_log_columns))
            )
        allowed_indicators = {"has_rolling", "has_anneal"}
        unknown_indicators = set(self.data.process_indicator_features).difference(allowed_indicators)
        if unknown_indicators:
            errors.append(
                "unsupported data.process_indicator_features: "
                + ", ".join(sorted(unknown_indicators))
            )
        indicator_dependencies = {
            "has_rolling": {"rolling_pct"},
            "has_anneal": {"T_anneal", "t_anneal"},
        }
        for indicator in self.data.process_indicator_features:
            missing_dependencies = indicator_dependencies.get(indicator, set()).difference(
                self.data.process_numeric_columns
            )
            if missing_dependencies:
                errors.append(
                    f"data.process_indicator_features '{indicator}' requires numeric columns: "
                    + ", ".join(sorted(missing_dependencies))
                )
        unknown_log_columns = set(self.data.descriptor_log_columns).difference(
            self.data.descriptor_columns
        )
        if unknown_log_columns:
            errors.append(
                "data.descriptor_log_columns must be selected descriptor columns: "
                + ", ".join(sorted(unknown_log_columns))
            )
        unknown_exclusions = set(self.data.descriptor_exclude_columns).difference(
            self.data.descriptor_columns
        )
        if unknown_exclusions:
            errors.append(
                "data.descriptor_exclude_columns must be selected descriptor columns: "
                + ", ".join(sorted(unknown_exclusions))
            )
        if set(self.data.descriptor_exclude_columns) == set(self.data.descriptor_columns):
            errors.append("data.descriptor_exclude_columns cannot remove every descriptor")
        if self.model.composition_encoder not in {"element_transformer", "composition_mlp"}:
            errors.append("model.composition_encoder must be element_transformer or composition_mlp")
        if self.model.fraction_representation not in {"f0", "f1", "f2", "f3"}:
            errors.append("model.fraction_representation must be one of f0, f1, f2, f3")
        if self.model.fraction_feature_dim < 2:
            errors.append("model.fraction_feature_dim must be at least 2")
        if self.model.fraction_pe_resolution <= 0.0 or self.model.fraction_pe_base <= 1.0:
            errors.append("fraction PE resolution must be positive and base must exceed 1")
        if not 0.0 < self.model.fraction_log_epsilon < 1.0:
            errors.append("model.fraction_log_epsilon must be in (0, 1)")
        if self.model.token_fusion not in {"gated_sum", "weighted_sum", "concat"}:
            errors.append("model.token_fusion must be gated_sum, weighted_sum, or concat")
        if self.model.token_gate_balance_weight < 0.0:
            errors.append("model.token_gate_balance_weight must be non-negative")
        if not isinstance(self.model.use_vib, bool) or not isinstance(self.model.factorized_latent, bool):
            errors.append("model.use_vib and model.factorized_latent must be boolean")
        if self.model.beta_adjustment_factor <= 1.0:
            errors.append("model.beta_adjustment_factor must exceed 1")
        if not 0.0 < self.model.beta_minimum <= self.model.beta_maximum:
            errors.append("model beta limits must satisfy 0 < beta_minimum <= beta_maximum")
        if not (
            self.model.beta_minimum
            <= self.model.chemical_beta_initial
            <= self.model.beta_maximum
            and self.model.beta_minimum
            <= self.model.context_beta_initial
            <= self.model.beta_maximum
        ):
            errors.append("initial beta values must lie within the configured beta limits")
        if (
            self.model.chemical_target_kl_per_dim <= 0.0
            or self.model.context_target_kl_per_dim <= 0.0
        ):
            errors.append("target KL values must be positive")
        if self.model.decoder_type not in {"sparse_simplex", "softmax"}:
            errors.append("model.decoder_type must be sparse_simplex or softmax")
        if self.model.token_dim % self.model.transformer_heads != 0:
            errors.append("model.token_dim must be divisible by model.transformer_heads")
        if not 0.0 <= self.model.dropout_rate < 1.0:
            errors.append("model.dropout_rate must be in [0, 1)")
        if not 1 <= self.model.decoder_min_elements <= self.model.decoder_max_elements:
            errors.append("decoder element limits must satisfy 1 <= min <= max")
        # The design range narrows the trained support; it can never widen it,
        # because the decoder was never fitted outside its reconstruction range.
        if not (
            self.model.decoder_min_elements
            <= self.design.design_min_elements
            <= self.design.design_max_elements
            <= self.model.decoder_max_elements
        ):
            errors.append(
                "design element limits must satisfy model.decoder_min_elements <= "
                "design.design_min_elements <= design.design_max_elements <= "
                "model.decoder_max_elements"
            )
        if (
            self.model.decoder_active_elements is not None
            and self.model.decoder_active_elements < self.model.decoder_min_elements
        ):
            errors.append("legacy decoder_active_elements cannot be below decoder_min_elements")
        if not 0.0 < self.model.decoder_presence_threshold < 1.0:
            errors.append("model.decoder_presence_threshold must be in (0, 1)")
        if self.model.decoder_gumbel_temperature <= 0.0:
            errors.append("model.decoder_gumbel_temperature must be positive")
        if self.model.primary_uncertainty_mode not in {"point_mse", "gaussian_nll", "cqr"}:
            errors.append(
                "model.primary_uncertainty_mode must be point_mse, gaussian_nll, or cqr"
            )
        quantiles = self.model.primary_quantiles
        if tuple(sorted(set(quantiles))) != quantiles or 0.50 not in quantiles:
            errors.append("model.primary_quantiles must be unique, sorted, and contain 0.50")
        if any(not 0.0 < value < 1.0 for value in quantiles):
            errors.append("all primary quantiles must be in (0, 1)")
        point_upper = self.model.primary_point_upper_quantile
        if self.model.disentangle_weight < 0.0:
            errors.append("model.disentangle_weight must be non-negative")
        if self.model.use_physical_edge_bias and (
            self.data.descriptor_path is None or self.data.mixing_enthalpy_path is None
        ):
            errors.append(
                "physical edge bias requires both data.descriptor_path and "
                "data.mixing_enthalpy_path; disable it when curated pair data are unavailable"
            )
        allowed_aleatoric = set(CONTINUOUS_TASKS)
        if not set(self.model.continuous_aleatoric_tasks).issubset(allowed_aleatoric):
            errors.append("model.continuous_aleatoric_tasks contains an unsupported task")
        expected_tasks = {"YS", "UTS", "elongation", "composition"}
        if set(self.training.task_loss_weights) != expected_tasks:
            errors.append(
                "training.task_loss_weights must contain exactly the HEA tasks: "
                "YS, UTS, elongation, and composition"
            )
        if any((not isinstance(value, (int, float))) or value < 0 for value in self.training.task_loss_weights.values()):
            errors.append("all task loss weights must be non-negative numbers")
        if self.training.epochs < 1 or self.training.batch_size < 1 or self.training.learning_rate <= 0.0:
            errors.append("training epochs, batch size, and learning rate must be positive")
        if not isinstance(self.training.use_tail_aware_primary_loss, bool):
            errors.append("training.use_tail_aware_primary_loss must be boolean")
        if not 0.0 < self.training.primary_tail_quantile < 1.0:
            errors.append("training.primary_tail_quantile must be in (0, 1)")
        if self.training.primary_tail_alpha < 0.0 or self.training.primary_tail_loss_weight < 0.0:
            errors.append("primary tail alpha and loss weight must be non-negative")
        if self.training.alloy_descriptor_loss_weight < 0.0:
            errors.append("training.alloy_descriptor_loss_weight must be non-negative")
        if self.uncertainty.backend not in {"deep_ensemble", "mc_dropout"}:
            errors.append("uncertainty.backend must be deep_ensemble or mc_dropout")
        if len(set(self.training.seeds)) != len(self.training.seeds):
            errors.append("training.seeds must be unique")
        if self.uncertainty.backend == "deep_ensemble" and len(self.training.seeds) < 2:
            errors.append("deep_ensemble requires at least two training seeds")
        if self.uncertainty.backend == "mc_dropout" and len(self.training.seeds) != 1:
            errors.append("mc_dropout requires exactly one training seed")
        if not 0.0 < self.uncertainty.alpha < 1.0:
            errors.append("uncertainty.alpha must be in (0, 1)")
        if self.model.primary_uncertainty_mode == "cqr":
            if self.model.primary_point_estimator not in {"quantile_gate", "direct_mean"}:
                errors.append(
                    "model.primary_point_estimator must be quantile_gate or direct_mean"
                )
            required = (self.uncertainty.alpha / 2.0, 1.0 - self.uncertainty.alpha / 2.0)
            if point_upper <= 0.50 or not any(
                abs(point_upper - value) < 1.0e-8 for value in quantiles
            ):
                errors.append(
                    "model.primary_point_upper_quantile must be a configured quantile above 0.50"
                )
            if any(not any(abs(value - candidate) < 1.0e-8 for candidate in quantiles) for value in required):
                errors.append("CQR primary quantiles must contain alpha/2 and 1-alpha/2")
            if point_upper > required[1] + 1.0e-8:
                errors.append(
                    "model.primary_point_upper_quantile cannot exceed the reported CQR upper quantile"
                )
        if self.uncertainty.probability_calibration not in {"isotonic", "platt"}:
            errors.append("uncertainty.probability_calibration must be isotonic or platt")
        if self.uncertainty.minimum_calibration_labels < 2:
            errors.append("uncertainty.minimum_calibration_labels must be at least 2")
        if self.uncertainty.conformal_unit not in {"row", "group"}:
            errors.append("uncertainty.conformal_unit must be 'row' or 'group'")
        if self.uncertainty.mondrian_bins < 1:
            errors.append("uncertainty.mondrian_bins must be positive")
        if self.uncertainty.evaluation_bins < 1:
            errors.append("uncertainty.evaluation_bins must be positive")
        if self.uncertainty.probability_lower_bound_bins < 2:
            errors.append("uncertainty.probability_lower_bound_bins must be at least 2")
        if self.design.design_load <= 0.0:
            errors.append("design.design_load must be positive")
        if self.design.refinement_scalarization not in {"weighted_sum", "random_chebyshev"}:
            errors.append("design.refinement_scalarization must be weighted_sum or random_chebyshev")
        if self.design.chebyshev_augmentation < 0.0 or self.design.chebyshev_concentration <= 0.0:
            errors.append("Chebyshev augmentation must be non-negative and concentration positive")
        if self.design.constraint_penalty_weight < 0.0:
            errors.append("design.constraint_penalty_weight must be non-negative")
        if set(self.design.objective_weights) != set(self.design.objective_directions):
            errors.append("design objective weights and directions must have identical keys")
        allowed_objectives = {"YS", "UTS", "elongation"}
        if not set(self.design.objective_weights).issubset(allowed_objectives):
            errors.append("design objectives must be YS, UTS, or elongation")
        if not set(self.design.minimum_constraints).issubset(allowed_objectives):
            errors.append("design minimum constraints must target YS, UTS, or elongation")
        if any(value < 0.0 for value in self.design.objective_weights.values()):
            errors.append("design objective weights must be non-negative")
        if not any(value > 0.0 for value in self.design.objective_weights.values()):
            errors.append("at least one design objective weight must be positive")
        if any(value not in {"maximize", "minimize"} for value in self.design.objective_directions.values()):
            errors.append("design objective directions must be maximize or minimize")
        # A "minimum" constraint is only meaningful for a maximized property.
        # A minimized property is judged by its upper bound, so bounding it from
        # below would be the opposite of a conservative requirement.
        minimized_constraints = sorted(
            task for task in self.design.minimum_constraints
            if self.design.objective_directions.get(task, "maximize") == "minimize"
        )
        if minimized_constraints:
            errors.append(
                "design.minimum_constraints cannot target minimized objectives: "
                + ", ".join(minimized_constraints)
            )
        design_tasks = {
            task for task, weight in self.design.objective_weights.items() if weight > 0.0
        }.union(self.design.minimum_constraints)
        missing_aleatoric = design_tasks.difference({self.data.primary_task}).difference(
            self.model.continuous_aleatoric_tasks
        )
        if missing_aleatoric:
            errors.append(
                "inverse-design continuous objectives/constraints require aleatoric heads: "
                + ", ".join(sorted(missing_aleatoric))
            )
        if errors:
            raise ValueError("Invalid experiment configuration:\n- " + "\n- ".join(errors))
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        data = dict(raw.get("data", {}))
        for key in ("descriptor_columns", "descriptor_log_columns", "descriptor_exclude_columns"):
            if key in data:
                data[key] = tuple(data[key])
        for key in (
            "process_numeric_columns", "process_categorical_columns",
            "process_log1p_columns", "process_indicator_features",
        ):
            if key in data:
                data[key] = tuple(data[key])
        if "element_columns" in data and data["element_columns"] is not None:
            data["element_columns"] = tuple(data["element_columns"])
        if "metadata_columns" in data:
            data["metadata_columns"] = tuple(data["metadata_columns"])
        if "alloy_descriptor_columns" in data:
            data["alloy_descriptor_columns"] = tuple(data["alloy_descriptor_columns"])
        if "holdout_family" in data:
            data["holdout_family"] = tuple(data["holdout_family"])
        training = dict(raw.get("training", {}))
        if "seeds" in training:
            training["seeds"] = tuple(training["seeds"])
        design = dict(raw.get("design", {}))
        if "gmm_components" in design:
            design["gmm_components"] = tuple(design["gmm_components"])
        model = dict(raw.get("model", {}))
        for key in ("hardness_quantiles", "primary_quantiles", "continuous_aleatoric_tasks"):
            if key in model:
                model[key] = tuple(model[key])
        return cls(
            data=DataConfig(**data),
            model=ModelConfig(**model),
            training=TrainingConfig(**training),
            uncertainty=UncertaintyConfig(**raw.get("uncertainty", {})),
            design=DesignConfig(**design),
        ).validate()
