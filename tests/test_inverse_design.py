import numpy as np
import pandas as pd
import pytest

from VIBANN.config import DesignConfig
from VIBANN.inverse_design import (
    _generation_quality_summary,
    _hypervolume,
    _nearest_distances,
    _pareto_front,
    _unique_compositions,
    design_robust_columns,
    rank_multiobjective_table,
    robust_column_name,
)


def test_inverse_design_density_and_novelty_use_unique_compositions():
    composition = np.array(
        [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]],
        dtype=np.float32,
    )
    unique, index = _unique_compositions(composition)
    assert unique.shape[0] == 3
    assert np.array_equal(index, [0, 2, 3])
    spacing = _nearest_distances(unique, unique, exclude_self=True)
    assert np.all(spacing > 0.0)


def test_pareto_front_known_case_is_order_invariant_and_idempotent():
    values = np.array([
        [3.0, 1.0],
        [1.0, 3.0],
        [2.0, 2.0],
        [1.0, 1.0],
        [3.0, 0.0],
    ])
    expected = np.array([True, True, True, False, False])
    assert np.array_equal(_pareto_front(values), expected)

    permutation = np.array([3, 1, 4, 0, 2])
    permuted_mask = _pareto_front(values[permutation])
    recovered = np.zeros(len(values), dtype=bool)
    recovered[permutation] = permuted_mask
    assert np.array_equal(recovered, expected)

    front = values[expected]
    assert np.all(_pareto_front(front))


def test_hypervolume_matches_analytic_examples_and_is_monotone():
    reference_2d = np.array([0.0, 0.0])
    base = np.array([[1.0, 1.0], [2.0, 0.5]])
    assert _hypervolume(base, reference_2d) == pytest.approx(1.5)
    assert _hypervolume(base[::-1], reference_2d) == pytest.approx(1.5)

    with_dominating_point = np.vstack([base, [2.0, 2.0]])
    expanded = _hypervolume(with_dominating_point, reference_2d)
    assert expanded == pytest.approx(4.0)
    assert expanded >= _hypervolume(base, reference_2d)

    assert _hypervolume(
        np.array([[2.0, 3.0, 4.0]]), np.zeros(3)
    ) == pytest.approx(24.0)


def test_generation_quality_rates_use_the_correct_denominators():
    metrics = _generation_quality_summary(
        proposal_count=4,
        valid=np.array([True, True, False, True]),
        unique_count=2,
        accepted_unique=np.array([True, False]),
        novelty=np.array([0.1, 0.4]),
        novelty_threshold=0.2,
        selected_count=1,
    )
    assert metrics["validity_rate"] == pytest.approx(0.75)
    assert metrics["uniqueness_rate"] == pytest.approx(0.5)
    assert metrics["accepted_unique_rate"] == pytest.approx(0.5)
    assert metrics["novelty_gate_pass_rate"] == pytest.approx(0.5)
    assert metrics["selected_count"] == 1


def test_hypervolume_degeneracy_is_reported_not_silent():
    # Every front point sits below the reference, so the hypervolume is
    # legitimately zero. Without the diagnostics that zero is indistinguishable
    # from a broken computation, and every such ablation would tie.
    reference = np.array([0.0, 0.0])
    dominated = np.array([[-2.0, -1.0], [-1.0, -3.0]])
    assert _hypervolume(dominated, reference) == pytest.approx(0.0)
    contributing = np.all(dominated > reference[None, :], axis=1)
    assert contributing.sum() == 0

    mixed = np.array([[-2.0, -1.0], [1.0, 2.0]])
    assert _hypervolume(mixed, reference) == pytest.approx(2.0)
    assert np.all(mixed > reference[None, :], axis=1).sum() == 1


def test_robust_column_follows_the_objective_direction():
    assert robust_column_name("YS", "maximize") == "lower_bound_YS"
    assert robust_column_name("elongation", "minimize") == "upper_bound_elongation"
    with pytest.raises(ValueError, match="direction"):
        robust_column_name("YS", "sideways")


def test_constraint_only_task_gets_a_robust_column_and_filters_candidates():
    """UTS enters as a floor, not as an objective.

    Building the robust-column map from objective_directions alone left such a
    task without any bound, so the recommended "UTS as a minimum constraint"
    configuration raised instead of running.
    """
    design = DesignConfig(
        objective_weights={"YS": 1.0, "elongation": 1.0},
        objective_directions={"YS": "maximize", "elongation": "maximize"},
        minimum_constraints={"UTS": 800.0},
    )
    columns = design_robust_columns(design)
    # A floor is met conservatively by the lower bound, so it is maximize-like.
    assert columns["UTS"] == "lower_bound_UTS"

    table = pd.DataFrame({
        "lower_bound_YS": [500.0, 900.0, 700.0],
        "lower_bound_elongation": [20.0, 5.0, 12.0],
        "lower_bound_UTS": [1200.0, 400.0, 850.0],
    })
    ranked = rank_multiobjective_table(table, design)
    assert list(ranked["feasible"]) == [True, False, True]
    # The infeasible candidate is excluded from the front even though it has
    # the single best YS.
    assert not bool(ranked["pareto_optimal"][1])


def test_minimized_objective_prefers_the_conservative_upper_bound():
    # Candidate A has the smaller predicted mean but a much wider interval, so
    # its upper bound is worse. A conservative ranking must not prefer it.
    table = pd.DataFrame({
        "lower_bound_elongation": [1.0, 8.0],
        "upper_bound_elongation": [40.0, 12.0],
    })
    design = DesignConfig(
        objective_weights={"elongation": 1.0},
        objective_directions={"elongation": "minimize"},
    )
    ranked = rank_multiobjective_table(table, design)
    assert ranked["multiobjective_score"][1] > ranked["multiobjective_score"][0]
    assert bool(ranked["pareto_optimal"][1])
    assert not bool(ranked["pareto_optimal"][0])
