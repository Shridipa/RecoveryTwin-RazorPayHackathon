import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
import pytest

from recoverytwin.financial.experiment_lab import (
    paired_policy_bootstrap, policy_value_matrix, robustness_grid,
)


@pytest.fixture
def experiment_data():
    n = 160
    df = pd.DataFrame({
        "amount": np.full(n, 1000.0),
        **{f"potential_outcome_prob_{a}": np.full(n, p)
           for a, p in enumerate([0.2, 0.5, 0.4, 0.3])},
    })
    dt = pd.DataFrame({
        "recommended_action": np.ones(n, dtype=int),
        "control_prob": np.full(n, 0.2),
        "retry_prob": np.full(n, 0.48),
        "reminder_prob": np.full(n, 0.4),
        "alternative_method_prob": np.full(n, 0.3),
    })
    return df, dt


def test_policy_values_use_expected_probabilities_and_costs(experiment_data):
    df, dt = experiment_data
    values, actions = policy_value_matrix(df, dt, {0: 0, 1: 10, 2: 20, 3: 30})
    assert values["do_nothing"].sum() == pytest.approx(32000)
    assert values["always_retry"].sum() == pytest.approx(78400)
    assert values["oracle"].sum() == pytest.approx(78400)
    assert np.all(actions["oracle"] == 1)


def test_bootstrap_is_reproducible_and_reports_paired_intervals(experiment_data):
    df, dt = experiment_data
    first = paired_policy_bootstrap(df, dt, n_bootstrap=150, random_seed=7)
    second = paired_policy_bootstrap(df, dt, n_bootstrap=150, random_seed=7)
    assert first == second
    assert first["metadata"]["interval_method"].startswith("paired")
    assert first["policies"]["recoverytwin"]["incremental_ci_total"][0] <= 0 <= first["policies"]["recoverytwin"]["incremental_ci_total"][1] or first["policies"]["recoverytwin"]["incremental_vs_do_nothing_total"] > 0


def test_bootstrap_rejects_bad_inputs(experiment_data):
    df, dt = experiment_data
    with pytest.raises(ValueError, match="at least 100"):
        paired_policy_bootstrap(df, dt, n_bootstrap=10)
    bad = dt.copy()
    bad.loc[0, "recommended_action"] = 9
    with pytest.raises(ValueError, match="valid action"):
        policy_value_matrix(df, bad)


def test_bootstrap_requires_probability_ground_truth(experiment_data):
    df, dt = experiment_data
    with pytest.raises(ValueError, match="Missing simulator probability"):
        paired_policy_bootstrap(df.drop(columns=["potential_outcome_prob_2"] ), dt)


def test_robustness_grid_is_explicit_and_complete(experiment_data):
    df, dt = experiment_data
    result = robustness_grid(
        df, dt, recovery_multipliers=(0.8, 1.0),
        treatment_multipliers=(1.0,), degradation_levels=(0.0, 0.5),
        cost_multipliers=(1.0,),
    )
    assert result["metadata"]["scenario_count"] == 4
    assert len(result["scenarios"]) == 4
    assert 0 <= result["summary"]["recoverytwin_beats_do_nothing_fraction"] <= 1
