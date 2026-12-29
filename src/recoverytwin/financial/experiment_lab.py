"""Paired policy experiments and robustness analysis for synthetic RecoveryTwin data.

All values are simulator expected values, not observed merchant outcomes.
Bootstrap intervals resample payments as paired units so policy differences
retain the same payment mix in every replicate.
"""
from __future__ import annotations

from itertools import product
from typing import Any
import numpy as np
import pandas as pd

POLICY_NAMES = ("do_nothing", "always_retry", "max_probability", "recoverytwin", "oracle")


def _validate_inputs(df: pd.DataFrame, decision_table: pd.DataFrame, action_costs: dict[int, float]):
    if len(df) == 0 or len(df) != len(decision_table):
        raise ValueError("df and decision_table must have the same non-zero row count.")
    if "amount" not in df:
        raise ValueError("df must contain amount.")
    amounts = df["amount"].to_numpy(dtype=float)
    if not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError("amounts must be finite and non-negative.")
    prob_cols = [f"potential_outcome_prob_{a}" for a in range(4)]
    missing = [c for c in prob_cols if c not in df]
    if missing:
        raise ValueError(f"Missing simulator probability columns: {missing}")
    probs = df[prob_cols].to_numpy(dtype=float)
    if not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
        raise ValueError("Potential outcome probabilities must be finite and in [0, 1].")
    costs = np.asarray([action_costs.get(a, 0.0) for a in range(4)], dtype=float)
    if not np.isfinite(costs).all() or (costs < 0).any():
        raise ValueError("Action costs must be finite and non-negative.")
    return amounts, probs, costs


def policy_value_matrix(
    df: pd.DataFrame,
    decision_table: pd.DataFrame,
    action_costs: dict[int, float] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return per-payment expected net value and action vectors for each policy."""
    action_costs = action_costs or {0: 0.0, 1: 0.5, 2: 1.0, 3: 2.5}
    amounts, probs, costs = _validate_inputs(df, decision_table, action_costs)
    n = len(df)
    if "recommended_action" not in decision_table:
        raise ValueError("decision_table must contain recommended_action.")
    actions = {
        "do_nothing": np.zeros(n, dtype=int),
        "always_retry": np.ones(n, dtype=int),
        "recoverytwin": decision_table["recommended_action"].to_numpy(dtype=int),
    }
    pred_cols = ["control_prob", "retry_prob", "reminder_prob", "alternative_method_prob"]
    if not all(c in decision_table for c in pred_cols):
        raise ValueError("decision_table is missing one or more predicted action probabilities.")
    predicted = decision_table[pred_cols].to_numpy(dtype=float)
    if not np.isfinite(predicted).all() or ((predicted < 0) | (predicted > 1)).any():
        raise ValueError("Predicted action probabilities must be finite and in [0, 1].")
    actions["max_probability"] = np.argmax(predicted, axis=1)
    if any(a.shape != (n,) or not np.isin(a, [0, 1, 2, 3]).all() for a in actions.values()):
        raise ValueError("Policy actions must be valid action IDs with one action per payment.")
    actions["oracle"] = np.argmax(probs * amounts[:, None] - costs[None, :], axis=1)
    values = {
        name: probs[np.arange(n), selected] * amounts - costs[selected]
        for name, selected in actions.items()
    }
    return values, actions


def paired_policy_bootstrap(
    df: pd.DataFrame,
    decision_table: pd.DataFrame,
    action_costs: dict[int, float] | None = None,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap policy value, incremental value, and regret using paired rows."""
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")
    values, actions = policy_value_matrix(df, decision_table, action_costs)
    n = len(df)
    baseline = values["do_nothing"]
    oracle = values["oracle"]
    alpha = (1.0 - confidence_level) / 2.0
    rng = np.random.default_rng(random_seed)
    metrics: dict[str, dict[str, Any]] = {}
    for name, row_values in values.items():
        incremental = row_values - baseline
        regret = oracle - row_values
        # Resample identical payment indices for all policies and contrasts.
        boot_value = np.empty(n_bootstrap)
        boot_incremental = np.empty(n_bootstrap)
        boot_regret = np.empty(n_bootstrap)
        for b in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            boot_value[b] = row_values[idx].mean()
            boot_incremental[b] = incremental[idx].mean()
            boot_regret[b] = regret[idx].mean()
        def interval(samples):
            low, high = np.quantile(samples, [alpha, 1.0 - alpha])
            return [float(low * n), float(high * n)]
        metrics[name] = {
            "expected_net_value_total": float(row_values.sum()),
            "expected_net_value_per_payment": float(row_values.mean()),
            "net_value_ci_total": interval(boot_value),
            "incremental_vs_do_nothing_total": float(incremental.sum()),
            "incremental_ci_total": interval(boot_incremental),
            "regret_vs_oracle_total": float(regret.sum()),
            "regret_ci_total": interval(boot_regret),
            "intervention_rate": float(np.mean(actions[name] > 0)),
            "action_counts": {str(a): int(np.sum(actions[name] == a)) for a in range(4)},
        }
    comparisons = {}
    for name in POLICY_NAMES:
        if name == "do_nothing":
            continue
        diff = values[name] - baseline
        # Same paired bootstrap draw for each comparison; reproducible and
        # directly estimates uncertainty in the policy's incremental value.
        rng_pair = np.random.default_rng(random_seed + 1)
        samples = np.empty(n_bootstrap)
        for b in range(n_bootstrap):
            idx = rng_pair.integers(0, n, size=n)
            samples[b] = diff[idx].mean()
        low, high = np.quantile(samples, [alpha, 1.0 - alpha])
        comparisons[name] = {
            "difference_total": float(diff.sum()),
            "ci_total": [float(low * n), float(high * n)],
            "ci_excludes_zero": bool(high < 0 or low > 0),
        }
    return {
        "metadata": {
            "data_type": "synthetic simulator",
            "n_payments": n,
            "n_bootstrap": n_bootstrap,
            "confidence_level": confidence_level,
            "random_seed": random_seed,
            "interval_method": "paired percentile bootstrap over payment rows",
            "estimand": "simulator expected net value; not observed production revenue",
        },
        "policies": metrics,
        "paired_comparisons_vs_do_nothing": comparisons,
    }


def robustness_grid(
    df: pd.DataFrame,
    decision_table: pd.DataFrame,
    action_costs: dict[int, float] | None = None,
    recovery_multipliers=(0.7, 1.0, 1.3),
    treatment_multipliers=(0.5, 1.0),
    degradation_levels=(0.0, 0.25, 0.5),
    cost_multipliers=(0.5, 1.0, 2.0),
) -> dict[str, Any]:
    """Evaluate fixed policies over a transparent factorial stress grid."""
    from recoverytwin.financial.economic import FinancialEvaluator
    base_costs = action_costs or {0: 0.0, 1: 0.5, 2: 1.0, 3: 2.5}
    evaluator = FinancialEvaluator(intervention_costs=base_costs)
    scenarios = []
    for recovery, treatment, degradation, cost_mult in product(
        recovery_multipliers, treatment_multipliers, degradation_levels, cost_multipliers
    ):
        costs = {a: float(c * cost_mult) for a, c in base_costs.items()}
        policies = evaluator.evaluate_comparison_policies(
            df, decision_table, action_costs=costs,
            recovery_rate_multiplier=float(recovery),
            treatment_effect_multiplier=float(treatment),
            degradation_factor=float(degradation),
        )
        values = {k: float(v["net_revenue"]) for k, v in policies.items()}
        scenarios.append({
            "recovery_rate_multiplier": float(recovery),
            "treatment_effect_multiplier": float(treatment),
            "degradation_factor": float(degradation),
            "cost_multiplier": float(cost_mult),
            "policy_net_values": values,
            "recoverytwin_incremental_vs_do_nothing": values["recoverytwin"] - values["do_nothing"],
            "recoverytwin_vs_max_probability": values["recoverytwin"] - values["max_probability"],
            "oracle_regret": values["oracle"] - values["recoverytwin"],
        })
    return {
        "metadata": {
            "data_type": "synthetic simulator",
            "scenario_count": len(scenarios),
            "grid": {
                "recovery_rate_multipliers": list(recovery_multipliers),
                "treatment_effect_multipliers": list(treatment_multipliers),
                "degradation_levels": list(degradation_levels),
                "cost_multipliers": list(cost_multipliers),
            },
            "interpretation": "Deterministic stress scenarios, not confidence intervals or production forecasts.",
        },
        "scenarios": scenarios,
        "summary": {
            "recoverytwin_beats_do_nothing_fraction": float(np.mean([
                s["recoverytwin_incremental_vs_do_nothing"] > 0 for s in scenarios
            ])),
            "recoverytwin_beats_max_probability_fraction": float(np.mean([
                s["recoverytwin_vs_max_probability"] > 0 for s in scenarios
            ])),
            "worst_incremental_vs_do_nothing": float(min(
                s["recoverytwin_incremental_vs_do_nothing"] for s in scenarios
            )),
            "worst_regret": float(max(s["oracle_regret"] for s in scenarios)),
        },
    }
