"""
RecoveryTwin Financial Policy Simulator — Core Economic Model.

Computes financial metrics for payment recovery policies:
  - Expected revenue per payment
  - Net value after intervention costs
  - Time-adjusted recovery value
  - Merchant margin-adjusted profit
  - ROI calculations
  - Policy comparison against baselines and oracle

All monetary values are synthetic (INR).
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import yaml


def load_financial_config(path: str = "configs/financial.yaml") -> Dict:
    """Load financial configuration."""
    p = Path(path)
    if not p.exists():
        return {}
    with open(p) as f:
        return yaml.safe_load(f)


def compute_expected_revenue(
    recovery_probs: np.ndarray,
    amounts: np.ndarray,
    intervention_cost: float = 0.0,
) -> np.ndarray:
    """
    Expected net revenue for each payment under a given action.

    EV(a) = P(recovery | X, a) * amount - cost(a)

    Parameters
    ----------
    recovery_probs : (n,) array of P(recovery | X, a)
    amounts        : (n,) array of payment amounts
    intervention_cost : scalar cost of this intervention

    Returns
    -------
    (n,) array of expected net revenue per payment
    """
    return recovery_probs * amounts - intervention_cost


def compute_incremental_revenue(
    recovery_probs: np.ndarray,
    control_probs: np.ndarray,
    amounts: np.ndarray,
    intervention_cost: float = 0.0,
) -> np.ndarray:
    """
    Incremental revenue of an intervention over control.

    IncrementalRevenue(a) = [P(Y|X,a) - P(Y|X,0)] * amount - cost(a)
    """
    cate = recovery_probs - control_probs
    return amounts * cate - intervention_cost


def compute_time_discount(
    expected_hours: np.ndarray,
    lambda_val: float = 0.0,
    half_life: float = 24.0,
) -> np.ndarray:
    """
    Time discount factor for recovery.

    Two parameterizations:
      1. Exponential: discount = exp(-lambda * t)
      2. Half-life:   discount = exp(-0.693 * t / half_life)

    If lambda_val > 0, uses exponential decay.
    Otherwise uses half_life.
    """
    if lambda_val > 0:
        return np.exp(-lambda_val * expected_hours)
    return np.exp(-0.693 * expected_hours / max(half_life, 0.1))


def compute_merchant_profit(
    revenue: np.ndarray,
    margin: float,
    intervention_cost: float,
) -> np.ndarray:
    """
    Expected merchant profit from recovered payment.

    MerchantProfit = revenue * margin - intervention_cost
    """
    return revenue * margin - intervention_cost


class FinancialEvaluator:
    """Evaluate payment-recovery policies using simulator ground-truth probabilities.

    potential_outcome_prob_a stores P(recovery | X, action=a), while
    potential_outcome_a stores one binary synthetic outcome draw. Expected-value
    accounting uses probabilities only; binary draws are retained for diagnostics.
    """

    def __init__(
        self,
        intervention_costs: Dict[int, float] = None,
        merchant_margin: float = 0.015,
    ):
        self.costs = intervention_costs or {0: 0.0, 1: 0.50, 2: 1.00, 3: 2.50}
        self.merchant_margin = merchant_margin

    @staticmethod
    def _validate_actions(actions: np.ndarray, n: int) -> np.ndarray:
        actions = np.asarray(actions, dtype=int)
        if actions.shape != (n,):
            raise ValueError(f"Expected {n} selected actions, got shape {actions.shape}")
        if not np.isin(actions, [0, 1, 2, 3]).all():
            raise ValueError("Actions must contain only action IDs 0, 1, 2, or 3.")
        return actions

    @staticmethod
    def _get_potential_probabilities(df: pd.DataFrame) -> np.ndarray:
        columns = [f"potential_outcome_prob_{a}" for a in range(4)]
        missing = [column for column in columns if column not in df.columns]
        if missing:
            raise ValueError(
                "Financial evaluation requires simulator probability columns "
                f"{missing}. Regenerate the synthetic dataset with the updated "
                "PaymentEnvironment; binary potential outcomes cannot be used "
                "as recovery probabilities."
            )
        probs = df[columns].to_numpy(dtype=float)
        if not np.isfinite(probs).all():
            raise ValueError("Potential recovery probabilities must be finite.")
        if ((probs < 0.0) | (probs > 1.0)).any():
            raise ValueError("Potential recovery probabilities must be within [0, 1].")
        return probs

    def _apply_scenario_modifiers(
        self,
        potential_probs: np.ndarray,
        actions: np.ndarray,
        df: pd.DataFrame,
        costs: Dict[int, float],
        degradation_factor: float = 0.0,
        treatment_effect_multiplier: float = 1.0,
        recovery_rate_multiplier: float = 1.0,
    ) -> np.ndarray:
        """Apply stress modifiers to probabilities, never binary outcomes."""
        if not 0.0 <= degradation_factor <= 1.0:
            raise ValueError("degradation_factor must be between 0 and 1.")
        if treatment_effect_multiplier < 0 or recovery_rate_multiplier < 0:
            raise ValueError("Scenario multipliers must be non-negative.")

        original = np.asarray(potential_probs, dtype=float)
        modified = original.copy()
        modified[:, 0] = np.clip(
            original[:, 0] * recovery_rate_multiplier, 0.0, 1.0
        )
        control_probs = modified[:, 0].copy()
        effect_scale = treatment_effect_multiplier * (1.0 - degradation_factor)
        for action in range(1, 4):
            treatment_effect = original[:, action] - original[:, 0]
            modified[:, action] = np.clip(
                control_probs + treatment_effect * effect_scale, 0.0, 1.0
            )
        return modified

    def _summarize_policy(
        self,
        actions: np.ndarray,
        probabilities: np.ndarray,
        amounts: np.ndarray,
        costs: Dict[int, float],
    ) -> Dict[str, Any]:
        n = len(actions)
        selected_probs = probabilities[np.arange(n), actions]
        cost_arr = np.asarray([costs.get(int(a), 0.0) for a in actions], dtype=float)
        if not np.isfinite(cost_arr).all() or (cost_arr < 0).any():
            raise ValueError("Intervention costs must be finite and non-negative.")

        expected_gross = float(np.sum(selected_probs * amounts))
        total_cost = float(cost_arr.sum())
        expected_net = expected_gross - total_cost
        expected_recovered = float(selected_probs.sum())
        return {
            "actions": actions,
            "expected_gross_revenue": expected_gross,
            "net_revenue": float(expected_net),
            "recovery_rate": float(selected_probs.mean()) if n else 0.0,
            "expected_recovered_payments": expected_recovered,
            "n_recovered": expected_recovered,
            "n_interventions": int((actions > 0).sum()),
            "total_cost": total_cost,
            "incremental_revenue": 0.0,
            "roi": 0.0,
        }

    def evaluate_policy(
        self,
        df: pd.DataFrame,
        decision_table: pd.DataFrame,
        action_costs: Dict[int, float] = None,
        time_discount_lambda: float = 0.0,
        time_discount_half_life: float = 24.0,
        degradation_factor: float = 0.0,
        treatment_effect_multiplier: float = 1.0,
        recovery_rate_multiplier: float = 1.0,
        amount_multiplier: float = 1.0,
    ) -> Dict[str, Any]:
        """Evaluate RecoveryTwin using expected gross value less intervention costs."""
        del time_discount_lambda, time_discount_half_life
        costs = self.costs if action_costs is None else action_costs
        n = len(df)
        if len(decision_table) != n:
            raise ValueError("df and decision_table must contain the same number of rows.")
        amounts = df["amount"].to_numpy(dtype=float) * amount_multiplier
        if not np.isfinite(amounts).all() or (amounts < 0).any():
            raise ValueError("Payment amounts must be finite and non-negative.")

        actions = self._validate_actions(
            decision_table["recommended_action"].to_numpy()
            if "recommended_action" in decision_table.columns
            else np.zeros(n, dtype=int), n,
        )
        potential_probs = self._get_potential_probabilities(df)
        modified_probs = self._apply_scenario_modifiers(
            potential_probs, actions, df, costs,
            degradation_factor=degradation_factor,
            treatment_effect_multiplier=treatment_effect_multiplier,
            recovery_rate_multiplier=recovery_rate_multiplier,
        )

        result = self._summarize_policy(actions, modified_probs, amounts, costs)
        baseline = self._summarize_policy(
            np.zeros(n, dtype=int), modified_probs, amounts, costs
        )
        result["incremental_revenue"] = result["net_revenue"] - baseline["net_revenue"]
        result["roi"] = (
            result["incremental_revenue"] / result["total_cost"]
            if result["total_cost"] > 0 else 0.0
        )
        result["total_intervention_cost"] = result["total_cost"]
        result["intervention_rate"] = float((actions > 0).mean()) if n else 0.0
        result["cost_per_recovered_payment"] = (
            result["total_cost"] / result["expected_recovered_payments"]
            if result["expected_recovered_payments"] > 0 else 0.0
        )
        result["recovery_per_payment"] = result["net_revenue"] / n if n else 0.0
        result["n_payments"] = int(n)
        result["n_intervened"] = result["n_interventions"]
        result["action_distribution"] = {
            action: float(np.mean(actions == action)) if n else 0.0
            for action in range(4)
        }
        result["recovery_by_action"] = {}
        for action in range(4):
            mask = actions == action
            if mask.any():
                selected = modified_probs[mask, action]
                expected_gross = float(np.sum(selected * amounts[mask]))
                result["recovery_by_action"][action] = {
                    "count": int(mask.sum()),
                    "recovery_rate": float(selected.mean()),
                    "expected_recovered_payments": float(selected.sum()),
                    "avg_amount": float(amounts[mask].mean()),
                    "expected_gross_revenue": expected_gross,
                    "total_revenue": expected_gross,
                }
        return result

    def evaluate_comparison_policies(
        self,
        df: pd.DataFrame,
        decision_table: pd.DataFrame,
        action_costs: Dict[int, float] = None,
        **scenario_kwargs,
    ) -> Dict[str, Dict[str, Any]]:
        """Compare baselines, RecoveryTwin, and a ground-truth net-value oracle."""
        costs = self.costs if action_costs is None else action_costs
        n = len(df)
        if len(decision_table) != n:
            raise ValueError("df and decision_table must contain the same number of rows.")
        amounts = df["amount"].to_numpy(dtype=float) * scenario_kwargs.get("amount_multiplier", 1.0)
        if not np.isfinite(amounts).all() or (amounts < 0).any():
            raise ValueError("Payment amounts must be finite and non-negative.")

        potential_probs = self._get_potential_probabilities(df)
        modified_probs = self._apply_scenario_modifiers(
            potential_probs, np.zeros(n, dtype=int), df, costs,
            degradation_factor=scenario_kwargs.get("degradation_factor", 0.0),
            treatment_effect_multiplier=scenario_kwargs.get("treatment_effect_multiplier", 1.0),
            recovery_rate_multiplier=scenario_kwargs.get("recovery_rate_multiplier", 1.0),
        )

        policies: Dict[str, Dict[str, Any]] = {}
        def add_policy(name: str, actions: np.ndarray) -> None:
            policies[name] = self._summarize_policy(actions, modified_probs, amounts, costs)

        add_policy("do_nothing", np.zeros(n, dtype=int))
        add_policy("always_retry", np.ones(n, dtype=int))

        prob_cols = [
            "control_prob", "retry_prob", "reminder_prob", "alternative_method_prob"
        ]
        if all(column in decision_table.columns for column in prob_cols):
            predicted_probs = decision_table[prob_cols].to_numpy(dtype=float)
            if not np.isfinite(predicted_probs).all():
                raise ValueError("Decision-table probabilities must be finite.")
            max_prob_actions = np.argmax(predicted_probs, axis=1)
        else:
            max_prob_actions = np.ones(n, dtype=int)
        add_policy("max_probability", self._validate_actions(max_prob_actions, n))

        recoverytwin_actions = self._validate_actions(
            decision_table["recommended_action"].to_numpy()
            if "recommended_action" in decision_table.columns
            else np.zeros(n, dtype=int), n,
        )
        add_policy("recoverytwin", recoverytwin_actions)

        # Oracle is an upper bound: it knows true simulator probabilities and
        # chooses the action with the highest expected net value after costs.
        action_costs = np.asarray([costs.get(a, 0.0) for a in range(4)], dtype=float)
        if not np.isfinite(action_costs).all() or (action_costs < 0).any():
            raise ValueError("Intervention costs must be finite and non-negative.")
        true_expected_net = modified_probs * amounts[:, None] - action_costs[None, :]
        oracle_actions = np.argmax(true_expected_net, axis=1)
        add_policy("oracle", oracle_actions)

        baseline_net = policies["do_nothing"]["net_revenue"]
        for policy in policies.values():
            policy["incremental_revenue"] = policy["net_revenue"] - baseline_net
            policy["roi"] = (
                policy["incremental_revenue"] / policy["total_cost"]
                if policy["total_cost"] > 0 else 0.0
            )
            policy["total_intervention_cost"] = policy["total_cost"]
        return policies
