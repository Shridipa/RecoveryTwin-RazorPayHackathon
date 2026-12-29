"""Run Phase 9 paired policy experiments on the synthetic RecoveryTwin simulator."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd

from recoverytwin.causal.s_learner import SLearner
from recoverytwin.decision.engine import DecisionEngine, load_policy_config, DEFAULT_COSTS
from recoverytwin.financial.experiment_lab import paired_policy_bootstrap, robustness_grid


def main() -> int:
    data_dir = Path("data/processed/debug")
    required = [data_dir / name for name in ("train.parquet", "test.parquet")]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        print(f"Missing data files: {missing}. Run python scripts/generate_dataset.py first.")
        return 1

    train = pd.read_parquet(required[0])
    test = pd.read_parquet(required[1])
    learner = SLearner(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        min_child_samples=50, random_state=42,
    )
    learner.fit(train)
    engine = DecisionEngine(load_policy_config())

    def predict_fn(frame, action):
        return learner.predict_counterfactual(frame, treatment=action)

    decision_table = engine.build_decision_table(test, predict_fn, survival_probs=None)
    bootstrap = paired_policy_bootstrap(
        test, decision_table, action_costs=DEFAULT_COSTS,
        n_bootstrap=2000, confidence_level=0.95, random_seed=42,
    )
    robustness = robustness_grid(test, decision_table, action_costs=DEFAULT_COSTS)

    report = {
        "phase": 9,
        "title": "Paired Policy Experiment Lab",
        "data_disclaimer": (
            "All figures are expected values generated from a synthetic simulator. "
            "They are not Razorpay production data, observed merchant revenue, or a forecast."
        ),
        "bootstrap": bootstrap,
        "robustness": robustness,
    }
    out = Path("reports/phase9")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "experiment_lab.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    lines = [
        "# RecoveryTwin — Phase 9 Experiment Lab",
        "",
        "> **Synthetic simulator only.** These are model/simulator expected-value estimates,",
        "> not Razorpay production data, observed merchant revenue, or a forecast.",
        "",
        "## Paired bootstrap policy comparison",
        "",
        f"- Payments: {bootstrap['metadata']['n_payments']:,}",
        f"- Bootstrap replicates: {bootstrap['metadata']['n_bootstrap']:,}",
        f"- Confidence level: {bootstrap['metadata']['confidence_level']:.0%}",
        f"- Method: {bootstrap['metadata']['interval_method']}",
        "",
        "| Policy | Expected net value | 95% CI | Incremental vs control | Incremental 95% CI | Regret vs oracle |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in bootstrap["policies"].items():
        fmt = lambda pair: f"₹{pair[0]:,.0f} to ₹{pair[1]:,.0f}"
        lines.append(
            f"| {name} | ₹{metrics['expected_net_value_total']:,.0f} "
            f"| {fmt(metrics['net_value_ci_total'])} "
            f"| ₹{metrics['incremental_vs_do_nothing_total']:,.0f} "
            f"| {fmt(metrics['incremental_ci_total'])} "
            f"| ₹{metrics['regret_vs_oracle_total']:,.0f} |"
        )
    lines += [
        "",
        "## Stress-grid robustness",
        "",
        f"- Scenarios evaluated: {robustness['metadata']['scenario_count']}",
        f"- RecoveryTwin beats do-nothing: {robustness['summary']['recoverytwin_beats_do_nothing_fraction']:.1%}",
        f"- RecoveryTwin beats max-probability: {robustness['summary']['recoverytwin_beats_max_probability_fraction']:.1%}",
        f"- Worst incremental value vs do-nothing: ₹{robustness['summary']['worst_incremental_vs_do_nothing']:,.0f}",
        f"- Worst regret vs oracle: ₹{robustness['summary']['worst_regret']:,.0f}",
        "",
        "The stress grid varies recovery-rate multiplier, treatment-effect multiplier,",
        "treatment degradation, and intervention-cost multiplier. It is a deterministic",
        "sensitivity analysis, not a probability distribution or confidence interval.",
        "",
        "## Interpretation guardrails",
        "",
        "- Bootstrap intervals quantify payment-sample uncertainty conditional on this simulator and fitted policy.",
        "- They do not include model-training uncertainty, simulator misspecification, or real-world deployment effects.",
        "- The oracle uses simulator ground-truth probabilities and is an unattainable upper-bound comparator.",
        "- A positive result on this synthetic dataset is not evidence of production uplift.",
        "",
        "Full scenario-level results are in `experiment_lab.json`.",
    ]
    (out / "experiment_lab.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Phase 9 reports written to {out}")
    print(f"Bootstrap policies: {', '.join(bootstrap['policies'])}")
    print(f"Stress scenarios: {robustness['metadata']['scenario_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
