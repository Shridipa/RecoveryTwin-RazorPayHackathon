import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src') )
import numpy as np
import pandas as pd
import pytest
from recoverytwin.causal.evaluation import evaluate_ate,evaluate_policy
from recoverytwin.causal.t_learner import TLearner

def toy(n=400):
    rng=np.random.RandomState(7); arm=np.arange(n)%4; cat=np.where(np.arange(n)%2,"zeta","alpha")
    amount=rng.uniform(100,1000,n); p=np.column_stack([np.full(n,.2),np.full(n,.3),np.full(n,.35),np.full(n,.25)])
    y=(rng.rand(n)<p[np.arange(n),arm]).astype(int)
    d={"payment_id":np.arange(n),"customer_id":np.arange(n),"merchant_id":np.arange(n)%5,
       "timestamp":pd.date_range("2024-01-01",periods=n),"category":cat,"amount":amount,
       "intervention":arm,"recovered":y,"customer_fatigue":np.ones(n)}
    d.update({f"potential_outcome_prob_{i}":p[:,i] for i in range(4)})
    d.update({f"potential_outcome_{i}":(rng.rand(n)<p[:,i]).astype(int) for i in range(4)})
    d.update({f"propensity_{i}":np.full(n,.25) for i in range(4)})
    return pd.DataFrame(d)

def test_ate_uses_probability_truth_not_binary_draws():
    d=toy(); c={1:np.full(len(d),.1),2:np.full(len(d),.15),3:np.full(len(d),.05)}
    r=evaluate_ate(c,d)
    assert r["treatment_1"]["truth_source"]=="potential_outcome_probabilities"
    assert r["treatment_1"]["true_ate"]==pytest.approx(.1)

def test_policy_value_is_expected_financial_value_and_cost_aware():
    d=toy(); c={1:np.full(len(d),.1),2:np.full(len(d),.15),3:np.full(len(d),.05)}
    r=evaluate_policy(c,d,costs={0:0,1:1,2:1000,3:1})
    assert r["value_unit"]=="expected_currency_units_per_payment"
    assert r["learned_value"]<=r["oracle_value"]+1e-8

def test_evaluation_requires_probability_truth():
    d=toy().drop(columns=[f"potential_outcome_prob_{i}" for i in range(4)])
    with pytest.raises(ValueError,match="Regenerate data"): evaluate_ate({1:np.zeros(len(d))},d)

def test_tlearner_encoder_is_stable_for_unseen_categories():
    d=toy(); model=TLearner(n_estimators=15,max_depth=2,min_child_samples=5).fit(d)
    batch=d.iloc[:20].copy(); batch["category"]="unseen-category"
    a=model.predict_counterfactual(batch,1)
    b=model.predict_counterfactual(batch.sample(frac=1,random_state=9),1)
    assert np.isfinite(a).all() and np.allclose(np.sort(a),np.sort(b))

def test_eda_writes_auditable_outputs_without_mutating_data(tmp_path):
    from recoverytwin.data.eda import run_eda
    d=toy()
    before=d.copy(deep=True)
    report=run_eda(d,output_dir=tmp_path)
    assert report["dataset"]["rows"]==len(d)
    assert "propensity_overlap" in report
    assert report["treatment"]["control"]["mean_assigned_potential_probability"] is not None
    assert all(x["feature"] != "customer_fatigue" for x in report["largest_covariate_imbalances"])
    assert (tmp_path/"eda_summary.json").exists()
    assert (tmp_path/"eda_report.md").exists()
    assert (tmp_path/"treatment_distribution.png").exists()
    pd.testing.assert_frame_equal(d,before)

def test_probability_ground_truth_is_explicitly_blocked_from_model_features():
    from recoverytwin.data.validator import BLOCKED_FEATURES
    assert all(f"potential_outcome_prob_{i}" in BLOCKED_FEATURES for i in range(4))
