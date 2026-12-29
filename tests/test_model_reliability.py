import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import numpy as np
import pandas as pd
import pytest
from recoverytwin.evaluation.model_reliability import _metrics, drift_diagnostics, run_reliability_audit, subgroup_reliability


def make_frames():
    rng=np.random.default_rng(12); n=900; x=rng.normal(size=n)
    p=1/(1+np.exp(-(-.2+.8*x))); y=rng.binomial(1,p); arm=rng.integers(0,4,n)
    df=pd.DataFrame({"timestamp":pd.date_range("2024-01-01",periods=n,freq="D"),
      "recovered":y,"intervention":arm,"merchant_id":rng.integers(0,40,n).astype(str),
      "amount":rng.uniform(100,5000,n),
      "attempt_count":rng.integers(1,4,n),
      "failure_reason":rng.choice(["network","bank","limit"],n),
      "payment_method":rng.choice(["upi","card"],n),"bank":rng.choice(["A","B","C"],n),
      "device":rng.choice(["mobile","web"],n),"merchant_category":rng.choice(["retail","travel"],n),
      **{f"potential_outcome_prob_{a}":np.clip(p+a*.02,0,1) for a in range(4)}})
    return df.iloc[:600].copy(),df.iloc[600:750].copy(),df.iloc[750:].copy()


def test_metrics_and_bins():
    m=_metrics(np.array([0,1,0,1]),np.array([.1,.8,.2,.9]))
    assert 0<=m["brier"]<=1
    assert sum(x["count"] for x in m["reliability_bins"])==4


def test_drift_detects_unseen_categories():
    train,_,test=make_frames(); test.loc[test.index[:20],"bank"]="new-bank"
    d=drift_diagnostics(train,test,["amount","bank"])
    assert d["unseen_category_share"]["bank"]>0
    assert "amount" in d["numeric_psi"]


def test_small_groups_are_suppressed():
    _,_,test=make_frames()
    result=subgroup_reliability(test,np.full(len(test),.5),min_group_size=10000)
    assert result["bank"]["groups"]==[]
    assert result["bank"]["suppressed_groups"]>0


def test_audit_and_temporal_guard():
    train,val,test=make_frames()
    report=run_reliability_audit(train,val,test,bootstrap_replicates=2,seed=7)
    assert report["selected_model_by_validation"] in {"logistic_regression","random_forest"}
    assert not any(c.startswith("potential_outcome") or c.startswith("propensity_") for c in report["metadata"]["features"])
    assert report["metadata"]["bootstrap_replicates_completed"]==2
    assert report["metadata"]["bootstrap_unit"]=="merchant_id_cluster"
    assert report["training_uncertainty"]["metrics"]["brier"]["percentile_95_ci"] is not None
    assert len(report["rolling_temporal_validation"])==3
    assert report["test_probability_reliability"]["n"]==len(test)
    with pytest.raises(ValueError,match="strictly chronological"):
        run_reliability_audit(val,train,test,bootstrap_replicates=1)


def test_absent_simulator_truth_is_explicit():
    train,val,test=make_frames()
    test=test.drop(columns=[f"potential_outcome_prob_{a}" for a in range(4)])
    report=run_reliability_audit(train,val,test,bootstrap_replicates=1)
    assert report["model_comparison"]["logistic_regression"]["test_simulator_probability_check"]["available"] is False

def test_feature_registry_blocks_simulator_truth_globally():
    from recoverytwin.data.feature_availability import get_model_features, audit_features
    frame = pd.DataFrame({
        "amount": [100.0], "intervention": [1],
        **{f"potential_outcome_prob_{a}": [0.2] for a in range(4)},
        **{f"propensity_{a}": [0.25] for a in range(4)},
    })
    features = get_model_features(frame, include_treatment=True)
    assert "amount" in features and "intervention" in features
    assert not any(c.startswith("potential_outcome") or c.startswith("propensity_") for c in features)
    assert audit_features(frame, include_treatment=True)["n_unknown"] == 0
