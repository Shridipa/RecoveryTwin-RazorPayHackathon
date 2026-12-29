"""Evaluate causal effects against simulator probability ground truth, not noisy binary draws."""
import numpy as np
import pandas as pd
from typing import Dict,Any
from scipy import stats

def _truth(df):
    cols=[f"potential_outcome_prob_{t}" for t in range(4)]
    missing=[c for c in cols if c not in df]
    if missing: raise ValueError(f"Causal evaluation requires potential-outcome probability columns; missing {missing}. Regenerate data with scripts/generate_dataset.py.")
    p=df[cols].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any(): raise ValueError("Ground-truth probabilities must be finite and in [0,1].")
    return p

def _check(cates,n):
    for t,v in cates.items():
        a=np.asarray(v,dtype=float)
        if a.shape!=(n,) or not np.isfinite(a).all(): raise ValueError(f"CATE for treatment {t} must be a finite vector of length {n}.")

def evaluate_ate(cate_estimates:Dict[int,np.ndarray],df:pd.DataFrame)->Dict[str,Any]:
    p=_truth(df); _check(cate_estimates,len(df)); out={}
    for t,est in cate_estimates.items():
        t=int(t)
        if t not in (1,2,3): continue
        est=np.asarray(est,dtype=float); truth=p[:,t]-p[:,0]; mse=float(np.mean((est-truth)**2))
        corr=stats.spearmanr(est,truth).statistic if len(truth)>1 else np.nan
        err=abs(float(est.mean()-truth.mean()))
        out[f"treatment_{t}"]={"truth_source":"potential_outcome_probabilities","true_ate":float(truth.mean()),
          "estimated_ate":float(est.mean()),"ate_error":err,"ate_relative_error":float(err/max(abs(truth.mean()),1e-8)),
          "cate_mse":mse,"cate_spearman_corr":float(corr) if np.isfinite(corr) else None,
          "pehe":float(np.sqrt(mse)),"n_samples":len(est)}
    return out

def evaluate_policy(cate_estimates:Dict[int,np.ndarray],df:pd.DataFrame,costs:Dict[int,float]=None)->Dict[str,Any]:
    """Evaluate expected recovered amount less intervention cost; CATE is probability uplift vs control."""
    p=_truth(df); n=len(df); _check(cate_estimates,n)
    ts=sorted(int(t) for t in cate_estimates if int(t) in (1,2,3))
    if not ts: raise ValueError("At least one non-control CATE is required.")
    amount=pd.to_numeric(df.amount,errors="raise").to_numpy(dtype=float)
    if not np.isfinite(amount).all() or (amount<0).any(): raise ValueError("amount must be finite and nonnegative.")
    costs = costs or {0: 0.0, 1: 0.50, 2: 1.00, 3: 2.50}
    def action_cost(t):
        if t == 3 and costs is None:
            return 2.50 + 0.001 * amount
        return np.full(n, float(costs.get(t, 0.0)))
    # Simulator's alternative-method cost includes a 0.1% amount component.
    use_simulator_costs = costs is None
    def cost_vector(t):
        if t == 3 and use_simulator_costs:
            return 2.50 + 0.001 * amount
        return np.full(n, float(costs.get(t, 0.0)))
    actions=[0]+ts
    predicted=np.column_stack([np.zeros(n) if t==0 else np.asarray(cate_estimates[t])*amount-cost_vector(t) for t in actions])
    oracle_scores=np.column_stack([np.zeros(n) if t==0 else (p[:,t]-p[:,0])*amount-cost_vector(t) for t in actions])
    learned=np.asarray(actions)[np.argmax(predicted,axis=1)]; oracle=np.asarray(actions)[np.argmax(oracle_scores,axis=1)]
    rng=np.random.RandomState(42); random=rng.choice(actions,size=n)
    def value(chosen):
        chosen=np.asarray(chosen,dtype=int)
        return float(np.mean(p[np.arange(n),chosen]*amount-np.array([0.0 for a in chosen]) if False else np.array([
            (2.50 + 0.001 * amount[i]) if int(a) == 3 and use_simulator_costs
            else float(costs.get(int(a), 0.0)) for i, a in enumerate(chosen)])))
    ov=value(oracle); lv=value(learned); rv=value(random); cv=value(np.zeros(n,dtype=int)); regret=ov-lv
    return {"value_unit":"expected_currency_units_per_payment","oracle_value":ov,"learned_value":lv,
      "random_value":rv,"control_value":cv,"regret":float(regret),"regret_pct":float(regret/max(abs(ov),1e-8)*100),
      "optimal_assignment_fraction":float(np.mean(learned==oracle)),"lift_vs_control":float(lv-cv),
      "lift_vs_random":float(lv-rv),
      "learned_action_distribution":{str(a):float(np.mean(learned==a)) for a in actions},
      "oracle_action_distribution":{str(a):float(np.mean(oracle==a)) for a in actions}}

def evaluate_best_action(cate_estimates:Dict[int,np.ndarray],df:pd.DataFrame)->Dict[str,Any]:
    p=_truth(df); _check(cate_estimates,len(df)); ts=sorted(int(t) for t in cate_estimates if int(t) in (1,2,3))
    if not ts: raise ValueError("At least one non-control CATE is required.")
    est=np.column_stack([np.asarray(cate_estimates[t]) for t in ts]); true=np.column_stack([p[:,t]-p[:,0] for t in ts])
    learned=np.asarray(ts)[np.argmax(est,axis=1)]; best=np.asarray(ts)[np.argmax(true,axis=1)]
    return {"accuracy":float(np.mean(learned==best)),"n_samples":len(df),
      "learned_distribution":{str(t):float(np.mean(learned==t)) for t in ts},
      "true_distribution":{str(t):float(np.mean(best==t)) for t in ts}}

def run_full_causal_evaluation(cate_estimates,df,model_name="model"):
    return {"model":model_name,"ate_evaluation":evaluate_ate(cate_estimates,df),
      "policy_evaluation":evaluate_policy(cate_estimates,df),
      "best_action_evaluation":evaluate_best_action(cate_estimates,df)}
