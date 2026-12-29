"""Reliability audits for synthetic RecoveryTwin payment-recovery models."""
from pathlib import Path
from typing import Any
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from recoverytwin.data.feature_availability import get_model_features
from recoverytwin.data.validator import BLOCKED_FEATURES

GROUP_COLUMNS = ("failure_reason", "payment_method", "bank", "device", "merchant_category")
MODEL_NAMES = ("logistic_regression", "random_forest")


def _validate(df, name):
    missing = {"timestamp", "recovered", "intervention"} - set(df.columns)
    if missing or df.empty:
        raise ValueError(f"{name} is empty or missing required columns: {sorted(missing)}")
    if not np.isin(pd.to_numeric(df.recovered, errors="raise"), [0, 1]).all():
        raise ValueError(f"{name}.recovered must contain only 0/1")


def _features(df, columns):
    x = df.reindex(columns=columns).copy()
    for c in x:
        if pd.api.types.is_datetime64_any_dtype(x[c]):
            x[c] = pd.to_datetime(x[c]).astype("int64")
    return x


def _pipeline(x, name, seed):
    numeric = x.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical = [c for c in x if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                                               ("scale", StandardScaler(with_mean=False))]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                               ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    if name == "logistic_regression":
        estimator = LogisticRegression(max_iter=1200, C=1.0, random_state=seed)
    elif name == "random_forest":
        estimator = RandomForestClassifier(n_estimators=160, max_depth=12, min_samples_leaf=20,
                                           max_features="sqrt", n_jobs=-1, random_state=seed)
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("preprocess", ColumnTransformer(transformers)), ("model", estimator)])


def _metrics(y, p):
    y = np.asarray(y, dtype=int); p = np.clip(np.asarray(p, dtype=float), 1e-7, 1-1e-7)
    if len(y) == 0 or len(y) != len(p) or not np.isfinite(p).all():
        raise ValueError("Metric inputs must be finite, nonempty and equal length.")
    bins = []; ece = 0.0
    for i in range(10):
        lo, hi = i/10, (i+1)/10
        mask = (p >= lo) & ((p < hi) if i < 9 else (p <= hi))
        if mask.any():
            obs, pred = float(y[mask].mean()), float(p[mask].mean())
            ece += float(mask.mean()) * abs(obs-pred)
            bins.append({"lower":lo,"upper":hi,"count":int(mask.sum()),
                         "mean_predicted":pred,"observed_rate":obs})
    two = np.unique(y).size == 2
    return {"n":int(len(y)), "prevalence":float(y.mean()),
            "pr_auc":float(average_precision_score(y,p)) if two else None,
            "roc_auc":float(roc_auc_score(y,p)) if two else None,
            "brier":float(brier_score_loss(y,p)), "log_loss":float(log_loss(y,p,labels=[0,1])),
            "ece_10_bins":float(ece), "reliability_bins":bins}


def _calibrator(y, p):
    if np.unique(y).size < 2: return None
    model = LogisticRegression(C=1.0, solver="lbfgs", random_state=42)
    model.fit(np.asarray(p).reshape(-1,1), y)
    return model


def _calibrated(model, p):
    return np.asarray(p) if model is None else model.predict_proba(np.asarray(p).reshape(-1,1))[:,1]


def _psi(reference, current):
    a = np.asarray(reference,dtype=float); b = np.asarray(current,dtype=float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if min(len(a),len(b)) < 20: return 0.0
    edges = np.unique(np.quantile(a,np.linspace(0,1,11)))
    if len(edges)<3: return 0.0
    edges[0],edges[-1] = -np.inf,np.inf
    x=np.histogram(a,bins=edges)[0].astype(float); y=np.histogram(b,bins=edges)[0].astype(float)
    x=np.clip(x/x.sum(),1e-6,None); y=np.clip(y/y.sum(),1e-6,None)
    return float(np.sum((y-x)*np.log(y/x)))


def drift_diagnostics(train,test,features):
    numeric=[c for c in features if pd.api.types.is_numeric_dtype(train[c])]
    categorical=[c for c in features if c not in numeric]
    num_psi={c:_psi(pd.to_numeric(train[c],errors="coerce"),pd.to_numeric(test[c],errors="coerce")) for c in numeric}
    cat_psi={}; unseen={}
    for c in categorical:
        a=train[c].fillna("__MISSING__").astype(str).value_counts(normalize=True)
        b=test[c].fillna("__MISSING__").astype(str).value_counts(normalize=True)
        keys=a.index.union(b.index); x=np.clip(a.reindex(keys,fill_value=0).to_numpy(),1e-6,None)
        y=np.clip(b.reindex(keys,fill_value=0).to_numpy(),1e-6,None); x/=x.sum(); y/=y.sum()
        cat_psi[c]=float(np.sum((y-x)*np.log(y/x)))
        known=set(train[c].dropna().astype(str))
        unseen[c]=float(test[c].dropna().astype(str).map(lambda v:v not in known).mean()) if test[c].notna().any() else 0.0
    z=[]
    for c in numeric:
        ref=pd.to_numeric(train[c],errors="coerce").replace([np.inf,-np.inf],np.nan)
        med=ref.median(); mad=(ref-med).abs().median()
        if pd.notna(mad) and mad>0:
            z.append((pd.to_numeric(test[c],errors="coerce")-med).abs()/(1.4826*mad))
    score=pd.concat(z,axis=1).max(axis=1) if z else pd.Series(dtype=float)
    return {"numeric_psi":num_psi,"categorical_psi":cat_psi,"unseen_category_share":unseen,
            "robust_ood":{"share_max_robust_z_gt_6":float((score>6).mean()) if len(score) else None,
                          "share_max_robust_z_gt_10":float((score>10).mean()) if len(score) else None},
            "interpretation":"PSI and robust-z are screening indicators, not automatic failure thresholds."}


def subgroup_reliability(df, probabilities, min_group_size=100):
    out={}; y=df.recovered.to_numpy(dtype=int); p=np.asarray(probabilities,dtype=float)
    for c in GROUP_COLUMNS:
        if c not in df: continue
        values=df[c].fillna("__MISSING__").astype(str).to_numpy()
        groups=[]
        for value in pd.unique(values):
            idx=np.flatnonzero(values==value)
            if len(idx)<min_group_size: continue
            m=_metrics(y[idx],p[idx])
            groups.append({"group":str(value),"n":m["n"],"prevalence":m["prevalence"],
                           "brier":m["brier"],"ece_10_bins":m["ece_10_bins"],"pr_auc":m["pr_auc"]})
        out[c]={"minimum_group_size":min_group_size,"groups":groups,
                "suppressed_groups":int(len(pd.unique(values))-len(groups))}
    return out


def _simulator_check(df,p):
    cols=[f"potential_outcome_prob_{a}" for a in range(4)]
    if not set(cols).issubset(df.columns):
        return {"available":False,"reason":"Potential-outcome probabilities are absent."}
    arms=pd.to_numeric(df.intervention,errors="raise").to_numpy(dtype=int)
    truth=np.array([df.iloc[i][cols[arms[i]]] for i in range(len(df))],dtype=float)
    return {"available":True,"mean_absolute_error_to_assigned_simulator_probability":float(np.mean(np.abs(np.asarray(p)-truth))),
            "mean_predicted_probability":float(np.mean(p)),"mean_assigned_simulator_probability":float(truth.mean()),
            "interpretation":"Synthetic conditional-probability truth; distinct from calibration against sampled binary outcomes."}


def _bootstrap_indices(frame, rng):
    """Resample merchant clusters where available, otherwise customers, then payment rows."""
    cluster = "merchant_id" if "merchant_id" in frame.columns else (
        "customer_id" if "customer_id" in frame.columns else None
    )
    if cluster is None:
        return rng.integers(0, len(frame), size=len(frame)), "payment_row"
    groups = frame.groupby(cluster, dropna=False).indices
    keys = list(groups)
    sampled = rng.integers(0, len(keys), size=len(keys))
    indices = np.concatenate([np.asarray(groups[keys[i]], dtype=int) for i in sampled])
    return indices, f"{cluster}_cluster"


def run_reliability_audit(train,validation,test,bootstrap_replicates=100,seed=42):
    for n,f in (("train",train),("validation",validation),("test",test)): _validate(f,n)
    frames=[f.copy() for f in (train,validation,test)]
    for f in frames: f["timestamp"]=pd.to_datetime(f.timestamp,errors="raise")
    train,validation,test=frames
    if not (train.timestamp.max()<validation.timestamp.min() and validation.timestamp.max()<test.timestamp.min()):
        raise ValueError("Splits must be strictly chronological and non-overlapping.")
    features=[c for c in get_model_features(train,include_treatment=True)
              if c not in BLOCKED_FEATURES
              and not c.startswith("potential_outcome")
              and not c.startswith("propensity_")]
    if not features: raise ValueError("No approved model features found.")
    xt,xv,xs=(_features(f,features) for f in (train,validation,test))
    yt,yv,ys=(f.recovered.to_numpy(dtype=int) for f in (train,validation,test))
    results={}; fitted={}
    for name in MODEL_NAMES:
        model=_pipeline(xt,name,seed); model.fit(xt,yt)
        pv=model.predict_proba(xv)[:,1]; ps=model.predict_proba(xs)[:,1]
        cal=_calibrator(yv,pv); pc=_calibrated(cal,ps)
        results[name]={"validation_raw":_metrics(yv,pv),"test_raw":_metrics(ys,ps),
                       "test_sigmoid_calibrated":_metrics(ys,pc),"calibration_fitted_on":"validation only",
                       "test_simulator_probability_check":_simulator_check(test,pc)}
        fitted[name]=(model,cal)
    selected=min(MODEL_NAMES,key=lambda n:results[n]["validation_raw"]["brier"])
    rng=np.random.default_rng(seed); n=len(train); boot=[]
    for b in range(bootstrap_replicates):
        idx,bootstrap_unit=_bootstrap_indices(train,rng); xb=xt.iloc[idx]; yb=yt[idx]
        if np.unique(yb).size<2: continue
        replica=_pipeline(xb,selected,seed+b+1); replica.fit(xb,yb)
        pv=replica.predict_proba(xv)[:,1]; cal=_calibrator(yv,pv)
        m=_metrics(ys,_calibrated(cal,replica.predict_proba(xs)[:,1]))
        boot.append({k:m[k] for k in ("brier","pr_auc","ece_10_bins")})
    uncertainty={}
    for metric in ("brier","pr_auc","ece_10_bins"):
        vals=np.asarray([r[metric] for r in boot if r[metric] is not None],dtype=float)
        uncertainty[metric]={"replicates":int(len(vals)),
          "percentile_95_ci":[float(v) for v in np.quantile(vals,[.025,.975])] if len(vals) else None,
          "median":float(np.median(vals)) if len(vals) else None}
    combined=pd.concat([train,validation],ignore_index=True); combined["timestamp"]=pd.to_datetime(combined.timestamp)
    folds=[]
    for end,start,stop in [("2024-06-30","2024-07-01","2024-07-31"),
                           ("2024-07-31","2024-08-01","2024-08-31"),
                           ("2024-08-31","2024-09-01","2024-10-31")]:
        tr=combined[combined.timestamp<pd.Timestamp(end)+pd.Timedelta(days=1)]
        ev=combined[(combined.timestamp>=start)&(combined.timestamp<pd.Timestamp(stop)+pd.Timedelta(days=1))]
        if len(tr)<100 or len(ev)<50 or ev.recovered.nunique()<2:
            folds.append({"train_end":end,"evaluation_start":start,"evaluation_end":stop,
                          "status":"skipped_insufficient_data","train_rows":len(tr),"evaluation_rows":len(ev)})
            continue
        fx,ex=_features(tr,features),_features(ev,features); fold={}
        for name in MODEL_NAMES:
            model=_pipeline(fx,name,seed); model.fit(fx,tr.recovered.to_numpy(dtype=int))
            fold[name]=_metrics(ev.recovered.to_numpy(dtype=int),model.predict_proba(ex)[:,1])
        folds.append({"train_end":end,"evaluation_start":start,"evaluation_end":stop,
                      "status":"evaluated","train_rows":len(tr),"evaluation_rows":len(ev),"models":fold})
    best_model,best_cal=fitted[selected]
    best_prob=_calibrated(best_cal,best_model.predict_proba(xs)[:,1])
    return {"metadata":{"data_type":"synthetic simulator","feature_count":len(features),"features":features,
                        "train_rows":len(train),"validation_rows":len(validation),"test_rows":len(test),
                        "bootstrap_replicates_requested":bootstrap_replicates,"bootstrap_replicates_completed":len(boot),
                        "bootstrap_unit":bootstrap_unit,
                        "selection_rule":"lowest validation raw Brier; test not used for selection",
                        "calibration":"sigmoid fitted on validation predictions only"},
            "model_comparison":results,"selected_model_by_validation":selected,
            "training_uncertainty":{"method":f"cluster bootstrap of training set ({bootstrap_unit}); refit preprocessing, model and validation calibrator",
                                    "metrics":uncertainty},
            "rolling_temporal_validation":folds,
            "subgroup_reliability":subgroup_reliability(test,best_prob),
            "drift":drift_diagnostics(train,test,features),
            "test_probability_reliability":_metrics(ys,best_prob),
            "disclaimer":"Synthetic-only diagnostics. Subgroup slices are operational, not demographic fairness claims. Training bootstrap intervals condition on this simulator and fixed temporal test set; they do not capture simulator misspecification or deployment shift."}


def write_report(report,output_dir="reports/phase10"):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    (out/"model_reliability.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    lines=["# RecoveryTwin — Model Reliability Audit","",
           "> Synthetic simulator only; not production performance or uplift.","",
           f"- Selected model (validation Brier): {report['selected_model_by_validation']}",
           f"- Training bootstrap refits: {report['metadata']['bootstrap_replicates_completed']}","",
           "## Test model comparison",""]
    for name,r in report["model_comparison"].items():
        m=r["test_sigmoid_calibrated"]
        lines.append(f"- {name}: PR-AUC={m['pr_auc']}; Brier={m['brier']:.4f}; ECE={m['ece_10_bins']:.4f}")
    lines += ["","## Training uncertainty (95% percentile intervals)",""]
    for name,r in report["training_uncertainty"]["metrics"].items(): lines.append(f"- {name}: {r['percentile_95_ci']}")
    lines += ["","## Rolling temporal validation",""]
    for f in report["rolling_temporal_validation"]:
        lines.append(f"- {f['evaluation_start']} to {f['evaluation_end']}: {f['status']} (train={f['train_rows']}, eval={f['evaluation_rows']})")
    lines += ["","## Drift","", "PSI is descriptive screening, not an automatic deployment gate."]
    for c,v in report["drift"]["numeric_psi"].items(): lines.append(f"- {c}: PSI={v:.4f}")
    lines += ["","## Operational subgroup reliability",""]
    for c,v in report["subgroup_reliability"].items():
        lines.append(f"- {c}: {len(v['groups'])} groups reported; {v['suppressed_groups']} suppressed.")
    lines += ["",report["disclaimer"],""]
    (out/"model_reliability.md").write_text("\n".join(lines),encoding="utf-8")
