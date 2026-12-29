"""Descriptive and diagnostic EDA for locally generated synthetic payment data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ACTIONS = {0:"control", 1:"retry", 2:"reminder", 3:"alternative_method"}
PROBS = [f"potential_outcome_prob_{i}" for i in range(4)]
PROPS = [f"propensity_{i}" for i in range(4)]

def _clean(x):
    if isinstance(x, dict): return {str(k): _clean(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, (np.bool_,)): return bool(x)
    if isinstance(x, pd.Timestamp): return x.isoformat()
    if pd.isna(x): return None
    return x

def _split_stats(frame):
    if frame is None: return None
    return {"rows":len(frame), "start":pd.to_datetime(frame.timestamp).min(),
            "end":pd.to_datetime(frame.timestamp).max(),
            "recovery_rate":float(frame.recovered.mean()),
            "mean_amount":float(frame.amount.mean()),
            "treatment_share":{ACTIONS[int(k)]:float(v/len(frame))
                for k,v in frame.intervention.value_counts().items()}}

def run_eda(df, train=None, validation=None, test=None, output_dir="reports/eda"):
    required={"payment_id","timestamp","amount","intervention","recovered"}
    missing=sorted(required-set(df.columns))
    if missing: raise ValueError(f"EDA missing required columns: {missing}")
    if df.empty: raise ValueError("Cannot run EDA on an empty dataset")
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    d=df.copy(); d["timestamp"]=pd.to_datetime(d.timestamp,errors="coerce")
    miss=d.isna().sum().sort_values(ascending=False)
    num=d.select_dtypes(include=[np.number])
    desc=num.describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).T
    categorical={c:d[c].value_counts(dropna=False).head(20).to_dict()
                 for c in d.select_dtypes(include=["object","category"]).columns}
    treatment={}
    for t,name in ACTIONS.items():
        a=d[d.intervention==t]
        treatment[name]={"count":len(a),"share":len(a)/len(d),
          "observed_recovery_rate":float(a.recovered.mean()) if len(a) else None,
          "mean_amount":float(a.amount.mean()) if len(a) else None,
          "median_amount":float(a.amount.median()) if len(a) else None,
          "mean_cost":float(a.intervention_cost.mean()) if len(a) and "intervention_cost" in a else None,
          "mean_assigned_potential_probability":float(a[f"potential_outcome_prob_{t}"].mean()) if len(a) and f"potential_outcome_prob_{t}" in a else None,
          "observed_minus_expected_recovery":float(a.recovered.mean()-a[f"potential_outcome_prob_{t}"].mean()) if len(a) and f"potential_outcome_prob_{t}" in a else None}
    warnings=[]
    propensity={}
    if set(PROPS).issubset(d.columns):
        p=d[PROPS].astype(float)
        propensity={"min":p.min().to_dict(),"max":p.max().to_dict(),
          "mean":p.mean().to_dict(),"share_below_001":(p<.01).mean().to_dict(),
          "share_below_005":(p<.05).mean().to_dict(),
          "row_sum_max_abs_error":float((p.sum(axis=1)-1).abs().max())}
        if (p<.01).any().any(): warnings.append("Some assignment propensities < 0.01; inspect positivity.")
        if propensity["row_sum_max_abs_error"]>1e-6: warnings.append("Propensity rows do not sum to one.")
    else: warnings.append("Propensity columns missing; overlap diagnostics incomplete.")
    potential={}
    if set(PROBS).issubset(d.columns):
        q=d[PROBS].astype(float)
        potential={"mean_probability_by_action":q.mean().to_dict(),
          "cate_mean_vs_control":{str(t):float((q[PROBS[t]]-q[PROBS[0]]).mean()) for t in range(1,4)},
          "all_probabilities_in_range":bool(q.ge(0).all().all() and q.le(1).all().all())}
    else: warnings.append("Potential-outcome probabilities missing; causal ground-truth EDA incomplete.")
    excluded=set(PROPS+PROBS+[f"potential_outcome_{i}" for i in range(4)]+
      ["recovered","recovery_time_hours","revenue_recovered","intervention_cost",
       "true_best_intervention","intervention","payment_id","customer_fatigue"])
    balance=[]
    for c in num.columns:
        if c in excluded: continue
        s=d[c].replace([np.inf,-np.inf],np.nan); sd=s.std()
        if not np.isfinite(sd) or sd<=1e-12: continue
        means=d.assign(_x=s).groupby("intervention")["_x"].mean()
        if len(means)>1:
            balance.append({"feature":c,"max_abs_standardized_mean_deviation":
                float(((means-s.mean())/sd).abs().max())})
    balance.sort(key=lambda x:x["max_abs_standardized_mean_deviation"],reverse=True)
    outliers={}
    for col in num.columns:
        if col in {"payment_id","customer_id","merchant_id"}: continue
        values=pd.to_numeric(d[col],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
        if values.empty: continue
        q1,q3=values.quantile([.25,.75]); iqr=q3-q1
        if iqr>0:
            count=int(((values<q1-1.5*iqr)|(values>q3+1.5*iqr)).sum())
            outliers[col]={"count":count,"share":float(count/len(values)),
                           "lower_fence":float(q1-1.5*iqr),"upper_fence":float(q3+1.5*iqr)}
    segments={}
    for col in ["failure_reason","payment_method","bank","device","merchant_category"]:
        if col in d.columns:
            grouped=d.groupby(col,dropna=False).agg(
                payments=("payment_id","count"), recovery_rate=("recovered","mean"),
                mean_amount=("amount","mean")).sort_values("payments",ascending=False).head(20)
            segments[col]=grouped.to_dict(orient="index")
    report={"dataset":{"rows":len(d),"columns":len(d.columns),
      "duplicate_payment_ids":int(d.payment_id.duplicated().sum()),
      "missing_timestamps":int(d.timestamp.isna().sum()),
      "timestamp_min":d.timestamp.min(),"timestamp_max":d.timestamp.max(),
      "invalid_treatment_ids":sorted(set(d.intervention.dropna())-set(range(4)))},
      "missingness":miss.to_dict(),"numeric_describe":desc.replace({np.nan:None}).to_dict(orient="index"),
      "recovery_outcome_distribution":d.recovered.value_counts(dropna=False).to_dict(),
      "observed_recovery_rate":float(d.recovered.mean()),"iqr_outlier_diagnostics":outliers,"segment_analysis":segments,
      "categorical_top_values":categorical,"treatment":treatment,
      "propensity_overlap":propensity,"potential_outcomes":potential,
      "largest_covariate_imbalances":balance[:20],"warnings":warnings,
      "temporal_splits":{"train":_split_stats(train),"validation":_split_stats(validation),
                         "test":_split_stats(test)} if train is not None and validation is not None and test is not None else {}}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,4))
    missing_nonzero=miss[miss>0].head(25).sort_values()
    if len(missing_nonzero):
        missing_nonzero.plot(kind="barh",ax=ax)
    else:
        ax.text(.5,.5,"No missing values detected",ha="center",va="center",transform=ax.transAxes)
        ax.set_yticks([])
    ax.set_title("Missing values by column"); ax.set_xlabel("Rows"); fig.tight_layout()
    fig.savefig(out/"missingness.png",dpi=140); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); d.intervention.value_counts().reindex(range(4),fill_value=0).plot(kind="bar",ax=ax)
    ax.set_title("Treatment allocation"); ax.set_xlabel("Treatment ID"); ax.set_ylabel("Payments")
    fig.tight_layout(); fig.savefig(out/"treatment_distribution.png",dpi=140); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4)); d.set_index("timestamp").resample("W")["recovered"].mean().plot(ax=ax)
    ax.set_title("Weekly observed recovery rate"); ax.set_ylabel("Rate"); fig.tight_layout()
    fig.savefig(out/"weekly_recovery_rate.png",dpi=140); plt.close(fig)
    if set(PROBS).issubset(d.columns):
        fig,ax=plt.subplots(figsize=(9,4)); d[PROBS].rename(columns={PROBS[i]:ACTIONS[i] for i in range(4)}).boxplot(ax=ax)
        ax.set_title("Potential recovery probabilities by action"); ax.set_ylabel("Probability")
        fig.tight_layout(); fig.savefig(out/"potential_probability_by_action.png",dpi=140); plt.close(fig)
    with open(out/"eda_summary.json","w",encoding="utf-8") as f: json.dump(_clean(report),f,indent=2,allow_nan=False)
    lines=["# RecoveryTwin synthetic-data EDA","",f"- Rows: {len(d):,}",
      f"- Columns: {len(d.columns)}",
      f"- Duplicate payment IDs: {report['dataset']['duplicate_payment_ids']}",
      f"- Missing timestamps: {report['dataset']['missing_timestamps']}",
      f"- Overall observed recovery: {report['observed_recovery_rate']:.2%}",
      f"- Timestamp range: {d.timestamp.min()} to {d.timestamp.max()}","","## Treatment allocation",""]
    for name,s in treatment.items():
        expected=s["mean_assigned_potential_probability"]
        gap=s["observed_minus_expected_recovery"]
        calibration=(f"; expected={expected:.3f}; observed-expected={gap:+.3f}" if expected is not None else "")
        lines.append(f"- **{name}**: {s['count']:,} ({s['share']:.2%}); observed recovery {s['observed_recovery_rate']:.3f}{calibration}")
    if propensity:
        lines += ["","## Assignment overlap","",
          f"- Maximum propensity row-sum error: {propensity['row_sum_max_abs_error']:.2e}",
          f"- Minimum assignment propensity: {min(propensity['min'].values()):.3f}",
          f"- Maximum assignment propensity: {max(propensity['max'].values()):.3f}"]
    if potential:
        lines += ["","## Simulator ground truth",""] + [
          f"- Mean CATE vs control, treatment {t}: {potential['cate_mean_vs_control'][str(t)]:+.3f}"
          for t in range(1,4)]
    if report["temporal_splits"]:
        lines += ["","## Temporal splits",""] + [
          f"- **{name}**: {stats_['rows']:,} rows; {stats_['start']} to {stats_['end']}"
          for name,stats_ in report["temporal_splits"].items()]
    lines += ["","## Diagnostics",""]+[f"- {w}" for w in warnings]
    lines += ["","## Largest pre-treatment covariate imbalances",""]+[f"- {x['feature']}: {x['max_abs_standardized_mean_deviation']:.3f}" for x in balance[:20]]
    lines += ["","## Generated plots","","- missingness.png","- treatment_distribution.png","- weekly_recovery_rate.png","- potential_probability_by_action.png",
      "","IQR tail flags are exploratory distribution diagnostics, not proof of bad records; zero-inflated and naturally skewed fields can trigger them. Do not drop rows based on these flags alone.", "", "Synthetic data diagnostics only; not evidence of real-world payment performance."]
    (out/"eda_report.md").write_text("\n".join(lines),encoding="utf-8")
    return report
