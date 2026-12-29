"""T-Learner with stable, training-fitted categorical preprocessing."""
import numpy as np
import pandas as pd
from typing import Dict, List
from sklearn.preprocessing import OrdinalEncoder
from lightgbm import LGBMClassifier

class TLearner:
    def __init__(self,n_estimators=300,max_depth=6,learning_rate=.05,random_state=42,min_child_samples=30):
        self.n_estimators=n_estimators; self.max_depth=max_depth; self.learning_rate=learning_rate
        self.random_state=random_state; self.min_child_samples=min_child_samples
        self.models={}; self.feature_names=None; self.categorical_columns=[]; self.encoder=None
        self.n_treatments=4
    def _raw(self,df):
        from recoverytwin.data.validator import BLOCKED_FEATURES
        excluded=set(BLOCKED_FEATURES)|{"payment_id","customer_id","merchant_id","timestamp","true_best_intervention","intervention"}
        return df[[c for c in df.columns if c not in excluded and not c.startswith("potential_outcome") and not c.startswith("propensity_")]].copy()
    def _fit_x(self,df):
        X=self._raw(df); self.feature_names=list(X.columns)
        self.categorical_columns=X.select_dtypes(include=["object","category","bool"]).columns.tolist()
        self.encoder=OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1)
        if self.categorical_columns:
            X[self.categorical_columns]=self.encoder.fit_transform(X[self.categorical_columns].fillna("__MISSING__").astype(str))
        X=X.apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
        self.fill_values=X.median().reindex(self.feature_names).fillna(0)
        return X.fillna(self.fill_values).fillna(0).to_numpy(dtype=float)
    def _transform(self,df):
        if self.feature_names is None: raise RuntimeError("Fit T-Learner before prediction.")
        X=self._raw(df).reindex(columns=self.feature_names)
        if self.categorical_columns:
            X[self.categorical_columns]=self.encoder.transform(X[self.categorical_columns].fillna("__MISSING__").astype(str))
        X=X.apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
        return X.fillna(self.fill_values).fillna(0).to_numpy(dtype=float)
    def fit(self,df,y_col="recovered"):
        if df.empty or y_col not in df or "intervention" not in df: raise ValueError("Training data must be nonempty and contain outcome and intervention.")
        X=self._fit_x(df); y=pd.to_numeric(df[y_col],errors="raise").to_numpy(); arms=pd.to_numeric(df.intervention,errors="raise").to_numpy()
        if not set(np.unique(arms)).issubset(set(range(4))): raise ValueError("Treatment IDs must be 0,1,2,3.")
        self.models={}
        for arm in range(4):
            mask=arms==arm
            if mask.sum()<50: raise ValueError(f"Treatment {arm} has only {mask.sum()} rows; at least 50 required.")
            if np.unique(y[mask]).size<2: raise ValueError(f"Treatment {arm} contains only one outcome class.")
            model=LGBMClassifier(n_estimators=self.n_estimators,max_depth=self.max_depth,learning_rate=self.learning_rate,min_child_samples=self.min_child_samples,random_state=self.random_state,verbose=-1,n_jobs=-1)
            model.fit(X[mask],y[mask]); self.models[arm]=model
        return self
    def predict_counterfactual(self,df,treatment):
        if treatment not in self.models: raise ValueError(f"No model trained for treatment {treatment}")
        return self.models[treatment].predict_proba(self._transform(df))[:,1]
    def estimate_cate(self,df,treatments:List[int]=None):
        if treatments is None: treatments=[a for a in range(1,4) if a in self.models]
        y0=self.predict_counterfactual(df,0)
        return {a:self.predict_counterfactual(df,a)-y0 for a in treatments if a in self.models}
    def get_feature_importance(self)->Dict[str,Dict[str,float]]:
        out={}
        for arm,model in self.models.items():
            imp=model.feature_importances_.astype(float); total=imp.sum()
            if total>0: imp/=total
            out[f"treatment_{arm}"]=dict(zip(self.feature_names,imp))
        return out
