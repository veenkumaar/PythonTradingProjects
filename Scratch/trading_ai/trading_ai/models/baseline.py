from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split


@dataclass
class BaselineClassifier:
    target_horizon: int = 1  # predict next-day direction
    prob_threshold: float = 0.55
    random_state: int = 42

    def prepare(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        df = df.copy()
        df["future_return"] = df["Close"].pct_change(self.target_horizon).shift(-self.target_horizon)
        df["direction"] = (df["future_return"] > 0).astype(int)
        feature_cols = [c for c in df.columns if c not in {"future_return", "direction"}]
        df = df.dropna()
        X = df[feature_cols]
        y = df["direction"]
        return X, y

    def train(self, df: pd.DataFrame, calibrate: bool = True, optimize_threshold: bool = True):
        from .walkforward import calibrate_model, optimize_probability_threshold
        X, y = self.prepare(df)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, shuffle=False)
        base = RandomForestClassifier(n_estimators=300, random_state=self.random_state)
        if calibrate:
            self.model = calibrate_model(base, X_train, y_train)
        else:
            self.model = base.fit(X_train, y_train)
        proba = self.model.predict_proba(X_test)
        # Handle single-class case (all future_return same sign in period)
        if proba.shape[1] == 1:
            y_prob = proba[:, 0]
            optimize_threshold = False
            self.prob_threshold = 0.5
        else:
            y_prob = proba[:, 1]
            if optimize_threshold:
                self.prob_threshold = optimize_probability_threshold(y_test, y_prob, metric="f1")
        y_pred = (y_prob >= self.prob_threshold).astype(int)
        report = classification_report(y_test, y_pred, output_dict=True)
        report["threshold"] = self.prob_threshold
        # Feature importances (model + permutation)
        if hasattr(self.model, "feature_importances_"):
            model_imp = dict(zip(X.columns, self.model.feature_importances_))
            report["feature_importance_model"] = model_imp
        try:
            perm = permutation_importance(self.model, X_test, y_test, n_repeats=5, random_state=self.random_state, n_jobs=-1)
            perm_imp = dict(zip(X.columns, perm.importances_mean))
            report["feature_importance_permutation"] = perm_imp
        except Exception:
            pass
        return report

    def predict_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "model"):
            raise RuntimeError("Model not trained.")
        X, _ = self.prepare(df)
        probs = self.model.predict_proba(X)[:, 1]
        signals = (probs > self.prob_threshold).astype(int)
        out = df.loc[X.index, ["Close"]].copy()
        out["prob_up"] = probs
        out["signal"] = signals
        return out
