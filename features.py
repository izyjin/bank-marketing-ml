"""Preprocessing steps shared by train_model.py and app.py.

The saved model (model.joblib) is a scikit-learn Pipeline that contains these
steps, so the app can give it raw customer data, exactly as in bank-full.csv.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NUM_COLS = ["age", "balance", "day", "campaign", "pdays", "previous"]
BINARY_COLS = ["default", "housing", "loan"]
CAT_COLS = ["job", "marital", "education", "contact", "month", "poutcome"]
INPUT_COLS = NUM_COLS + BINARY_COLS + CAT_COLS


def prepare_features(X: pd.DataFrame) -> pd.DataFrame:
    """Same cleaning as in Week 2-3: binary columns to 0/1, poutcome 'unknown' -> 'not_contacted',
    new feature previously_contacted (pdays != -1)."""
    X = X[INPUT_COLS].copy()
    X["poutcome"] = X["poutcome"].replace("unknown", "not_contacted")
    X["previously_contacted"] = (X["pdays"] != -1).astype(int)
    for col in BINARY_COLS:
        X[col] = X[col].map({"no": 0, "yes": 1})
    return X


class IQRCapper(BaseEstimator, TransformerMixin):
    """Cap outliers with the IQR rule. Limits are learned on the training data only."""

    def __init__(self, columns=("balance", "campaign")):
        self.columns = columns

    def fit(self, X, y=None):
        self.limits_ = {}
        for col in self.columns:
            q1, q3 = X[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            self.limits_[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        return self

    def transform(self, X):
        X = X.copy()
        for col, (low, high) in self.limits_.items():
            X[col] = np.clip(X[col], low, high)
        return X
