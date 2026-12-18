"""Train the final model (Logistic Regression) and save it to model.joblib.

The steps are the same as in our Week 3 notebook: drop rows with unknown job,
drop duration (data leakage), 80/20 stratified split with random_state=42,
IQR capping and StandardScaler fitted on the training set, one-hot encoding
with drop_first=True. Everything is saved as one Pipeline, so the app can
pass raw inputs to the model.

    python train_model.py
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import CAT_COLS, INPUT_COLS, NUM_COLS, IQRCapper, prepare_features

ROOT = Path(__file__).resolve().parent
RANDOM_STATE = 42


def build_pipeline() -> Pipeline:
    encode = ColumnTransformer(
        [
            ("scale", StandardScaler(), NUM_COLS),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_COLS),
        ],
        remainder="passthrough",  # default, housing, loan, previously_contacted
    )
    return Pipeline([
        ("prepare", FunctionTransformer(prepare_features)),
        ("cap_outliers", IQRCapper(columns=("balance", "campaign"))),
        ("encode", encode),
        ("model", LogisticRegression(max_iter=1000)),
    ])


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "bank-full.csv", sep=";")
    df = df[df["job"] != "unknown"]
    X = df[INPUT_COLS]
    y = (df["y"] == "yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    pipe = build_pipeline().fit(X_train, y_train)
    pred = pipe.predict(X_test)
    cv = cross_val_score(build_pipeline(), X_train, y_train, cv=5, scoring="f1")

    print(f"Accuracy : {accuracy_score(y_test, pred):.4f}")
    print(f"Precision: {precision_score(y_test, pred):.4f}")
    print(f"Recall   : {recall_score(y_test, pred):.4f}")
    print(f"F1       : {f1_score(y_test, pred):.4f}")
    print(f"5-fold CV F1 (pipeline refitted in every fold): {cv.mean():.4f} ± {cv.std():.4f}")
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))

    joblib.dump(pipe, ROOT / "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()
