"""Reproduce the Week 3 modelling results of Team 44.

This script re-implements the preprocessing and modelling steps described in
reports/week3_modelling.pdf (the original Week 3 notebook export), so the
results can be rerun from the raw dataset in one command:

    python src/reproduce_week3.py

It prints the test metrics and 5-fold cross-validation F1 for the three models
and the confusion matrix of the best model (Logistic Regression).
"""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA = Path(__file__).resolve().parent.parent / "data" / "bank-full.csv"
RANDOM_STATE = 42
NUM_COLS = ["age", "balance", "day", "campaign", "pdays", "previous"]
CAT_COLS = ["job", "marital", "education", "contact", "month", "poutcome"]


def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df = df[df["job"] != "unknown"].copy()                  # 288 rows removed
    df["poutcome"] = df["poutcome"].replace("unknown", "not_contacted")
    df = df.drop(columns=["duration"])                      # data leakage
    df["previously_contacted"] = (df["pdays"] != -1).astype(int)
    for col in ["default", "housing", "loan", "y"]:
        df[col] = df[col].map({"no": 0, "yes": 1})
    return pd.get_dummies(df, columns=CAT_COLS, drop_first=True, dtype=int)


def main() -> None:
    data = load_and_clean(DATA)
    X, y = data.drop(columns=["y"]), data["y"]
    print(f"Rows: {len(data):,}  Features: {X.shape[1]}  Share of 'yes': {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    X_train, X_test = X_train.copy(), X_test.copy()

    # IQR capping, limits computed on the training set only
    for col in ["balance", "campaign"]:
        q1, q3 = X_train[col].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        X_train[col] = X_train[col].clip(low, high)
        X_test[col] = X_test[col].clip(low, high)

    # Scaling, fitted on the training set only
    X_train[NUM_COLS] = X_train[NUM_COLS].astype(float)
    X_test[NUM_COLS] = X_test[NUM_COLS].astype(float)
    scaler = StandardScaler().fit(X_train[NUM_COLS])
    X_train[NUM_COLS] = scaler.transform(X_train[NUM_COLS])
    X_test[NUM_COLS] = scaler.transform(X_test[NUM_COLS])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree (max_depth=5)": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
    }

    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring="f1")
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "CV F1 mean": cv.mean(),
            "CV F1 std": cv.std(),
        })

    print("\nPrecision, Recall and F1 are for the 'yes' class (1).")
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    best = models["Logistic Regression"]
    cm = confusion_matrix(y_test, best.predict(X_test))
    print("\nLogistic Regression confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(cm, index=["actual 0", "actual 1"], columns=["pred 0", "pred 1"]))


if __name__ == "__main__":
    main()
