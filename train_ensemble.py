"""
Train and evaluate ensemble learning models combining the 5 base classifiers
(Logistic Regression, SVM-RBF, Random Forest, XGBoost, KNN).

Ensembles:
  1. Hard Voting Classifier
  2. Soft Voting Classifier
  3. Stacking Classifier (Logistic Regression meta-learner, 5-fold CV)
  4. Stacking Classifier (Random Forest meta-learner, 5-fold CV)
"""

from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


META_COLS = ["split", "language", "label", "writer_id", "filename", "filepath"]
LABEL_MAP = {"left_hand": 0, "right_hand": 1}


def load_split(path: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c not in META_COLS]
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    return X, y, df


def build_base_estimators() -> list[tuple[str, object]]:
    return [
        (
            "lr",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
                ]
            ),
        ),
        (
            "svm",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", SVC(kernel="rbf", probability=True, random_state=42)),
                ]
            ),
        ),
        (
            "rf",
            RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        ),
        (
            "xgb",
            XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                eval_metric="logloss",
            ),
        ),
        (
            "knn",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier(n_neighbors=7, n_jobs=-1)),
                ]
            ),
        ),
    ]


def evaluate_model(model, X: np.ndarray, y: np.ndarray) -> dict:
    y_pred = model.predict(X)
    has_proba = hasattr(model, "predict_proba")
    y_prob = model.predict_proba(X)[:, 1] if has_proba else None

    p, r, f1, _ = precision_recall_fscore_support(
        y, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": accuracy_score(y, y_pred),
        "macro_f1": f1_score(y, y_pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y, y_prob) if y_prob is not None else np.nan,
        "left_prec": p[0],
        "left_rec": r[0],
        "left_f1": f1[0],
        "right_prec": p[1],
        "right_rec": r[1],
        "right_f1": f1[1],
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def main() -> None:
    features_dir = Path("features")
    results_dir = Path("results")
    models_dir = Path("models")
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train, _ = load_split(features_dir / "features_train.csv")
    X_val, y_val, _ = load_split(features_dir / "features_val.csv")
    X_test, y_test, test_df = load_split(features_dir / "features_test.csv")

    ensembles = {
        "Voting (Hard)": VotingClassifier(
            estimators=build_base_estimators(),
            voting="hard",
            n_jobs=-1,
        ),
        "Voting (Soft)": VotingClassifier(
            estimators=build_base_estimators(),
            voting="soft",
            n_jobs=-1,
        ),
        "Stacking (LogReg)": StackingClassifier(
            estimators=build_base_estimators(),
            final_estimator=LogisticRegression(max_iter=1000, random_state=42),
            cv=5,
            n_jobs=-1,
        ),
        "Stacking (RandomForest)": StackingClassifier(
            estimators=build_base_estimators(),
            final_estimator=RandomForestClassifier(
                n_estimators=200, max_depth=5, random_state=42, n_jobs=-1
            ),
            cv=5,
            n_jobs=-1,
        ),
    }

    summary_rows = []
    per_class_rows = []
    pred_df = test_df[META_COLS].copy()

    for name, model in ensembles.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        val_m = evaluate_model(model, X_val, y_val)
        test_m = evaluate_model(model, X_test, y_test)

        slug = (
            name.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
        )
        joblib.dump(model, models_dir / f"ensemble_{slug}.joblib")

        pred_df[f"pred_{slug}"] = np.where(
            test_m["y_pred"] == 1, "right_hand", "left_hand"
        )
        if test_m["y_prob"] is not None:
            pred_df[f"prob_right_{slug}"] = np.round(test_m["y_prob"], 4)

        summary_rows.append(
            {
                "model": name,
                "train_time_s": round(train_time, 2),
                "val_acc": round(val_m["accuracy"], 4),
                "val_macro_f1": round(val_m["macro_f1"], 4),
                "val_auc": round(val_m["roc_auc"], 4) if not np.isnan(val_m["roc_auc"]) else np.nan,
                "test_acc": round(test_m["accuracy"], 4),
                "test_macro_f1": round(test_m["macro_f1"], 4),
                "test_auc": round(test_m["roc_auc"], 4) if not np.isnan(test_m["roc_auc"]) else np.nan,
            }
        )

        for split_name, m in [("val", val_m), ("test", test_m)]:
            per_class_rows.append(
                {
                    "split": split_name,
                    "model": name,
                    "left_prec": round(m["left_prec"], 4),
                    "left_rec": round(m["left_rec"], 4),
                    "left_f1": round(m["left_f1"], 4),
                    "right_prec": round(m["right_prec"], 4),
                    "right_rec": round(m["right_rec"], 4),
                    "right_f1": round(m["right_f1"], 4),
                }
            )

        print(f"\n=== {name} (train: {train_time:.2f}s) ===")
        print(
            f"Val  -> Acc: {val_m['accuracy']:.4f} | Macro-F1: {val_m['macro_f1']:.4f} | AUC: {val_m['roc_auc']:.4f}"
        )
        print(
            f"Test -> Acc: {test_m['accuracy']:.4f} | Macro-F1: {test_m['macro_f1']:.4f} | AUC: {test_m['roc_auc']:.4f}"
        )
        print("Test Confusion Matrix:\n", confusion_matrix(y_test, test_m["y_pred"]))

    summary_df = pd.DataFrame(summary_rows)
    per_class_df = pd.DataFrame(per_class_rows)

    summary_df.to_csv(results_dir / "ensemble_results.csv", index=False)
    per_class_df.to_csv(results_dir / "ensemble_per_class_metrics.csv", index=False)
    pred_df.to_csv(results_dir / "ensemble_test_predictions.csv", index=False)

    print("\n=== Ensemble Summary ===")
    print(summary_df.to_string(index=False))
    print("\n=== Ensemble Per-Class Metrics ===")
    print(per_class_df.to_string(index=False))


if __name__ == "__main__":
    main()
