"""
Train and evaluate 5 traditional machine learning models on the extracted
handwriting features for left_hand vs right_hand classification.

Models:
  1. Logistic Regression
  2. Support Vector Machine (RBF)
  3. Random Forest
  4. XGBoost
  5. K-Nearest Neighbors (KNN)
"""

from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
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


def evaluate(model, X: np.ndarray, y: np.ndarray) -> dict:
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y, y_prob),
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

    print(
        f"Loaded splits: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}"
    )

    models = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, random_state=42)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss",
        ),
        "KNN (k=7)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=7, n_jobs=-1)),
            ]
        ),
    }

    rows = []
    pred_df = test_df[META_COLS].copy()

    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        val_metrics = evaluate(model, X_val, y_val)
        test_metrics = evaluate(model, X_test, y_test)

        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        joblib.dump(model, models_dir / f"{slug}.joblib")

        pred_df[f"pred_{slug}"] = np.where(test_metrics["y_pred"] == 1, "right_hand", "left_hand")
        pred_df[f"prob_right_{slug}"] = np.round(test_metrics["y_prob"], 4)

        rows.append(
            {
                "model": name,
                "train_time_s": round(train_time, 2),
                "val_acc": round(val_metrics["accuracy"], 4),
                "val_f1": round(val_metrics["f1"], 4),
                "val_auc": round(val_metrics["roc_auc"], 4),
                "test_acc": round(test_metrics["accuracy"], 4),
                "test_precision": round(test_metrics["precision"], 4),
                "test_recall": round(test_metrics["recall"], 4),
                "test_f1": round(test_metrics["f1"], 4),
                "test_auc": round(test_metrics["roc_auc"], 4),
            }
        )

        print(f"\n=== {name} (train: {train_time:.2f}s) ===")
        print(
            f"Val  -> Acc: {val_metrics['accuracy']:.4f} | F1: {val_metrics['f1']:.4f} | AUC: {val_metrics['roc_auc']:.4f}"
        )
        print(
            f"Test -> Acc: {test_metrics['accuracy']:.4f} | F1: {test_metrics['f1']:.4f} | AUC: {test_metrics['roc_auc']:.4f}"
        )
        print("Test Confusion Matrix:\n", confusion_matrix(y_test, test_metrics["y_pred"]))
        print(
            classification_report(
                y_test,
                test_metrics["y_pred"],
                target_names=["left_hand", "right_hand"],
                digits=4,
            )
        )

    results_df = pd.DataFrame(rows).sort_values(by="test_acc", ascending=False)
    results_path = results_dir / "ml_results.csv"
    results_df.to_csv(results_path, index=False)

    preds_path = results_dir / "test_predictions.csv"
    pred_df.to_csv(preds_path, index=False)

    print("\n=== Summary (sorted by Test Accuracy) ===")
    print(results_df.to_string(index=False))
    print(f"\nSaved {results_path} and {preds_path}")


if __name__ == "__main__":
    main()
