"""
Hybrid feature fusion (397-D handcrafted + 512-D ResNet-18 CNN = 909-D),
ensemble learning, and evaluation plots (model comparison, confusion matrices, ROC curves).
"""

from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


META_COLS = ["split", "language", "label", "writer_id", "filename", "filepath"]
LABEL_MAP = {"left_hand": 0, "right_hand": 1}


def load_hybrid_split(split: str, features_dir: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    hc_df = pd.read_csv(features_dir / f"features_{split}.csv")
    cnn_df = pd.read_csv(features_dir / f"cnn_features_{split}.csv")

    merged = pd.merge(
        hc_df,
        cnn_df,
        on=META_COLS,
        how="inner",
        validate="one_to_one",
    )
    feat_cols = [c for c in merged.columns if c not in META_COLS]
    X = merged[feat_cols].to_numpy(dtype=np.float32)
    y = merged["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    return X, y, merged[META_COLS]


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
    y_prob = model.predict_proba(X)[:, 1]
    p, r, f1, _ = precision_recall_fscore_support(
        y, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": accuracy_score(y, y_pred),
        "macro_f1": f1_score(y, y_pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y, y_prob),
        "left_prec": p[0],
        "left_rec": r[0],
        "left_f1": f1[0],
        "right_prec": p[1],
        "right_rec": r[1],
        "right_f1": f1[1],
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def make_plots(
    results_dir: Path,
    plots_dir: Path,
    hybrid_summary: pd.DataFrame,
    y_test: np.ndarray,
    test_probs: dict[str, np.ndarray],
    test_preds: dict[str, np.ndarray],
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Comparison bar chart across Handcrafted vs CNN vs Hybrid
    hc = pd.read_csv(results_dir / "ml_results.csv")[["model", "test_acc", "test_auc"]].assign(
        feature_set="Handcrafted (397-D)"
    )
    cnn = pd.read_csv(results_dir / "cnn_ml_results.csv")[["model", "test_acc", "test_auc"]].assign(
        feature_set="CNN ResNet-18 (512-D)"
    )
    hyb = hybrid_summary[
        hybrid_summary["model"].isin(hc["model"].unique())
    ][["model", "test_acc", "test_auc"]].assign(feature_set="Hybrid (909-D)")
    comp = pd.concat([hc, cnn, hyb], ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    models_order = ["Random Forest", "XGBoost", "KNN (k=7)", "Logistic Regression", "SVM (RBF)"]
    sets = ["Handcrafted (397-D)", "CNN ResNet-18 (512-D)", "Hybrid (909-D)"]
    x = np.arange(len(models_order))
    width = 0.25

    for i, s in enumerate(sets):
        sub = comp[comp["feature_set"] == s].set_index("model").reindex(models_order)
        axes[0].bar(x + (i - 1) * width, sub["test_acc"], width, label=s)
        axes[1].bar(x + (i - 1) * width, sub["test_auc"], width, label=s)

    axes[0].set_title("Test Accuracy by Feature Set")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models_order, rotation=20, ha="right")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].set_title("Test ROC-AUC by Feature Set")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models_order, rotation=20, ha="right")
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("ROC-AUC")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(plots_dir / "model_comparison.png", dpi=150)
    plt.close()

    # 2. ROC curves on Test set for Hybrid models + ensembles
    plt.figure(figsize=(8, 6))
    for name, prob in test_probs.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc_val = roc_auc_score(y_test, prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (0.500)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Test ROC Curves — Hybrid Features (909-D)")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / "roc_curves_hybrid.png", dpi=150)
    plt.close()

    # 3. Confusion matrices for top 3 Hybrid models
    top_models = hybrid_summary.head(3)["model"].tolist()
    fig, axes = plt.subplots(1, len(top_models), figsize=(4.5 * len(top_models), 4))
    if len(top_models) == 1:
        axes = [axes]
    for ax, name in zip(axes, top_models):
        cm = confusion_matrix(y_test, test_preds[name])
        disp = ConfusionMatrixDisplay(cm, display_labels=["left_hand", "right_hand"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        acc = accuracy_score(y_test, test_preds[name])
        ax.set_title(f"{name}\n(Test Acc={acc:.3f})")
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrices_hybrid.png", dpi=150)
    plt.close()


def main() -> None:
    features_dir = Path("features")
    results_dir = Path("results")
    models_dir = Path("models")
    plots_dir = results_dir / "plots"

    X_train, y_train, _ = load_hybrid_split("train", features_dir)
    X_val, y_val, _ = load_hybrid_split("val", features_dir)
    X_test, y_test, test_meta = load_hybrid_split("test", features_dir)
    print(f"Hybrid shapes: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

    models = dict(build_base_estimators())
    name_map = {
        "lr": "Logistic Regression",
        "svm": "SVM (RBF)",
        "rf": "Random Forest",
        "xgb": "XGBoost",
        "knn": "KNN (k=7)",
    }
    named_models = {name_map[k]: v for k, v in models.items()}
    named_models["Voting (Soft)"] = VotingClassifier(
        estimators=build_base_estimators(), voting="soft", n_jobs=-1
    )
    named_models["Stacking (LogReg)"] = StackingClassifier(
        estimators=build_base_estimators(),
        final_estimator=LogisticRegression(max_iter=1000, random_state=42),
        cv=5,
        n_jobs=-1,
    )

    summary_rows = []
    per_class_rows = []
    test_probs = {}
    test_preds = {}
    pred_df = test_meta.copy()

    for name, model in named_models.items():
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
            .replace("=", "")
        )
        joblib.dump(model, models_dir / f"hybrid_{slug}.joblib")

        test_probs[name] = test_m["y_prob"]
        test_preds[name] = test_m["y_pred"]
        pred_df[f"pred_{slug}"] = np.where(
            test_m["y_pred"] == 1, "right_hand", "left_hand"
        )
        pred_df[f"prob_right_{slug}"] = np.round(test_m["y_prob"], 4)

        summary_rows.append(
            {
                "model": name,
                "train_time_s": round(train_time, 2),
                "val_acc": round(val_m["accuracy"], 4),
                "val_macro_f1": round(val_m["macro_f1"], 4),
                "val_auc": round(val_m["roc_auc"], 4),
                "test_acc": round(test_m["accuracy"], 4),
                "test_macro_f1": round(test_m["macro_f1"], 4),
                "test_auc": round(test_m["roc_auc"], 4),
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

    summary_df = pd.DataFrame(summary_rows).sort_values(by="test_acc", ascending=False)
    per_class_df = pd.DataFrame(per_class_rows)

    summary_df.to_csv(results_dir / "hybrid_ml_results.csv", index=False)
    per_class_df.to_csv(results_dir / "hybrid_per_class_metrics.csv", index=False)
    pred_df.to_csv(results_dir / "hybrid_test_predictions.csv", index=False)

    make_plots(results_dir, plots_dir, summary_df, y_test, test_probs, test_preds)

    print("\n=== Hybrid (909-D) Summary (sorted by Test Accuracy) ===")
    print(summary_df.to_string(index=False))
    print("\n=== Hybrid (909-D) Test Per-Class Metrics ===")
    print(per_class_df[per_class_df["split"] == "test"].to_string(index=False))
    print(f"\nSaved plots to {plots_dir}")


if __name__ == "__main__":
    main()
