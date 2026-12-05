"""
Apply writer-balanced mitigation techniques to fix low left_hand recall:
  1. Writer-balanced sample weighting: weight = 1 / n_samples_per_writer (class-balanced)
  2. Validation-tuned decision threshold (maximizing Val Macro-F1)
  3. 5-Fold StratifiedGroupKFold (grouped by writer_id) across all 4,408 images

Evaluated on both ResNet-18 CNN (512-D) and Handcrafted (397-D) features.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


META_COLS = ["split", "language", "label", "writer_id", "filename", "filepath"]
LABEL_MAP = {"left_hand": 0, "right_hand": 1}


def compute_writer_weights(df: pd.DataFrame) -> np.ndarray:
    """Each unique (writer_id, label) gets equal total weight; classes sum equally."""
    counts = df.groupby(["writer_id", "label"])["filename"].transform("count").to_numpy()
    w = 1.0 / counts.astype(np.float64)
    y = df["label"].map(LABEL_MAP).to_numpy()
    for cls in (0, 1):
        mask = y == cls
        if np.any(mask):
            w[mask] = w[mask] / w[mask].sum() * (len(y) / 2.0)
    return w


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_score = 0.5, -1.0
    for t in np.linspace(0.20, 0.85, 66):
        pred = (y_prob >= t).astype(int)
        score = f1_score(y_true, pred, average="macro", zero_division=0)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return best_t


def calc_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "acc": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "auc": roc_auc_score(y_true, y_prob),
        "left_prec": p[0],
        "left_rec": r[0],
        "left_f1": f1[0],
        "right_prec": p[1],
        "right_rec": r[1],
        "right_f1": f1[1],
    }


def make_models() -> dict[str, object]:
    return {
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
    }


def fit_with_weights(model, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
    if isinstance(model, Pipeline):
        model.fit(X, y, clf__sample_weight=w)
    else:
        model.fit(X, y, sample_weight=w)


def load_feature_set(prefix: str, features_dir: Path) -> pd.DataFrame:
    dfs = [
        pd.read_csv(features_dir / f"{prefix}_{s}.csv")
        for s in ("train", "val", "test")
    ]
    return pd.concat(dfs, ignore_index=True)


def run_split_and_cv(name: str, df: pd.DataFrame, results_dir: Path) -> None:
    feat_cols = [c for c in df.columns if c not in META_COLS]
    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)

    X_tr = tr_df[feat_cols].to_numpy(dtype=np.float32)
    y_tr = tr_df["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    w_tr = compute_writer_weights(tr_df)

    X_va = va_df[feat_cols].to_numpy(dtype=np.float32)
    y_va = va_df["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    X_te = te_df[feat_cols].to_numpy(dtype=np.float32)
    y_te = te_df["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)

    split_rows = []
    for m_name, model in make_models().items():
        fit_with_weights(model, X_tr, y_tr, w_tr)
        val_prob = model.predict_proba(X_va)[:, 1]
        test_prob = model.predict_proba(X_te)[:, 1]

        best_t = find_best_threshold(y_va, val_prob)
        val_m = calc_metrics(y_va, val_prob, best_t)
        test_m = calc_metrics(y_te, test_prob, best_t)

        split_rows.append(
            {
                "feature_set": name,
                "model": m_name,
                "tuned_thresh": round(best_t, 3),
                "val_acc": round(val_m["acc"], 4),
                "val_left_rec": round(val_m["left_rec"], 4),
                "val_right_rec": round(val_m["right_rec"], 4),
                "val_auc": round(val_m["auc"], 4),
                "test_acc": round(test_m["acc"], 4),
                "test_macro_f1": round(test_m["macro_f1"], 4),
                "test_left_prec": round(test_m["left_prec"], 4),
                "test_left_rec": round(test_m["left_rec"], 4),
                "test_right_prec": round(test_m["right_prec"], 4),
                "test_right_rec": round(test_m["right_rec"], 4),
                "test_auc": round(test_m["auc"], 4),
            }
        )

    split_out = pd.DataFrame(split_rows)
    print(f"\n=== {name}: Writer-Weighted + Val-Tuned Threshold (Val/Test) ===")
    print(split_out.to_string(index=False))

    # 5-Fold StratifiedGroupKFold (writer-disjoint across all 4,408 images)
    X_all = df[feat_cols].to_numpy(dtype=np.float32)
    y_all = df["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    groups = df["writer_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5)

    cv_rows = []
    for m_name, _ in make_models().items():
        oof_probs = np.zeros(len(df), dtype=np.float32)
        fold_ts = []
        for tr_i, te_i in sgkf.split(X_all, y_all, groups):
            m = make_models()[m_name]
            w_fold = compute_writer_weights(df.iloc[tr_i].reset_index(drop=True))
            fit_with_weights(m, X_all[tr_i], y_all[tr_i], w_fold)
            oof_probs[te_i] = m.predict_proba(X_all[te_i])[:, 1]
            # Tune threshold on training OOF or use 0.5 since writer weights already balance priors
            fold_ts.append(0.5)

        m_50 = calc_metrics(y_all, oof_probs, 0.50)
        best_oof_t = find_best_threshold(y_all, oof_probs)
        m_tuned = calc_metrics(y_all, oof_probs, best_oof_t)

        cv_rows.append(
            {
                "feature_set": name,
                "model": m_name,
                "oof_auc": round(m_50["auc"], 4),
                "acc@0.5": round(m_50["acc"], 4),
                "left_rec@0.5": round(m_50["left_rec"], 4),
                "right_rec@0.5": round(m_50["right_rec"], 4),
                "best_t": round(best_oof_t, 3),
                "acc@best_t": round(m_tuned["acc"], 4),
                "macro_f1@best_t": round(m_tuned["macro_f1"], 4),
                "left_prec@best_t": round(m_tuned["left_prec"], 4),
                "left_rec@best_t": round(m_tuned["left_rec"], 4),
                "right_prec@best_t": round(m_tuned["right_prec"], 4),
                "right_rec@best_t": round(m_tuned["right_rec"], 4),
            }
        )

    cv_out = pd.DataFrame(cv_rows)
    print(f"\n=== {name}: 5-Fold Writer-Disjoint GroupKFold (4,408 images) ===")
    print(cv_out.to_string(index=False))

    slug = name.lower().replace(" ", "_").replace("-", "_")
    split_out.to_csv(results_dir / f"mitigated_split_{slug}.csv", index=False)
    cv_out.to_csv(results_dir / f"mitigated_groupcv_{slug}.csv", index=False)


def main() -> None:
    features_dir = Path("features")
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    hc_df = load_feature_set("features", features_dir)
    cnn_df = load_feature_set("cnn_features", features_dir)

    run_split_and_cv("Handcrafted 397D", hc_df, results_dir)
    run_split_and_cv("CNN ResNet18 512D", cnn_df, results_dir)


if __name__ == "__main__":
    main()
