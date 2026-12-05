"""
Train and evaluate English-only and Hindi-only models separately
(with writer-balanced weighting and 5-fold writer-disjoint StratifiedGroupKFold)
on both CNN ResNet-18 (512-D) and Handcrafted (397-D) features.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from writer_balanced_eval import (
    LABEL_MAP,
    META_COLS,
    compute_writer_weights,
    find_best_threshold,
    fit_with_weights,
    load_feature_set,
    make_models,
)


def evaluate_language(
    lang: str,
    feat_name: str,
    df: pd.DataFrame,
) -> tuple[list[dict], list[dict]]:
    sub = df[df["language"] == lang].reset_index(drop=True)
    feat_cols = [c for c in sub.columns if c not in META_COLS]

    # 1. Original Train / Val / Test split
    tr_df = sub[sub["split"] == "train"].reset_index(drop=True)
    va_df = sub[sub["split"] == "val"].reset_index(drop=True)
    te_df = sub[sub["split"] == "test"].reset_index(drop=True)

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
        p_va = model.predict_proba(X_va)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        t = find_best_threshold(y_va, p_va)

        pr, rc, f1, _ = precision_recall_fscore_support(
            y_te, (p_te >= t).astype(int), labels=[0, 1], zero_division=0
        )
        split_rows.append(
            {
                "language": lang,
                "feature_set": feat_name,
                "model": m_name,
                "t": round(t, 2),
                "val_acc": round(accuracy_score(y_va, p_va >= t), 4),
                "test_acc": round(accuracy_score(y_te, p_te >= t), 4),
                "test_auc": round(roc_auc_score(y_te, p_te), 4),
                "left_prec": round(pr[0], 4),
                "left_rec": round(rc[0], 4),
                "right_prec": round(pr[1], 4),
                "right_rec": round(rc[1], 4),
            }
        )

    # 2. 5-Fold Writer-Disjoint StratifiedGroupKFold
    X_all = sub[feat_cols].to_numpy(dtype=np.float32)
    y_all = sub["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    groups = sub["writer_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5)

    cv_rows = []
    for m_name in make_models().keys():
        oof = np.zeros(len(sub), dtype=np.float32)
        for tr_i, te_i in sgkf.split(X_all, y_all, groups):
            m = make_models()[m_name]
            w = compute_writer_weights(sub.iloc[tr_i].reset_index(drop=True))
            fit_with_weights(m, X_all[tr_i], y_all[tr_i], w)
            oof[te_i] = m.predict_proba(X_all[te_i])[:, 1]

        t = find_best_threshold(y_all, oof)
        pred = (oof >= t).astype(int)
        pr, rc, f1, _ = precision_recall_fscore_support(
            y_all, pred, labels=[0, 1], zero_division=0
        )
        cv_rows.append(
            {
                "language": lang,
                "feature_set": feat_name,
                "model": m_name,
                "oof_auc": round(roc_auc_score(y_all, oof), 4),
                "acc@0.5": round(accuracy_score(y_all, oof >= 0.5), 4),
                "best_t": round(t, 2),
                "acc@best_t": round(accuracy_score(y_all, pred), 4),
                "macro_f1": round(f1_score(y_all, pred, average="macro", zero_division=0), 4),
                "left_prec": round(pr[0], 4),
                "left_rec": round(rc[0], 4),
                "right_prec": round(pr[1], 4),
                "right_rec": round(rc[1], 4),
            }
        )

    return split_rows, cv_rows


def main() -> None:
    features_dir = Path("features")
    results_dir = Path("results")

    hc_df = load_feature_set("features", features_dir)
    cnn_df = load_feature_set("cnn_features", features_dir)

    all_split, all_cv = [], []
    for lang in ("english", "hindi"):
        for feat_name, df in [("CNN ResNet18 512D", cnn_df), ("Handcrafted 397D", hc_df)]:
            s_rows, c_rows = evaluate_language(lang, feat_name, df)
            all_split.extend(s_rows)
            all_cv.extend(c_rows)

    split_df = pd.DataFrame(all_split)
    cv_df = pd.DataFrame(all_cv)

    split_df.to_csv(results_dir / "lang_separate_split.csv", index=False)
    cv_df.to_csv(results_dir / "lang_separate_groupcv.csv", index=False)

    print("=== Separate Language: 5-Fold Writer-Disjoint GroupKFold ===")
    print(cv_df.to_string(index=False))
    print("\n=== Separate Language: Train / Val / Test Split ===")
    print(split_df.to_string(index=False))


if __name__ == "__main__":
    main()
