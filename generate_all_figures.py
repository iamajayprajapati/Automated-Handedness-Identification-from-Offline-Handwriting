"""
Generate publication-ready figures and graphs in results/plots/ covering:
  1. Dataset & Writer Distribution (sample counts vs unique writer counts)
  2. Visual Preprocessing Pipeline on a real sample image
  3. Full 3-Branch Architecture Comparison (Conventional ML, Deep Learning, Hybrid)
  4. 5-Fold Writer-Disjoint GroupKFold ROC Curves (Handcrafted vs CNN)
  5. Confusion Matrices (Overall, English, Hindi) for CNN ResNet-18 + SVM (RBF)
  6. Before vs After Writer-Balanced Mitigation (Precision, Recall, F1)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import median_filter
from skimage.filters import threshold_otsu
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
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


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 150,
    }
)


def fig1_dataset_distribution(hc_df: pd.DataFrame, plots_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: Image counts by split & label
    counts = (
        hc_df.groupby(["split", "label"])["filename"]
        .count()
        .unstack(fill_value=0)
        .reindex(["train", "val", "test"])
    )
    x = np.arange(len(counts))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, counts["left_hand"], w, label="left_hand", color="#4C72B0")
    b2 = axes[0].bar(x + w / 2, counts["right_hand"], w, label="right_hand", color="#DD8452")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Train", "Val", "Test"])
    axes[0].set_ylabel("Number of Images")
    axes[0].set_title("Image Counts by Split & Handedness")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 30, f"{int(h)}", ha="center", va="bottom", fontsize=8)

    # Right: Unique writers by language & label
    w_counts = (
        hc_df.groupby(["language", "label"])["writer_id"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(["english", "hindi"])
    )
    x2 = np.arange(len(w_counts))
    b3 = axes[1].bar(x2 - w / 2, w_counts["left_hand"], w, label="left_hand", color="#4C72B0")
    b4 = axes[1].bar(x2 + w / 2, w_counts["right_hand"], w, label="right_hand", color="#DD8452")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["English", "Hindi"])
    axes[1].set_ylabel("Unique Writers")
    axes[1].set_title("Unique Writers by Language & Handedness (10x Imbalance)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 2, f"{int(h)}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(plots_dir / "fig1_dataset_writer_distribution.png", dpi=150)
    plt.close()


def fig2_preprocessing_steps(dataset_root: Path, plots_dir: Path) -> None:
    sample_path = sorted(dataset_root.rglob("*.jpg"))[0]
    gray = np.asarray(Image.open(sample_path).convert("L"), dtype=np.uint8)
    denoised = median_filter(gray, size=3)
    thresh = threshold_otsu(denoised)
    fg = denoised < thresh
    ys, xs = np.where(fg)
    y0, y1 = max(0, int(ys.min()) - 2), min(denoised.shape[0], int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(denoised.shape[1], int(xs.max()) + 3)
    cropped = denoised[y0:y1, x0:x1]
    norm_img = np.asarray(
        Image.fromarray(cropped).resize((256, 128), Image.BILINEAR), dtype=np.float32
    ) / 255.0

    fig, axes = plt.subplots(5, 1, figsize=(10, 7.5))
    steps = [
        (gray, f"1. Original Grayscale ({gray.shape[0]}x{gray.shape[1]})"),
        (denoised, "2. Noise Removal (3x3 Median Filter)"),
        (fg.astype(np.uint8) * 255, f"3. Otsu Binarization (thresh={thresh:.0f})"),
        (cropped, f"4. Edge-to-Edge Cropping ({cropped.shape[0]}x{cropped.shape[1]})"),
        (norm_img, "5. Normalized Image (128x256, [0, 1])"),
    ]
    for ax, (img, title) in zip(axes, steps):
        ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(plots_dir / "fig2_preprocessing_pipeline.png", dpi=150)
    plt.close()


def fig3_architecture_comparison(results_dir: Path, plots_dir: Path) -> None:
    df = pd.read_csv(results_dir / "full_architecture_results.csv")
    fig, ax = plt.subplots(figsize=(11, 7))
    labels = [f"{r['branch']}: {r['model']}" for _, r in df.iterrows()]
    y = np.arange(len(labels))
    ax.barh(y - 0.18, df["val_acc"], height=0.35, label="Val Accuracy", color="#4C72B0")
    ax.barh(y + 0.18, df["test_acc"], height=0.35, label="Test Accuracy", color="#55A868")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("Accuracy")
    ax.set_title("3-Branch Architecture Comparison (Conventional ML, Deep Learning, Hybrid)")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / "fig3_architecture_comparison.png", dpi=150)
    plt.close()


def _get_groupcv_oofs(df: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    feat_cols = [c for c in df.columns if c not in META_COLS]
    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = df["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    groups = df["writer_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5)

    oofs = {}
    for m_name in make_models().keys():
        oof = np.zeros(len(df), dtype=np.float32)
        for tr_i, te_i in sgkf.split(X, y, groups):
            m = make_models()[m_name]
            w = compute_writer_weights(df.iloc[tr_i].reset_index(drop=True))
            fit_with_weights(m, X[tr_i], y[tr_i], w)
            oof[te_i] = m.predict_proba(X[te_i])[:, 1]
        oofs[m_name] = oof
    return y, oofs


def fig4_and_fig5_groupcv_plots(
    hc_df: pd.DataFrame, cnn_df: pd.DataFrame, plots_dir: Path
) -> None:
    y_hc, oofs_hc = _get_groupcv_oofs(hc_df)
    y_cnn, oofs_cnn = _get_groupcv_oofs(cnn_df)

    # Fig 4: Side-by-side ROC curves (Handcrafted vs CNN)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, title, y_true, oofs in [
        (axes[0], "5-Fold GroupKFold ROC — Handcrafted (397-D)", y_hc, oofs_hc),
        (axes[1], "5-Fold GroupKFold ROC — CNN ResNet-18 (512-D)", y_cnn, oofs_cnn),
    ]:
        for m_name, prob in oofs.items():
            fpr, tpr, _ = roc_curve(y_true, prob)
            auc_val = roc_auc_score(y_true, prob)
            ax.plot(fpr, tpr, lw=1.8, label=f"{m_name} (AUC = {auc_val:.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (0.500)")
        ax.set_title(title)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(plots_dir / "fig4_writer_balanced_roc_curves.png", dpi=150)
    plt.close()

    # Fig 5: Confusion matrices for best model (CNN ResNet-18 + SVM RBF)
    best_prob = oofs_cnn["SVM (RBF)"]
    best_t = find_best_threshold(y_cnn, best_prob)
    pred = (best_prob >= best_t).astype(int)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    subsets = [
        ("Overall (4,408)", np.ones(len(cnn_df), dtype=bool)),
        ("English (2,056)", (cnn_df["language"] == "english").to_numpy()),
        ("Hindi (2,352)", (cnn_df["language"] == "hindi").to_numpy()),
    ]
    for ax, (title, mask) in zip(axes, subsets):
        cm = confusion_matrix(y_cnn[mask], pred[mask])
        disp = ConfusionMatrixDisplay(cm, display_labels=["left_hand", "right_hand"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        acc = accuracy_score(y_cnn[mask], pred[mask])
        ax.set_title(f"{title}\nAcc = {acc:.3f} (t = {best_t:.2f})")

    plt.suptitle("CNN ResNet-18 + SVM (RBF) — 5-Fold Writer-Disjoint Confusion Matrices", y=1.02)
    plt.tight_layout()
    plt.savefig(plots_dir / "fig5_confusion_matrices_cnn_svm.png", dpi=150, bbox_inches="tight")
    plt.close()


def fig6_before_after_mitigation(results_dir: Path, plots_dir: Path) -> None:
    before = pd.read_csv(results_dir / "cnn_per_class_metrics.csv")
    before = before[before["split"] == "test"].set_index("model")
    after = pd.read_csv(results_dir / "mitigated_split_cnn_resnet18_512d.csv").set_index("model")

    models = ["SVM (RBF)", "Random Forest", "XGBoost", "Logistic Regression"]
    x = np.arange(len(models))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    # Left Recall
    b_lrec = [before.loc[m, "left_rec"] for m in models]
    a_lrec = [after.loc[m, "test_left_rec"] for m in models]
    axes[0].bar(x - w / 2, b_lrec, w, label="Before (Unweighted, t=0.50)", color="#C44E52")
    axes[0].bar(x + w / 2, a_lrec, w, label="After (Writer-Weighted + Tuned t)", color="#55A868")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=15, ha="right")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Left-Hand Recall")
    axes[0].set_title("Test Left-Hand Recall: Before vs After Mitigation (CNN 512-D)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    # Test Accuracy
    before_acc = pd.read_csv(results_dir / "cnn_ml_results.csv").set_index("model")
    b_acc = [before_acc.loc[m, "test_acc"] for m in models]
    a_acc = [after.loc[m, "test_acc"] for m in models]
    axes[1].bar(x - w / 2, b_acc, w, label="Before (Unweighted, t=0.50)", color="#C44E52")
    axes[1].bar(x + w / 2, a_acc, w, label="After (Writer-Weighted + Tuned t)", color="#55A868")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=15, ha="right")
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("Test Accuracy")
    axes[1].set_title("Test Overall Accuracy: Before vs After Mitigation (CNN 512-D)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(plots_dir / "fig6_before_after_mitigation.png", dpi=150)
    plt.close()


def main() -> None:
    dataset_root = Path("Dataset").resolve()
    features_dir = Path("features")
    results_dir = Path("results")
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    hc_df = load_feature_set("features", features_dir)
    cnn_df = load_feature_set("cnn_features", features_dir)

    print("Generating Fig 1: Dataset & Writer Distribution...")
    fig1_dataset_distribution(hc_df, plots_dir)

    print("Generating Fig 2: Visual Preprocessing Pipeline...")
    fig2_preprocessing_steps(dataset_root, plots_dir)

    print("Generating Fig 3: 3-Branch Architecture Comparison...")
    fig3_architecture_comparison(results_dir, plots_dir)

    print("Generating Fig 4 & Fig 5: 5-Fold GroupKFold ROC & Confusion Matrices...")
    fig4_and_fig5_groupcv_plots(hc_df, cnn_df, plots_dir)

    print("Generating Fig 6: Before vs After Mitigation...")
    fig6_before_after_mitigation(results_dir, plots_dir)

    print(f"All figures saved to {plots_dir}")


if __name__ == "__main__":
    main()
