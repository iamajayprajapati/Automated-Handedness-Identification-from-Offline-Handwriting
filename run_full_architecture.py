"""
Full Handwriting Handedness Identification Pipeline (left_hand vs right_hand)
matching the 3-branch architecture:

1. Preprocessing:
   - Edge-to-Edge Cropping
   - Noise Removal (3x3 Median Filter)
   - Binarization (Otsu)
   - Normalization (128x256 resize + [0, 1] scaling)

2. Classification:
   A. Conventional Machine Learning (Handcrafted 397-D features):
      SVM, K-NN, Decision Tree, Random Forest, XGBoost, AdaBoost
   B. Deep Learning:
      5-Layer CNN (end-to-end), VGG16, ResNet34, ResNet50
   C. Hybrid Classification:
      Feature Extraction (Trained 5-Layer CNN, 128-D) ->
      Classifiers (SVM, K-NN, Decision Tree, Random Forest, XGBoost, AdaBoost) +
      Ensemble Methods (Soft Voting, Stacking)
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import median_filter
from skimage.filters import threshold_otsu
from sklearn.ensemble import (
    AdaBoostClassifier,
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
from sklearn.tree import DecisionTreeClassifier
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms
from torchvision.models import (
    ResNet34_Weights,
    ResNet50_Weights,
    VGG16_Weights,
    resnet34,
    resnet50,
    vgg16,
)
from xgboost import XGBClassifier

from extract_features import (
    extract_contour_features,
    extract_hog_features,
    extract_slant_histogram,
    extract_stroke_orientation,
    build_feature_names,
)


META_COLS = ["split", "language", "label", "writer_id", "filename", "filepath"]
LABEL_MAP = {"left_hand": 0, "right_hand": 1}
IMG_H, IMG_W = 128, 256


# ---------------------------------------------------------------------------
# 1. Preprocessing
# ---------------------------------------------------------------------------
def preprocess_image(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply:
      1) Noise Removal (3x3 median filter)
      2) Binarization (Otsu)
      3) Edge-to-Edge Cropping around foreground ink
      4) Normalization (resize to 128x256, [0, 1] float32)
    Returns (norm_gray_128x256, fg_mask_128x256).
    """
    denoised = median_filter(gray, size=3)
    if denoised.min() < denoised.max():
        thresh = threshold_otsu(denoised)
        fg = denoised < thresh
    else:
        fg = np.zeros_like(denoised, dtype=bool)

    ys, xs = np.where(fg)
    if len(ys) > 0:
        y0, y1 = max(0, int(ys.min()) - 2), min(denoised.shape[0], int(ys.max()) + 3)
        x0, x1 = max(0, int(xs.min()) - 2), min(denoised.shape[1], int(xs.max()) + 3)
        cropped_gray = denoised[y0:y1, x0:x1]
        cropped_fg = fg[y0:y1, x0:x1]
    else:
        cropped_gray = denoised
        cropped_fg = fg

    pil_gray = Image.fromarray(cropped_gray).resize((IMG_W, IMG_H), Image.BILINEAR)
    pil_fg = Image.fromarray((cropped_fg.astype(np.uint8) * 255)).resize(
        (IMG_W, IMG_H), Image.NEAREST
    )

    norm_gray = np.asarray(pil_gray, dtype=np.float32) / 255.0
    fg_mask = np.asarray(pil_fg, dtype=np.uint8) > 127
    return norm_gray, fg_mask


def _process_single_handcrafted(args: tuple[str, str]) -> dict:
    img_path_str, dataset_root_str = args
    img_path = Path(img_path_str)
    rel = img_path.relative_to(dataset_root_str)
    parts = rel.parts
    gray = np.asarray(Image.open(img_path).convert("L"), dtype=np.uint8)
    norm_gray, fg = preprocess_image(gray)
    gray_u8 = (norm_gray * 255.0).astype(np.uint8)

    slant = extract_slant_histogram(gray_u8, fg, bins=9)
    stroke_orient = extract_stroke_orientation(fg, bins=12)
    contour_dir, contour_hinge = extract_contour_features(fg, dir_bins=16, hinge_bins=12)
    hog_32x64, hog_64x64 = extract_hog_features(gray_u8)
    feats = np.concatenate(
        [slant, stroke_orient, contour_dir, contour_hinge, hog_32x64, hog_64x64]
    )
    return {
        "split": parts[0],
        "language": parts[1],
        "label": parts[2],
        "writer_id": img_path.name.split("_")[0],
        "filename": img_path.name,
        "filepath": str(rel).replace("\\", "/"),
        "features": feats,
    }


def build_ml_classifiers() -> dict[str, object]:
    """6 Conventional ML classifiers matching the architecture diagram."""
    return {
        "SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, random_state=42)),
            ]
        ),
        "K-NN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=7, n_jobs=-1)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=42),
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
        "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=42),
    }


def eval_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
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


# ---------------------------------------------------------------------------
# 2. Deep Learning Models
# ---------------------------------------------------------------------------
class FiveLayerCNN(nn.Module):
    """5-Layer CNN (5 Conv+BN+ReLU+Pool blocks) with 128-D embedding head."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Layer 1: (1, 128, 256) -> (16, 64, 128)
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Layer 2: -> (32, 32, 64)
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Layer 3: -> (64, 16, 32)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Layer 4: -> (128, 8, 16)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Layer 5: -> (128, 1, 1)
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.embed = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.embed(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.forward_features(x)
        return self.classifier(emb)


class PreprocessedImageDataset(Dataset):
    def __init__(self, paths: list[Path], labels: np.ndarray, rgb: bool = False) -> None:
        self.paths = paths
        self.labels = labels
        self.rgb = rgb
        self.norm_rgb = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        gray = np.asarray(Image.open(self.paths[idx]).convert("L"), dtype=np.uint8)
        norm_gray, _ = preprocess_image(gray)
        t = torch.from_numpy(norm_gray).unsqueeze(0)  # (1, 128, 256)
        if self.rgb:
            t = self.norm_rgb(t.repeat(3, 1, 1))
        return t, int(self.labels[idx])


def train_five_layer_cnn(
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    epochs: int = 10,
    batch_size: int = 64,
) -> tuple[FiveLayerCNN, dict, dict, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    torch.manual_seed(42)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = FiveLayerCNN(num_classes=2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    best_auc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

        val_probs, val_y = _predict_torch(model, val_loader)
        val_auc = roc_auc_score(val_y, val_probs)
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"  [5-Layer CNN] Epoch {epoch}/{epochs} | Val AUC: {val_auc:.4f}")

    model.load_state_dict(best_state)
    model.eval()

    val_probs, val_y = _predict_torch(model, val_loader)
    test_probs, test_y = _predict_torch(model, test_loader)
    val_m = eval_predictions(val_y, (val_probs >= 0.5).astype(int), val_probs)
    test_m = eval_predictions(test_y, (test_probs >= 0.5).astype(int), test_probs)

    # Extract 128-D embeddings for Hybrid branch
    train_eval_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
    X_tr = _extract_5cnn_emb(model, train_eval_loader)
    X_va = _extract_5cnn_emb(model, val_loader)
    X_te = _extract_5cnn_emb(model, test_loader)
    return model, val_m, test_m, (X_tr, X_va, X_te)


@torch.no_grad()
def _predict_torch(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, ys = [], []
    for xb, yb in loader:
        p = torch.softmax(model(xb), dim=1)[:, 1].numpy()
        probs.append(p)
        ys.append(yb.numpy())
    return np.concatenate(probs), np.concatenate(ys)


@torch.no_grad()
def _extract_5cnn_emb(model: FiveLayerCNN, loader: DataLoader) -> np.ndarray:
    model.eval()
    embs = []
    for xb, _ in loader:
        embs.append(model.forward_features(xb).numpy().astype(np.float32))
    return np.vstack(embs)


def train_backbone_dl(
    name: str,
    backbone_fn,
    weights,
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
) -> tuple[dict, dict]:
    """Extract frozen pretrained backbone features and train an MLP classification head."""
    t0 = time.perf_counter()
    net = backbone_fn(weights=weights)
    if name == "VGG16":
        in_dim = net.classifier[0].in_features
        net.classifier = nn.Identity()
    else:
        in_dim = net.fc.in_features
        net.fc = nn.Identity()
    net.eval()

    def _get_feats(ds: Dataset) -> tuple[np.ndarray, np.ndarray]:
        loader = DataLoader(ds, batch_size=64, shuffle=False)
        xs, ys = [], []
        with torch.no_grad():
            for xb, yb in loader:
                xs.append(net(xb).numpy().astype(np.float32))
                ys.append(yb.numpy())
        return np.vstack(xs), np.concatenate(ys)

    X_tr, y_tr = _get_feats(train_ds)
    X_va, y_va = _get_feats(val_ds)
    X_te, y_te = _get_feats(test_ds)

    torch.manual_seed(42)
    head = nn.Sequential(
        nn.Linear(in_dim, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, 2),
    )
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=128,
        shuffle=True,
    )

    best_auc = -1.0
    best_state = None
    for _ in range(25):
        head.train()
        for xb, yb in tr_loader:
            opt.zero_grad()
            loss = crit(head(xb), yb)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            vp = torch.softmax(head(torch.from_numpy(X_va)), dim=1)[:, 1].numpy()
            auc = roc_auc_score(y_va, vp)
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        val_probs = torch.softmax(head(torch.from_numpy(X_va)), dim=1)[:, 1].numpy()
        test_probs = torch.softmax(head(torch.from_numpy(X_te)), dim=1)[:, 1].numpy()

    elapsed = time.perf_counter() - t0
    print(f"  [{name}] Done in {elapsed:.1f}s")
    return (
        eval_predictions(y_va, (val_probs >= 0.5).astype(int), val_probs),
        eval_predictions(y_te, (test_probs >= 0.5).astype(int), test_probs),
    )


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    dataset_root = Path("Dataset").resolve()
    results_dir = Path("results")
    plots_dir = results_dir / "plots"
    models_dir = Path("models")
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    all_paths = sorted(dataset_root.rglob("*.jpg"))
    print(f"Total images: {len(all_paths)}")

    all_rows = []

    # -----------------------------------------------------------------------
    # Branch A: Preprocessing + Handcrafted Features + Conventional ML
    # -----------------------------------------------------------------------
    print("\n--- Branch A: Preprocessing + Conventional ML ---")
    t0 = time.perf_counter()
    tasks = [(str(p), str(dataset_root)) for p in all_paths]
    with ProcessPoolExecutor(max_workers=8) as ex:
        hc_results = list(ex.map(_process_single_handcrafted, tasks, chunksize=32))
    print(f"Preprocessed & extracted handcrafted features in {time.perf_counter() - t0:.2f}s")

    hc_meta = pd.DataFrame([{k: r[k] for k in META_COLS} for r in hc_results])
    hc_feats = np.vstack([r["features"] for r in hc_results])

    def _split_idx(s: str) -> np.ndarray:
        return (hc_meta["split"] == s).to_numpy()

    tr_idx, va_idx, te_idx = _split_idx("train"), _split_idx("val"), _split_idx("test")
    y_all = hc_meta["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    y_tr, y_va, y_te = y_all[tr_idx], y_all[va_idx], y_all[te_idx]

    for name, clf in build_ml_classifiers().items():
        clf.fit(hc_feats[tr_idx], y_tr)
        val_m = eval_predictions(y_va, clf.predict(hc_feats[va_idx]), clf.predict_proba(hc_feats[va_idx])[:, 1])
        test_m = eval_predictions(y_te, clf.predict(hc_feats[te_idx]), clf.predict_proba(hc_feats[te_idx])[:, 1])
        all_rows.append({"branch": "Conventional ML", "model": name, **{f"val_{k}": round(v, 4) for k, v in val_m.items()}, **{f"test_{k}": round(v, 4) for k, v in test_m.items()}})

    # -----------------------------------------------------------------------
    # Branch B: Deep Learning (5-Layer CNN, VGG16, ResNet34, ResNet50)
    # -----------------------------------------------------------------------
    print("\n--- Branch B: Deep Learning ---")
    tr_paths = [all_paths[i] for i in np.where(tr_idx)[0]]
    va_paths = [all_paths[i] for i in np.where(va_idx)[0]]
    te_paths = [all_paths[i] for i in np.where(te_idx)[0]]

    ds_tr_gray = PreprocessedImageDataset(tr_paths, y_tr, rgb=False)
    ds_va_gray = PreprocessedImageDataset(va_paths, y_va, rgb=False)
    ds_te_gray = PreprocessedImageDataset(te_paths, y_te, rgb=False)

    cnn5, val_m, test_m, (X5_tr, X5_va, X5_te) = train_five_layer_cnn(
        ds_tr_gray, ds_va_gray, ds_te_gray, epochs=10, batch_size=64
    )
    torch.save(cnn5.state_dict(), models_dir / "five_layer_cnn.pt")
    all_rows.append({"branch": "Deep Learning", "model": "5-Layer CNN", **{f"val_{k}": round(v, 4) for k, v in val_m.items()}, **{f"test_{k}": round(v, 4) for k, v in test_m.items()}})

    ds_tr_rgb = PreprocessedImageDataset(tr_paths, y_tr, rgb=True)
    ds_va_rgb = PreprocessedImageDataset(va_paths, y_va, rgb=True)
    ds_te_rgb = PreprocessedImageDataset(te_paths, y_te, rgb=True)

    for dl_name, fn, w in [
        ("VGG16", vgg16, VGG16_Weights.DEFAULT),
        ("ResNet34", resnet34, ResNet34_Weights.DEFAULT),
        ("ResNet50", resnet50, ResNet50_Weights.DEFAULT),
    ]:
        val_m, test_m = train_backbone_dl(dl_name, fn, w, ds_tr_rgb, ds_va_rgb, ds_te_rgb)
        all_rows.append({"branch": "Deep Learning", "model": dl_name, **{f"val_{k}": round(v, 4) for k, v in val_m.items()}, **{f"test_{k}": round(v, 4) for k, v in test_m.items()}})

    # -----------------------------------------------------------------------
    # Branch C: Hybrid Classification (5-Layer CNN Features -> 6 ML + Ensembles)
    # -----------------------------------------------------------------------
    print("\n--- Branch C: Hybrid Classification (5-Layer CNN -> ML + Ensembles) ---")
    for name, clf in build_ml_classifiers().items():
        clf.fit(X5_tr, y_tr)
        val_m = eval_predictions(y_va, clf.predict(X5_va), clf.predict_proba(X5_va)[:, 1])
        test_m = eval_predictions(y_te, clf.predict(X5_te), clf.predict_proba(X5_te)[:, 1])
        all_rows.append({"branch": "Hybrid (5-CNN + ML)", "model": name, **{f"val_{k}": round(v, 4) for k, v in val_m.items()}, **{f"test_{k}": round(v, 4) for k, v in test_m.items()}})

    base_ests = [(k.lower().replace(" ", "_").replace("-", ""), v) for k, v in build_ml_classifiers().items()]
    ensembles = {
        "Ensemble (Soft Voting)": VotingClassifier(estimators=base_ests, voting="soft", n_jobs=-1),
        "Ensemble (Stacking LogReg)": StackingClassifier(
            estimators=base_ests,
            final_estimator=LogisticRegression(max_iter=1000, random_state=42),
            cv=5,
            n_jobs=-1,
        ),
    }
    for name, ens in ensembles.items():
        ens.fit(X5_tr, y_tr)
        val_m = eval_predictions(y_va, ens.predict(X5_va), ens.predict_proba(X5_va)[:, 1])
        test_m = eval_predictions(y_te, ens.predict(X5_te), ens.predict_proba(X5_te)[:, 1])
        all_rows.append({"branch": "Hybrid (Ensemble)", "model": name, **{f"val_{k}": round(v, 4) for k, v in val_m.items()}, **{f"test_{k}": round(v, 4) for k, v in test_m.items()}})

    summary_df = pd.DataFrame(all_rows)
    out_csv = results_dir / "full_architecture_results.csv"
    summary_df.to_csv(out_csv, index=False)

    print("\n=== Full Architecture Results ===")
    print(summary_df[["branch", "model", "val_acc", "val_auc", "test_acc", "test_macro_f1", "test_auc"]].to_string(index=False))

    # Plot unified comparison
    plt.figure(figsize=(12, 6))
    labels = [f"{r['branch']}: {r['model']}" for _, r in summary_df.iterrows()]
    y_pos = np.arange(len(labels))
    plt.barh(y_pos - 0.18, summary_df["test_acc"], height=0.35, label="Test Accuracy")
    plt.barh(y_pos + 0.18, summary_df["test_auc"], height=0.35, label="Test ROC-AUC")
    plt.yticks(y_pos, labels, fontsize=8)
    plt.xlim(0, 1.0)
    plt.xlabel("Score")
    plt.title("Full Architecture Comparison (Conventional ML vs Deep Learning vs Hybrid)")
    plt.legend()
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / "full_architecture_comparison.png", dpi=150)
    plt.close()
    print(f"\nSaved {out_csv} and {plots_dir / 'full_architecture_comparison.png'}")


if __name__ == "__main__":
    main()
