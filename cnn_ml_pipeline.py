"""
CNN feature extraction (ResNet-18, 512-D embeddings) + ML classification
for left_hand vs right_hand handwriting classification.
"""

from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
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
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
from xgboost import XGBClassifier


META_COLS = ["split", "language", "label", "writer_id", "filename", "filepath"]
LABEL_MAP = {"left_hand": 0, "right_hand": 1}


class HandwritingDataset(Dataset):
    def __init__(self, image_paths: list[Path], dataset_root: Path, transform) -> None:
        self.image_paths = image_paths
        self.dataset_root = dataset_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        rel = img_path.relative_to(self.dataset_root)
        parts = rel.parts
        meta = {
            "split": parts[0],
            "language": parts[1],
            "label": parts[2],
            "writer_id": img_path.name.split("_")[0],
            "filename": img_path.name,
            "filepath": str(rel).replace("\\", "/"),
        }
        img = Image.open(img_path).convert("RGB")
        tensor = self.transform(img)
        return tensor, meta


def extract_cnn_features(
    dataset_root: Path, batch_size: int = 64
) -> pd.DataFrame:
    image_paths = sorted(dataset_root.rglob("*.jpg"))
    print(f"Found {len(image_paths)} images for CNN feature extraction")

    transform = transforms.Compose(
        [
            transforms.Resize((128, 256)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    ds = HandwritingDataset(image_paths, dataset_root, transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model.eval()

    all_feats = []
    all_meta = []
    t0 = time.perf_counter()

    with torch.no_grad():
        for tensors, metas in loader:
            feats = model(tensors).cpu().numpy().astype(np.float32)
            all_feats.append(feats)
            for i in range(len(metas["filename"])):
                all_meta.append({k: metas[k][i] for k in META_COLS})

    elapsed = time.perf_counter() - t0
    feat_matrix = np.vstack(all_feats)
    print(f"Extracted ResNet-18 features {feat_matrix.shape} in {elapsed:.2f}s")

    feat_cols = [f"cnn_{i}" for i in range(feat_matrix.shape[1])]
    meta_df = pd.DataFrame(all_meta)
    feat_df = pd.DataFrame(feat_matrix, columns=feat_cols)
    return pd.concat([meta_df, feat_df], axis=1)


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


def main() -> None:
    dataset_root = Path("Dataset").resolve()
    features_dir = Path("features")
    results_dir = Path("results")
    models_dir = Path("models")
    features_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    full_df = extract_cnn_features(dataset_root, batch_size=64)
    feat_cols = [c for c in full_df.columns if c.startswith("cnn_")]

    for split_name, split_df in full_df.groupby("split"):
        split_df.to_csv(features_dir / f"cnn_features_{split_name}.csv", index=False)

    train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
    val_df = full_df[full_df["split"] == "val"].reset_index(drop=True)
    test_df = full_df[full_df["split"] == "test"].reset_index(drop=True)

    X_train = train_df[feat_cols].to_numpy(dtype=np.float32)
    y_train = train_df["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    X_val = val_df[feat_cols].to_numpy(dtype=np.float32)
    y_val = val_df["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    X_test = test_df[feat_cols].to_numpy(dtype=np.float32)
    y_test = test_df["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)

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

    summary_rows = []
    per_class_rows = []
    pred_df = test_df[META_COLS].copy()

    for name, model in models.items():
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
        joblib.dump(model, models_dir / f"cnn_{slug}.joblib")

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

        print(f"\n=== {name} (train: {train_time:.2f}s) ===")
        print(
            f"Val  -> Acc: {val_m['accuracy']:.4f} | Macro-F1: {val_m['macro_f1']:.4f} | AUC: {val_m['roc_auc']:.4f}"
        )
        print(
            f"Test -> Acc: {test_m['accuracy']:.4f} | Macro-F1: {test_m['macro_f1']:.4f} | AUC: {test_m['roc_auc']:.4f}"
        )
        print("Test Confusion Matrix:\n", confusion_matrix(y_test, test_m["y_pred"]))

    summary_df = pd.DataFrame(summary_rows).sort_values(by="test_acc", ascending=False)
    per_class_df = pd.DataFrame(per_class_rows)

    summary_df.to_csv(results_dir / "cnn_ml_results.csv", index=False)
    per_class_df.to_csv(results_dir / "cnn_per_class_metrics.csv", index=False)
    pred_df.to_csv(results_dir / "cnn_test_predictions.csv", index=False)

    print("\n=== CNN + ML Summary (sorted by Test Accuracy) ===")
    print(summary_df.to_string(index=False))
    print("\n=== CNN + ML Per-Class Metrics ===")
    print(per_class_df.to_string(index=False))


if __name__ == "__main__":
    main()
