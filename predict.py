"""
Test / Inference script using the best writer-balanced model
(ResNet-18 CNN 512-D embeddings + SVM RBF with writer-balanced weighting).

Usage:
  python predict.py                          # Evaluates on Dataset/test
  python predict.py --image path/to/img.jpg  # Predicts a single image
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from writer_balanced_eval import (
    LABEL_MAP,
    META_COLS,
    compute_writer_weights,
    find_best_threshold,
)


MODEL_PATH = Path("models/best_cnn_svm_writer_balanced.joblib")
DEFAULT_THRESHOLD = 0.68


def train_and_save_best_model() -> tuple[object, float]:
    features_dir = Path("features")
    tr_df = pd.read_csv(features_dir / "cnn_features_train.csv")
    va_df = pd.read_csv(features_dir / "cnn_features_val.csv")
    feat_cols = [c for c in tr_df.columns if c not in META_COLS]

    X_tr = tr_df[feat_cols].to_numpy(dtype=np.float32)
    y_tr = tr_df["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    w_tr = compute_writer_weights(tr_df)

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, random_state=42)),
        ]
    )
    model.fit(X_tr, y_tr, clf__sample_weight=w_tr)

    X_va = va_df[feat_cols].to_numpy(dtype=np.float32)
    y_va = va_df["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)
    p_va = model.predict_proba(X_va)[:, 1]
    val_t = find_best_threshold(y_va, p_va)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": val_t}, MODEL_PATH)
    return model, val_t


def predict_single_image(image_path: Path, model, threshold: float) -> tuple[str, float]:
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
    cnn = resnet18(weights=ResNet18_Weights.DEFAULT)
    cnn.fc = torch.nn.Identity()
    cnn.eval()

    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        emb = cnn(tensor).numpy().astype(np.float32)

    prob_right = float(model.predict_proba(emb)[0, 1])
    pred_label = "right_hand" if prob_right >= threshold else "left_hand"
    return pred_label, prob_right


def main() -> None:
    parser = argparse.ArgumentParser(description="Test handedness classifier.")
    parser.add_argument("--image", type=str, default="", help="Optional single image path.")
    args = parser.parse_args()

    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        model, threshold = bundle["model"], bundle["threshold"]
    else:
        model, threshold = train_and_save_best_model()

    if args.image:
        img_path = Path(args.image)
        pred_label, prob_right = predict_single_image(img_path, model, threshold)
        conf = prob_right if pred_label == "right_hand" else (1.0 - prob_right)
        print(f"Image: {img_path}")
        print(f"Prediction: {pred_label} (P(right_hand)={prob_right:.4f}, confidence={conf:.4f}, threshold={threshold:.2f})")
        return

    te_df = pd.read_csv("features/cnn_features_test.csv")
    feat_cols = [c for c in te_df.columns if c not in META_COLS]
    X_te = te_df[feat_cols].to_numpy(dtype=np.float32)
    y_te = te_df["label"].map(LABEL_MAP).to_numpy(dtype=np.int64)

    p_te = model.predict_proba(X_te)[:, 1]
    y_pred = (p_te >= threshold).astype(int)

    te_out = te_df[META_COLS].copy()
    te_out["pred_label"] = np.where(y_pred == 1, "right_hand", "left_hand")
    te_out["prob_right_hand"] = np.round(p_te, 4)
    te_out["correct"] = te_out["label"] == te_out["pred_label"]
    te_out.to_csv("results/final_test_predictions.csv", index=False)

    print(f"=== Test Set Evaluation (threshold={threshold:.2f}, n={len(te_df)}) ===")
    print(f"Test Accuracy: {accuracy_score(y_te, y_pred):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_te, y_pred))
    print(
        classification_report(
            y_te, y_pred, target_names=["left_hand", "right_hand"], digits=4
        )
    )
    print("Saved per-image test predictions to results/final_test_predictions.csv")


if __name__ == "__main__":
    main()
