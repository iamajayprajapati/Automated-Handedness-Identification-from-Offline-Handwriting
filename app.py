"""
Flask Web Application for Left-Hand vs Right-Hand Writer Identification
using ResNet-18 CNN (512-D) + Writer-Balanced SVM (RBF).
"""

import base64
import io
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request
import joblib
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_cnn_svm_writer_balanced.joblib"
TEST_DIR = BASE_DIR / "Dataset" / "test"

app = Flask(__name__)

# Load model bundle & ResNet-18 feature extractor once at startup
_bundle = joblib.load(MODEL_PATH)
_svm_model = _bundle["model"]
_threshold = float(_bundle["threshold"])

_cnn = resnet18(weights=ResNet18_Weights.DEFAULT)
_cnn.fc = torch.nn.Identity()
_cnn.eval()

_transform = transforms.Compose(
    [
        transforms.Resize((128, 256)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def _pil_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def run_inference(img: Image.Image) -> dict:
    rgb = img.convert("RGB")
    resized = rgb.resize((256, 128), Image.BILINEAR)
    tensor = _transform(rgb).unsqueeze(0)

    with torch.no_grad():
        emb = _cnn(tensor).numpy().astype(np.float32)

    prob_right = float(_svm_model.predict_proba(emb)[0, 1])
    prob_left = 1.0 - prob_right
    pred_label = "right_hand" if prob_right >= _threshold else "left_hand"

    return {
        "prediction": pred_label,
        "display_label": "Right-Handed Writer" if pred_label == "right_hand" else "Left-Handed Writer",
        "prob_right": round(prob_right, 4),
        "prob_left": round(prob_left, 4),
        "threshold": round(_threshold, 2),
        "orig_preview": _pil_to_data_uri(rgb),
        "resized_preview": _pil_to_data_uri(resized),
    }


def _list_sample_images() -> list[dict]:
    samples = []
    for lang in ("english", "hindi"):
        for hand in ("left_hand", "right_hand"):
            folder = TEST_DIR / lang / hand
            if not folder.exists():
                continue
            for p in sorted(folder.glob("*.jpg")):
                samples.append(
                    {
                        "rel_path": str(p.relative_to(BASE_DIR)).replace("\\", "/"),
                        "name": f"{lang.title()} · {hand.replace('_', ' ').title()} · {p.name}",
                        "true_label": hand,
                    }
                )
    return samples


@app.route("/", methods=["GET"])
def index():
    samples = _list_sample_images()
    return render_template(
        "index.html",
        samples=samples,
        threshold=round(_threshold, 2),
    )


@app.route("/predict", methods=["POST"])
def predict():
    if "file" in request.files and request.files["file"].filename:
        file_storage = request.files["file"]
        img = Image.open(file_storage.stream)
        res = run_inference(img)
        res["source"] = file_storage.filename
        res["true_label"] = None
        return jsonify(res)

    sample_rel = request.form.get("sample_path", "")
    if sample_rel:
        sample_path = (BASE_DIR / sample_rel).resolve()
        if not str(sample_path).startswith(str(TEST_DIR.resolve())) or not sample_path.exists():
            return jsonify({"error": "Invalid sample path."}), 400
        img = Image.open(sample_path)
        res = run_inference(img)
        res["source"] = sample_path.name
        res["true_label"] = sample_path.parent.name
        return jsonify(res)

    return jsonify({"error": "Please upload an image or select a sample."}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
