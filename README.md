# Handwriting Handedness Identification (Left-Handed vs Right-Handed)

Offline writer-independent handedness classification across **English** and **Hindi** handwriting using handcrafted geometric features, deep CNN embeddings (**ResNet-18**), and writer-balanced machine learning.

## Key Results (5-Fold Writer-Disjoint `StratifiedGroupKFold`, Zero Leakage)
| Setup | Feature Set | Model | Accuracy | ROC-AUC | Left Prec / Rec | Right Prec / Rec |
|---|---|---|---:|---:|---:|---:|
| **Combined (4,408)** | **CNN ResNet-18 (512-D)** | **SVM (RBF)** | **74.52%** | **0.8155** | 0.7949 / 0.6611 | 0.7099 / 0.8294 |
| Combined (4,408) | Contour-Hinge (144-D) | SVM (RBF) | 73.14% | 0.8128 | — | — |
| Combined (4,408) | All Handcrafted (397-D) | SVM (RBF) | 72.96% | 0.8097 | 0.7976 / 0.6152 | 0.6869 / 0.8439 |
| **Test Split (52)** | **CNN ResNet-18 (512-D)** | **SVM (RBF)** | **75.00%** | 0.7663 | 0.8421 / 0.6154 | 0.6970 / 0.8846 |

## Run Locally
```bash
pip install -r requirements.txt
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

## Deploy Live (Render / Railway)
1. Create a **New Web Service** on [Render](https://render.com) connected to this GitHub repository.
2. Build Command: `pip install -r requirements.txt`
3. Start Command: `gunicorn app:app --bind 0.0.0.0:$PORT --timeout 120`
