import os
import sys
import csv
import json
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import precision_score, recall_score, roc_auc_score, confusion_matrix

# Allow importing pure-Python tf_keras bundled in task2/_deps
TASK4_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TASK4_DIR)
TASK2_DIR = os.path.join(ROOT_DIR, "task2")
DEPS_DIR = os.path.join(TASK2_DIR, "_deps")
if os.path.isdir(DEPS_DIR) and DEPS_DIR not in sys.path:
    sys.path.insert(0, DEPS_DIR)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tf_keras as keras

IMG_SIZE = 224


def load_split(split_name, good_only=False):
    paths, labels, subtypes = [], [], []
    with open(os.path.join(TASK2_DIR, "splits.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != split_name:
                continue
            if good_only and int(row["label"]) != 0:
                continue
            paths.append(os.path.join(TASK2_DIR, row["rel_path"]))
            labels.append(int(row["label"]))
            subtypes.append(row["subtype"])
    imgs = [
        np.asarray(Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32)
        for p in paths
    ]
    return np.stack(imgs), np.array(labels, dtype=int), subtypes, paths


def extract_patch_features(backbone, X):
    # Frozen EfficientNetB0 outputs a (N, 7, 7, 1280) spatial feature grid
    fmap = backbone.predict(X, batch_size=32, verbose=0)
    norms = np.linalg.norm(fmap, axis=-1, keepdims=True) + 1e-8
    return fmap / norms


def score_images(nn_index, patch_map):
    # Compute distance of every 7x7 patch to its nearest normal training patch
    n, h, w, c = patch_map.shape
    dists, _ = nn_index.kneighbors(patch_map.reshape(-1, c))
    heatmaps = dists[:, 0].reshape(n, h, w)
    # Image anomaly score = max patch distance (catches small local defects)
    scores = heatmaps.max(axis=(1, 2))
    return scores, heatmaps


# 1. Load Task 2 splits: train on GOOD images only, calibrate on good val, test on same test set
X_train_good, _, _, _ = load_split("train", good_only=True)
X_val_good, _, _, _ = load_split("val", good_only=True)
X_test, y_test, test_subtypes, test_paths = load_split("test", good_only=False)
print(f"Train (good only): {len(X_train_good)} | Val (good only): {len(X_val_good)} | Test: {len(X_test)}")

# 2. Extract patch features with frozen pretrained EfficientNetB0 (no fine-tuning)
backbone = keras.applications.EfficientNetB0(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
backbone.trainable = False

train_patches = extract_patch_features(backbone, X_train_good).reshape(-1, 1280)
nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(train_patches)

# 3. Pick threshold using only good validation images (95th percentile -> ~5% false alarm budget)
val_scores, _ = score_images(nn, extract_patch_features(backbone, X_val_good))
threshold = float(np.percentile(val_scores, 95))

# 4. Evaluate on the exact same test set as Task 2
test_scores, test_heatmaps = score_images(nn, extract_patch_features(backbone, X_test))
test_preds = (test_scores >= threshold).astype(int)

precision = float(precision_score(y_test, test_preds, zero_division=0))
recall = float(recall_score(y_test, test_preds, zero_division=0))
auroc = float(roc_auc_score(y_test, test_scores))
tn, fp, fn, tp = confusion_matrix(y_test, test_preds, labels=[0, 1]).ravel()

print(f"\nThreshold (95th pct of good val): {threshold:.4f}")
print(f"Task 4 Test -> Precision: {precision:.3f} | Recall: {recall:.3f} | AUROC: {auroc:.3f} | CM [TN={tn}, FP={fp}, FN={fn}, TP={tp}]")

# Load Task 2 metrics for direct comparison
with open(os.path.join(TASK2_DIR, "metrics.json"), encoding="utf-8") as f:
    t2 = json.load(f)["test_metrics_chosen"]
print(f"Task 2 Test -> Precision: {t2['precision']:.3f} | Recall: {t2['recall']:.3f} | AUROC: {t2['roc_auc']:.3f}")

# 5. Bonus: Save anomaly heatmaps for 3 defective test images (distinct defect types)
defect_indices, seen_types = [], set()
for i, (y, st) in enumerate(zip(y_test, test_subtypes)):
    if y == 1 and st not in seen_types:
        defect_indices.append(i)
        seen_types.add(st)
    if len(defect_indices) == 3:
        break
fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
for col, idx in enumerate(defect_indices):
    img_uint8 = X_test[idx].astype(np.uint8)
    hmap = np.array(Image.fromarray(test_heatmaps[idx]).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))

    axes[0, col].imshow(img_uint8)
    axes[0, col].set_title(f"{test_subtypes[idx]} (score={test_scores[idx]:.2f})")
    axes[0, col].axis("off")

    axes[1, col].imshow(img_uint8)
    axes[1, col].imshow(hmap, cmap="jet", alpha=0.45)
    axes[1, col].set_title("Anomaly Heatmap")
    axes[1, col].axis("off")

plt.tight_layout()
plt.savefig(os.path.join(TASK4_DIR, "anomaly_heatmaps.png"), dpi=150)
plt.close(fig)

with open(os.path.join(TASK4_DIR, "results.json"), "w", encoding="utf-8") as f:
    json.dump({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "auroc": auroc,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }, f, indent=2)
