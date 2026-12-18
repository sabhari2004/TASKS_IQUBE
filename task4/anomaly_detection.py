import os                                          # Build paths relative to task4/ and task2/
import sys                                         # Add task2/_deps so pure-Python tf_keras can be imported
import csv                                         # Read Task 2's splits.csv without extra dependencies
import json                                        # Load Task 2 metrics for comparison & save Task 4 results
import numpy as np                                 # Normalize feature vectors and compute anomaly scores
from PIL import Image                              # Load and resize images to 224x224
import matplotlib.pyplot as plt                    # Plot original defects + anomaly heatmaps
from sklearn.neighbors import NearestNeighbors     # Fast 1-NN search over normal patch embeddings
from sklearn.metrics import precision_score, recall_score, roc_auc_score, confusion_matrix

TASK4_DIR = os.path.dirname(os.path.abspath(__file__))   # Folder containing anomaly_detection.py
ROOT_DIR = os.path.dirname(TASK4_DIR)                    # Repository root (c:\...\Tasks)
TASK2_DIR = os.path.join(ROOT_DIR, "task2")              # Reuse exact splits & data from Task 2
DEPS_DIR = os.path.join(TASK2_DIR, "_deps")
if os.path.isdir(DEPS_DIR) and DEPS_DIR not in sys.path:
    sys.path.insert(0, DEPS_DIR)                          # Ensure tf_keras imports cleanly

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"                 # Suppress TensorFlow INFO logs
os.environ["TF_USE_LEGACY_KERAS"] = "1"                  # Use tf_keras matching Task 2
import tf_keras as keras                                 # Load frozen ImageNet EfficientNetB0 backbone

IMG_SIZE = 224                                           # Same input size as Task 2 for fair comparison


def load_split(split_name, good_only=False):
    """Load images and labels from Task 2's splits.csv (optionally keeping only good parts)."""
    paths, labels, subtypes = [], [], []
    with open(os.path.join(TASK2_DIR, "splits.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != split_name:               # Filter to requested split (train/val/test)
                continue
            if good_only and int(row["label"]) != 0:     # Skip defective images during good-only training/calibration
                continue
            paths.append(os.path.join(TASK2_DIR, row["rel_path"]))
            labels.append(int(row["label"]))
            subtypes.append(row["subtype"])
    imgs = [
        # Keep float32 in 0..255 because EfficientNetB0 rescales internally
        np.asarray(Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32)
        for p in paths
    ]
    return np.stack(imgs), np.array(labels, dtype=int), subtypes, paths


def extract_patch_features(backbone, X):
    """Run frozen EfficientNetB0 and L2-normalize each 7x7 spatial patch vector."""
    fmap = backbone.predict(X, batch_size=32, verbose=0)  # Shape: (N, 7, 7, 1280) -> 49 spatial patches per image
    norms = np.linalg.norm(fmap, axis=-1, keepdims=True) + 1e-8  # Avoid divide-by-zero
    return fmap / norms                                  # Unit-length vectors make Euclidean distance match cosine


def score_images(nn_index, patch_map):
    """Score each image by how far its most unusual patch is from normal training patches."""
    n, h, w, c = patch_map.shape
    dists, _ = nn_index.kneighbors(patch_map.reshape(-1, c))  # Distance to 1 nearest good patch in memory bank
    heatmaps = dists[:, 0].reshape(n, h, w)                   # Reshape back to (N, 7, 7) spatial anomaly map
    scores = heatmaps.max(axis=(1, 2))                        # Max patch distance catches small local defects
    return scores, heatmaps


# 1. Load Task 2 splits: train on GOOD images only, calibrate on good val, evaluate on exact same test set
X_train_good, _, _, _ = load_split("train", good_only=True)
X_val_good, _, _, _ = load_split("val", good_only=True)
X_test, y_test, test_subtypes, test_paths = load_split("test", good_only=False)
print(f"Train (good only): {len(X_train_good)} | Val (good only): {len(X_val_good)} | Test: {len(X_test)}")

# 2. Build frozen ImageNet EfficientNetB0 backbone (no fine-tuning, zero defective examples seen)
backbone = keras.applications.EfficientNetB0(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
backbone.trainable = False                               # Keep pretrained weights completely frozen

train_patches = extract_patch_features(backbone, X_train_good).reshape(-1, 1280)  # 145 * 49 = 7,105 normal patches
nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(train_patches)       # Index normal patch memory bank

# 3. Pick threshold from normal validation images only (95th percentile allows ~5% false alarms)
val_scores, _ = score_images(nn, extract_patch_features(backbone, X_val_good))
threshold = float(np.percentile(val_scores, 95))

# 4. Score the held-out test set and compare directly against Task 2
test_scores, test_heatmaps = score_images(nn, extract_patch_features(backbone, X_test))
test_preds = (test_scores >= threshold).astype(int)      # Flag image as defective if max patch distance >= threshold

precision = float(precision_score(y_test, test_preds, zero_division=0))
recall = float(recall_score(y_test, test_preds, zero_division=0))
auroc = float(roc_auc_score(y_test, test_scores))
tn, fp, fn, tp = confusion_matrix(y_test, test_preds, labels=[0, 1]).ravel()

print(f"\nThreshold (95th pct of good val): {threshold:.4f}")
print(f"Task 4 Test -> Precision: {precision:.3f} | Recall: {recall:.3f} | AUROC: {auroc:.3f} | CM [TN={tn}, FP={fp}, FN={fn}, TP={tp}]")

# Print Task 2 test results side by side for quick comparison
with open(os.path.join(TASK2_DIR, "metrics.json"), encoding="utf-8") as f:
    t2 = json.load(f)["test_metrics_chosen"]
print(f"Task 2 Test -> Precision: {t2['precision']:.3f} | Recall: {t2['recall']:.3f} | AUROC: {t2['roc_auc']:.3f}")

# 5. Bonus: Visualize anomaly heatmaps for 3 distinct defective test images (bent, color, flip)
defect_indices, seen_types = [], set()
for i, (y, st) in enumerate(zip(y_test, test_subtypes)):
    if y == 1 and st not in seen_types:                  # Pick first example of each unseen defect subtype
        defect_indices.append(i)
        seen_types.add(st)
    if len(defect_indices) == 3:
        break

fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
for col, idx in enumerate(defect_indices):
    img_uint8 = X_test[idx].astype(np.uint8)
    # Upsample 7x7 patch anomaly map smoothly to 224x224 so it overlays the part cleanly
    hmap = np.array(Image.fromarray(test_heatmaps[idx]).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))

    axes[0, col].imshow(img_uint8)
    axes[0, col].set_title(f"{test_subtypes[idx]} (score={test_scores[idx]:.2f})")
    axes[0, col].axis("off")

    axes[1, col].imshow(img_uint8)
    axes[1, col].imshow(hmap, cmap="jet", alpha=0.45)    # Red regions indicate highest distance from normal patches
    axes[1, col].set_title("Anomaly Heatmap")
    axes[1, col].axis("off")

plt.tight_layout()
plt.savefig(os.path.join(TASK4_DIR, "anomaly_heatmaps.png"), dpi=150)
plt.close(fig)

# Save Task 4 metrics to JSON
with open(os.path.join(TASK4_DIR, "results.json"), "w", encoding="utf-8") as f:
    json.dump({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "auroc": auroc,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }, f, indent=2)
