import os                                          # Build file paths between task4/ and task2/
import sys                                         # Let Python find task2/_deps for tf_keras
import csv                                         # Read Task 2's splits.csv file
import json                                        # Read Task 2's metrics and save Task 4's results
import numpy as np                                 # Math for normalizing features and finding max scores
from PIL import Image                              # Open and resize images
import matplotlib.pyplot as plt                    # Save the anomaly heatmap picture
from sklearn.neighbors import NearestNeighbors     # Finds the closest matching "good" patch for each test patch
from sklearn.metrics import precision_score, recall_score, roc_auc_score, confusion_matrix

TASK4_DIR = os.path.dirname(os.path.abspath(__file__))   # Folder where this script lives
ROOT_DIR = os.path.dirname(TASK4_DIR)                    # Main Tasks folder
TASK2_DIR = os.path.join(ROOT_DIR, "task2")              # Task 2 folder (we reuse its exact data and splits)
DEPS_DIR = os.path.join(TASK2_DIR, "_deps")
if os.path.isdir(DEPS_DIR) and DEPS_DIR not in sys.path:
    sys.path.insert(0, DEPS_DIR)                          # Add _deps so tf_keras imports cleanly

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"                 # Hide noisy TensorFlow messages
os.environ["TF_USE_LEGACY_KERAS"] = "1"                  # Use tf_keras matching Task 2
import tf_keras as keras                                 # Loads pretrained EfficientNetB0

IMG_SIZE = 224                                           # Same 224x224 size used in Task 2


def load_split(split_name, good_only=False):
    """Load images from Task 2's splits.csv (can filter to good images only)."""
    paths, labels, subtypes = [], [], []
    with open(os.path.join(TASK2_DIR, "splits.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != split_name:               # Keep only train, val, or test
                continue
            if good_only and int(row["label"]) != 0:     # Ignore defective images when building the "good" model
                continue
            paths.append(os.path.join(TASK2_DIR, row["rel_path"]))
            labels.append(int(row["label"]))
            subtypes.append(row["subtype"])
    imgs = [
        # Keep values 0..255 because EfficientNetB0 handles scaling inside the model
        np.asarray(Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32)
        for p in paths
    ]
    return np.stack(imgs), np.array(labels, dtype=int), subtypes, paths


def extract_patch_features(backbone, X):
    """Get a 7x7 grid of feature vectors for each image and scale each vector to length 1."""
    fmap = backbone.predict(X, batch_size=32, verbose=0)  # Output shape: (num_images, 7, 7, 1280)
    norms = np.linalg.norm(fmap, axis=-1, keepdims=True) + 1e-8  # Vector lengths (plus tiny number to avoid /0)
    return fmap / norms                                  # Scaling to length 1 makes comparing patches fair


def score_images(nn_index, patch_map):
    """Compare each test patch to the closest good patch; biggest mismatch = image anomaly score."""
    n, h, w, c = patch_map.shape
    dists, _ = nn_index.kneighbors(patch_map.reshape(-1, c))  # Distance from every patch to nearest good patch
    heatmaps = dists[:, 0].reshape(n, h, w)                   # 7x7 map showing where the image looks unusual
    scores = heatmaps.max(axis=(1, 2))                        # Max score catches even small local defects
    return scores, heatmaps


# 1. Load Task 2's splits: only GOOD images for train/val, full test set for fair comparison
X_train_good, _, _, _ = load_split("train", good_only=True)
X_val_good, _, _, _ = load_split("val", good_only=True)
X_test, y_test, test_subtypes, test_paths = load_split("test", good_only=False)
print(f"Train (good only): {len(X_train_good)} | Val (good only): {len(X_val_good)} | Test: {len(X_test)}")

# 2. Load frozen pretrained EfficientNetB0 (no training or fine-tuning!)
backbone = keras.applications.EfficientNetB0(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
backbone.trainable = False                               # Keep weights frozen

train_patches = extract_patch_features(backbone, X_train_good).reshape(-1, 1280)  # All 7,105 normal patches
nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(train_patches)       # Store normal patches for fast lookup

# 3. Pick cutoff using only good validation images (95th percentile allows ~5% false alarms)
val_scores, _ = score_images(nn, extract_patch_features(backbone, X_val_good))
threshold = float(np.percentile(val_scores, 95))

# 4. Score all test images and compare against Task 2
test_scores, test_heatmaps = score_images(nn, extract_patch_features(backbone, X_test))
test_preds = (test_scores >= threshold).astype(int)      # Predict defective if score >= threshold

precision = float(precision_score(y_test, test_preds, zero_division=0))
recall = float(recall_score(y_test, test_preds, zero_division=0))
auroc = float(roc_auc_score(y_test, test_scores))
tn, fp, fn, tp = confusion_matrix(y_test, test_preds, labels=[0, 1]).ravel()

print(f"\nThreshold (95th pct of good val): {threshold:.4f}")
print(f"Task 4 Test -> Precision: {precision:.3f} | Recall: {recall:.3f} | AUROC: {auroc:.3f} | CM [TN={tn}, FP={fp}, FN={fn}, TP={tp}]")

# Print Task 2's test numbers right below for easy comparison
with open(os.path.join(TASK2_DIR, "metrics.json"), encoding="utf-8") as f:
    t2 = json.load(f)["test_metrics_chosen"]
print(f"Task 2 Test -> Precision: {t2['precision']:.3f} | Recall: {t2['recall']:.3f} | AUROC: {t2['roc_auc']:.3f}")

# 5. Bonus: Draw anomaly heatmaps for 3 different types of defects
defect_indices, seen_types = [], set()
for i, (y, st) in enumerate(zip(y_test, test_subtypes)):
    if y == 1 and st not in seen_types:                  # Pick one image from each defect type (bent, color, flip)
        defect_indices.append(i)
        seen_types.add(st)
    if len(defect_indices) == 3:
        break

fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
for col, idx in enumerate(defect_indices):
    img_uint8 = X_test[idx].astype(np.uint8)
    # Stretch the 7x7 anomaly map up to 224x224 so it lays nicely over the photo
    hmap = np.array(Image.fromarray(test_heatmaps[idx]).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))

    axes[0, col].imshow(img_uint8)
    axes[0, col].set_title(f"{test_subtypes[idx]} (score={test_scores[idx]:.2f})")
    axes[0, col].axis("off")

    axes[1, col].imshow(img_uint8)
    axes[1, col].imshow(hmap, cmap="jet", alpha=0.45)    # Bright red shows where the defect is
    axes[1, col].set_title("Anomaly Heatmap")
    axes[1, col].axis("off")

plt.tight_layout()
plt.savefig(os.path.join(TASK4_DIR, "anomaly_heatmaps.png"), dpi=150)
plt.close(fig)

# Save Task 4 results to JSON
with open(os.path.join(TASK4_DIR, "results.json"), "w", encoding="utf-8") as f:
    json.dump({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "auroc": auroc,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }, f, indent=2)
