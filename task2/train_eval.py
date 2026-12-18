import os                                          # For file paths and environment variables
import sys                                         # To add local pure-Python tf_keras folder to import path
import csv                                         # Built-in CSV reader/writer (avoids extra dependencies)
import json                                        # To save evaluation metrics and threshold for Task 3/4
import random                                      # To fix Python's RNG seed for reproducibility
import numpy as np                                 # For array stacking and threshold sweep math
from PIL import Image                              # To load and resize images
import matplotlib.pyplot as plt                    # To plot training curves, threshold trade-off, and confusion matrix

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # Folder where train_eval.py lives
DEPS_DIR = os.path.join(SCRIPT_DIR, "_deps")              # Local folder containing pure-Python tf_keras
if os.path.isdir(DEPS_DIR) and DEPS_DIR not in sys.path:
    sys.path.insert(0, DEPS_DIR)                          # Prepend so tf_keras imports cleanly without optree._C

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"                  # Hide noisy TensorFlow INFO/WARNING C++ logs
os.environ["TF_USE_LEGACY_KERAS"] = "1"                   # Use tf_keras (Keras 2) compatible with this environment
import tensorflow as tf                                   # TensorFlow runtime for data pipeline & training
import tf_keras as keras                                  # Keras API for EfficientNetB0 and training loops
from tf_keras import layers                               # Neural network & augmentation layers
from sklearn.metrics import (                             # Standard classification & ranking metrics
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    ConfusionMatrixDisplay,
)

SPLITS_CSV = os.path.join(SCRIPT_DIR, "splits.csv")                            # Leak-free split manifest from prepare_data.py
MODEL_KERAS_PATH = os.path.join(SCRIPT_DIR, "efficientnet_b0_metal_nut.h5")    # Full trained model saved for Task 3
WEIGHTS_PATH = os.path.join(SCRIPT_DIR, "efficientnet_b0_metal_nut.weights.h5")  # Checkpoint weights during training

IMG_SIZE = 224                                            # Standard EfficientNet-B0 input resolution
BATCH_SIZE = 16                                           # Small batch size works well on ~200 training images
SEED = 42                                                 # Fixed random seed for reproducible runs


def set_seed(seed=SEED):
    """Fix seeds across Python, NumPy, and TensorFlow for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_split_rows(csv_path):
    """Read splits.csv and verify that train, val, and test have zero overlapping image paths."""
    rows = {"train": [], "val": [], "test": []}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["label"] = int(row["label"])              # Convert "0"/"1" string to integer
            rows[row["split"]].append(row)

    # Safety check: guarantee zero data leakage between splits
    train_paths = {r["rel_path"] for r in rows["train"]}
    val_paths = {r["rel_path"] for r in rows["val"]}
    test_paths = {r["rel_path"] for r in rows["test"]}
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)
    return rows


def load_images_and_labels(row_list):
    """Load images as float32 arrays in [0, 255] because EfficientNetB0 rescales internally."""
    imgs = []
    labels = []
    for r in row_list:
        p = os.path.join(SCRIPT_DIR, r["rel_path"])
        with Image.open(p) as im:
            im = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            imgs.append(np.asarray(im, dtype=np.float32))  # Keep 0..255 range (no /255.0!) for EfficientNetB0
        labels.append(r["label"])
    return np.stack(imgs), np.array(labels, dtype=np.float32)


def build_train_dataset(X_train, y_train):
    """
    Create a shuffled, augmented tf.data pipeline for training only.
    Why these augmentations:
      - Flips & 180-deg rotation: top-down metal nuts look valid at any angle.
      - Mild brightness/contrast only: avoids hue/saturation jitter since 'color' is a defect class.
      - No aggressive random cropping: avoids cutting off 'bent' edges near the border.
    """
    augmentation = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.5, fill_mode="nearest"),
        layers.RandomBrightness(factor=0.1, value_range=(0.0, 255.0)),
        layers.RandomContrast(factor=0.1),
    ], name="train_augmentation")

    ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    ds = ds.shuffle(len(X_train), seed=SEED, reshuffle_each_iteration=True)  # Shuffle order every epoch
    ds = ds.batch(BATCH_SIZE)
    ds = ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)                   # Overlap CPU preprocessing with model steps


def build_model():
    """Attach a binary classifier head on top of ImageNet-pretrained EfficientNet-B0."""
    base_model = keras.applications.EfficientNetB0(
        weights="imagenet",                               # Start from rich visual features instead of random weights
        include_top=False,                                # Drop 1000-class ImageNet head; keep convolutional backbone
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base_model.trainable = False                          # Stage 1 keeps backbone frozen so random head doesn't wreck it

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    x = base_model(inputs, training=False)                # Run backbone in inference mode (keeps ImageNet BatchNorm stats)
    x = layers.GlobalAveragePooling2D()(x)                # Average 7x7 feature map into a single 1280-dim vector
    x = layers.Dropout(0.3)(x)                            # Regularization to reduce overfitting on 201 train images
    outputs = layers.Dense(1, activation="sigmoid", name="defect_prob")(x)  # Output probability in [0, 1]

    model = keras.Model(inputs, outputs, name="efficientnet_b0_metal_nut")
    return model, base_model


def select_threshold_on_val(val_probs, val_labels):
    """
    Tune the classification threshold on the validation set (never the test set!).
    Maximizes F2-score, which weights Recall 2x more than Precision because a missed
    defect (False Negative) is much costlier than a false alarm (False Positive).
    """
    thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
    records = []
    for t in thresholds:
        preds = (val_probs >= t).astype(int)
        prec = precision_score(val_labels, preds, zero_division=0)
        rec = recall_score(val_labels, preds, zero_division=0)
        f1 = f1_score(val_labels, preds, zero_division=0)
        f2 = fbeta_score(val_labels, preds, beta=2.0, zero_division=0)
        records.append({"threshold": float(t), "precision": prec, "recall": rec, "f1": f1, "f2": f2})

    best_f2 = max(r["f2"] for r in records)
    tied = [r for r in records if r["f2"] >= best_f2 - 1e-9]
    below_half = [r for r in tied if r["threshold"] < 0.50]
    # Among tied top-F2 thresholds, pick a conservative one below 0.50 to favor defect recall
    chosen = below_half[-1]["threshold"] if below_half else tied[0]["threshold"]
    return float(chosen), records


def compute_metrics(y_true, probs, threshold):
    """Compute precision, recall, F1, F2, AUCs, and confusion matrix counts at a threshold."""
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "f2": float(fbeta_score(y_true, preds, beta=2.0, zero_division=0)),
        "accuracy": float((y_true == preds).mean()),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def save_plots(history_all, stage1_epochs, thr_records, chosen_thr, test_labels, test_probs):
    """Save training curves and threshold/confusion-matrix evaluation plots."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history_all["loss"]) + 1)

    ax1.plot(epochs, history_all["loss"], marker="o", label="Train Loss")
    ax1.plot(epochs, history_all["val_loss"], marker="s", label="Val Loss")
    ax1.axvline(stage1_epochs + 0.5, color="gray", linestyle="--", label="Unfreeze Top Layers")
    ax1.set(title="Training & Validation Loss", xlabel="Epoch", ylabel="Binary Cross-Entropy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history_all["val_pr_auc"], marker="o", color="tab:green", label="Val PR-AUC")
    ax2.plot(epochs, history_all["val_auc"], marker="s", color="tab:purple", label="Val ROC-AUC")
    ax2.axvline(stage1_epochs + 0.5, color="gray", linestyle="--", label="Unfreeze Top Layers")
    ax2.set(title="Validation AUC over Epochs", xlabel="Epoch", ylabel="Score", ylim=(0.5, 1.02))
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "training_history.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    thrs = [r["threshold"] for r in thr_records]
    precs = [r["precision"] for r in thr_records]
    recs = [r["recall"] for r in thr_records]
    f2s = [r["f2"] for r in thr_records]

    axes[0].plot(thrs, precs, label="Precision", color="tab:blue")
    axes[0].plot(thrs, recs, label="Recall", color="tab:red")
    axes[0].plot(thrs, f2s, label="F2 Score", color="tab:green", linestyle="--")
    axes[0].axvline(chosen_thr, color="black", linestyle=":", linewidth=2, label=f"Chosen ({chosen_thr:.2f})")
    axes[0].set(title="Validation Threshold Trade-off", xlabel="Decision Threshold", ylabel="Score", ylim=(0, 1.05))
    axes[0].legend(loc="lower left", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    for ax, thr, title in [
        (axes[1], 0.50, "Test Confusion Matrix (Default t=0.50)"),
        (axes[2], chosen_thr, f"Test Confusion Matrix (Chosen t={chosen_thr:.2f})"),
    ]:
        preds = (test_probs >= thr).astype(int)
        cm = confusion_matrix(test_labels, preds, labels=[0, 1])
        disp = ConfusionMatrixDisplay(cm, display_labels=["Good (0)", "Defective (1)"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(title)

    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, "evaluation_plots.png"), dpi=150)
    plt.close(fig)


def main():
    set_seed(SEED)                                        # Ensure deterministic split loading and initialization
    rows = load_split_rows(SPLITS_CSV)                    # Load train/val/test rows with zero leakage
    X_train, y_train = load_images_and_labels(rows["train"])
    X_val, y_val = load_images_and_labels(rows["val"])
    X_test, y_test = load_images_and_labels(rows["test"])

    n_good = int((y_train == 0).sum())
    n_def = int((y_train == 1).sum())
    # Upweight defective samples (~2.59x) so class imbalance does not bias model toward "good"
    class_weight = {0: 1.0, 1: n_good / n_def}
    print(f"Train samples: {len(y_train)} (good={n_good}, defective={n_def}, pos_weight={n_good/n_def:.2f})")
    print(f"Val samples:   {len(y_val)} | Test samples: {len(y_test)}")

    train_ds = build_train_dataset(X_train, y_train)
    model, base_model = build_model()

    # Stage 1: Train only the new classifier head while EfficientNet-B0 backbone stays frozen
    stage1_epochs = 8
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(curve="ROC", name="auc"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    print("\n--- Stage 1: Training Classifier Head (Frozen Backbone) ---")
    h1 = model.fit(
        train_ds,
        validation_data=(X_val, y_val),
        epochs=stage1_epochs,
        class_weight=class_weight,
        verbose=2,
    )

    # Stage 2: Unfreeze top 40 layers to adapt high-level features to metal_nut defects
    base_model.trainable = True
    for layer in base_model.layers[:-40]:
        layer.trainable = False                           # Keep early edge/texture layers frozen
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False                       # Keep BN frozen so small batch size doesn't destabilize stats

    stage2_epochs = 20
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=2e-4),  # Smaller LR prevents overwriting ImageNet features
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(curve="ROC", name="auc"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    checkpoint_cb = keras.callbacks.ModelCheckpoint(
        WEIGHTS_PATH,
        monitor="val_loss",                               # Save model with best calibrated validation loss
        mode="min",
        save_best_only=True,
        save_weights_only=True,
        verbose=1,
    )
    lr_cb = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",                               # Halve LR when validation loss plateaus
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1,
    )
    early_stop_cb = keras.callbacks.EarlyStopping(
        monitor="val_loss",                               # Stop early if no improvement for 7 epochs
        mode="min",
        patience=7,
        restore_best_weights=True,
    )

    print("\n--- Stage 2: Fine-Tuning Top EfficientNet-B0 Layers ---")
    h2 = model.fit(
        train_ds,
        validation_data=(X_val, y_val),
        epochs=stage2_epochs,
        class_weight=class_weight,
        callbacks=[checkpoint_cb, lr_cb, early_stop_cb],
        verbose=2,
    )

    # Load best checkpoint weights and export full .h5 model for Task 3
    if os.path.exists(WEIGHTS_PATH):
        model.load_weights(WEIGHTS_PATH)
    model.save(MODEL_KERAS_PATH)
    model.save_weights(WEIGHTS_PATH)

    history_all = {
        k: h1.history[k] + h2.history[k]
        for k in ["loss", "val_loss", "val_auc", "val_pr_auc"]
    }

    # Select decision threshold on validation set
    val_probs = model.predict(X_val, batch_size=32, verbose=0).ravel()
    val_labels_int = y_val.astype(int)
    chosen_thr, thr_records = select_threshold_on_val(val_probs, val_labels_int)
    val_metrics_default = compute_metrics(val_labels_int, val_probs, 0.50)
    val_metrics_chosen = compute_metrics(val_labels_int, val_probs, chosen_thr)

    # Final unbiased evaluation on held-out test set
    test_probs = model.predict(X_test, batch_size=32, verbose=0).ravel()
    test_labels_int = y_test.astype(int)
    test_metrics_default = compute_metrics(test_labels_int, test_probs, 0.50)
    test_metrics_chosen = compute_metrics(test_labels_int, test_probs, chosen_thr)

    print("\n=== Validation Set Threshold Selection ===")
    print(f"Chosen threshold (max F2 on val): {chosen_thr:.2f}")
    print(f"Val @ 0.50 -> Precision: {val_metrics_default['precision']:.3f}, Recall: {val_metrics_default['recall']:.3f}, F2: {val_metrics_default['f2']:.3f}")
    print(f"Val @ {chosen_thr:.2f} -> Precision: {val_metrics_chosen['precision']:.3f}, Recall: {val_metrics_chosen['recall']:.3f}, F2: {val_metrics_chosen['f2']:.3f}")

    print("\n=== Test Set Results ===")
    for name, m in [("Default (0.50)", test_metrics_default), (f"Chosen ({chosen_thr:.2f})", test_metrics_chosen)]:
        cm = m["confusion_matrix"]
        print(
            f"{name:15s} | Precision: {m['precision']:.3f} | Recall: {m['recall']:.3f} | "
            f"F1: {m['f1']:.3f} | F2: {m['f2']:.3f} | Acc: {m['accuracy']:.3f} | "
            f"ROC-AUC: {m['roc_auc']:.3f} | PR-AUC: {m['pr_auc']:.3f} | "
            f"CM [TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}]"
        )

    print("\nTest Breakdown by Subtype (Chosen Threshold):")
    by_subtype = {}
    for r, prob in zip(rows["test"], test_probs):
        st = r["subtype"]
        by_subtype.setdefault(st, []).append((r["label"], float(prob)))

    subtype_summary = {}
    for st in sorted(by_subtype):
        items = by_subtype[st]
        correct = sum(1 for lbl, p in items if (p >= chosen_thr) == bool(lbl))
        mean_p = float(np.mean([p for _, p in items]))
        subtype_summary[st] = {"correct": correct, "total": len(items), "mean_prob": mean_p}
        print(f"  {st:8s}: {correct}/{len(items)} correct | mean P(defect)={mean_p:.3f}")

    save_plots(history_all, stage1_epochs, thr_records, chosen_thr, test_labels_int, test_probs)

    # Save per-image test predictions for error inspection
    pred_csv = os.path.join(SCRIPT_DIR, "test_predictions.csv")
    with open(pred_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rel_path", "subtype", "label", "mask_rel_path", "prob_defect", "pred_default", "pred_chosen"])
        for r, prob in zip(rows["test"], test_probs):
            writer.writerow([
                r["rel_path"],
                r["subtype"],
                r["label"],
                r["mask_rel_path"],
                f"{prob:.6f}",
                int(prob >= 0.50),
                int(prob >= chosen_thr),
            ])

    # Save metrics and chosen threshold so Task 3 and Task 4 read the exact same numbers
    summary = {
        "architecture": "EfficientNetB0",
        "img_size": IMG_SIZE,
        "chosen_threshold": chosen_thr,
        "val_metrics_default": val_metrics_default,
        "val_metrics_chosen": val_metrics_chosen,
        "test_metrics_default": test_metrics_default,
        "test_metrics_chosen": test_metrics_chosen,
        "test_by_subtype": subtype_summary,
    }
    with open(os.path.join(SCRIPT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved Keras model:   {MODEL_KERAS_PATH}")
    print(f"Saved model weights: {WEIGHTS_PATH}")
    print("Saved plots & metrics.json.")


if __name__ == "__main__":
    main()
