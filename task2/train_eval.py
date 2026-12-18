import os                                          # Build file paths and set TensorFlow options
import sys                                         # Let Python find our local tf_keras folder
import csv                                         # Read splits.csv and write test predictions
import json                                        # Save final scores and chosen threshold
import random                                      # Control Python randomness
import numpy as np                                 # Work with image arrays and number lists
from PIL import Image                              # Open and resize images
import matplotlib.pyplot as plt                    # Draw training and test result charts

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # Folder where this script lives
DEPS_DIR = os.path.join(SCRIPT_DIR, "_deps")              # Local folder holding tf_keras
if os.path.isdir(DEPS_DIR) and DEPS_DIR not in sys.path:
    sys.path.insert(0, DEPS_DIR)                          # Add _deps so tf_keras loads cleanly

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"                  # Hide extra TensorFlow startup messages
os.environ["TF_USE_LEGACY_KERAS"] = "1"                   # Use tf_keras (works cleanly on this PC)
import tensorflow as tf                                   # Deep learning engine
import tf_keras as keras                                  # High-level model building API
from tf_keras import layers                               # Building blocks like Dropout and Dense
from sklearn.metrics import (                             # Tools to score precision, recall, and confusion matrix
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    ConfusionMatrixDisplay,
)

SPLITS_CSV = os.path.join(SCRIPT_DIR, "splits.csv")                            # Clean splits created by prepare_data.py
MODEL_KERAS_PATH = os.path.join(SCRIPT_DIR, "efficientnet_b0_metal_nut.h5")    # Saved model file used later in Task 3
WEIGHTS_PATH = os.path.join(SCRIPT_DIR, "efficientnet_b0_metal_nut.weights.h5")  # Best checkpoint weights during training

IMG_SIZE = 224                                            # Image size expected by EfficientNet-B0
BATCH_SIZE = 16                                           # Train on 16 images per step
SEED = 42                                                 # Fixed seed so runs are repeatable


def set_seed(seed=SEED):
    """Set random seeds so results don't jump around between runs."""
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_split_rows(csv_path):
    """Read splits.csv and check that no image appears in more than one split."""
    rows = {"train": [], "val": [], "test": []}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["label"] = int(row["label"])              # Turn "0"/"1" text into numbers
            rows[row["split"]].append(row)

    # Safety check: make sure train, val, and test have zero shared images
    train_paths = {r["rel_path"] for r in rows["train"]}
    val_paths = {r["rel_path"] for r in rows["val"]}
    test_paths = {r["rel_path"] for r in rows["test"]}
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)
    return rows


def load_images_and_labels(row_list):
    """Load images and resize to 224x224 (keep pixel values 0..255 for EfficientNetB0)."""
    imgs = []
    labels = []
    for r in row_list:
        p = os.path.join(SCRIPT_DIR, r["rel_path"])
        with Image.open(p) as im:
            im = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            imgs.append(np.asarray(im, dtype=np.float32))  # EfficientNetB0 scales pixels by itself inside the model
        labels.append(r["label"])
    return np.stack(imgs), np.array(labels, dtype=np.float32)


def build_train_dataset(X_train, y_train):
    """
    Create the training data stream with safe image augmentations:
      - Flip & rotate: a nut looks normal from any top-down angle.
      - Small brightness/contrast change only: big color shifts could hide 'color' defects.
      - No cropping: cropping might cut off a bent edge.
    """
    augmentation = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.5, fill_mode="nearest"),
        layers.RandomBrightness(factor=0.1, value_range=(0.0, 255.0)),
        layers.RandomContrast(factor=0.1),
    ], name="train_augmentation")

    ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    ds = ds.shuffle(len(X_train), seed=SEED, reshuffle_each_iteration=True)  # Mix image order every epoch
    ds = ds.batch(BATCH_SIZE)
    ds = ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)                   # Prepare next batch while current batch trains


def build_model():
    """Put a simple yes/no defect head on top of a pretrained EfficientNet-B0."""
    base_model = keras.applications.EfficientNetB0(
        weights="imagenet",                               # Start with features already learned from ImageNet
        include_top=False,                                # Remove the 1000-class ImageNet head
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base_model.trainable = False                          # Freeze pretrained layers first so training stays stable

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    x = base_model(inputs, training=False)                # Run pretrained layers in test mode
    x = layers.GlobalAveragePooling2D()(x)                # Turn 7x7 feature map into one 1280-number summary
    x = layers.Dropout(0.3)(x)                            # Randomly drop 30% of connections to prevent memorizing
    outputs = layers.Dense(1, activation="sigmoid", name="defect_prob")(x)  # Output defect chance from 0 to 1

    model = keras.Model(inputs, outputs, name="efficientnet_b0_metal_nut")
    return model, base_model


def select_threshold_on_val(val_probs, val_labels):
    """
    Pick the cutoff score on the validation set (never peek at the test set!).
    Uses F2-score, which cares 2x more about catching defects (recall) than false alarms.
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
    # If several thresholds tie for best F2, pick a lower one (<0.50) to stay extra safe on defects
    chosen = below_half[-1]["threshold"] if below_half else tied[0]["threshold"]
    return float(chosen), records


def compute_metrics(y_true, probs, threshold):
    """Calculate precision, recall, F1, F2, AUCs, and confusion matrix counts."""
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
    """Save loss/AUC training charts and threshold/confusion-matrix test charts."""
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
    set_seed(SEED)                                        # Fix random numbers for repeatable training
    rows = load_split_rows(SPLITS_CSV)                    # Load train/val/test image lists
    X_train, y_train = load_images_and_labels(rows["train"])
    X_val, y_val = load_images_and_labels(rows["val"])
    X_test, y_test = load_images_and_labels(rows["test"])

    n_good = int((y_train == 0).sum())
    n_def = int((y_train == 1).sum())
    # Give defective images ~2.59x weight because there are fewer defective samples than good ones
    class_weight = {0: 1.0, 1: n_good / n_def}
    print(f"Train samples: {len(y_train)} (good={n_good}, defective={n_def}, pos_weight={n_good/n_def:.2f})")
    print(f"Val samples:   {len(y_val)} | Test samples: {len(y_test)}")

    train_ds = build_train_dataset(X_train, y_train)
    model, base_model = build_model()

    # Stage 1: Train only the new top layer while pretrained layers stay frozen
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

    # Stage 2: Unfreeze the last 40 layers so the model fine-tunes to metal nut defects
    base_model.trainable = True
    for layer in base_model.layers[:-40]:
        layer.trainable = False                           # Keep early basic shape/edge layers frozen
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False                       # Keep BatchNorm frozen so small batches stay steady

    stage2_epochs = 20
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=2e-4),  # Use a small learning rate for gentle tuning
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(curve="ROC", name="auc"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    checkpoint_cb = keras.callbacks.ModelCheckpoint(
        WEIGHTS_PATH,
        monitor="val_loss",                               # Save the model whenever validation loss reaches a new low
        mode="min",
        save_best_only=True,
        save_weights_only=True,
        verbose=1,
    )
    lr_cb = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",                               # Cut learning rate in half if validation stops improving
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1,
    )
    early_stop_cb = keras.callbacks.EarlyStopping(
        monitor="val_loss",                               # Stop training early if no improvement for 7 epochs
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

    # Reload the best checkpoint and save the full model for Task 3
    if os.path.exists(WEIGHTS_PATH):
        model.load_weights(WEIGHTS_PATH)
    model.save(MODEL_KERAS_PATH)
    model.save_weights(WEIGHTS_PATH)

    history_all = {
        k: h1.history[k] + h2.history[k]
        for k in ["loss", "val_loss", "val_auc", "val_pr_auc"]
    }

    # Pick the best decision threshold using validation predictions
    val_probs = model.predict(X_val, batch_size=32, verbose=0).ravel()
    val_labels_int = y_val.astype(int)
    chosen_thr, thr_records = select_threshold_on_val(val_probs, val_labels_int)
    val_metrics_default = compute_metrics(val_labels_int, val_probs, 0.50)
    val_metrics_chosen = compute_metrics(val_labels_int, val_probs, chosen_thr)

    # Test the finished model once on the untouched test set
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

    # Save each test image's score to a CSV file so mistakes are easy to inspect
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
