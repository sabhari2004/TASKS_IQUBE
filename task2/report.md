# Task 2 Report: MVTec AD `metal_nut` Defect Classifier

## 1. Dataset & Exploration
We selected the **`metal_nut`** category from the MVTec AD dataset (`335` RGB images at `700 × 700` resolution; `430` total files including `93` pixel-level ground-truth masks).
- **Original MVTec folders:** `train/` contains `220` `good` images and `0` defective images (designed for unsupervised anomaly detection). `test/` contains `22` `good` images and `93` defective images across four defect types:
  - `bent`: `25`
  - `color`: `22`
  - `flip`: `23` (nut placed upside-down)
  - `scratch`: `23`
- **Overall class balance:** `242` good (`72.2%`) vs. `93` defective (`27.8%`), an imbalance ratio of roughly `2.6 : 1`.

See [data_exploration.png](file:///c:/Users/HP/Desktop/Tasks/task2/data_exploration.png) for class distributions and sample images.

---

## 2. Leak-Free Split Strategy
Because MVTec's `train/` directory has no defective examples, a supervised classifier cannot train directly on the original folder split. Instead, we:
1. **Pooled** all `335` images (`242` good + `93` defective) before splitting.
2. Applied a **stratified 60% / 20% / 20% split** (`random_state=42`) stratified by **original subtype** (`good`, `bent`, `color`, `flip`, `scratch`) so every split contains proportional examples of all four defect types:
   - **Train (`201`):** `145` good, `56` defective (`15` bent, `13` color, `14` flip, `14` scratch)
   - **Validation (`67`):** `48` good, `19` defective (`5` bent, `4` color, `5` flip, `5` scratch)
   - **Test (`67`):** `49` good, `18` defective (`5` bent, `5` color, `4` flip, `4` scratch)
3. **Zero leakage guarantees:** Disjoint file paths are persisted in [splits.csv](file:///c:/Users/HP/Desktop/Tasks/task2/splits.csv) and asserted at runtime; augmentations are applied dynamically only to the `train` split.

---

## 3. Model Architecture & Training
- **Backbone:** Pretrained `EfficientNetB0` (ImageNet weights, `224 × 224` input) with a `GlobalAveragePooling2D`, `Dropout(0.3)`, and a single sigmoid output unit predicting $P(\text{defective})$.
- **Domain-specific augmentation (train only):** Horizontal/vertical flips and $\pm 180^\circ$ rotations (valid because top-down metal nuts are rotationally invariant in the image plane), plus mild brightness/contrast jitter (`0.1`). Hue/saturation shifts were intentionally omitted because `color` is an actual defect class, and aggressive cropping was avoided so edge defects (`bent`) are never cropped out.
- **Two-stage fine-tuning:**
  - *Stage 1 (8 epochs):* Froze `EfficientNetB0`, trained the classifier head (`Adam`, `lr=1e-3`) with `class_weight={0: 1.0, 1: 2.59}` to upweight defective samples.
  - *Stage 2 (20 epochs):* Unfroze the top 40 layers (keeping `BatchNormalization` frozen), fine-tuned with `Adam(2e-4)` + `ReduceLROnPlateau`, checkpointing on lowest `val_loss` (`0.1031` at Epoch 19).

---

## 4. Results (Test Set, `n = 67`)

| Threshold | Precision | Recall | F1 | F2 | Accuracy | ROC-AUC | PR-AUC | Confusion Matrix (TN / FP / FN / TP) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Default (`0.50`) | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `49 / 0 / 0 / 18` |
| **Chosen (`0.49`)** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`49 / 0 / 0 / 18`** |

**Test breakdown by subtype (`t = 0.49`):**
- `bent`: `5/5` (mean $P(\text{defect}) = 0.981$)
- `color`: `5/5` (mean $P(\text{defect}) = 0.996$)
- `flip`: `4/4` (mean $P(\text{defect}) = 1.000$)
- `scratch`: `4/4` (mean $P(\text{defect}) = 0.999$)
- `good`: `49/49` (mean $P(\text{defect}) = 0.057$)

See [training_history.png](file:///c:/Users/HP/Desktop/Tasks/task2/training_history.png) and [evaluation_plots.png](file:///c:/Users/HP/Desktop/Tasks/task2/evaluation_plots.png).

---

## 5. Decision Threshold Choice
On the **validation set** (`48` good, `19` defective), we swept thresholds from `0.10` to `0.90` and optimized **$F_2$-score** (which weights Recall $2\times$ more than Precision), breaking ties in favor of the lower (more conservative) threshold:
- Raising the threshold to `~0.73` would yield `100%` validation precision (`0` false alarms), **but drops validation recall to `94.7%`** (`1` missed defect).
- At **`t = 0.49`** (tied max $F_2 = 0.979$), validation **Recall is `100%` (`19/19`)** and Precision is `90.5%` (`TN=46, FP=2, FN=0, TP=19`).
- **Trade-off rationale:** On a manufacturing line, a missed defect (False Negative) risks shipping a faulty nut that can fail in assembly or trigger a costly recall, whereas a false alarm (False Positive) only routes a good part to quick secondary inspection. Therefore, accepting `2` false alarms on validation to preserve zero missed defects is the right operational choice.

---

## 6. Known Weaknesses
1. **Small sample size (`335` images total; `18` defective in test):** Achieving `100%` on a 67-image test set has wide statistical confidence intervals—only 2–3 harder samples could shift metrics noticeably (as seen on validation where `2` good nuts triggered false alarms).
2. **Closed-set defect assumption:** Supervised fine-tuning only learns the four observed defect modes (`bent`, `color`, `flip`, `scratch`). Novel defect types (e.g., rust, cracks, missing threads) or lighting shifts on a real factory camera may be misclassified—which Task 4's good-only anomaly detector directly addresses.
3. **Downsampling to `224 × 224`:** Resizing from `700 × 700` discards fine spatial detail, making hairline micro-scratches harder to spot than gross defects like `flip`.
4. **Saved Artifacts for Task 3:** Full model saved to `efficientnet_b0_metal_nut.h5`, standalone weights to `efficientnet_b0_metal_nut.weights.h5`, and threshold/metrics metadata to `metrics.json`.
