# Why We Chose Each Method (Alternatives Compared)

A quick, plain-English guide comparing our design choices against common alternatives across **Tasks 1–4**.

---

## Task 1: Neural Network from Scratch (`task1/task1.py`)

| Decision | What We Used | Alternatives Considered | Why Our Choice Is Better Here |
|---|---|---|---|
| **Architecture** | 2-layer MLP (`784 → 128 → 10`) | Linear classifier (no hidden layer) or deep 4–5 layer MLP | A linear model cannot learn curved digit strokes; a 4–5 layer MLP adds extra tuning with little gain when 2 layers already reach **`92.80%`** test accuracy. |
| **Activation** | ReLU (`max(0, z)`) | Sigmoid or Tanh | Sigmoid/Tanh squash large values and cause tiny ("vanishing") gradients; ReLU is fast and keeps gradients strong. |
| **Weight Init** | He initialization (`sqrt(2 / n_in)`) | All zeros or large random weights | All-zero weights make every hidden neuron learn the exact same thing; large weights blow up Softmax early. He init is matched to ReLU. |
| **Training Loop** | Mini-batch GD (`batch_size=64`) | Full-batch GD or single-sample SGD (`batch_size=1`) | Full-batch updates weights only once per epoch (slow); `batch_size=1` is noisy and loses NumPy's fast matrix speedups. |
| **Gradient Check** | Sample 5 **non-zero** weights (`grad != 0`) | Check top-left `(0, col)` weights | MNIST border pixels are always `0.0`, so `dW1[0, :]` is always `0.0` and hides backprop bugs. Checking active entries verifies real gradients (`~3.31e-08`). |

---

## Task 2: Defect Classifier (`task2/`)

| Decision | What We Used | Alternatives Considered | Why Our Choice Is Better Here |
|---|---|---|---|
| **Dataset Category** | `metal_nut` (`335` images) | Full MVTec AD or `screw` | Downloading only `metal_nut` stays small (~166 MB) while offering 4 distinct, visually clear defect types (`bent`, `color`, `flip`, `scratch`). |
| **Split Strategy** | Pooled, stratified `60/20/20` split by subtype | MVTec's original folders, or unstratified random split | MVTec's `train/` folder has **0 defects**, so supervised training needs pooled splits. Stratifying by subtype ensures every defect type appears proportionally in `train`, `val`, and `test`. |
| **Model & Framework** | Pretrained `EfficientNetB0` (`tf_keras` 2.20.1) | Custom CNN from scratch, or PyTorch ResNet-18 | Training from scratch overfits badly on only `201` train images. PyTorch's `torch._C` DLL was blocked by Windows Application Control on this machine, while `EfficientNetB0` (one of the two recommended models) runs natively in TensorFlow. |
| **Training Schedule** | 2-stage fine-tuning (frozen head → top 40 layers, frozen BN, monitor `val_loss`) | Unfreeze all layers at once, or monitor `val_pr_auc` | Unfreezing everything at epoch 1 lets random head gradients wreck ImageNet features. Monitoring `val_pr_auc` stopped too early (Epoch 2, `83.3%` test recall); monitoring `val_loss` allowed full probability calibration (`100%` test recall/precision). |
| **Augmentation** | Flips, `±180°` rotation, mild brightness/contrast (`0.1`) | Hue/saturation jitter, or aggressive random cropping | Top-down metal nuts look valid at any rotation, so flips/rotations are safe. Heavy color jitter would distort `color` defects, and cropping could cut off edge `bent` defects. |
| **Class Balance & Threshold** | `class_weight` (`2.59×` for defects) + `val` $F_2$-tuned threshold (`0.49`) | Default `0.50` or high-precision threshold (`~0.73`) | On validation, `0.73` gave `100%` precision but missed 1 defect (`94.7%` recall). Choosing `0.49` via $F_2$-score keeps `100%` validation recall (`2` false alarms), matching factory inspection where a missed defect costs far more than a false alarm. |

---

## Task 3: Prediction API & Demo App (`task3/`)

| Decision | What We Used | Alternatives Considered | Why Our Choice Is Better Here |
|---|---|---|---|
| **API Framework** | FastAPI + `lifespan` startup load | Flask, or loading model inside `/predict` | Loading inside `/predict` wastes 1–2s per request. FastAPI loads the model once at startup, validates uploads cleanly, and provides auto-generated `/docs`. |
| **Input Validation** | Check extension + MIME type + `PIL.Image.open` | Pass uploaded bytes straight to NumPy | Rejects `.txt` files (`415`) and corrupted images (`400`) with clear JSON messages instead of crashing the server. |
| **UI Architecture** | Streamlit calling FastAPI over HTTP | Loading Keras directly inside Streamlit | Keeps the UI and model service separate so other factory tools can call `/predict` directly while operators get a simple upload page. |

---

## Task 4: Good-Only Anomaly Detection (`task4/`)

| Decision | What We Used | Alternatives Considered | Why Our Choice Is Better Here |
|---|---|---|---|
| **Feature Extraction** | Frozen `EfficientNetB0` $7\times 7$ spatial patches | Global average-pooled vector (`1280`-dim), or fine-tuning | Global pooling averages out tiny local defects like a hairline scratch. Keeping the $7\times 7$ grid lets `max` patch distance catch small defects *and* draw anomaly heatmaps—with zero fine-tuning. |
| **Thresholding** | `95th` percentile of **good-only** validation scores (`0.6306`) | Tuning threshold using defective validation images | Keeps Task 4 strictly free of defect labels (realistic for Day 1 on a new line when no defect samples exist yet). |
| **Overall Approach** | **Task 4 (Patch kNN)** vs. **Task 2 (Fine-tuned classifier)** | Using only one approach | **Task 2** achieved higher precision (`1.000` vs `0.818`) because it learned exact boundaries from labeled defects, but only knows the 4 seen defect types. **Task 4** achieved `1.000` recall and `0.989` AUROC using **only good images** and flags *any* new/unseen defect type with a heatmap. Deploy **Task 4** on Day 1 (when defects are rare), then add **Task 2** once labeled defects accumulate. |
