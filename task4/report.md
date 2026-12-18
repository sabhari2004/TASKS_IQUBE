# Task 4: Good-Only Anomaly Detection vs. Supervised Classifier

## Method
Using the exact same `metal_nut` splits from [splits.csv](../task2/splits.csv):
1. **Training (`145` good images only):** Extracted $7 \times 7 \times 1280$ L2-normalized spatial patch embeddings from a **frozen ImageNet-pretrained `EfficientNetB0`** (no fine-tuning, zero defective images).
2. **Scoring (PatchCore-style 1-NN):** Each test image's $7 \times 7$ patches are matched against the `7,105` normal training patches via Euclidean distance; the image anomaly score is the **maximum patch distance** (which catches small local defects like scratches or dents).
3. **Threshold (`0.6306`):** Set to the **95th percentile** of normal validation scores (`48` good val images), still using zero defective labels.

---

## Comparison Table (Same Test Set: `49` Good, `18` Defective)

| Approach | Training Data Used | Precision | Recall | AUROC | Confusion Matrix (TN / FP / FN / TP) |
|---|---|---:|---:|---:|---|
| **Task 2: Fine-tuned `EfficientNetB0`** | `145` good + `56` defective | `1.000` | `1.000` | `1.000` | `49 / 0 / 0 / 18` |
| **Task 4: Frozen `EfficientNetB0` + Patch kNN** | `145` good **only** | `0.818` | `1.000` | `0.989` | `45 / 4 / 0 / 18` |

---

## Trade-offs & Which One to Deploy
- **Accuracy vs. Label Cost:** Task 2 achieves higher precision (`1.000` vs. `0.818`) because supervised fine-tuning learns exact decision boundaries between good parts and the 4 known defect types. Task 4 pays a modest false-alarm cost (`4` false positives on good parts) because it never sees defective examples.
- **Open-Set Generalization:** Task 2 only knows the 4 defect types seen during training (`bent`, `color`, `flip`, `scratch`) and can fail silently on brand-new defect modes (e.g., rust or cracks). Task 4 flags *any* visual deviation from normal parts and localizes it with a spatial heatmap ([anomaly_heatmaps.png](file:///c:/Users/HP/Desktop/Tasks/task4/anomaly_heatmaps.png)).
- **Deployment Recommendation:**
  - **On Day 1 (new production line / rare defects):** Deploy **Task 4 (Good-only Patch kNN)** because it needs only normal parts, catches `100%` of defects (`AUROC = 0.989`), and highlights *where* the anomaly is for human operators.
  - **Once labeled defects accumulate (or in a two-stage pipeline):** Use **Task 2** (with threshold `0.49`) for the highest precision on known defects, or pair **Task 2** with **Task 4** as a safety net for unexpected defect types.
