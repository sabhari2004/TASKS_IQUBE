# Task 4 Report: Good-Only Anomaly Detection vs. Supervised Classifier

## Goal
In real factories, defects are rare, so you often only have **good** parts to train on. Task 4 builds an anomaly detector that learns only what normal metal nuts look like, flags anything unusual, and compares directly against Task 2 on the exact same test set.

## Pictorial Workflow

![Task 4 Workflow](workflow.png)

## How It Works (`anomaly_detection.py`)
1. **Same splits as Task 2 (`splits.csv`):** Trains on the 145 good training photos only (zero defective photos used), calibrates on the 48 good validation photos, and evaluates on the exact same 67-image test set (49 good, 18 defective).
2. **Frozen pretrained backbone:** Passes images through ImageNet-pretrained `EfficientNetB0` with zero fine-tuning, producing a 7 by 7 grid (49 spatial patches) per image.
3. **Normal patch lookup bank (PatchCore-style kNN):** Saves all 7,105 normal patch vectors (`145 x 49`) into a nearest-neighbor index.
4. **Scoring and heatmaps:** Each test patch is compared to its closest normal patch. The largest patch mismatch becomes the image anomaly score (catching even small local scratches or dents), and the 7 by 7 mismatch map creates a visual heatmap.
5. **Good-only threshold (`0.6306`):** Set to the 95th percentile of the 48 good validation scores, using zero defective labels.

## Comparison Table (Same Test Set: 49 Good, 18 Defective)

| Approach | Training Data Used | Precision | Recall | AUROC | Scorecard (TN / FP / FN / TP) |
|---|---|---:|---:|---:|---|
| **Task 2: Fine-tuned EfficientNetB0** | 145 good and 56 defective | 1.000 (100%) | 1.000 (100%) | 1.000 | 49 / 0 / 0 / 18 |
| **Task 4: Frozen EfficientNetB0 + Patch kNN** | 145 good only (0 defects) | 0.818 (81.8%) | 1.000 (100%) | 0.989 | 45 / 4 / 0 / 18 |

## Anomaly Heatmaps (3 Different Defect Types)
Red areas show where the patch embeddings differ most from normal parts, pinpointing the bent wing, paint mark, and upside-down surface.

![Anomaly Heatmaps on Defective Nuts](anomaly_heatmaps.png)

## Trade-offs and Deployment Choice
- **Precision vs. label cost:** Task 2 achieves 100 percent precision (0 false alarms) because it learns exact boundaries from labeled defects, while Task 4 produces 4 false alarms (`FP = 4`) because it never sees defective examples.
- **Catching surprise defects:** Task 2 only recognizes the four defect types seen in training (`bent`, `color`, `flip`, `scratch`). Task 4 achieved **100 percent recall** (`18/18` defects caught) and `0.989` AUROC using only good images, and can flag completely new defect types while showing operators where the flaw is.
- **Which one to deploy:** Deploy **Task 4** on Day 1 of a new production line when defect photos are scarce. Once enough labeled defect examples are collected, switch to **Task 2** (with threshold `0.49`) for maximum precision, or run both together so Task 4 catches unexpected defect types.
