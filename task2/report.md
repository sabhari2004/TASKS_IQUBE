# Task 2 Report: Metal Nut Defect Classifier

## Goal
Build an AI inspector that looks at a factory photo of a metal nut and decides whether it is **good** (safe to ship) or **defective** (damaged and needs to be removed).

## Pictorial Workflow

![Task 2 Workflow](workflow.png)

## 1. Exploring the Dataset (`prepare_data.py`)
We downloaded the **metal_nut** category from the public MVTec AD dataset, containing 335 color photos at 700 by 700 resolution:
- **Good parts:** 242 photos (72.2 percent)
- **Defective parts:** 93 photos (27.8 percent), covering four types of damage:
  - **bent (25):** A wing or corner of the nut is bent or dented.
  - **color (22):** Unwanted paint spot or discoloration on the surface.
  - **flip (23):** The nut was placed upside down.
  - **scratch (23):** Visible scrape marks on the metal.

![Dataset Exploration](data_exploration.png)

## 2. Leak-Free Split Strategy
Think of splitting data like studying for an exam:
- **Train set (201 photos, 60 percent):** Practice examples the model learns from.
- **Validation set (67 photos, 20 percent):** A practice quiz used to tune our cutoff threshold.
- **Test set (67 photos, 20 percent):** The locked final exam held untouched until the very end.

**Why we did not use MVTec's original folders:** MVTec puts only good photos in its `train` folder (220 good, 0 defective). A supervised classifier cannot learn what a defect looks like without seeing defective examples. So we pooled all 335 photos together first, then split them 60 / 20 / 20 while keeping the exact same balance of `good`, `bent`, `color`, `flip`, and `scratch` in every group (saved in `splits.csv`). Runtime assertions verify that zero images appear in more than one split.

## 3. Model and Training (`train_eval.py`)
Because 201 training photos is small, training a network from scratch would cause it to memorize the training photos. Instead, we used **transfer learning** with ImageNet-pretrained `EfficientNetB0` (resized to 224 by 224):
- **Safe training augmentations:** Random horizontal and vertical flips, random rotation (valid because a metal nut looks normal at any top-down angle), and mild brightness/contrast tweaks (`0.1`). We skipped hue/saturation changes because `color` is an actual defect class, and skipped random cropping so edge defects like `bent` are never cut off.
- **Handling class imbalance:** Good photos outnumber defects 2.6 to 1, so defective images were given `2.59` times weight in the loss function.
- **Two-stage fine-tuning:**
  1. **Stage 1 (8 epochs):** Freeze the `EfficientNetB0` backbone and train only the new binary output head.
  2. **Stage 2 (up to 20 epochs):** Unfreeze the top 40 layers (keeping BatchNormalization frozen) with a small learning rate (`2e-4`), saving the checkpoint with the lowest validation loss (`0.1031` at Epoch 19).

![Training and Validation Curves](training_history.png)

## 4. Test Results (67 Unseen Photos)

Plain-English scorecard guide:
- **TN (True Negative):** Good part, correctly called good.
- **FP (False Positive / False Alarm):** Good part, wrongly flagged as defective.
- **FN (False Negative / Missed Defect):** Defective part, wrongly called good (the riskiest mistake).
- **TP (True Positive):** Defective part, correctly caught.
- **Precision:** Out of all parts flagged defective, how many were truly defective.
- **Recall:** Out of all truly defective parts, how many were caught.

| Threshold | Precision | Recall | Accuracy | Scorecard (TN / FP / FN / TP) |
|---|---:|---:|---:|---|
| Default (0.50) | 1.000 (100%) | 1.000 (100%) | 1.000 (100%) | 49 / 0 / 0 / 18 |
| **Chosen (0.49)** | **1.000 (100%)** | **1.000 (100%)** | **1.000 (100%)** | **49 / 0 / 0 / 18** |

Every category on the test set scored 100 percent: `5/5` bent, `5/5` color, `4/4` flip, `4/4` scratch, and `49/49` good.

![Validation Threshold Curve and Test Confusion Matrices](evaluation_plots.png)

## 5. Why We Chose Threshold 0.49
The model outputs a probability between 0.00 (good) and 1.00 (defective). We chose the cutoff using the **validation set** (48 good, 19 defective):
- In factory inspection, **a missed defect (FN) is far costlier than a false alarm (FP)**. Shipping a faulty nut risks assembly failure, while a false alarm only triggers a quick human re-check.
- On the validation set, raising the cutoff to `0.73` achieved 100 percent precision (0 false alarms) **but missed 1 defective nut** (94.7 percent recall).
- By optimizing **F2-score** (which weights recall twice as heavily as precision), we chose **0.49**: it achieved **100 percent validation recall** (`19/19` defects caught) with only 2 false alarms (`TN=46, FP=2, FN=0, TP=19`).

## 6. Known Weaknesses
1. **Small dataset size (335 total, 18 defects in test):** Scoring 100 percent on 67 test images has wide statistical uncertainty, and 2 good parts on validation still triggered false alarms.
2. **Closed-set defect assumption:** Supervised training only teaches the four known defect types (`bent`, `color`, `flip`, `scratch`). Brand-new defect types (such as rust or cracks) could be missed, which is why Task 4 builds a good-only anomaly detector.
3. **Resizing from 700x700 to 224x224:** Downsampling discards fine surface detail, making tiny hairline scratches harder to spot.
4. **Saved artifacts for Task 3:** Full model saved to `efficientnet_b0_metal_nut.h5`, weights to `efficientnet_b0_metal_nut.weights.h5`, and threshold/metrics to `metrics.json`.
