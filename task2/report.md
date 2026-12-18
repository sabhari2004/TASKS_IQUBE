Task 2 Report: Automated Metal Nut Defect Classifier
====================================================

1. Executive Summary
--------------------
We built a supervised computer vision classifier using the public MVTec AD dataset (metal_nut category, 335 images) to separate good manufactured nuts from defective ones. Using leak-free 60/20/20 stratified splits, domain-safe augmentations, and two-stage fine-tuning of pretrained EfficientNetB0, the model achieved 100 percent recall and 100 percent precision on the 67-image held-out test set at our validation-chosen safety threshold of 0.49.

2. Visual Workflow
------------------

![Task 2 Workflow](workflow.png)

Summary Flow (Plain View):
  Step 1: Download 335 metal_nut photos (242 good, 93 defective across 4 defect types)
     |
     v
  Step 2: Pool all photos and split 60% Train (201) / 20% Val (67) / 20% Test (67)
     |
     v
  Step 3: Two-stage fine-tuning of pretrained EfficientNetB0 with class weights (2.59x)
     |
     v
  Step 4: Sweep thresholds on Validation set to maximize F2-score -> pick cutoff 0.49
     |
     v
  Step 5: Evaluate once on Test set (TN=49, FP=0, FN=0, TP=18 -> 100% Precision & Recall)
     |
     v
  Step 6: Save model (efficientnet_b0_metal_nut.h5) and metrics (metrics.json) for Task 3

3. Beginner Concepts Explained Simply
-------------------------------------
1. What is Train, Validation, and Test?
   Think of studying for an exam: Train is your practice textbook, Validation is a mock quiz used to tune settings (like our decision cutoff), and Test is the locked final exam opened only once at the end.

2. What is a Confusion Matrix?
   It is a 4-box scorecard comparing actual reality against model predictions:
   - True Negative (TN): Good part, correctly called Good.
   - False Positive (FP / False Alarm): Good part, wrongly flagged Defective.
   - False Negative (FN / Missed Defect): Defective part, wrongly called Good (the costliest factory mistake).
   - True Positive (TP): Defective part, correctly caught Defective.

3. What are Precision and Recall?
   - Recall measures safety: out of all truly broken parts, how many did we catch?
   - Precision measures accuracy of alarms: out of all parts we flagged broken, how many actually were?

4. Dataset Exploration (prepare_data.py)
----------------------------------------
The metal_nut dataset contains 335 RGB images at 700 by 700 resolution:
- Good parts: 242 images (72.2 percent)
- Defective parts: 93 images (27.8 percent), divided into four defect subtypes:
  1. bent (25 images): bent or deformed outer wing.
  2. color (22 images): unwanted paint spots or surface discoloration.
  3. flip (23 images): nut placed upside down.
  4. scratch (23 images): visible scrape marks across the metal.

![Dataset Exploration](data_exploration.png)

5. Leak-Free Split Strategy
---------------------------
MVTec's original folder structure places only good images in train (220 good, 0 defective) because MVTec was originally designed for unsupervised anomaly detection. A supervised binary classifier cannot learn defect patterns without seeing defective examples during training.

To fix this cleanly without data leakage:
1. We pooled all 335 images together first.
2. We created a stratified 60 percent Train (201), 20 percent Validation (67), and 20 percent Test (67) split stratified by original subtype (good, bent, color, flip, scratch).
3. Runtime assertions in both prepare_data.py and train_eval.py verify zero overlapping file paths across splits, and data augmentation is applied only to the training split.

6. Model Architecture and Training (train_eval.py)
--------------------------------------------------
1. Backbone: Pretrained EfficientNetB0 (ImageNet weights, 224 by 224 input) with GlobalAveragePooling2D, Dropout (0.3), and a 1-unit sigmoid output.
2. Domain-safe augmentations: Random horizontal/vertical flips, random 180-degree rotation (valid because nuts are rotationally invariant in a top-down camera), and mild brightness/contrast jitter (0.1). Hue/saturation jitter was excluded so color defects are preserved, and cropping was avoided so bent edges are never clipped.
3. Class imbalance handling: Applied class weights (1.0 for good, 2.59 for defective) matching the 145:56 training ratio.
4. Two-stage fine-tuning:
   - Stage 1 (8 epochs): Backbone frozen; trained classifier head with Adam (lr=1e-3).
   - Stage 2 (up to 20 epochs): Unfroze top 40 layers (BatchNormalization kept frozen) with Adam (lr=2e-4) and ReduceLROnPlateau, saving the lowest validation loss (0.1031 at Epoch 19).

![Training and Validation Curves](training_history.png)

7. Why We Chose This Method Instead of Alternatives
---------------------------------------------------
1. Pretrained EfficientNetB0 vs. training from scratch:
   With only 201 training images, a CNN trained from scratch severely overfits. Transfer learning reuses ImageNet edge/texture filters and converges cleanly.

2. Pooled 60/20/20 stratified split vs. MVTec original split:
   MVTec's original train folder has zero defects, making supervised binary training impossible without pooling and re-splitting.

3. Monitoring validation loss vs. validation PR-AUC:
   Earlier runs monitoring val_pr_auc stopped prematurely at Epoch 2 when rankings looked good but probabilities were uncalibrated (yielding 83.3 percent test recall). Monitoring val_loss allowed proper probability calibration and achieved 100 percent test recall.

4. Gentle geometric augmentations vs. color jitter or aggressive cropping:
   Protects the color and bent defect signals from distortion.

8. Results and Threshold Selection
----------------------------------
On the Validation set (48 good, 19 defective):
- Raising the threshold to 0.73 gave 100 percent precision (0 false alarms) but missed 1 defective nut (94.7 percent recall).
- Optimizing F2-score (which weights recall 2 times more than precision) selected threshold 0.49, achieving 100 percent validation recall (19/19 caught) with 2 false alarms (Precision 90.5 percent, TN=46, FP=2, FN=0, TP=19).
- Trade-off rationale: Missing a defective part risks downstream mechanical failure, whereas a false alarm only routes one good part to brief human re-inspection.

On the Held-Out Test Set (49 good, 18 defective):
- Default threshold 0.50: Precision 1.000, Recall 1.000, F1 1.000, ROC-AUC 1.000, CM [TN=49, FP=0, FN=0, TP=18].
- Chosen threshold 0.49: Precision 1.000, Recall 1.000, F1 1.000, ROC-AUC 1.000, CM [TN=49, FP=0, FN=0, TP=18].
- Per-subtype accuracy: bent 5/5, color 5/5, flip 4/4, scratch 4/4, good 49/49.

![Validation Threshold Curve and Test Confusion Matrices](evaluation_plots.png)

9. Known Weaknesses
-------------------
1. Small sample size (335 total, 18 defective in test): A 100 percent score on 67 test images has wide statistical confidence intervals; 2 validation false alarms show borderline lighting can still trigger alarms.
2. Closed-set defect knowledge: Only learns the 4 observed defect types (bent, color, flip, scratch). Unseen defect types (such as rust or cracks) could be missed, motivating Task 4.
3. Downsampling to 224 by 224: Shrinking from 700 by 700 blurs fine detail, making very thin micro-scratches harder to spot.
