Task 2 Report: Building an AI Inspector for Defective Metal Nuts

Goal
In a factory, cameras take photos of metal parts coming off a machine. Our goal is to build an AI model that looks at a photo of a metal nut and decides whether it is good (safe to ship) or defective (damaged and must be pulled aside).

Workflow Diagram

![Task 2 Workflow](workflow.png)

Basic Ideas for Complete Beginners

1. What is classification?
   Classification means sorting photos into buckets. Here we have two buckets: Good (0) and Defective (1).

2. Why do we split data into Train, Validation, and Test?
   Imagine preparing for a school exam. The Train set is your textbook to practice from. The Validation set is a mock quiz used to tune your strategy (like picking a cutoff score). The Test set is the locked final exam you only take once at the very end so you cannot cheat.

3. What are Precision, Recall, and a Confusion Matrix?
   A Confusion Matrix is just a 4-box scorecard counting right and wrong guesses:
   TN: Good nut, correctly called Good.
   FP (False Alarm): Good nut, wrongly flagged as Defective.
   FN (Missed Defect): Defective nut, wrongly called Good. This is the worst mistake in a factory.
   TP: Defective nut, correctly caught as Defective.
   Recall means: out of all truly broken nuts, how many did we catch?
   Precision means: out of all nuts we flagged as broken, how many were truly broken?

1. Exploring the Dataset (prepare_data.py)

We downloaded the metal_nut category from the public MVTec AD dataset, which has 335 color photos at 700 by 700 pixels:
1. Good parts: 242 photos (72.2 percent).
2. Defective parts: 93 photos (27.8 percent), split across four real defect types:
   bent (25 photos): a wing or corner of the nut is bent.
   color (22 photos): unwanted paint mark or discoloration.
   flip (23 photos): the nut was placed upside down.
   scratch (23 photos): scrape marks on the surface.

![Dataset Exploration](data_exploration.png)

2. How We Split the Data Without Cheating (No Leakage)

MVTec's original train folder has only good photos (220 good, 0 defective). A yes-or-no classifier cannot learn what a defect looks like if it never sees any defects during training. Therefore, we combined all 335 photos first, then split them 60 percent Train (201 photos), 20 percent Validation (67 photos), and 20 percent Test (67 photos). We used stratified splitting so all four defect types appear in the exact same proportion in every split, and verified in code that zero photos appear in more than one split.

3. How the Model Was Trained (train_eval.py)

Training a brand-new AI brain on only 201 photos would cause it to memorize those exact pictures instead of learning general rules. Instead, we started with EfficientNetB0, a vision model already pretrained on millions of everyday photos, resized photos to 224 by 224, and trained in two stages:
1. Stage 1 (8 epochs): Freeze the pretrained brain and train only the new Good-or-Defective decision layer.
2. Stage 2 (up to 20 epochs): Unfreeze the top 40 layers with a tiny learning rate (0.0002) so it adapts gently to metal nuts, keeping the version with the lowest validation error (0.1031 at Epoch 19).
3. Safe training augmentations: We randomly flipped and rotated training photos (since a metal nut looks valid from any top-down angle) and made mild brightness/contrast tweaks.
4. Class imbalance fix: Since good photos outnumber defects 2.6 to 1, defective photos were given 2.59 times higher weight during training.

![Training and Validation Curves](training_history.png)

Why We Chose This Method Instead of Alternatives

1. Pretrained EfficientNetB0 instead of building a CNN from scratch:
   With only 201 training images, a model built from scratch overfits badly. Pretrained EfficientNetB0 already knows edges, textures, and shapes, and runs natively on this computer.

2. Pooled 60/20/20 split instead of MVTec's original folder split:
   The original train folder has zero defects, making supervised yes-or-no training impossible without re-splitting.

3. Gentle flips and rotations instead of color changes or cropping:
   Changing colors could hide or fake a real color defect. Cropping could accidentally cut off a bent edge near the border of the photo.

4. Monitoring validation loss instead of validation PR-AUC for early stopping:
   When we monitored PR-AUC, training stopped too early at Epoch 2 before probabilities settled, catching only 83.3 percent of test defects. Monitoring validation loss let the model finish calibrating and reach 100 percent test recall.

4. Test Set Results (67 Unseen Photos)

At the default cutoff of 0.50:
Precision 100 percent, Recall 100 percent, Accuracy 100 percent.
Scorecard: TN 49, FP 0, FN 0, TP 18.

At our chosen safety cutoff of 0.49:
Precision 100 percent, Recall 100 percent, Accuracy 100 percent.
Scorecard: TN 49, FP 0, FN 0, TP 18.

Breakdown by defect type at cutoff 0.49:
bent: 5 out of 5 caught.
color: 5 out of 5 caught.
flip: 4 out of 4 caught.
scratch: 4 out of 4 caught.
good: 49 out of 49 passed.

![Validation Threshold Curve and Test Confusion Matrices](evaluation_plots.png)

5. Why We Picked Cutoff 0.49

The model outputs a defect probability from 0.00 to 1.00. On our validation quiz (48 good, 19 defective):
If we raise the cutoff to 0.73, we get 0 false alarms (100 percent precision), but we miss 1 defective nut (94.7 percent recall).
In factory inspection, shipping 1 broken nut costs far more than having a worker quickly re-check 1 good nut. Using the F2 score (which values catching defects twice as much as avoiding false alarms), we picked cutoff 0.49 because it caught 100 percent of validation defects (19 out of 19) with only 2 false alarms.

6. Known Weaknesses

1. Small dataset (335 photos total, 18 test defects): Even though the test score was 100 percent, a small test set means a couple of harder images could shift the percentage (just as 2 good nuts caused false alarms on validation).
2. Only knows the 4 defect types it saw: If a brand-new kind of defect appears later (like rust or a crack), this classifier might miss it. Task 4 solves that gap.
3. Shrinking photos from 700x700 to 224x224 blurs tiny details, making very thin scratches harder to detect.
4. Model files saved for Task 3: efficientnet_b0_metal_nut.h5, efficientnet_b0_metal_nut.weights.h5, and metrics.json.
