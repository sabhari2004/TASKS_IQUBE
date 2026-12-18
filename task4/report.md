Task 4 Report: Good-Only Anomaly Detection vs. Supervised Classifier
====================================================================

1. Executive Summary
--------------------
In real manufacturing lines, defects are rare when a new product launches, leaving only good parts for training. Task 4 builds a good-only anomaly detector using a frozen pretrained EfficientNetB0 backbone and spatial patch k-Nearest Neighbors (kNN). Evaluated on the exact same 67-image test set as Task 2, it caught 100 percent of defects (Recall 1.000, Precision 0.818, AUROC 0.989) without ever seeing a single defective training photo, and generated spatial heatmaps pinpointing each flaw.

2. Visual Workflow
------------------

![Task 4 Workflow](workflow.png)

Summary Flow (Plain View):
  Step 1: Load only the 145 good training photos from Task 2's splits.csv (0 defective photos)
     |
     v
  Step 2: Pass photos through frozen ImageNet EfficientNetB0 to get a 7 by 7 patch grid (49 patches)
     |
     v
  Step 3: Store all 7,105 L2-normalized normal patches in a 1-NN lookup memory bank
     |
     v
  Step 4: Set alarm threshold at the 95th percentile of 48 good validation photos (0.6306)
     |
     v
  Step 5: Score Task 2's test set using the maximum patch distance per image
     |
     v
  Step 6: Achieve 100% Recall (0.989 AUROC) and plot anomaly heatmaps on defective parts

3. Beginner Concepts Explained Simply
-------------------------------------
1. What is anomaly detection?
   Instead of learning from examples of broken parts, the computer only learns what normal parts look like. Anything noticeably different from all normal examples is flagged as an anomaly.

2. Why split each photo into 49 patches (7 by 7)?
   Averaging an entire image into one vector can hide a small scratch or dent. Comparing 49 small spatial patches individually catches tiny local flaws and reveals exactly where on the nut the flaw sits.

3. What does AUROC mean?
   AUROC scores how well the model separates good parts from defective ones across every possible threshold. 0.500 is random guessing, and 1.000 is perfect separation.

4. Why We Chose This Method Instead of Alternatives
---------------------------------------------------
1. 7 by 7 spatial patch kNN vs. global image pooling:
   Global pooling blends the whole nut together and weakens sensitivity to small defects like scratches. Patch-level matching preserves local detail and gives free spatial heatmaps.

2. Good-only 95th-percentile threshold vs. tuning threshold on defective validation images:
   Keeps Task 4 strictly free of defect labels, matching real Day 1 factory deployment before defects have been collected.

3. Frozen ImageNet backbone vs. fine-tuning:
   Fine-tuning with only one class (good only) collapses features toward a single constant; keeping the pretrained backbone frozen preserves rich visual texture descriptors.

5. Direct Comparison with Task 2 (Same Test Set: 49 Good, 18 Defective)
-----------------------------------------------------------------------
Task 2 (Supervised Fine-tuned EfficientNetB0, trained on 145 good + 56 defective):
  Precision: 1.000 (100 percent)
  Recall:    1.000 (100 percent)
  AUROC:     1.000
  Scorecard: TN=49, FP=0, FN=0, TP=18

Task 4 (Good-Only Frozen EfficientNetB0 + Patch kNN, trained on 145 good only):
  Precision: 0.818 (81.8 percent)
  Recall:    1.000 (100 percent)
  AUROC:     0.989
  Scorecard: TN=45, FP=4, FN=0, TP=18

6. Spatial Anomaly Heatmaps (Bonus)
-----------------------------------
Upsampling the 7 by 7 patch distance grids highlights defective regions in bright red, directly pinpointing the bent wing, paint mark, and upside-down surface.

![Anomaly Heatmaps on Defective Nuts](anomaly_heatmaps.png)

7. Trade-offs and Deployment Recommendation
-------------------------------------------
1. Precision vs. Label Cost:
   Task 2 achieves 100 percent precision (0 false alarms) because supervised fine-tuning learns exact boundaries from labeled defects. Task 4 incurs 4 false alarms on good parts because it never sees defective examples.

2. Open-Set Generalization:
   Task 2 only knows the 4 defect types seen during training (bent, color, flip, scratch). Task 4 catches 100 percent of defects without defect labels and can flag brand-new, unexpected defect types while showing operators where the flaw is.

3. Recommended Deployment Strategy:
   Deploy Task 4 on Day 1 of a new production line when defects are scarce. Once labeled defect examples accumulate, transition to Task 2 (with cutoff 0.49) for zero false alarms, or pair both models so Task 4 serves as a safety net for novel defect types.
